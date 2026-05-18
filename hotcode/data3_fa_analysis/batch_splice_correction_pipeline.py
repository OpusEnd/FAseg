#!/usr/bin/env python3
"""
batch_splice_correction_pipeline.py
====================================
Apply splice-excision thermal correction to ALL heated datasets,
then re-run step-function analysis and regenerate heatmaps.

Algorithm (generalized from DS1W1 splice-S1):
  1. Load each dataset's existing cell_mapping.pkl (GMM/KMeans-based)
  2. Per-cell: smooth mean intensity -> detect peak->trough thermal drop
  3. Per-track: excise cut frames, shift post-cut intensity, renumber frames
  4. Save corrected measurements.csv
  5. Re-run step-function + heatmaps on corrected data

Heated datasets (heat onset at local ~45s, center of 90s window):
  DS2W1, DS2W2, DS2W4, DS3W1, DS3W3, DS4W1, DS4W2, DS4W3, DS6W1
"""
from __future__ import annotations

import json, os, pickle, time, warnings, re
from pathlib import Path
import yaml

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.ndimage import distance_transform_edt
import tifffile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.family": "sans-serif", "axes.unicode_minus": False,
})

FA_DIR = Path("/data3/fa_analysis")
CELL_COLORS = ["#E74C3C", "#3498DB", "#2ECC71", "#F39C12", "#9B59B6",
               "#1ABC9C", "#E67E22", "#34495E"]
MIN_FRAMES = 20
SAVE_SVG = os.getenv("SAVE_SVG", "0") == "1"
RUN_KINETICS_HEATMAPS = os.getenv("RUN_KINETICS_HEATMAPS", "1") == "1"
RUN_SPEED_HEATMAPS = os.getenv("RUN_SPEED_HEATMAPS", "1") == "1"
JUMPRATE_BIN_S = float(os.getenv("JUMPRATE_BIN_S", "3.0"))
HEATMAP_PCT_LOW = float(os.getenv("HEATMAP_PCT_LOW", "5"))
HEATMAP_PCT_HIGH = float(os.getenv("HEATMAP_PCT_HIGH", "95"))
PANEL_MAX_COLS = int(os.getenv("PANEL_MAX_COLS", "10"))
PANEL_BINS_PER_PAGE = int(os.getenv("PANEL_BINS_PER_PAGE", "30"))
DENSITY_MIN_ACTIVE_FA = int(os.getenv("DENSITY_MIN_ACTIVE_FA", "10"))
MASK_DIR = Path(os.getenv("MASK_DIR", "/data3/fa_analysis/mask"))
USE_MASK_ASSIGN = os.getenv("USE_MASK_ASSIGN", "1") == "1"
SPLICE_PLAN_PATH = Path(os.getenv("SPLICE_PLAN_PATH", "/home/inspur/focal_site_profiling_deploy/focal_site_profiling/datasets_splice_plan.yaml"))
DATASET_FILTER = set([s.strip() for s in os.getenv("DATASET_FILTER", "").split(",") if s.strip()])
SPLICE_ONLY = os.getenv("SPLICE_ONLY", "0") == "1"
POSTPROC_ONLY = (os.getenv("POSTPROC_ONLY", "0") == "1") or (os.getenv("REPORT_ONLY", "0") == "1")
HEATMAP_ONLY = os.getenv("HEATMAP_ONLY", "0") == "1"

# Splice consistency with DS1 runner
ALIGN_CELL_MINIMUM = True
SPLICE_OUTLIER_REMOVE = True
SPLICE_OUTLIER_WINDOW = 5
SPLICE_OUTLIER_SIGMA = 3.0
SPLICE_OUTLIER_MIN_ABS_JUMP = 5.0
SPLICE_OUTLIER_MAX_REMOVE_EACH_SIDE = 2

HEATED_DATASETS = [
    {"key": "DS2W1", "dir": FA_DIR / "DS2W1_raw_20260321"},
    {"key": "DS2W2", "dir": FA_DIR / "DS2W2_raw_20260321"},
    {"key": "DS2W4", "dir": FA_DIR / "DS2W4_raw_20260321"},
    {"key": "DS3W1", "dir": FA_DIR / "DS3W1_raw_20260321"},
    {"key": "DS3W3", "dir": FA_DIR / "DS3W3_raw_20260321"},
    {"key": "DS4W1", "dir": FA_DIR / "DS4W1_raw_20260321"},
    {"key": "DS4W2", "dir": FA_DIR / "DS4W2_raw_20260321"},
    {"key": "DS4W3", "dir": FA_DIR / "DS4W3_raw_20260321"},
    {"key": "DS6W1", "dir": FA_DIR / "DS6W1_raw_20260321"},
]

_DS_OVERRIDES = {}
if SPLICE_PLAN_PATH.exists():
    try:
        _plan = yaml.safe_load(SPLICE_PLAN_PATH.read_text())
        for d in _plan.get("datasets", []):
            did = str(d.get("dataset_id", "")).strip()
            if did:
                _DS_OVERRIDES[did] = d.get("overrides", {}) or {}
    except Exception:
        _DS_OVERRIDES = {}


def _splice_params_for_ds(ds_key: str):
    ov = _DS_OVERRIDES.get(ds_key, {})
    sr = ov.get("search_range_s", [2.0, 20.0])
    if not (isinstance(sr, (list, tuple)) and len(sr) == 2):
        sr = [2.0, 20.0]
    return {
        "smooth_w": int(ov.get("smooth_window_frames", 200)),
        "search_range_s": (float(sr[0]), float(sr[1])),
        "max_cut_duration_s": float(ov.get("max_cut_duration_s", 8.0)),
        "drop_threshold_pct": float(ov.get("drop_threshold_pct", 0.15)),
    }


def _ds_label_from_key(ds_key: str) -> str | None:
    m = re.match(r"(DS\d+)", str(ds_key))
    return m.group(1) if m else None


def assign_by_mask(df: pd.DataFrame, ds_key: str):
    ds_label = _ds_label_from_key(ds_key)
    if not ds_label:
        return None
    mask_path = MASK_DIR / f"{ds_label}.tif"
    if not mask_path.exists():
        return None
    mask = tifffile.imread(str(mask_path))
    if mask.ndim > 2:
        mask = mask.squeeze()
    mask = np.asarray(mask)
    if mask.ndim != 2:
        return None
    raw_labels = np.unique(mask[mask > 0])
    if len(raw_labels) == 0:
        return None
    raw_labels = np.sort(raw_labels)
    remap = {int(v): i + 1 for i, v in enumerate(raw_labels.tolist())}
    mask_std = np.zeros_like(mask, dtype=np.int32)
    for rv, nv in remap.items():
        mask_std[mask == rv] = nv
    if np.any(mask_std == 0):
        _, inds = distance_transform_edt(mask_std == 0, return_indices=True)
        nearest_label = mask_std[inds[0], inds[1]]
    else:
        nearest_label = mask_std
    cents = df.groupby("track_id")[["centroid_x", "centroid_y"]].mean()
    x = np.clip(np.rint(cents["centroid_x"].to_numpy()).astype(int), 0, mask_std.shape[1] - 1)
    y = np.clip(np.rint(cents["centroid_y"].to_numpy()).astype(int), 0, mask_std.shape[0] - 1)
    labels = nearest_label[y, x].astype(int)
    labels[labels <= 0] = 1
    cents["cell"] = labels
    return cents["cell"].to_dict()


def mask_grid_for_dataset(ds_key: str, nx: int, ny: int):
    ds_label = _ds_label_from_key(ds_key)
    if not ds_label:
        return None
    p = MASK_DIR / f"{ds_label}.tif"
    if not p.exists():
        return None
    m = tifffile.imread(str(p))
    if m.ndim > 2:
        m = m.squeeze()
    m = np.asarray(m)
    if m.ndim != 2:
        return None
    yy = np.linspace(0, m.shape[0] - 1, ny).astype(int)
    xx = np.linspace(0, m.shape[1] - 1, nx).astype(int)
    g = (m[np.ix_(yy, xx)] > 0).astype(float)
    return g


# ======== Section 1: Splice-Excision Correction ========

def detect_cut_window(df_cell, fi, stim_start_s,
                      smooth_w=200, search_range_s=(2.0, 20.0),
                      max_cut_duration_s=8.0, drop_threshold_pct=0.15):
    mn = df_cell.groupby('frame')['intensity_mean'].mean()
    mn_s = pd.Series(uniform_filter1d(mn.values, smooth_w), index=mn.index)

    stim_f = int(stim_start_s / fi)
    search_f0 = stim_f + int(search_range_s[0] / fi)
    search_f1 = stim_f + int(search_range_s[1] / fi)
    search_f1 = min(search_f1, mn_s.index.max())

    region = mn_s.loc[search_f0:search_f1]
    if len(region) < 20:
        return None

    mid = search_f0 + (search_f1 - search_f0) // 3
    peak_region = mn_s.loc[search_f0:mid]
    if len(peak_region) == 0:
        return None
    peak_f = int(peak_region.idxmax())
    peak_v = float(peak_region.loc[peak_f])

    trough_region = mn_s.loc[peak_f:search_f1]
    if len(trough_region) == 0:
        return None
    trough_f_raw = int(trough_region.idxmin())

    max_cut_frames = int(max_cut_duration_s / fi)
    if (trough_f_raw - peak_f) > max_cut_frames:
        capped_f = peak_f + max_cut_frames
        capped_region = mn_s.loc[peak_f:capped_f]
        trough_f = int(capped_region.idxmin())
        trough_v = float(capped_region.loc[trough_f])
        print(f"    [CAP] trough {trough_f_raw} ({trough_f_raw*fi:.2f}s) -> "
              f"{trough_f} ({trough_f*fi:.2f}s)", flush=True)
    else:
        trough_f = trough_f_raw
        trough_v = float(mn_s.loc[trough_f])

    drop = peak_v - trough_v
    drop_pct = drop / peak_v * 100 if peak_v > 0 else 0

    if drop_pct < drop_threshold_pct:
        print(f"    [SKIP] drop={drop_pct:.2f}% < {drop_threshold_pct:.2f}% threshold", flush=True)
        return None

    return {
        'cut_start': peak_f, 'cut_end': trough_f,
        'peak_val': peak_v, 'trough_val': trough_v,
        'drop': float(drop), 'drop_pct': float(drop_pct),
        'cut_duration_s': float((trough_f - peak_f) * fi),
        'cut_frames': trough_f - peak_f,
    }


def _remove_splice_outliers(pre_vals: np.ndarray, post_vals: np.ndarray) -> tuple[int, int]:
    if len(pre_vals) == 0 or len(post_vals) == 0:
        return 0, 0
    jump = float(post_vals[0] - pre_vals[-1])
    local = np.concatenate([pre_vals[-SPLICE_OUTLIER_WINDOW:], post_vals[:SPLICE_OUTLIER_WINDOW]])
    if len(local) < 4:
        local_std = 0.0
    else:
        local_std = float(np.std(np.diff(local.astype(float))))
    thr = max(SPLICE_OUTLIER_MIN_ABS_JUMP, SPLICE_OUTLIER_SIGMA * local_std)
    if abs(jump) <= thr:
        return 0, 0
    rm = min(SPLICE_OUTLIER_MAX_REMOVE_EACH_SIDE, len(pre_vals), len(post_vals), 1)
    return rm, rm


def align_cell_minimum(df: pd.DataFrame, cell_col: str = "cell") -> tuple[pd.DataFrame, dict]:
    out = df.copy()
    shifts = {}
    for cid, g in out.groupby(cell_col):
        curve = g.groupby("frame")["intensity_mean"].mean()
        if len(curve) == 0:
            shifts[int(cid)] = 0.0
            continue
        min_v = float(curve.min())
        out.loc[g.index, "intensity_mean"] = out.loc[g.index, "intensity_mean"] - min_v
        shifts[int(cid)] = min_v
    out["intensity_mean"] = out["intensity_mean"].clip(lower=1e-6)
    return out, shifts


def apply_splice_correction(df, fi, cell_map, stim_start_s=45.0, ds_key=""):
    df = df.copy()
    if "frame_raw" not in df.columns:
        df["frame_raw"] = df["frame"].astype(int)
    if "t_raw" not in df.columns:
        df["t_raw"] = df["frame_raw"] * fi
    df['cell'] = df['track_id'].map(cell_map)
    cell_ids = sorted(set(cell_map.values()))
    splice_info = {}
    splice_outlier_removed = {}
    result_parts = []
    edge_frames = 30

    for cid in cell_ids:
        mask = df.cell == cid
        df_cell = df[mask].copy()
        n_tracks = df_cell.track_id.nunique()
        print(f"\n  Cell {cid}: {n_tracks} tracks", flush=True)

        sp = _splice_params_for_ds(ds_key)
        cut = detect_cut_window(
            df_cell, fi, stim_start_s,
            smooth_w=sp["smooth_w"],
            search_range_s=sp["search_range_s"],
            max_cut_duration_s=sp["max_cut_duration_s"],
            drop_threshold_pct=sp["drop_threshold_pct"],
        )
        if cut is None:
            print(f"    -> No cut applied", flush=True)
            result_parts.append(df_cell)
            splice_info[cid] = {'cut_applied': False}
            continue

        print(f"    Cut: frame {cut['cut_start']}..{cut['cut_end']} "
              f"({cut['cut_start']*fi:.2f}s..{cut['cut_end']*fi:.2f}s), "
              f"dur={cut['cut_duration_s']:.2f}s, drop={cut['drop']:.2f} ({cut['drop_pct']:.2f}%)",
              flush=True)

        cut_start = cut['cut_start']
        cut_end = cut['cut_end']
        n_cut = cut_end - cut_start

        spliced = []
        shifts = []
        for tid, grp in df_cell.groupby('track_id'):
            grp = grp.sort_values('frame').copy()
            frames = grp['frame'].values

            pre_mask = frames < cut_start
            cut_mask = (frames >= cut_start) & (frames <= cut_end)
            post_mask = frames > cut_end

            n_pre = pre_mask.sum()
            n_post = post_mask.sum()
            n_cut_here = cut_mask.sum()

            if n_cut_here == 0:
                if n_pre > 0 and n_post == 0:
                    spliced.append(grp)
                elif n_pre == 0 and n_post > 0:
                    g = grp.copy()
                    g['frame'] = g['frame'] - n_cut
                    g['t'] = g['frame'] * fi
                    g['intensity_mean'] = g['intensity_mean'] + cut['drop']
                    spliced.append(g)
                    shifts.append(cut['drop'])
                else:
                    spliced.append(grp)
                continue

            pre_part = grp[pre_mask]
            post_part = grp[post_mask]

            if n_pre > 0 and n_post > 0:
                pre_level = pre_part.tail(min(edge_frames, n_pre))['intensity_mean'].mean()
                post_level = post_part.head(min(edge_frames, n_post))['intensity_mean'].mean()
                shift = pre_level - post_level
            elif n_pre > 0:
                spliced.append(pre_part)
                continue
            elif n_post > 0:
                shift = cut['drop']
            else:
                continue

            shifts.append(shift)
            parts = []
            pre_use = pre_part if n_pre > 0 else None
            if n_post > 0:
                p = post_part.copy()
                p['frame'] = p['frame'] - n_cut
                p['t'] = p['frame'] * fi
                p['intensity_mean'] = p['intensity_mean'] + shift
                post_use = p
            else:
                post_use = None

            rm_pre = rm_post = 0
            if SPLICE_OUTLIER_REMOVE and (pre_use is not None) and (post_use is not None):
                rm_pre, rm_post = _remove_splice_outliers(
                    pre_use['intensity_mean'].to_numpy(dtype=float),
                    post_use['intensity_mean'].to_numpy(dtype=float),
                )
                if rm_pre > 0:
                    pre_use = pre_use.iloc[:-rm_pre]
                if rm_post > 0:
                    post_use = post_use.iloc[rm_post:]
            splice_outlier_removed[cid] = splice_outlier_removed.get(cid, 0) + rm_pre + rm_post

            if pre_use is not None and len(pre_use) > 0:
                parts.append(pre_use)
            if post_use is not None and len(post_use) > 0:
                parts.append(post_use)
            if parts:
                spliced.append(pd.concat(parts))

        df_spliced = pd.concat(spliced, ignore_index=True) if spliced else df_cell
        result_parts.append(df_spliced)

        shifts_arr = np.array(shifts) if shifts else np.array([0])
        splice_info[cid] = {
            'cut_applied': True,
            'cut_start_frame': cut_start, 'cut_end_frame': cut_end,
            'cut_start_s': float(cut_start * fi), 'cut_end_s': float(cut_end * fi),
            'cut_duration_s': cut['cut_duration_s'], 'n_cut_frames': n_cut,
            'peak_val': cut['peak_val'], 'trough_val': cut['trough_val'],
            'drop_global': cut['drop'], 'drop_pct': cut['drop_pct'],
            'per_track_shift_mean': float(shifts_arr.mean()),
            'per_track_shift_median': float(np.median(shifts_arr)),
            'per_track_shift_std': float(shifts_arr.std()),
            'n_tracks_spliced': len(shifts),
        }
        print(f"    Per-track shift: mean={shifts_arr.mean():.2f}, "
              f"median={np.median(shifts_arr):.2f}, std={shifts_arr.std():.2f}", flush=True)
        print(f"    Tracks spliced: {len(shifts)}", flush=True)

    df_out = pd.concat(result_parts, ignore_index=True)
    min_align_shift = {}
    if ALIGN_CELL_MINIMUM:
        df_out, min_align_shift = align_cell_minimum(df_out, cell_col="cell")
    return df_out, {
        "splice_info": splice_info,
        "min_align_shift": min_align_shift,
        "splice_outlier_removed": splice_outlier_removed,
    }


# ======== Section 2: Step-Function Analysis ========

def compute_step_function(signal):
    n = len(signal)
    if n < 4:
        return n // 2, 0.0
    cum = np.cumsum(signal)
    total = cum[-1]
    best_bp, best_diff = 1, 0.0
    for bp in range(2, n - 1):
        lm = cum[bp - 1] / bp
        rm = (total - cum[bp - 1]) / (n - bp)
        diff = rm - lm
        if abs(diff) > abs(best_diff):
            best_diff = diff
            best_bp = bp
    return best_bp, best_diff


def run_step_function(ds_key, df, fi, cell_map):
    frame_min = df["frame"].min()
    total_frames = df["frame"].max() - frame_min + 1
    total_s = total_frames * fi
    third = total_s / 3.0
    phases = [("P1", 0.0, third), ("P2", third, 2 * third), ("P3", 2 * third, total_s)]
    df = df.copy()
    df["t"] = (df["frame"] - frame_min) * fi
    has_raw = "frame_raw" in df.columns

    trk_cent = df.groupby("track_id").agg(
        x=("centroid_x", "mean"), y=("centroid_y", "mean")).to_dict("index")

    print(f"  [{ds_key}] {df.track_id.nunique()} tracks, total_s={total_s:.1f}, FI={fi:.6f}")

    results = []
    for tid, g in df.groupby("track_id"):
        cell = cell_map.get(tid, -1)
        if cell == -1:
            continue
        g = g.sort_values("frame")
        t_arr = g["t"].values
        tr_arr = g["frame_raw"].to_numpy(dtype=float) * fi if has_raw else None
        i_arr = g["intensity_mean"].values
        cx = trk_cent[tid]["x"]
        cy = trk_cent[tid]["y"]
        for pname, t0, t1 in phases:
            mask = (t_arr >= t0) & (t_arr < t1)
            n_in = mask.sum()
            if n_in < MIN_FRAMES:
                continue
            sig = i_arr[mask]
            t_p = t_arr[mask]
            bp_idx, step_amp = compute_step_function(sig)
            bp_time = t_p[bp_idx] if bp_idx < len(t_p) else t_p[-1]
            if has_raw:
                tr_p = tr_arr[mask]
                bp_time_raw = tr_p[bp_idx] if bp_idx < len(tr_p) else tr_p[-1]
            else:
                bp_time_raw = bp_time
            n20 = max(1, int(n_in * 0.2))
            results.append({
                "track_id": tid, "cell": cell, "phase": pname,
                "step_amp": step_amp, "bp_time_s": bp_time, "bp_idx": bp_idx,
                "bp_time_s_raw": bp_time_raw,
                "n_frames": n_in,
                "mean_first20pct": sig[:n20].mean(),
                "mean_last20pct": sig[-n20:].mean(),
                "net_change": sig[-n20:].mean() - sig[:n20].mean(),
                "phase_mean": sig.mean(), "phase_std": sig.std(),
                "x": cx, "y": cy,
                "direction": "UP" if step_amp > 1e-10 else (
                    "DOWN" if step_amp < -1e-10 else "FLAT"),
            })

    sf = pd.DataFrame(results)
    print(f"  [{ds_key}] {len(sf)} events, {sf.track_id.nunique()} tracks")
    return sf, phases, total_s


def detect_heated_cell(sf):
    cells = sorted(sf.cell.unique())
    if len(cells) < 2:
        return cells[0]
    best_c, best_d = cells[0], -999
    for c in cells:
        p1 = sf[(sf.cell == c) & (sf.phase == "P1")]
        p2 = sf[(sf.cell == c) & (sf.phase == "P2")]
        if len(p1) < 10 or len(p2) < 10:
            continue
        did = (p2.direction == "UP").mean() - (p1.direction == "UP").mean()
        if did > best_d:
            best_d = did
            best_c = c
    return best_c


# ======== Section 3: Heatmap Generation (all 8 types) ========

def save_fig(fig, p):
    fig.savefig(f"{p}.png")
    if SAVE_SVG:
        fig.savefig(f"{p}.svg")
    plt.close(fig)


def _render_allbin_panels(
    grids: list[np.ndarray],
    bins: np.ndarray,
    title: str,
    cbar_label: str,
    out_base: Path,
    cmap_name: str,
    vmin: float,
    vmax: float,
    signed: bool = False,
):
    """Render all time bins as subplot panels (paged when too many bins)."""
    n_bins = len(grids)
    if n_bins == 0:
        return
    per_page = max(1, int(PANEL_BINS_PER_PAGE))
    n_pages = int(np.ceil(n_bins / per_page))
    first_png = None
    first_svg = None
    for page in range(n_pages):
        b0 = page * per_page
        b1 = min(n_bins, (page + 1) * per_page)
        idxs = list(range(b0, b1))
        n_this = len(idxs)
        ncols = min(max(1, PANEL_MAX_COLS), n_this)
        nrows = int(np.ceil(n_this / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 2.7 * nrows + 0.8), squeeze=False)
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad("white")
        im = None
        for k, bi in enumerate(idxs):
            ax = axes[k // ncols, k % ncols]
            if signed:
                im = ax.imshow(grids[bi], cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
            else:
                im = ax.imshow(grids[bi], cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
            ax.set_title(f"{bins[bi]:.0f}-{bins[bi+1]:.0f}s", fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
        for k in range(n_this, nrows * ncols):
            axes[k // ncols, k % ncols].axis("off")
        fig.suptitle(title, fontsize=10)
        cax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label(cbar_label, fontsize=7)
        fig.tight_layout(rect=[0, 0, 0.91, 0.94])
        suffix = f"_page{page + 1:02d}" if n_pages > 1 else ""
        out_png = Path(f"{out_base}{suffix}.png")
        fig.savefig(out_png, dpi=200, bbox_inches="tight")
        if first_png is None:
            first_png = out_png
        if SAVE_SVG:
            out_svg = Path(f"{out_base}{suffix}.svg")
            fig.savefig(out_svg, bbox_inches="tight")
            if first_svg is None:
                first_svg = out_svg
        plt.close(fig)
    if n_pages > 1 and first_png is not None:
        base_png = Path(f"{out_base}.png")
        if base_png.exists() or base_png.is_symlink():
            base_png.unlink()
        base_png.symlink_to(first_png.name)
        if SAVE_SVG and first_svg is not None:
            base_svg = Path(f"{out_base}.svg")
            if base_svg.exists() or base_svg.is_symlink():
                base_svg.unlink()
            base_svg.symlink_to(first_svg.name)


def _extract_tbin_idx(name: str) -> int | None:
    m = re.search(r"tbin(\d+)_", name)
    return int(m.group(1)) if m else None


def _check_panel_csv_alignment(csv_dir: Path, csv_pattern: str, n_bins_expected: int, check_csv_path: Path, label: str):
    files = sorted(csv_dir.glob(csv_pattern))
    got = sorted({i for i in (_extract_tbin_idx(f.name) for f in files) if i is not None})
    expected = list(range(n_bins_expected))
    missing = sorted(set(expected) - set(got))
    extra = sorted(set(got) - set(expected))
    ok = (len(missing) == 0 and len(extra) == 0)
    pd.DataFrame([{
        "label": label,
        "csv_dir": str(csv_dir),
        "csv_pattern": csv_pattern,
        "expected_bins": n_bins_expected,
        "found_unique_bins": len(got),
        "ok": bool(ok),
        "missing_bins": ",".join(str(v) for v in missing),
        "extra_bins": ",".join(str(v) for v in extra),
    }]).to_csv(check_csv_path, index=False)
    print(f"  [csv-check] {label}: {'OK' if ok else 'MISSING'} -> {check_csv_path}", flush=True)


def generate_jumprate_demo_3s(ds_key, data_dir, sf_v, total_s, ext, df_corr, fi):
    """Export 3s jump-density grids (rect-bin, sum(1/N_FA_active)) under report/step_heatmaps/."""
    out = data_dir / "report" / "step_heatmaps"
    out.mkdir(parents=True, exist_ok=True)
    xmin, xmax, ymin, ymax = ext
    nx, ny = 1936 // 12, 1216 // 12
    time_col = "bp_time_s_raw" if "bp_time_s_raw" in sf_v.columns else "bp_time_s"
    tmax = float(sf_v[time_col].max()) if len(sf_v) else 0.0
    bins = np.arange(0.0, max(total_s, tmax) + JUMPRATE_BIN_S, JUMPRATE_BIN_S)
    mgrid = mask_grid_for_dataset(ds_key, nx, ny)
    if len(bins) < 2:
        return
    # Active FA denominator per bin (legacy-consistent density definition)
    fcol = "frame_raw" if ("frame_raw" in df_corr.columns and df_corr["frame_raw"].notna().any()) else "frame"
    frame_min = float(df_corr[fcol].min())
    trk = df_corr.groupby("track_id", as_index=False).agg(
        fmin=(fcol, "min"),
        fmax=(fcol, "max"),
    )
    trk["t_start"] = (trk["fmin"].astype(float) - frame_min) * float(fi)
    trk["t_end"] = (trk["fmax"].astype(float) - frame_min + 1.0) * float(fi)
    grids = []
    pos_vals = []
    bin_meta = []
    for i in range(len(bins) - 1):
        t0, t1 = bins[i], bins[i + 1]
        sub = sf_v[(sf_v[time_col] >= t0) & (sf_v[time_col] < t1)]
        n_active = int(((trk["t_start"] < t1) & (trk["t_end"] > t0)).sum())
        w = (1.0 / n_active) if n_active >= DENSITY_MIN_ACTIVE_FA else 0.0
        g = np.zeros((ny, nx), dtype=float)
        if len(sub) and w > 0:
            xi = np.clip(((sub["x"].to_numpy(dtype=float) - xmin) / (xmax - xmin + 1e-6) * (nx - 1)).astype(int), 0, nx - 1)
            yi = np.clip(((sub["y"].to_numpy(dtype=float) - ymin) / (ymax - ymin + 1e-6) * (ny - 1)).astype(int), 0, ny - 1)
            np.add.at(g, (yi, xi), w)
        if mgrid is not None:
            g = np.where(mgrid > 0, g, np.nan)
        grids.append(g)
        gv = g[np.isfinite(g) & (g > 0)]
        if len(gv):
            pos_vals.append(gv.ravel())
        pd.DataFrame(g).to_csv(out / f"steprate_wholeFOV_tbin{i:02d}_{t0:.0f}-{t1:.0f}s.csv",
                               index=False, float_format="%.4f")
        bin_meta.append({
            "tbin": i,
            "t0_s": float(t0),
            "t1_s": float(t1),
            "n_active_fa": int(n_active),
            "n_events": int(len(sub)),
            "event_weight": float(w),
            "usable": bool(w > 0),
        })
    pd.DataFrame(bin_meta).to_csv(out / "steprate_density_bin_meta.csv", index=False)
    if pos_vals:
        vals = np.concatenate(pos_vals)
        vmin = float(np.percentile(vals, HEATMAP_PCT_LOW))
        vmax = float(np.percentile(vals, HEATMAP_PCT_HIGH))
        if vmax <= vmin:
            vmin, vmax = 0.0, max(float(vals.max()), 1e-6)
    else:
        vmin, vmax = 0.0, 1.0
    _render_allbin_panels(
        grids=grids,
        bins=bins,
        title=f"{ds_key} jump density (3s bins)",
        cbar_label="sum(1/N_FA_active)",
        out_base=out / "demo_steprate_3s_wholeFOV",
        cmap_name="Reds",
        vmin=vmin,
        vmax=vmax,
        signed=False,
    )
    _check_panel_csv_alignment(
        csv_dir=out,
        csv_pattern="steprate_wholeFOV_tbin*.csv",
        n_bins_expected=len(grids),
        check_csv_path=out / "csv_panel_check_steprate_wholeFOV.csv",
        label=f"{ds_key}:steprate_wholeFOV",
    )
    # compatibility alias for legacy scripts
    legacy = data_dir / "report" / "jump_heatmaps"
    if legacy.exists() or legacy.is_symlink():
        if legacy.is_symlink() or legacy.is_file():
            legacy.unlink()
        else:
            import shutil
            shutil.rmtree(legacy)
    legacy.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.csv"):
        target = legacy / f.name.replace("steprate", "jumprate")
        target.symlink_to(f)
    chk_src = out / "csv_panel_check_steprate_wholeFOV.csv"
    chk_dst = legacy / "csv_panel_check_jumprate_wholeFOV.csv"
    if chk_dst.exists() or chk_dst.is_symlink():
        chk_dst.unlink()
    chk_dst.symlink_to(chk_src)
    meta_src = out / "steprate_density_bin_meta.csv"
    meta_dst = legacy / "jumprate_density_bin_meta.csv"
    if meta_dst.exists() or meta_dst.is_symlink():
        meta_dst.unlink()
    meta_dst.symlink_to(meta_src)
    demo_src = out / "demo_steprate_3s_wholeFOV.png"
    demo_alias_density = out / "demo_jump_density_3s_wholeFOV.png"
    if demo_alias_density.exists() or demo_alias_density.is_symlink():
        demo_alias_density.unlink()
    demo_alias_density.symlink_to(demo_src.name)
    demo_dst = legacy / "demo_jumprate_3s_wholeFOV.png"
    if demo_dst.exists() or demo_dst.is_symlink():
        demo_dst.unlink()
    demo_dst.symlink_to(demo_src)
    demo_dst2 = legacy / "demo_jump_density_3s_wholeFOV.png"
    if demo_dst2.exists() or demo_dst2.is_symlink():
        demo_dst2.unlink()
    demo_dst2.symlink_to(demo_src)


def generate_kinetics_outputs(ds_key, data_dir, df_corr, fi, cell_map, total_s):
    """Generate vr/dadt/speed heatmaps + simple summaries under report/kinetics."""
    out = data_dir / "report" / "kinetics"
    (out / "vr_heatmaps").mkdir(parents=True, exist_ok=True)
    (out / "dadt_heatmaps").mkdir(parents=True, exist_ok=True)
    (out / "speed_heatmaps").mkdir(parents=True, exist_ok=True)
    (out / "demo_figures").mkdir(parents=True, exist_ok=True)

    d = df_corr[["track_id", "frame", "centroid_x", "centroid_y", "area_pixels", "speed"]].copy()
    d["cell"] = d["track_id"].map(cell_map)
    d = d.dropna(subset=["cell"]).copy()
    d["cell"] = d["cell"].astype(int)
    d = d.sort_values(["track_id", "frame"])
    d["t"] = d["frame"] * fi

    centers = d.groupby("cell")[["centroid_x", "centroid_y"]].median().rename(columns={"centroid_x": "cx", "centroid_y": "cy"})
    d = d.join(centers, on="cell")
    d["r"] = np.sqrt((d["centroid_x"] - d["cx"]) ** 2 + (d["centroid_y"] - d["cy"]) ** 2)
    d["vr"] = d.groupby("track_id")["r"].transform(lambda s: np.gradient(s.to_numpy(dtype=float), fi) if len(s) >= 3 else np.full(len(s), np.nan))
    d["dadt"] = d.groupby("track_id")["area_pixels"].transform(lambda s: np.gradient(s.to_numpy(dtype=float), fi) if len(s) >= 3 else np.full(len(s), np.nan))

    # speed fallback if missing/zero-dominated
    if "speed" not in d.columns or d["speed"].fillna(0).abs().sum() == 0:
        def _spd(g):
            x = g["centroid_x"].to_numpy(dtype=float)
            y = g["centroid_y"].to_numpy(dtype=float)
            if len(g) < 2:
                return pd.Series(np.full(len(g), np.nan), index=g.index)
            ds = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2) / fi
            outv = np.r_[np.nan, ds]
            return pd.Series(outv, index=g.index)
        d["speed"] = d.groupby("track_id", group_keys=False).apply(_spd)

    nx, ny = 1936 // 12, 1216 // 12
    bins = np.arange(0.0, total_s + JUMPRATE_BIN_S, JUMPRATE_BIN_S)
    mgrid = mask_grid_for_dataset(ds_key, nx, ny)
    if len(bins) < 2:
        return

    def _bin_field(sub, field):
        gsum = np.zeros((ny, nx), dtype=float)
        gcnt = np.zeros((ny, nx), dtype=float)
        if len(sub):
            v = sub[field].to_numpy(dtype=float)
            m = ~np.isnan(v)
            if m.sum():
                xi = np.clip((sub.loc[m, "centroid_x"].to_numpy(dtype=float) / 12).astype(int), 0, nx - 1)
                yi = np.clip((sub.loc[m, "centroid_y"].to_numpy(dtype=float) / 12).astype(int), 0, ny - 1)
                np.add.at(gsum, (yi, xi), v[m])
                np.add.at(gcnt, (yi, xi), 1.0)
        outg = np.full((ny, nx), np.nan)
        ok = gcnt > 0
        outg[ok] = gsum[ok] / gcnt[ok]
        return outg

    fields = [("vr", "vr_heatmaps"), ("dadt", "dadt_heatmaps")]
    if RUN_SPEED_HEATMAPS:
        fields.append(("speed", "speed_heatmaps"))

    for field, subdir in fields:
        grids = []
        all_vals = []
        for i in range(len(bins) - 1):
            t0, t1 = bins[i], bins[i + 1]
            sub = d[(d["t"] >= t0) & (d["t"] < t1)]
            g = _bin_field(sub, field)
            if mgrid is not None:
                g = np.where(mgrid > 0, g, np.nan)
            grids.append(g)
            pd.DataFrame(g).to_csv(out / subdir / f"{ds_key}_wholeFOV_{field}_tbin{i:02d}_{t0:.0f}-{t1:.0f}s.csv",
                                   index=False, float_format="%.4f")
            for cid in sorted(d["cell"].unique()):
                sc = sub[sub["cell"] == cid]
                gc = _bin_field(sc, field)
                if np.any(~np.isnan(gc)):
                    pd.DataFrame(gc).to_csv(out / subdir / f"{ds_key}_cell{cid}_{field}_tbin{i:02d}_{t0:.0f}-{t1:.0f}s.csv",
                                           index=False, float_format="%.4f")
            if np.any(~np.isnan(g)):
                vals = g[~np.isnan(g)].astype(float)
                all_vals.append(vals)
        if all_vals:
            vals = np.concatenate(all_vals)
            if field == "speed":
                vmin = float(np.percentile(vals, HEATMAP_PCT_LOW))
                vmax = float(np.percentile(vals, HEATMAP_PCT_HIGH))
                if vmax <= vmin:
                    vmin, vmax = 0.0, max(float(np.nanmax(vals)), 1e-6)
            else:
                vmax = float(np.percentile(np.abs(vals), HEATMAP_PCT_HIGH))
                vmax = max(vmax, 1e-6)
                vmin = -vmax
        else:
            if field == "speed":
                vmin, vmax = 0.0, 1.0
            else:
                vmin, vmax = -1.0, 1.0
        _render_allbin_panels(
            grids=grids,
            bins=bins,
            title=f"{ds_key} {field} 3s bins",
            cbar_label=field,
            out_base=out / "demo_figures" / f"demo_{ds_key}_wholeFOV_{field}",
            cmap_name=("viridis" if field == "speed" else "coolwarm"),
            vmin=vmin,
            vmax=vmax,
            signed=(field != "speed"),
        )
        _check_panel_csv_alignment(
            csv_dir=out / subdir,
            csv_pattern=f"{ds_key}_wholeFOV_{field}_tbin*.csv",
            n_bins_expected=len(grids),
            check_csv_path=out / subdir / f"csv_panel_check_{field}_wholeFOV.csv",
            label=f"{ds_key}:{field}:wholeFOV",
        )

    d[["track_id", "cell", "frame", "t", "vr", "dadt", "speed"]].to_csv(out / "per_track_kinetics.csv", index=False)
    d.groupby("cell", as_index=False)[["vr", "dadt", "speed"]].median().to_csv(out / "per_cell_kinetics.csv", index=False)
    d2 = d.copy()
    d2["phase_bin"] = (d2["t"] // JUMPRATE_BIN_S).astype(int)
    d2.groupby("phase_bin", as_index=False)[["vr", "dadt", "speed"]].median().to_csv(out / "per_phase_kinetics.csv", index=False)


def generate_all_heatmaps(ds_key, data_dir, df, sf, cell_map, phases, fi, total_s, heated_cell):
    out = data_dir / "report" / "step_function_report_v2" / "heatmaps"
    out.mkdir(parents=True, exist_ok=True)

    cells = sorted(sf.cell.unique())
    cn = {c: f"Cell {c} ({'heated' if c == heated_cell else 'unheated'})" for c in cells}

    frame_min = df["frame"].min()
    trk = df.groupby("track_id").agg(
        cx=("centroid_x", "mean"), cy=("centroid_y", "mean"),
        fmin=("frame", "min"), fmax=("frame", "max"))
    trk["t_start"] = (trk.fmin - frame_min) * fi
    trk["t_end"] = (trk.fmax - frame_min + 1) * fi
    tc = trk[["cx", "cy"]].rename(columns={"cx": "centroid_x", "cy": "centroid_y"})

    xmin, xmax = tc["centroid_x"].min() - 5, tc["centroid_x"].max() + 5
    ymin, ymax = tc["centroid_y"].min() - 5, tc["centroid_y"].max() + 5
    EXT = [xmin, xmax, ymin, ymax]

    sf_v = sf.dropna(subset=["x", "y"])
    P2S, P2E = phases[1][1], phases[1][2]

    # 1. Per-phase 3-panel
    for pi, (pn, t0, t1) in enumerate(phases):
        sp = sf_v[sf_v.phase == pn]
        if len(sp) < 5:
            continue
        act = trk[(trk.t_start < t1) & (trk.t_end > t0)]
        n_up = (sp.direction == "UP").sum()
        n_dn = (sp.direction == "DOWN").sum()
        n_fa = len(act)
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        ax = axes[0]
        for ci, c in enumerate(cells):
            tids = {t for t, v in cell_map.items() if v == c}
            pts = tc.loc[tc.index.isin(tids)]
            if len(pts):
                ax.scatter(pts["centroid_x"], pts["centroid_y"], s=1.5, alpha=.3,
                           color=CELL_COLORS[ci], rasterized=True,
                           label=f"{cn[c]} ({len(pts)})")
        ax.set_title("FA Centroids", fontsize=9)
        ax.legend(fontsize=6, markerscale=4)
        ax.set_aspect("equal")
        ax.invert_yaxis()

        ax = axes[1]
        ax.scatter(tc["centroid_x"], tc["centroid_y"], s=.4, alpha=.08,
                   color="gray", rasterized=True)
        amp_max = sp["step_amp"].abs().max() or 1
        for ci, c in enumerate(cells):
            sub = sp[sp.cell == c]
            up = sub[sub.direction == "UP"]
            dn = sub[sub.direction == "DOWN"]
            if len(up):
                ax.scatter(up.x, up.y,
                           s=np.clip(up.step_amp.abs() / amp_max * 60 + 5, 5, 90).values,
                           alpha=.6, color=CELL_COLORS[ci], marker="^", zorder=3,
                           label=f"{cn[c]} up({len(up)})")
            if len(dn):
                ax.scatter(dn.x, dn.y,
                           s=np.clip(dn.step_amp.abs() / amp_max * 60 + 5, 5, 90).values,
                           alpha=.6, color=CELL_COLORS[ci], marker="v", zorder=3,
                           label=f"{cn[c]} dn({len(dn)})")
        ax.set_title(f"Step Locations {pn}", fontsize=9)
        ax.legend(fontsize=5, markerscale=1.5)
        ax.set_aspect("equal")
        ax.invert_yaxis()

        ax = axes[2]
        ue = sp[sp.direction == "UP"]
        if n_fa >= 10 and len(ue) >= 1:
            ec = ue.groupby("track_id").size()
            cv = np.array([ec.get(t, 0) for t in act.index], dtype=float)
            hb = ax.hexbin(act.cx.values, act.cy.values, C=cv, gridsize=30,
                           reduce_C_function=np.mean, mincnt=5, cmap="Reds", extent=EXT)
            plt.colorbar(hb, ax=ax, label="UP rate")
        ax.set_title(
            f"UP Rate {pn}\nUP {n_up}/{n_fa} ({n_up/n_fa*100:.1f}%)" if n_fa else f"UP Rate {pn}",
            fontsize=9)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        if pn == "P2":
            for s in axes[2].spines.values():
                s.set_edgecolor("#CC0000")
                s.set_linewidth(2)
        fig.suptitle(f"{ds_key} -- {pn} [{t0:.0f}-{t1:.0f}s]  (corrected)",
                     fontsize=12, fontweight="bold")
        fig.tight_layout()
        tag = f"phase{pi+1:02d}_{'stim' if pn == 'P2' else 'none'}_{pn}"
        save_fig(fig, str(out / tag))

    # 2. 3x3 grid
    fig, axes = plt.subplots(3, 3, figsize=(15, 13))
    dmax = 1
    for pn, _, _ in phases:
        sub = sf_v[sf_v.phase == pn]
        if len(sub) >= 4:
            ft, at = plt.subplots()
            hb = at.hexbin(sub.x.values, sub.y.values, gridsize=30, mincnt=1, extent=EXT)
            dmax = max(dmax, hb.get_array().max())
            plt.close(ft)
    pr = []
    for pn, t0, t1 in phases:
        act = trk[(trk.t_start < t1) & (trk.t_end > t0)]
        sub = sf_v[sf_v.phase == pn]
        if len(act) < 10:
            continue
        for d in ["UP", "DOWN"]:
            ed = sub[sub.direction == d]
            if len(ed) < 1:
                continue
            ec = ed.groupby("track_id").size()
            cv = np.array([ec.get(t, 0) for t in act.index], dtype=float)
            ft, at = plt.subplots()
            hb = at.hexbin(act.cx.values, act.cy.values, C=cv, gridsize=30,
                           reduce_C_function=np.mean, mincnt=5, extent=EXT)
            v = hb.get_array()
            if len(v):
                pr.extend(v.tolist())
            plt.close(ft)
    pv = np.ceil(np.percentile(pr, 95) * 100) / 100 if pr else 1.0

    for col, (pn, t0, t1) in enumerate(phases):
        sub = sf_v[sf_v.phase == pn]
        act = trk[(trk.t_start < t1) & (trk.t_end > t0)]
        n_up = (sub.direction == "UP").sum()
        n_dn = (sub.direction == "DOWN").sum()
        n_fa = len(act)
        is_stim = (pn == "P2")

        ax = axes[0, col]
        ax.scatter(tc["centroid_x"], tc["centroid_y"], s=.2, alpha=.04,
                   color="gray", rasterized=True)
        if len(sub) >= 4:
            hb = ax.hexbin(sub.x.values, sub.y.values, gridsize=30, cmap="hot_r",
                           mincnt=1, vmin=1, vmax=dmax, extent=EXT)
            plt.colorbar(hb, ax=ax, label="count", shrink=.8)
        ax.set_title(f"{pn} (n={len(sub)})", fontsize=9, fontweight="bold")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        if col == 0:
            ax.set_ylabel("Density\nY", fontsize=9)

        for ri, d, cm2, lb in [(1, "UP", "Reds", "UP"), (2, "DOWN", "Blues", "DN")]:
            ax = axes[ri, col]
            ax.scatter(tc["centroid_x"], tc["centroid_y"], s=.2, alpha=.04,
                       color="gray", rasterized=True)
            ed = sub[sub.direction == d]
            if len(act) >= 10 and len(ed) >= 1:
                ec = ed.groupby("track_id").size()
                cv = np.array([ec.get(t, 0) for t in act.index], dtype=float)
                hb = ax.hexbin(act.cx.values, act.cy.values, C=cv, gridsize=30,
                               reduce_C_function=np.mean, mincnt=5, cmap=cm2,
                               vmin=0, vmax=pv, extent=EXT)
                plt.colorbar(hb, ax=ax, label=f"{lb} rate", shrink=.8)
            nd = n_up if d == "UP" else n_dn
            arr = "UP" if d == "UP" else "DN"
            ax.set_title(f"{arr} {nd}/{n_fa} ({nd/n_fa*100:.1f}%)" if n_fa else "",
                         fontsize=8)
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            ax.set_aspect("equal")
            ax.invert_yaxis()
            if col == 0:
                ax.set_ylabel(f"{lb} Rate\nY", fontsize=9)
        bc = "#CC0000" if is_stim else "#888888"
        for r in range(3):
            for s in axes[r, col].spines.values():
                s.set_edgecolor(bc)
                s.set_linewidth(1.8 if is_stim else .8)
    fig.suptitle(f"{ds_key} -- Step-Function 3x3 (corrected, rate=events/FAs, min 5)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, str(out / "fracnorm_3x3"))

    # 3. Temporal 3s grids (UP, DOWN, Total density)
    WIN = 3.0
    windows = [(w, min(w + WIN, total_s)) for w in np.arange(0, total_s, WIN)]
    nw = len(windows)
    ncols = 6
    nrows = (nw + ncols - 1) // ncols

    wd = []
    for ws, we in windows:
        a = trk[(trk.t_start < we) & (trk.t_end > ws)]
        e = sf_v[(sf_v.bp_time_s >= ws) & (sf_v.bp_time_s < we)]
        wd.append((a, e))

    # Shared vmax for UP/DOWN
    arv = []
    for idx in range(nw):
        a, e = wd[idx]
        nf = len(a)
        if nf < 10:
            continue
        for d in ["UP", "DOWN"]:
            ev = e[e.direction == d]
            if len(ev) < 1:
                continue
            ca = np.full(len(ev), 1.0 / nf)
            ft, at = plt.subplots()
            hb = at.hexbin(ev.x.values, ev.y.values, C=ca, gridsize=25,
                           reduce_C_function=np.sum, mincnt=1, extent=EXT)
            arv.extend(hb.get_array().tolist())
            plt.close(ft)
    rv = np.ceil(np.percentile(arv, 95) * 1000) / 1000 if arv else 0.01

    for direction, cmap, oname, arrow in [
        ("UP", "Reds", "temporal_3s_uprate_grid", "UP"),
        ("DOWN", "Blues", "temporal_3s_dnrate_grid", "DN"),
    ]:
        fig, axg = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows))
        if nrows == 1:
            axg = axg.reshape(1, -1)
        for idx, (ws, we) in enumerate(windows):
            r, c = idx // ncols, idx % ncols
            ax = axg[r, c]
            a, e = wd[idx]
            ev = e[e.direction == direction]
            nf = len(a)
            ne = len(ev)
            ax.scatter(tc["centroid_x"], tc["centroid_y"], s=.15, alpha=.03,
                       color="gray", rasterized=True)
            if nf >= 10 and ne >= 1:
                ca = np.full(ne, 1.0 / nf)
                ax.hexbin(ev.x.values, ev.y.values, C=ca, gridsize=25,
                          reduce_C_function=np.sum, mincnt=1, cmap=cmap,
                          vmin=0, vmax=rv, extent=EXT)
            ih = ws >= P2S and we <= P2E
            ip = (ws >= P2S - 1) and (we <= P2E + 1)
            bc2 = "#CC0000" if ih else ("#FF9800" if ip else "#AAAAAA")
            lw2 = 2.0 if ih else (1.5 if ip else .6)
            for s in ax.spines.values():
                s.set_edgecolor(bc2)
                s.set_linewidth(lw2)
            pt = "P1" if we <= P2S else (
                "P3" if ws >= P2E else ("P2" if ws >= P2S else "P1-P2"))
            ax.set_title(f"{ws:.0f}-{we:.0f}s ({pt})\n{arrow}{ne}/{nf}",
                         fontsize=7, pad=2)
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            ax.invert_yaxis()
            ax.set_aspect("equal")
            ax.tick_params(labelsize=5)
            if r < nrows - 1:
                ax.set_xticklabels([])
            if c > 0:
                ax.set_yticklabels([])
        for i2 in range(nw, nrows * ncols):
            axg[i2 // ncols, i2 % ncols].set_visible(False)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, rv))
        sm.set_array([])
        fig.colorbar(sm, ax=axg, shrink=.6, pad=.02, label="sum(1/N_FA)")
        fig.suptitle(f"{ds_key} -- {direction} Step Density per 3s (corrected, vmax={rv:.4f})",
                     fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, .92, .95])
        save_fig(fig, str(out / oname))

    # Total density grid
    arv_total = []
    for idx in range(nw):
        a, e = wd[idx]
        nf = len(a)
        if nf < 10 or len(e) < 1:
            continue
        ca = np.full(len(e), 1.0 / nf)
        ft, at = plt.subplots()
        hb = at.hexbin(e.x.values, e.y.values, C=ca, gridsize=25,
                       reduce_C_function=np.sum, mincnt=1, extent=EXT)
        arv_total.extend(hb.get_array().tolist())
        plt.close(ft)
    dv = np.ceil(np.percentile(arv_total, 95) * 1000) / 1000 if arv_total else 0.01

    fig, axg = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows))
    if nrows == 1:
        axg = axg.reshape(1, -1)
    for idx, (ws, we) in enumerate(windows):
        r, c = idx // ncols, idx % ncols
        ax = axg[r, c]
        a, e = wd[idx]
        nf = len(a)
        ne = len(e)
        ax.scatter(tc["centroid_x"], tc["centroid_y"], s=0.15, alpha=0.03,
                   color="gray", rasterized=True)
        if nf >= 10 and ne >= 1:
            ca = np.full(ne, 1.0 / nf)
            ax.hexbin(e.x.values, e.y.values, C=ca, gridsize=25,
                      reduce_C_function=np.sum, mincnt=1, cmap="hot_r",
                      vmin=0, vmax=dv, extent=EXT)
        ih = ws >= P2S and we <= P2E
        ip = (ws >= P2S - 1) and (we <= P2E + 1)
        bc = "#CC0000" if ih else ("#FF9800" if ip else "#AAAAAA")
        lw = 2.0 if ih else (1.5 if ip else 0.6)
        for s in ax.spines.values():
            s.set_edgecolor(bc)
            s.set_linewidth(lw)
        pt = "P1" if we <= P2S else ("P3" if ws >= P2E else ("P2" if ws >= P2S else "P1-P2"))
        ax.set_title(f"{ws:.0f}-{we:.0f}s ({pt})\n{ne}/{nf} FA", fontsize=7, pad=2)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.tick_params(labelsize=5)
        if r < nrows - 1:
            ax.set_xticklabels([])
        if c > 0:
            ax.set_yticklabels([])
    for i2 in range(nw, nrows * ncols):
        axg[i2 // ncols, i2 % ncols].set_visible(False)
    sm = plt.cm.ScalarMappable(cmap="hot_r", norm=plt.Normalize(0, dv))
    sm.set_array([])
    fig.colorbar(sm, ax=axg, shrink=0.6, pad=0.02, label="sum(1/N_FA)")
    fig.suptitle(f"{ds_key} -- Total Step Density per 3s (corrected, vmax={dv:.4f})",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.92, 0.95])
    save_fig(fig, str(out / "temporal_3s_density_grid"))

    # 4. Step amplitude 2-panel
    t_mids = np.array([(ws + we) / 2 for ws, we in windows])
    df_flux = {(c, d): [] for c in cells for d in ["UP", "DOWN"]}
    df_net = {c: [] for c in cells}
    for ws, we in windows:
        act = trk[(trk.t_start < we) & (trk.t_end > ws)]
        sub2 = sf[(sf.bp_time_s >= ws) & (sf.bp_time_s < we)]
        for c in cells:
            nf2 = sum(1 for t in act.index if cell_map.get(t, -1) == c)
            ua = sub2[(sub2.cell == c) & (sub2.direction == "UP")]["step_amp"].abs()
            da = sub2[(sub2.cell == c) & (sub2.direction == "DOWN")]["step_amp"].abs()
            df_flux[(c, "UP")].append(ua.sum() / nf2 if nf2 else np.nan)
            df_flux[(c, "DOWN")].append(da.sum() / nf2 if nf2 else np.nan)
            df_net[c].append((ua.sum() - da.sum()) / nf2 if nf2 else np.nan)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 2]})
    for a in (a1, a2):
        a.axvspan(P2S, P2E, color="#FFCCCC", alpha=.3)
        a.axvline(P2S, color="#CC0000", ls="--", lw=.8, alpha=.5)
        a.axvline(P2E, color="#CC0000", ls="--", lw=.8, alpha=.5)
    ls2 = {"UP": "-", "DOWN": "--"}
    mk2 = {"UP": "^", "DOWN": "v"}
    for ci, c in enumerate(cells):
        for d in ["UP", "DOWN"]:
            a1.plot(t_mids, df_flux[(c, d)], ls=ls2[d], marker=mk2[d],
                    color=CELL_COLORS[ci], markersize=4, lw=1.5, alpha=.85,
                    label=f"{cn[c]} {'UP' if d == 'UP' else 'DN'}")
    a1.set_ylabel("Total Flux/FA", fontsize=10)
    a1.set_title(f"{ds_key} -- Step Amplitude x Count / FA (corrected)",
                 fontsize=12, fontweight="bold")
    a1.legend(fontsize=6, ncol=min(len(cells), 2), loc="upper right")
    a1.grid(True, alpha=.3)
    for ci, c in enumerate(cells):
        a2.plot(t_mids, df_net[c], "-o", color=CELL_COLORS[ci], markersize=4,
                lw=1.8, label=cn[c])
        a2.fill_between(t_mids, 0, df_net[c], color=CELL_COLORS[ci], alpha=.12)
    a2.axhline(0, color="black", lw=.8)
    a2.set_xlabel("Time (s)")
    a2.set_ylabel("Net Flux/FA")
    a2.legend(fontsize=9)
    a2.grid(True, alpha=.3)
    a2.set_xlim(0, total_s)
    fig.tight_layout()
    save_fig(fig, str(out / "temporal_3s_step_amplitude"))

    print(f"  [{ds_key}] All 8 heatmaps -> {out}")
    return out


# ======== Section 4: Summary ========

def compute_summary(ds_key, sf, heated_cell, phases, fi, splice_meta):
    cells = sorted(sf.cell.unique())
    s = {"dataset": ds_key, "n_cells": len(cells), "heated_cell": heated_cell,
         "n_tracks": sf.track_id.nunique(), "n_events": len(sf), "FI": fi,
         "corrected": True}
    for cid, info in splice_meta.get("splice_info", {}).items():
        tag = f"c{cid}"
        s[f"splice_{tag}_applied"] = info.get('cut_applied', False)
        if info.get('cut_applied'):
            s[f"splice_{tag}_cut_s"] = f"{info['cut_start_s']:.2f}-{info['cut_end_s']:.2f}"
            s[f"splice_{tag}_drop_pct"] = info['drop_pct']
    for cid, v in splice_meta.get("min_align_shift", {}).items():
        s[f"splice_c{cid}_min_align_shift"] = float(v)
    for cid, v in splice_meta.get("splice_outlier_removed", {}).items():
        s[f"splice_c{cid}_outlier_removed"] = int(v)
    for pn, t0, t1 in phases:
        p = sf[sf.phase == pn]
        s[f"{pn}_total"] = len(p)
        s[f"{pn}_up"] = (p.direction == "UP").sum()
        s[f"{pn}_down"] = (p.direction == "DOWN").sum()
        s[f"{pn}_up_frac"] = (p.direction == "UP").mean() if len(p) else 0
        for c in cells:
            pc = p[p.cell == c]
            tag = "heated" if c == heated_cell else f"c{c}"
            nu = (pc.direction == "UP").sum()
            nd = (pc.direction == "DOWN").sum()
            nt = len(pc)
            s[f"{pn}_{tag}_up"] = nu
            s[f"{pn}_{tag}_down"] = nd
            s[f"{pn}_{tag}_total"] = nt
            s[f"{pn}_{tag}_up_frac"] = nu / nt if nt else 0
    uh = [c for c in cells if c != heated_cell]
    if uh:
        p2h = s.get("P2_heated_up_frac", 0)
        p1h = s.get("P1_heated_up_frac", 0)
        p2u = np.mean([s.get(f"P2_c{c}_up_frac", 0) for c in uh])
        p1u = np.mean([s.get(f"P1_c{c}_up_frac", 0) for c in uh])
        s["DiD_UP"] = (p2h - p1h) - (p2u - p1u)
    else:
        s["DiD_UP"] = np.nan
    return s


# ======== Main ========

def process_one(ds_info):
    dk = ds_info["key"]
    dd = ds_info["dir"]
    t0 = time.time()
    print(f"\n{'='*60}\n  {dk}  ({dd})\n{'='*60}")

    meta = json.load(open(dd / "run_meta.json"))
    fi = meta["effective_frame_interval_s"]
    df = pd.read_csv(dd / "measurements.csv")
    cm_data = pickle.load(open(dd / "report" / "cell_mapping.pkl", "rb"))
    cell_map = cm_data["cell_map"]
    if USE_MASK_ASSIGN:
        m = assign_by_mask(df, dk)
        if m is not None:
            cell_map = m
            print(f"  [cell_assign] use mask -> {MASK_DIR / (_ds_label_from_key(dk) + '.tif')}", flush=True)
            cm_data = {"cell_map": cell_map, "n_cells": len(set(cell_map.values())), "method": "mask"}
            with open(dd / "report" / "cell_mapping.pkl", "wb") as f:
                pickle.dump(cm_data, f)
    n_cells = len(set(cell_map.values()))

    print(f"  Loaded {len(df)} rows, {df.track_id.nunique()} tracks, "
          f"{n_cells} cells, FI={fi:.6f}", flush=True)

    corr_csv = dd / "measurements_corrected.csv"
    splice_json = dd / "report" / "splice_info.json"

    if POSTPROC_ONLY or HEATMAP_ONLY:
        if corr_csv.exists():
            df_corr = pd.read_csv(corr_csv)
            print(f"  Reuse corrected -> {corr_csv} ({len(df_corr)} rows)", flush=True)
        else:
            print(f"  [WARN] corrected csv missing, fallback raw measurements.csv", flush=True)
            df_corr = df.copy()
        if splice_json.exists():
            splice_meta = json.load(open(splice_json, "r"))
        else:
            splice_meta = {"splice_info": {}, "min_align_shift": {}, "splice_outlier_removed": {}}
    else:
        print(f"\n  --- Splice correction (stim at ~45s) ---", flush=True)
        df_corr, splice_meta = apply_splice_correction(df, fi, cell_map, stim_start_s=45.0, ds_key=dk)

        print(f"\n  Splice summary:", flush=True)
        any_cut = False
        for cid, info in splice_meta.get("splice_info", {}).items():
            if info.get('cut_applied'):
                any_cut = True
                print(f"    Cell {cid}: cut {info['cut_start_s']:.2f}-{info['cut_end_s']:.2f}s "
                      f"({info['cut_duration_s']:.2f}s, {info['n_cut_frames']} frames), "
                      f"drop={info['drop_global']:.2f} ({info['drop_pct']:.2f}%)", flush=True)
            else:
                print(f"    Cell {cid}: no cut", flush=True)

        if not any_cut:
            print(f"  [WARN] No thermal drop detected in any cell -- using raw data", flush=True)
            df_corr = df.copy()

        df_corr.to_csv(corr_csv, index=False)
        print(f"  Saved corrected -> {corr_csv} ({len(df_corr)} rows)", flush=True)
        with open(splice_json, 'w') as f:
            json.dump(splice_meta, f, indent=2, default=str)

    if SPLICE_ONLY:
        s = {
            "dataset": dk, "n_cells": n_cells, "heated_cell": -1, "n_tracks": int(df_corr.track_id.nunique()),
            "n_events": 0, "FI": fi, "corrected": True, "runtime_s": time.time() - t0, "mode": "SPLICE_ONLY"
        }
        print(f"\n  [{dk}] SPLICE_ONLY done in {s['runtime_s']:.1f}s")
        return s

    # Step 2: Step-function analysis on corrected data
    print(f"\n  --- Step-function analysis ---", flush=True)
    out_dir = dd / "report" / "step_function_report_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    sf_path = out_dir / "step_function_results.csv"
    if (POSTPROC_ONLY or HEATMAP_ONLY) and sf_path.exists():
        sf = pd.read_csv(sf_path)
        frame_min = df_corr["frame"].min()
        total_frames = df_corr["frame"].max() - frame_min + 1
        total_s = float(total_frames * fi)
        third = total_s / 3.0
        phases = [("P1", 0.0, third), ("P2", third, 2 * third), ("P3", 2 * third, total_s)]
        print(f"  Reuse step_function_results.csv ({len(sf)} rows)")
    else:
        sf, phases, total_s = run_step_function(dk, df_corr, fi, cell_map)
        sf.to_csv(sf_path, index=False)
        print(f"  Saved step_function_results.csv ({len(sf)} rows)")

    hc = detect_heated_cell(sf)
    print(f"  Heated cell: {hc} (of {sorted(sf.cell.unique())})")

    # Step 3: Generate all heatmaps
    if not SPLICE_ONLY:
        print(f"\n  --- Generating heatmaps ---", flush=True)
        generate_all_heatmaps(dk, dd, df_corr, sf, cell_map, phases, fi, total_s, hc)
        generate_jumprate_demo_3s(dk, dd, sf.dropna(subset=["x", "y"]), total_s, (
            df_corr["centroid_x"].min() - 5, df_corr["centroid_x"].max() + 5,
            df_corr["centroid_y"].min() - 5, df_corr["centroid_y"].max() + 5,
        ), df_corr, fi)
        if RUN_KINETICS_HEATMAPS:
            print(f"\n  --- Generating kinetics heatmaps ---", flush=True)
            generate_kinetics_outputs(dk, dd, df_corr, fi, cell_map, total_s)

    s = compute_summary(dk, sf, hc, phases, fi, splice_meta)
    s["runtime_s"] = time.time() - t0
    s["mode"] = "HEATMAP_ONLY" if HEATMAP_ONLY else ("POSTPROC_ONLY" if POSTPROC_ONLY else "FULL")
    print(f"\n  [{dk}] Done in {s['runtime_s']:.1f}s")
    return s


def main():
    t_start = time.time()
    print("=" * 70)
    print(f"  BATCH SPLICE-CORRECTION PIPELINE -- {len(HEATED_DATASETS)} heated datasets")
    print("=" * 70)
    mode_flags = [SPLICE_ONLY, POSTPROC_ONLY, HEATMAP_ONLY]
    if sum(int(x) for x in mode_flags) > 1:
        raise RuntimeError("Only one of SPLICE_ONLY/POSTPROC_ONLY/HEATMAP_ONLY can be 1")
    mode_name = "SPLICE_ONLY" if SPLICE_ONLY else ("POSTPROC_ONLY" if POSTPROC_ONLY else ("HEATMAP_ONLY" if HEATMAP_ONLY else "FULL"))
    print(f"  Mode: {mode_name}")

    results = []
    datasets = HEATED_DATASETS
    if DATASET_FILTER:
        datasets = [d for d in HEATED_DATASETS if d["key"] in DATASET_FILTER]
        print(f"  DATASET_FILTER enabled -> {[d['key'] for d in datasets]}")
    for di in datasets:
        try:
            results.append(process_one(di))
        except Exception as e:
            import traceback
            traceback.print_exc()
            results.append({"dataset": di["key"], "error": str(e)})

    df_summary = pd.DataFrame(results)
    summary_path = FA_DIR / "batch_splice_correction_summary.csv"
    df_summary.to_csv(summary_path, index=False)

    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  SUMMARY -> {summary_path}")
    print(f"  Total time: {elapsed:.0f}s")
    print(f"{'='*70}")
    for s in results:
        if "error" in s:
            print(f"  {s['dataset']:8s} ERROR: {s['error']}")
        else:
            cut_info = []
            for cid in range(1, 4):
                if s.get(f"splice_c{cid}_applied"):
                    cut_info.append(f"c{cid}:{s[f'splice_c{cid}_cut_s']}({s[f'splice_c{cid}_drop_pct']:.1f}%)")
            cut_str = ", ".join(cut_info) if cut_info else "no-cut"
            print(f"  {s['dataset']:8s} | cells={s['n_cells']} heated={s['heated_cell']} | "
                  f"events={s['n_events']} | DiD_UP={s.get('DiD_UP', 0):.4f} | "
                  f"splice=[{cut_str}] | {s['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
