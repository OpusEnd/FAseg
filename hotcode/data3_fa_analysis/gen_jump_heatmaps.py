#!/usr/bin/env python3
"""
gen_jump_heatmaps.py  –  Per-Phase Jump Spatial Analysis  (fig07 style)
=======================================================================
For each experimental phase produces a 3-panel spatial figure similar
to per_cell/fig07_spatial_per_cell:

  Panel 1  –  All FA track centroids coloured by cell (background map)
  Panel 2  –  Jump locations in this phase  (^up  v down, size = |amplitude|)
  Panel 3  –  Jump-event density hexbin for this phase

Output:  {data_dir}/report/jump_heatmaps/

Usage:
    python3 gen_jump_heatmaps.py config_ds5.json
    python3 gen_jump_heatmaps.py --all        # DS1-DS6
"""
from __future__ import annotations

import json, sys, os, time, warnings, pickle
from pathlib import Path
from multiprocessing import Pool, cpu_count
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

import matplotlib.font_manager as fm
_cjk = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if os.path.exists(_cjk):
    fm.fontManager.addfont(_cjk)
    _cjk_family = "Noto Sans CJK SC"
else:
    _cjk_family = "sans-serif"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.family": "sans-serif",
    "font.sans-serif": [_cjk_family, "DejaVu Sans", "Arial", "sans-serif"],
    "axes.unicode_minus": False,
})

CELL_COLORS = [
    "#E74C3C", "#3498DB", "#2ECC71", "#F39C12",
    "#9B59B6", "#1ABC9C", "#E67E22", "#34495E",
]

FA_DIR = Path("/data3/fa_analysis")

ALL_CONFIGS = [
    FA_DIR / "config_ds1v2_avg100_20260315_170059.json",
    FA_DIR / "config_ds2.json",
    FA_DIR / "config_ds3.json",
    FA_DIR / "config_ds4.json",
    FA_DIR / "config_ds5.json",
    FA_DIR / "config_ds6.json",
]
HEATMAP_PCT_LOW = float(os.getenv("HEATMAP_PCT_LOW", "5"))
HEATMAP_PCT_HIGH = float(os.getenv("HEATMAP_PCT_HIGH", "95"))
MASK_DIR = Path(os.getenv("MASK_DIR", "/data3/fa_analysis/mask"))
MAKE_3S_PANELS = os.getenv("MAKE_3S_PANELS", "1") == "1"
DENSITY_MIN_ACTIVE_FA = int(os.getenv("DENSITY_MIN_ACTIVE_FA", "10"))


def save_fig(fig, path_no_ext: str):
    fig.savefig(f"{path_no_ext}.png")
    fig.savefig(f"{path_no_ext}.svg")
    plt.close(fig)


def _apply_hexbin_percentile(hb):
    arr = hb.get_array()
    if arr is None or len(arr) == 0:
        return
    vals = np.asarray(arr, dtype=float)
    lo = float(np.percentile(vals, HEATMAP_PCT_LOW))
    hi = float(np.percentile(vals, HEATMAP_PCT_HIGH))
    if hi <= lo:
        lo = float(np.min(vals))
        hi = float(np.max(vals))
    if hi <= lo:
        hi = lo + 1e-6
    hb.set_clim(lo, hi)


def _mask_label_from_dataset(ds_name: str):
    m = re.search(r"(DS\d+)", str(ds_name))
    return m.group(1) if m else None


def _load_mask(ds_name: str):
    ds = _mask_label_from_dataset(ds_name)
    if not ds:
        return None
    p = MASK_DIR / f"{ds}.tif"
    if not p.exists():
        return None
    import tifffile
    m = tifffile.imread(str(p))
    if m.ndim > 2:
        m = m.squeeze()
    m = np.asarray(m)
    return m if m.ndim == 2 else None


def _filter_by_mask(df_xy: pd.DataFrame, mask: np.ndarray, x_col="centroid_x", y_col="centroid_y"):
    if mask is None or len(df_xy) == 0:
        return df_xy
    x = np.clip(np.rint(df_xy[x_col].to_numpy()).astype(int), 0, mask.shape[1] - 1)
    y = np.clip(np.rint(df_xy[y_col].to_numpy()).astype(int), 0, mask.shape[0] - 1)
    keep = mask[y, x] > 0
    return df_xy.loc[keep].copy()


def phase_tag(ph) -> str:
    t = ph[3] if len(ph) > 3 else ""
    if isinstance(t, bool):
        return "stim" if t else "none"
    return str(t).lower().strip()


def is_baseline(ph) -> bool:
    return phase_tag(ph) in ("none", "false", "", "baseline", "wash", "post", "recovery")


def is_stim(ph) -> bool:
    return not is_baseline(ph)


def plabel(ph) -> str:
    return str(ph[2]).strip()


def _clean_ascii(s: str) -> str:
    return "".join(c if ord(c) < 128 else "_" for c in s).strip("_")


# ── Cell-map loading ─────────────────────────────────────────────

def load_cell_map(cfg: dict) -> dict:
    data_dir   = Path(cfg["data_dir"])
    report_dir = data_dir / "report"
    pkl_name   = cfg.get("cell_mapping_pkl", "")
    pkl_key    = cfg.get("cell_mapping_key", "cell_map")

    if pkl_name:
        p = report_dir / pkl_name
        if p.exists():
            with open(p, "rb") as f:
                d = pickle.load(f)
            raw = d.get(pkl_key, d.get("cell_map", d.get("new_cell_ids", {})))
            return {int(k): int(v) for k, v in raw.items()}

    std = report_dir / "cell_mapping.pkl"
    if std.exists():
        with open(std, "rb") as f:
            d = pickle.load(f)
        return {int(k): int(v) for k, v in d.get("cell_map", {}).items()}

    c3 = report_dir / "cell3_mapping.pkl"
    if c3.exists():
        with open(c3, "rb") as f:
            d = pickle.load(f)
        return {int(k): int(v) for k, v in d.get("new_cell_ids", {}).items()}

    print("  [cell_map] No pkl found – all tracks -> Cell 1")
    return {}


# ── Jump event loading ───────────────────────────────────────────

def _pelt_worker(args):
    import ruptures as rpt
    batch, fi = args
    results = []
    for tid, signal, frames in batch:
        n = len(signal)
        bkps = []
        if n >= 5:
            try:
                algo = rpt.Pelt(model="l2", min_size=2, jump=max(1, n // 500))
                algo.fit(signal)
                pen = 3.0 * np.log(n) * np.var(signal) if np.var(signal) > 0 else 1.0
                bkps = [b for b in algo.predict(pen=pen) if b < n]
            except Exception:
                bkps = []
        for bp in bkps:
            left  = signal[max(0, bp - 2):bp]
            right = signal[bp:min(n, bp + 2)]
            amp   = float(np.mean(right) - np.mean(left)) if (len(left) and len(right)) else 0.0
            results.append({
                "track_id": tid, "duration_frames": n,
                "bp_index": bp,
                "bp_frame": int(frames[bp]) if bp < n else int(frames[-1]),
                "amplitude": amp,
            })
    return results


def compute_jumps_from_measurements(df: pd.DataFrame, fi: float, n_workers=None) -> pd.DataFrame:
    if n_workers is None:
        n_workers = min(32, cpu_count())
    items = []
    for tid, g in df.groupby("track_id"):
        g = g.sort_values("frame")
        if len(g) >= 3:
            items.append((tid, g["intensity_mean"].values.astype(np.float64), g["frame"].values))
    if not items:
        return pd.DataFrame(columns=["track_id", "duration_frames", "bp_index", "bp_frame", "amplitude"])
    bs = max(1, len(items) // n_workers)
    batches = [(items[i:i + bs], fi) for i in range(0, len(items), bs)]
    print(f"    PELT: {len(items):,} tracks")
    rows = []
    with Pool(n_workers) as pool:
        for r in pool.imap_unordered(_pelt_worker, batches):
            rows.extend(r)
    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["track_id", "duration_frames", "bp_index", "bp_frame", "amplitude"])


def load_jump_events(cfg: dict) -> pd.DataFrame:
    data_dir   = Path(cfg["data_dir"])
    fi         = float(cfg["frame_interval"])
    report_dir = data_dir / "report"
    csv_path   = report_dir / "jump_events.csv"

    jdf = None
    if csv_path.exists():
        try:
            jdf = pd.read_csv(csv_path)
        except Exception:
            jdf = None

    if jdf is None or len(jdf) == 0:
        print("  [jumps] Recomputing PELT ...")
        meas = pd.read_csv(data_dir / "measurements.csv")
        jdf  = compute_jumps_from_measurements(meas, fi)
        if len(jdf) > 0:
            jdf.to_csv(report_dir / "jump_events_recomputed.csv", index=False)
    else:
        print(f"  [jumps] Loaded {len(jdf):,} events")

    if "bp_frame" in jdf.columns:
        jdf["bp_time_s"] = jdf["bp_frame"].astype(float) * fi
    elif "bp_time_s" not in jdf.columns:
        jdf["bp_time_s"] = 0.0
    return jdf


# ── Measurements ─────────────────────────────────────────────────

def load_measurements(cfg: dict) -> pd.DataFrame:
    data_dir = Path(cfg["data_dir"])
    needed = {"track_id", "frame", "frame_raw", "centroid_x", "centroid_y"}
    df = pd.read_csv(data_dir / "measurements.csv",
                     usecols=lambda c: c in needed)
    return df


def attach_jump_centroids(jdf: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    coords = df[["track_id", "frame", "centroid_x", "centroid_y"]].rename(
        columns={"frame": "bp_frame"})
    jdf2 = jdf.merge(coords, on=["track_id", "bp_frame"], how="left")

    track_mean = (df.groupby("track_id")[["centroid_x", "centroid_y"]]
                  .mean()
                  .rename(columns={"centroid_x": "_cx", "centroid_y": "_cy"}))
    jdf2 = jdf2.merge(track_mean, on="track_id", how="left")

    mask = jdf2["centroid_x"].isna()
    jdf2.loc[mask, "centroid_x"] = jdf2.loc[mask, "_cx"]
    jdf2.loc[mask, "centroid_y"] = jdf2.loc[mask, "_cy"]
    return jdf2.drop(columns=["_cx", "_cy"])


# ── Per-phase spatial figure (fig07 style) ───────────────────────

def make_phase_spatial(
    phase,
    jdf: pd.DataFrame,
    track_cents: pd.DataFrame,
    cell_map: dict,
    cell_ids: list,
    cell_names_map: dict,
    fi: float,
    out_path: str,
    ds_name: str,
):
    t_start, t_end = float(phase[0]), float(phase[1])
    label = plabel(phase)

    jdf_p = jdf[(jdf.bp_time_s >= t_start) & (jdf.bp_time_s < t_end)].copy()
    jdf_p = jdf_p.dropna(subset=["centroid_x", "centroid_y"])

    if len(jdf_p) == 0:
        print(f"    [{label}] No jumps – skipped")
        return

    n_up = int((jdf_p.amplitude > 0).sum())
    n_dn = int((jdf_p.amplitude < 0).sum())

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # -------- Panel 1: all FA centroids coloured by cell --------
    ax = axes[0]
    for ci, c in enumerate(cell_ids):
        tids_c = {t for t, v in cell_map.items() if v == c}
        pts = track_cents.loc[track_cents.index.isin(tids_c)]
        if len(pts) == 0:
            continue
        col   = CELL_COLORS[ci % len(CELL_COLORS)]
        cname = cell_names_map.get(str(c), f"Cell {c}")
        ax.scatter(pts["centroid_x"], pts["centroid_y"],
                   s=1.5, alpha=0.30, color=col,
                   label=f"{cname} ({len(pts)})", rasterized=True)
    ax.set_xlabel("X (px)"); ax.set_ylabel("Y (px)")
    ax.set_title("All FA Centroids (by cell)", fontsize=9)
    ax.legend(fontsize=7, markerscale=5)
    ax.set_aspect("equal"); ax.invert_yaxis()

    # -------- Panel 2: jump locations ▲ / ▼ --------------------
    ax = axes[1]
    ax.scatter(track_cents["centroid_x"], track_cents["centroid_y"],
               s=0.4, alpha=0.08, color="gray", zorder=1, rasterized=True)

    amp_max = jdf_p["amplitude"].abs().max() or 1.0
    for ci, c in enumerate(cell_ids):
        tids_c = {t for t, v in cell_map.items() if v == c}
        sub = jdf_p[jdf_p["track_id"].isin(tids_c)]
        if len(sub) == 0:
            continue
        col   = CELL_COLORS[ci % len(CELL_COLORS)]
        cname = cell_names_map.get(str(c), f"Cell {c}")

        up = sub[sub.amplitude > 0]
        dn = sub[sub.amplitude < 0]

        if len(up):
            sz = np.clip(up.amplitude.abs() / amp_max * 60 + 5, 5, 90)
            ax.scatter(up.centroid_x, up.centroid_y,
                       s=sz.values, alpha=0.60, color=col, marker="^",
                       zorder=3, label=f"{cname} up ({len(up)})")
        if len(dn):
            sz = np.clip(dn.amplitude.abs() / amp_max * 60 + 5, 5, 90)
            ax.scatter(dn.centroid_x, dn.centroid_y,
                       s=sz.values, alpha=0.60, color=col, marker="v",
                       zorder=3, label=f"{cname} dn ({len(dn)})")

    ax.set_xlabel("X (px)"); ax.set_ylabel("Y (px)")
    ax.set_title(f"Jump Locations  {label}\n(^ up  v down, size=|amp|)", fontsize=9)
    ax.legend(fontsize=7, markerscale=1.5)
    ax.set_aspect("equal"); ax.invert_yaxis()

    # -------- Panel 3: jump-density hexbin ----------------------
    ax = axes[2]
    all_x = jdf_p["centroid_x"].values
    all_y = jdf_p["centroid_y"].values
    if len(all_x) >= 4:
        hb = ax.hexbin(all_x, all_y, gridsize=40, cmap="hot_r", mincnt=1)
        _apply_hexbin_percentile(hb)
        plt.colorbar(hb, ax=ax, label="Jump density")
    else:
        ax.scatter(all_x, all_y, s=30, color="red", alpha=0.7)
    ax.set_xlabel("X (px)"); ax.set_ylabel("Y (px)")
    ax.set_title(f"Jump Density  {label}\nup={n_up}  dn={n_dn}  total={len(jdf_p)}", fontsize=9)
    ax.set_aspect("equal"); ax.invert_yaxis()

    fig.suptitle(f"{ds_name}  -  {label}  [{t_start:.0f}-{t_end:.0f} s]",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, out_path)
    print(f"    [{label}] up={n_up} dn={n_dn}  -> {Path(out_path).name}.png")


# ── Overview: all phases grid ─────────────────────────────────────

def make_overview_spatial(
    phases,
    jdf: pd.DataFrame,
    track_cents: pd.DataFrame,
    cell_ids: list,
    cell_names_map: dict,
    cell_map: dict,
    fi: float,
    out_path: str,
    ds_name: str,
):
    n     = len(phases)
    ncols = min(n, 4)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows), squeeze=False)

    for idx, phase in enumerate(phases):
        ax      = axes[idx // ncols][idx % ncols]
        t_start = float(phase[0]);  t_end = float(phase[1])
        label   = plabel(phase)

        jdf_p = jdf[(jdf.bp_time_s >= t_start) & (jdf.bp_time_s < t_end)].dropna(
            subset=["centroid_x", "centroid_y"])

        ax.scatter(track_cents["centroid_x"], track_cents["centroid_y"],
                   s=0.3, alpha=0.06, color="gray", rasterized=True)

        if len(jdf_p) >= 4:
            hb = ax.hexbin(jdf_p.centroid_x, jdf_p.centroid_y,
                           gridsize=30, cmap="hot_r", mincnt=1)
            _apply_hexbin_percentile(hb)
            plt.colorbar(hb, ax=ax, label="n")
        elif len(jdf_p) > 0:
            up = jdf_p[jdf_p.amplitude > 0]
            dn = jdf_p[jdf_p.amplitude < 0]
            if len(up): ax.scatter(up.centroid_x, up.centroid_y, s=8, color="red",  alpha=0.7, marker="^")
            if len(dn): ax.scatter(dn.centroid_x, dn.centroid_y, s=8, color="blue", alpha=0.7, marker="v")
        else:
            ax.text(0.5, 0.5, "No jumps", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9)

        bcolor = "#CC0000" if is_stim(phase) else "#888888"
        for sp in ax.spines.values():
            sp.set_edgecolor(bcolor); sp.set_linewidth(1.8 if is_stim(phase) else 0.8)

        ax.set_title(f"{label}\n{len(jdf_p)} events", fontsize=8)
        ax.set_aspect("equal"); ax.invert_yaxis()
        ax.set_xlabel("X (px)"); ax.set_ylabel("Y (px)")

    for idx2 in range(n, nrows * ncols):
        axes[idx2 // ncols][idx2 % ncols].set_visible(False)

    fig.suptitle(f"{ds_name}  -  Jump Density Overview (all phases)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, out_path)
    print(f"  [overview] {n} phases  ->  {Path(out_path).name}.png")


def make_3s_panels(
    jdf: pd.DataFrame,
    track_cents: pd.DataFrame,
    track_spans: pd.DataFrame,
    cell_map: dict,
    cell_ids: list,
    cell_names_map: dict,
    out_dir: Path,
    ds_name: str,
    bin_s: float = 3.0,
):
    if len(jdf) == 0:
        return
    pdir = out_dir / "panels_3s"
    pdir.mkdir(parents=True, exist_ok=True)
    cdir = out_dir / "panels_3s_csv"
    cdir.mkdir(parents=True, exist_ok=True)

    tmax = float(jdf["bp_time_s"].max()) if len(jdf) else 0.0
    bins = np.arange(0.0, tmax + bin_s, bin_s)
    if len(bins) < 2:
        return
    ny, nx = 1216 // 12, 1936 // 12
    meta = []

    for i in range(len(bins) - 1):
        t0, t1 = float(bins[i]), float(bins[i + 1])
        sub = jdf[(jdf.bp_time_s >= t0) & (jdf.bp_time_s < t1)].dropna(
            subset=["centroid_x", "centroid_y"]
        )
        n_active = int(((track_spans["t_start"] < t1) & (track_spans["t_end"] > t0)).sum())
        w = (1.0 / n_active) if n_active >= DENSITY_MIN_ACTIVE_FA else 0.0
        # Save per-bin jump-rate grid CSV (for panel-to-csv traceability)
        g = np.zeros((ny, nx), dtype=float)
        if len(sub) and w > 0:
            yi = np.clip((sub["centroid_y"].to_numpy(dtype=float) / 12.0).astype(int), 0, ny - 1)
            xi = np.clip((sub["centroid_x"].to_numpy(dtype=float) / 12.0).astype(int), 0, nx - 1)
            np.add.at(g, (yi, xi), w)
        pd.DataFrame(g).to_csv(
            cdir / f"jumprate_wholeFOV_tbin{i:02d}_{t0:.0f}-{t1:.0f}s.csv",
            index=False, float_format="%.4f"
        )
        meta.append({
            "tbin": i,
            "t0_s": float(t0),
            "t1_s": float(t1),
            "n_active_fa": int(n_active),
            "n_events": int(len(sub)),
            "event_weight": float(w),
            "usable": bool(w > 0),
        })

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Panel 1: all centroids
        ax = axes[0]
        for ci, c in enumerate(cell_ids):
            tids_c = {t for t, v in cell_map.items() if v == c}
            pts = track_cents.loc[track_cents.index.isin(tids_c)]
            if len(pts) == 0:
                continue
            col = CELL_COLORS[ci % len(CELL_COLORS)]
            cname = cell_names_map.get(str(c), f"Cell {c}")
            ax.scatter(
                pts["centroid_x"], pts["centroid_y"],
                s=1.2, alpha=0.24, color=col, rasterized=True,
                label=f"{cname} ({len(pts)})"
            )
        ax.set_title("All FA Centroids", fontsize=9)
        ax.set_xlabel("X (px)"); ax.set_ylabel("Y (px)")
        ax.legend(fontsize=6, markerscale=4)
        ax.set_aspect("equal"); ax.invert_yaxis()

        # Panel 2: up/down jump markers
        ax = axes[1]
        ax.scatter(track_cents["centroid_x"], track_cents["centroid_y"],
                   s=0.4, alpha=0.08, color="gray", zorder=1, rasterized=True)
        if len(sub):
            amp_max = sub["amplitude"].abs().max() or 1.0
            up = sub[sub.amplitude > 0]
            dn = sub[sub.amplitude < 0]
            if len(up):
                sz = np.clip(up.amplitude.abs() / amp_max * 55 + 5, 5, 85)
                ax.scatter(up.centroid_x, up.centroid_y, s=sz.values, marker="^",
                           color="#E74C3C", alpha=0.65, zorder=3, label=f"up ({len(up)})")
            if len(dn):
                sz = np.clip(dn.amplitude.abs() / amp_max * 55 + 5, 5, 85)
                ax.scatter(dn.centroid_x, dn.centroid_y, s=sz.values, marker="v",
                           color="#3498DB", alpha=0.65, zorder=3, label=f"dn ({len(dn)})")
        ax.set_title("Jump Locations", fontsize=9)
        ax.set_xlabel("X (px)"); ax.set_ylabel("Y (px)")
        ax.legend(fontsize=7, markerscale=1.2)
        ax.set_aspect("equal"); ax.invert_yaxis()

        # Panel 3: density
        ax = axes[2]
        if len(sub) >= 4:
            hb = ax.hexbin(sub.centroid_x, sub.centroid_y, gridsize=35, cmap="hot_r", mincnt=1)
            _apply_hexbin_percentile(hb)
            plt.colorbar(hb, ax=ax, label="n")
        elif len(sub) > 0:
            ax.scatter(sub.centroid_x, sub.centroid_y, s=20, color="red", alpha=0.75)
        else:
            ax.text(0.5, 0.5, "No jumps", ha="center", va="center", transform=ax.transAxes, fontsize=9)
        ax.set_title(f"Jump Density (n={len(sub)})", fontsize=9)
        ax.set_xlabel("X (px)"); ax.set_ylabel("Y (px)")
        ax.set_aspect("equal"); ax.invert_yaxis()

        fig.suptitle(f"{ds_name} 3s panel [{t0:.0f}-{t1:.0f}s]", fontsize=12, fontweight="bold")
        fig.tight_layout()
        save_fig(fig, str(pdir / f"tbin{i:02d}_{t0:.0f}-{t1:.0f}s"))

    csv_bins = sorted({int(re.search(r"tbin(\d+)_", f.name).group(1)) for f in cdir.glob("jumprate_wholeFOV_tbin*.csv")})
    expected_bins = list(range(len(bins) - 1))
    missing_bins = sorted(set(expected_bins) - set(csv_bins))
    extra_bins = sorted(set(csv_bins) - set(expected_bins))
    pd.DataFrame([{
        "label": f"{ds_name}:jump_panels_3s",
        "expected_bins": len(expected_bins),
        "found_unique_bins": len(csv_bins),
        "ok": (len(missing_bins) == 0 and len(extra_bins) == 0),
        "missing_bins": ",".join(str(v) for v in missing_bins),
        "extra_bins": ",".join(str(v) for v in extra_bins),
    }]).to_csv(out_dir / "csv_panel_check_jump_panels_3s.csv", index=False)
    pd.DataFrame(meta).to_csv(out_dir / "panels_3s_density_bin_meta.csv", index=False)
    print(f"  [3s-panels] {len(bins)-1} panels -> {pdir}/")


# ── Main driver ──────────────────────────────────────────────────

def run_dataset(cfg_path: str):
    t0 = time.time()
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)

    ds_name = cfg.get("dataset_name", str(cfg_path))
    fi      = float(cfg["frame_interval"])
    phases  = cfg["phases"]
    n_cells = int(cfg.get("n_cells", 1))
    cell_names_map = cfg.get("cell_names",
                             {str(c): f"Cell {c}" for c in range(1, n_cells + 1)})

    data_dir = Path(cfg["data_dir"])
    out_dir  = data_dir / "report" / "jump_heatmaps"
    out_dir.mkdir(parents=True, exist_ok=True)
    mask = _load_mask(ds_name)

    print(f"\n{'='*60}")
    print(f"Dataset: {ds_name}")
    print(f"  fi={fi}s | {len(phases)} phases | {n_cells} cell(s)")

    print("  Loading cell map...")
    cell_map = load_cell_map(cfg)

    print("  Loading jump events...")
    jdf = load_jump_events(cfg)
    if len(jdf) == 0:
        print("  No jump events – abort")
        return
    if "bp_time_s_raw" in jdf.columns:
        jdf["bp_time_s"] = jdf["bp_time_s_raw"].astype(float)
        print("  [time] using bp_time_s_raw for phase/panel binning", flush=True)

    print("  Loading measurements (centroids)...")
    df = load_measurements(cfg)

    print("  Computing track mean centroids...")
    track_cents = df.groupby("track_id")[["centroid_x", "centroid_y"]].mean()
    track_cents = _filter_by_mask(track_cents.reset_index(), mask).set_index("track_id")
    frame_col = "frame_raw" if ("frame_raw" in df.columns and df["frame_raw"].notna().any()) else "frame"
    frame_min = float(df[frame_col].min())
    track_spans = df.groupby("track_id", as_index=False).agg(
        fmin=(frame_col, "min"),
        fmax=(frame_col, "max"),
    )
    track_spans = track_spans[track_spans["track_id"].isin(track_cents.index)].copy()
    track_spans["t_start"] = (track_spans["fmin"].astype(float) - frame_min) * fi
    track_spans["t_end"] = (track_spans["fmax"].astype(float) - frame_min + 1.0) * fi

    if not cell_map:
        cell_map = {int(tid): 1 for tid in track_cents.index}

    print("  Attaching spatial coords to jump events...")
    jdf = attach_jump_centroids(jdf, df)
    jdf = _filter_by_mask(jdf, mask)
    del df

    jdf["cell"] = jdf["track_id"].map(lambda t: cell_map.get(int(t), 1))
    cell_ids    = sorted(set(cell_map.values()))

    print(f"  {len(track_cents)} tracks | {len(jdf):,} jump events | {len(cell_ids)} cell(s)")

    print("  Generating per-phase spatial figures...")
    for i, phase in enumerate(phases):
        label    = plabel(phase)
        tag      = _clean_ascii(f"phase{i+1:02d}_{phase_tag(phase)}_{label[:20]}")
        out_path = str(out_dir / tag)
        make_phase_spatial(
            phase, jdf, track_cents, cell_map, cell_ids, cell_names_map,
            fi, out_path, ds_name,
        )

    print("  Generating overview figure...")
    make_overview_spatial(
        phases, jdf, track_cents, cell_ids, cell_names_map, cell_map,
        fi, str(out_dir / "overview_jump_density"), ds_name,
    )

    if MAKE_3S_PANELS:
        bin_s = float(cfg.get("jump_rate_bin_size_s", 3.0))
        print("  Generating 3s panels...")
        make_3s_panels(
            jdf=jdf, track_cents=track_cents, track_spans=track_spans,
            cell_map=cell_map, cell_ids=cell_ids,
            cell_names_map=cell_names_map, out_dir=out_dir, ds_name=ds_name, bin_s=bin_s
        )

    print(f"  Done in {time.time() - t0:.1f}s  ->  {out_dir}/")


def main():
    args = sys.argv[1:]
    if not args or args[0] == "--all":
        cfgs = ALL_CONFIGS
    else:
        cfgs = [Path(a) if Path(a).exists() else FA_DIR / a for a in args]

    for cfg_path in cfgs:
        if not Path(cfg_path).exists():
            print(f"[SKIP] Config not found: {cfg_path}")
            continue
        try:
            run_dataset(str(cfg_path))
        except Exception as e:
            import traceback
            print(f"[ERROR] {cfg_path}: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()
