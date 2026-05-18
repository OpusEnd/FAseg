#!/usr/bin/env python3
"""Splice-S1 v3: Diagonal cell boundary + thermal-drop excision + vertical splice.

Fixes vs v1:
    - Use ae.cell_assign() for cell labeling (consistent with report)
    - Add max_cut_duration_s=8.0 cap to prevent over-wide cuts
    - Per-cell cut size used for frame renumbering (not max across cells)
    - Phase adjustment uses per-cell cut info correctly
"""
from __future__ import annotations

import json, os, pickle, shutil, time
from pathlib import Path
import yaml

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

import analyze_engine_v2 as ae

# ---------- paths ----------
SRC_CFG  = Path(os.getenv("SRC_CFG", '/data3/fa_analysis/config_DS1_firstHeat_raw10ms_20260319.json'))
SRC_DS   = Path(os.getenv("SRC_DS", '/data3/fa_analysis/DS1_firstHeat_raw10ms_20260319'))
BASE_OUT = Path(os.getenv("BASE_OUT", '/data3/fa_analysis/DS1W1_additive_compare_20260328'))
METHOD   = os.getenv("METHOD", 's1_splice_excision')
DESC     = 'Splice-S1 v3: mask-priority cell assignment + thermal-drop excision + vertical splice (per-cell, max 8s cut)'

# ---------- runtime knobs ----------
ALIGN_CELL_MINIMUM = True
SPLICE_OUTLIER_REMOVE = True
SPLICE_OUTLIER_WINDOW = 5
SPLICE_OUTLIER_SIGMA = 3.0
SPLICE_OUTLIER_MIN_ABS_JUMP = 5.0
SPLICE_OUTLIER_MAX_REMOVE_EACH_SIDE = 2
JUMP_METHOD = os.getenv("JUMP_METHOD", "stepfunction_legacy")
STEP_MIN_FRAMES = int(os.getenv("STEP_MIN_FRAMES", "20"))
JUMPRATE_BIN_S = float(os.getenv("JUMPRATE_BIN_S", "3.0"))
HEATMAP_PCT_LOW = float(os.getenv("HEATMAP_PCT_LOW", "5"))
HEATMAP_PCT_HIGH = float(os.getenv("HEATMAP_PCT_HIGH", "95"))
PANEL_MAX_COLS = int(os.getenv("PANEL_MAX_COLS", "10"))
PANEL_BINS_PER_PAGE = int(os.getenv("PANEL_BINS_PER_PAGE", "30"))
DENSITY_MIN_ACTIVE_FA = int(os.getenv("DENSITY_MIN_ACTIVE_FA", "10"))

# post-processing speed knobs
RUN_JUMP_HEATMAPS = os.getenv("RUN_JUMP_HEATMAPS", "0") == "1"
RUN_UNIFIED_HEATMAPS = os.getenv("RUN_UNIFIED_HEATMAPS", "0") == "1"
SKIP_REPORT_PLOTS = os.getenv("SKIP_REPORT_PLOTS", "0") == "1"
RUN_KINETICS_HEATMAPS = os.getenv("RUN_KINETICS_HEATMAPS", "1") == "1"
RUN_SPEED_HEATMAPS = os.getenv("RUN_SPEED_HEATMAPS", "1") == "1"
SPLICE_PLAN_PATH = Path(os.getenv("SPLICE_PLAN_PATH", "/home/inspur/focal_site_profiling_deploy/focal_site_profiling/datasets_splice_plan.yaml"))

# ---------- helpers ----------
def is_stim_phase(ph) -> bool:
    tag = ph[3] if len(ph) > 3 else False
    if isinstance(tag, bool):
        return bool(tag)
    return str(tag).lower().strip() not in ('none', 'false', '', 'baseline', 'wash', 'post', 'recovery')


def choose_partition_params(df):
    n_obs, n_tracks = len(df), int(df.track_id.nunique())
    min_obs = max(1500, int(0.015 * n_obs))
    min_tr  = max(18, int(0.05 * n_tracks))
    k = int(np.clip(min(n_obs // min_obs, n_tracks // min_tr, 10), 2, 10))
    return k, min_obs, min_tr


def build_adaptive_partitions(df):
    cent = df.groupby('track_id')[['centroid_x','centroid_y']].mean()
    k, min_obs, min_tr = choose_partition_params(df)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    zids = km.fit_predict(cent.values)
    tz = pd.Series(zids, index=cent.index, name='zone')
    stats = []
    for z in range(k):
        tids = tz[tz == z].index
        stats.append({'zone': z, 'tracks': int(len(tids)), 'obs': int(df.track_id.isin(tids).sum())})
    return tz, {'k_auto': k, 'min_obs_zone': min_obs, 'min_tracks_zone': min_tr, 'zone_stats': stats}


def ensure_links(dst):
    dst.mkdir(parents=True, exist_ok=True)
    for name in ['averaged', 'labels.npy', 'tracks.json']:
        src = SRC_DS / name; d = dst / name
        if d.exists() or d.is_symlink():
            d.unlink() if not (d.is_dir() and not d.is_symlink()) else shutil.rmtree(d)
        try: os.symlink(src, d)
        except: (shutil.copytree if src.is_dir() else shutil.copy2)(src, d)


def _remove_splice_outliers(pre_vals: np.ndarray, post_vals: np.ndarray) -> tuple[int, int]:
    """Return (#drop_pre, #drop_post) for splice-boundary outliers."""
    if len(pre_vals) == 0 or len(post_vals) == 0:
        return 0, 0
    jump = float(post_vals[0] - pre_vals[-1])
    local = np.concatenate([pre_vals[-SPLICE_OUTLIER_WINDOW:], post_vals[:SPLICE_OUTLIER_WINDOW]])
    if len(local) < 4:
        local_std = 0.0
    else:
        diffs = np.diff(local.astype(float))
        local_std = float(np.std(diffs))
    thr = max(SPLICE_OUTLIER_MIN_ABS_JUMP, SPLICE_OUTLIER_SIGMA * local_std)
    if abs(jump) <= thr:
        return 0, 0
    # symmetric trimming near splice point
    rm = min(SPLICE_OUTLIER_MAX_REMOVE_EACH_SIDE, len(pre_vals), len(post_vals), 1)
    return rm, rm


def align_cell_minimum(df: pd.DataFrame, cell_col: str = "cell") -> tuple[pd.DataFrame, dict]:
    """Align each cell mean-intensity curve to a common minimum (0)."""
    out = df.copy()
    shifts = {}
    for cid, g in out.groupby(cell_col):
        curve = g.groupby('frame')['intensity_mean'].mean()
        if len(curve) == 0:
            shifts[int(cid)] = 0.0
            continue
        min_v = float(curve.min())
        out.loc[g.index, 'intensity_mean'] = out.loc[g.index, 'intensity_mean'] - min_v
        shifts[int(cid)] = min_v
    # keep physically valid
    out['intensity_mean'] = out['intensity_mean'].clip(lower=1e-6)
    return out, shifts


def compute_step_function(signal: np.ndarray) -> tuple[int, float]:
    """Legacy step-function: one best breakpoint maximizing |post-pre mean|."""
    n = len(signal)
    if n < 4:
        return n // 2, 0.0
    cum = np.cumsum(signal.astype(float))
    total = cum[-1]
    best_bp, best_diff = 1, 0.0
    for bp in range(2, n - 1):
        lm = cum[bp - 1] / bp
        rm = (total - cum[bp - 1]) / (n - bp)
        diff = rm - lm
        if abs(diff) > abs(best_diff):
            best_diff = diff
            best_bp = bp
    return best_bp, float(best_diff)


def run_jump_detection_stepfunction_legacy(df: pd.DataFrame, fi: float, phases: list, min_frames: int = 20) -> pd.DataFrame:
    """Replicate legacy step-function detection: one event per track per phase."""
    phase_defs = [(ph[2], float(ph[0]), float(ph[1])) for ph in phases]
    out = []
    g_track = df.groupby('track_id')
    for tid, g in g_track:
        g = g.sort_values('frame')
        t_arr = g['t'].to_numpy(dtype=float)
        has_raw = 'frame_raw' in g.columns
        tr_arr = g['frame_raw'].to_numpy(dtype=float) * fi if has_raw else None
        i_arr = g['intensity_mean'].to_numpy(dtype=float)
        f_arr = g['frame'].to_numpy(dtype=int)
        for pname, t0, t1 in phase_defs:
            m = (t_arr >= t0) & (t_arr < t1)
            n_in = int(m.sum())
            if n_in < min_frames:
                continue
            sig = i_arr[m]
            tp = t_arr[m]
            trp = tr_arr[m] if has_raw else None
            fp = f_arr[m]
            bp_idx, step_amp = compute_step_function(sig)
            if len(tp) == 0:
                continue
            bp_idx = min(max(int(bp_idx), 0), len(tp) - 1)
            left = sig[:bp_idx]
            right = sig[bp_idx:]
            if len(left) == 0 or len(right) == 0:
                continue
            out.append({
                'track_id': int(tid),
                'phase': pname,
                'duration_frames': int(n_in),
                'bp_index': int(bp_idx),
                'bp_frame': int(fp[bp_idx]),
                'bp_time_s': float(tp[bp_idx]),
                'bp_time_s_raw': float(trp[bp_idx]) if trp is not None else float(tp[bp_idx]),
                'amplitude': float(step_amp),
                'intensity_before': float(np.mean(left)),
                'intensity_after': float(np.mean(right)),
            })
    return pd.DataFrame(out)


def gen_jumprate_3s_demo(df_corr: pd.DataFrame, jdf: pd.DataFrame, cfg2: dict, out_dir: Path, cell_map: dict):
    """Generate 3s jump-density heatmap demo: rect-grid sum(1/N_FA_active)."""
    if len(jdf) == 0:
        return
    hm_dir = out_dir / 'step_heatmaps'
    hm_dir.mkdir(parents=True, exist_ok=True)
    # merge jump locations
    pos = df_corr[['track_id', 'frame', 'centroid_x', 'centroid_y']].rename(columns={'frame': 'bp_frame'})
    jloc = jdf.merge(pos, on=['track_id', 'bp_frame'], how='left')
    jloc = jloc.dropna(subset=['centroid_x', 'centroid_y']).copy()
    if len(jloc) == 0:
        return
    jloc['cell'] = jloc['track_id'].map(cell_map)

    time_col = 'bp_time_s_raw' if 'bp_time_s_raw' in jdf.columns else 'bp_time_s'
    total_s = float(jdf[time_col].max()) if len(jdf) else float(df_corr['t'].max())
    bins = np.arange(0.0, total_s + JUMPRATE_BIN_S, JUMPRATE_BIN_S)
    if len(bins) < 2:
        return
    fi = float(cfg2.get('frame_interval', 0.01))
    fcol = 'frame_raw' if ('frame_raw' in df_corr.columns and df_corr['frame_raw'].notna().any()) else 'frame'
    frame_min = float(df_corr[fcol].min())
    trk = df_corr.groupby('track_id', as_index=False).agg(
        fmin=(fcol, 'min'),
        fmax=(fcol, 'max'),
    )
    trk['t_start'] = (trk['fmin'].astype(float) - frame_min) * fi
    trk['t_end'] = (trk['fmax'].astype(float) - frame_min + 1.0) * fi
    ny, nx = 1216 // 12, 1936 // 12
    grids = []
    pos_vals = []
    meta = []
    for i in range(len(bins) - 1):
        t0, t1 = bins[i], bins[i + 1]
        sub = jloc[(jloc[time_col] >= t0) & (jloc[time_col] < t1)]
        n_active = int(((trk['t_start'] < t1) & (trk['t_end'] > t0)).sum())
        w = (1.0 / n_active) if n_active >= DENSITY_MIN_ACTIVE_FA else 0.0
        g = np.zeros((ny, nx), dtype=float)
        if len(sub) and w > 0:
            yi = np.clip((sub['centroid_y'].to_numpy() / 12).astype(int), 0, ny - 1)
            xi = np.clip((sub['centroid_x'].to_numpy() / 12).astype(int), 0, nx - 1)
            np.add.at(g, (yi, xi), w)
        grids.append(g)
        if np.any(g > 0):
            pos_vals.append(g[g > 0].ravel())
        pd.DataFrame(g).to_csv(hm_dir / f'steprate_wholeFOV_tbin{i:02d}_{t0:.0f}-{t1:.0f}s.csv', index=False, float_format='%.4f')
        meta.append({
            'tbin': i, 't0_s': float(t0), 't1_s': float(t1),
            'n_active_fa': int(n_active), 'n_events': int(len(sub)),
            'event_weight': float(w), 'usable': bool(w > 0),
        })
    pd.DataFrame(meta).to_csv(hm_dir / 'steprate_density_bin_meta.csv', index=False)
    if pos_vals:
        vals = np.concatenate(pos_vals)
        vmin = float(np.percentile(vals, HEATMAP_PCT_LOW))
        vmax = float(np.percentile(vals, HEATMAP_PCT_HIGH))
        if vmax <= vmin:
            vmin, vmax = 0.0, max(float(vals.max()), 1e-6)
    else:
        vmin, vmax = 0.0, 1.0

    # demo png (whole FOV): render all bins as subplot panels, page if needed
    per_page = max(1, int(PANEL_BINS_PER_PAGE))
    n_pages = int(np.ceil(len(grids) / per_page))
    first_png = None
    for page in range(n_pages):
        b0 = page * per_page
        b1 = min(len(grids), (page + 1) * per_page)
        idxs = list(range(b0, b1))
        n_this = len(idxs)
        ncols = min(max(1, PANEL_MAX_COLS), n_this)
        nrows = int(np.ceil(n_this / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 2.7 * nrows + 0.8), squeeze=False)
        cmap = plt.cm.Reds.copy()
        cmap.set_bad('white')
        im = None
        for k, bi in enumerate(idxs):
            ax = axes[k // ncols, k % ncols]
            im = ax.imshow(grids[bi], cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto', interpolation='nearest')
            ax.set_title(f'{bins[bi]:.0f}-{bins[bi+1]:.0f}s', fontsize=7)
            ax.set_xticks([]); ax.set_yticks([])
        for k in range(n_this, nrows * ncols):
            axes[k // ncols, k % ncols].axis('off')
        fig.suptitle('Jump Density 3s bins (whole FOV)', fontsize=10)
        cax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label('sum(1/N_FA_active)', fontsize=7)
        fig.tight_layout(rect=[0, 0, 0.91, 0.94])
        suffix = f'_page{page+1:02d}' if n_pages > 1 else ''
        out_png = hm_dir / f'demo_steprate_3s_wholeFOV{suffix}.png'
        fig.savefig(out_png, dpi=200, bbox_inches='tight')
        if first_png is None:
            first_png = out_png
        plt.close(fig)
    if n_pages > 1 and first_png is not None:
        alias = hm_dir / 'demo_steprate_3s_wholeFOV.png'
        if alias.exists() or alias.is_symlink():
            alias.unlink()
        alias.symlink_to(first_png.name)
    density_alias = hm_dir / 'demo_jump_density_3s_wholeFOV.png'
    if density_alias.exists() or density_alias.is_symlink():
        density_alias.unlink()
    density_alias.symlink_to('demo_steprate_3s_wholeFOV.png')
    check_files = sorted(hm_dir.glob('steprate_wholeFOV_tbin*.csv'))
    got = sorted({int(f.name.split('tbin')[1].split('_')[0]) for f in check_files})
    exp = list(range(len(grids)))
    missing = sorted(set(exp) - set(got))
    extra = sorted(set(got) - set(exp))
    pd.DataFrame([{
        'label': 'DS1W1:steprate_wholeFOV',
        'expected_bins': len(grids),
        'found_unique_bins': len(got),
        'ok': (len(missing) == 0 and len(extra) == 0),
        'missing_bins': ','.join(str(v) for v in missing),
        'extra_bins': ','.join(str(v) for v in extra),
    }]).to_csv(hm_dir / 'csv_panel_check_steprate_wholeFOV.csv', index=False)
    # compatibility alias
    legacy = out_dir / 'jump_heatmaps'
    if legacy.exists() or legacy.is_symlink():
        if legacy.is_symlink() or legacy.is_file():
            legacy.unlink()
        else:
            shutil.rmtree(legacy)
    legacy.mkdir(parents=True, exist_ok=True)
    for f in hm_dir.glob('*.csv'):
        target = legacy / f.name.replace('steprate', 'jumprate')
        target.symlink_to(f)
    chk_src = hm_dir / 'csv_panel_check_steprate_wholeFOV.csv'
    chk_dst = legacy / 'csv_panel_check_jumprate_wholeFOV.csv'
    if chk_dst.exists() or chk_dst.is_symlink():
        chk_dst.unlink()
    chk_dst.symlink_to(chk_src)
    meta_src = hm_dir / 'steprate_density_bin_meta.csv'
    meta_dst = legacy / 'jumprate_density_bin_meta.csv'
    if meta_dst.exists() or meta_dst.is_symlink():
        meta_dst.unlink()
    meta_dst.symlink_to(meta_src)
    demo_src = hm_dir / 'demo_steprate_3s_wholeFOV.png'
    demo_dst = legacy / 'demo_jumprate_3s_wholeFOV.png'
    if demo_dst.exists() or demo_dst.is_symlink():
        demo_dst.unlink()
    demo_dst.symlink_to(demo_src)
    demo_dst2 = legacy / 'demo_jump_density_3s_wholeFOV.png'
    if demo_dst2.exists() or demo_dst2.is_symlink():
        demo_dst2.unlink()
    demo_dst2.symlink_to(demo_src)


def gen_kinetics_bundle(ds_dir: Path, out_dir: Path):
    """Generate and sync vr/dadt/speed kinetics outputs into report/kinetics."""
    if not RUN_KINETICS_HEATMAPS:
        print('[INFO] skip kinetics bundle (RUN_KINETICS_HEATMAPS=0)', flush=True)
        return
    rc_vr = os.system('/home/inspur/miniconda3/bin/python3 /home/inspur/focal_site_profiling_deploy/focal_site_profiling/figure2_radial_velocity_prepost.py DS1W1_post_splice')
    if rc_vr:
        print(f'[WARN] figure2_radial_velocity_prepost failed rc={rc_vr}', flush=True)
    if RUN_SPEED_HEATMAPS:
        rc_spd = os.system('/home/inspur/miniconda3/bin/python3 /data3/fa_analysis/speed_heatmap_ds1w1_s1.py')
        if rc_spd:
            print(f'[WARN] speed_heatmap_ds1w1_s1 failed rc={rc_spd}', flush=True)
    kin = out_dir / 'kinetics'
    kin.mkdir(parents=True, exist_ok=True)
    src = Path('/data3/fa_analysis/figure2_radial_velocity_split/DS1W1_post_splice')
    (kin / 'vr_heatmaps').mkdir(parents=True, exist_ok=True)
    (kin / 'dadt_heatmaps').mkdir(parents=True, exist_ok=True)
    (kin / 'demo_figures').mkdir(parents=True, exist_ok=True)
    (kin / 'long_track_curves').mkdir(parents=True, exist_ok=True)
    for f in (src / 'vr_heatmaps').glob('*.csv'):
        shutil.copy2(f, kin / 'vr_heatmaps' / f.name)
    for f in (src / 'dadt_heatmaps').glob('*.csv'):
        shutil.copy2(f, kin / 'dadt_heatmaps' / f.name)
    for f in (src / 'demo_figures').glob('*vr*.png'):
        shutil.copy2(f, kin / 'demo_figures' / f.name)
    for f in (src / 'demo_figures').glob('*dadt*.png'):
        shutil.copy2(f, kin / 'demo_figures' / f.name)
    for f in (src / 'long_track_curves').glob('*.csv'):
        shutil.copy2(f, kin / 'long_track_curves' / f.name)


# ---------- detect thermal drop per cell ----------
def detect_cut_window(df_cell: pd.DataFrame, fi: float, stim_start_s: float,
                      smooth_w: int = 200, search_range_s: tuple = (2.0, 20.0),
                      max_cut_duration_s: float = 8.0) -> dict | None:
    """Detect the thermal descent in the cell-mean intensity curve.

    Now with max_cut_duration_s cap.  If the detected trough is beyond the
    cap, we find the steepest-descent end within the cap instead.
    """
    mn = df_cell.groupby('frame')['intensity_mean'].mean()
    mn_s = pd.Series(uniform_filter1d(mn.values, smooth_w), index=mn.index)

    stim_f = int(stim_start_s / fi)
    search_f0 = stim_f + int(search_range_s[0] / fi)
    search_f1 = stim_f + int(search_range_s[1] / fi)
    search_f1 = min(search_f1, mn_s.index.max())

    region = mn_s.loc[search_f0:search_f1]
    if len(region) < 20:
        return None

    # Peak before descent: max in first third of search region
    mid = search_f0 + (search_f1 - search_f0) // 3
    peak_region = mn_s.loc[search_f0:mid]
    peak_f = int(peak_region.idxmax())
    peak_v = float(peak_region.loc[peak_f])

    # Trough: min in region after peak
    trough_region = mn_s.loc[peak_f:search_f1]
    trough_f_raw = int(trough_region.idxmin())
    trough_v_raw = float(trough_region.loc[trough_f_raw])

    # Cap cut duration
    max_cut_frames = int(max_cut_duration_s / fi)
    if (trough_f_raw - peak_f) > max_cut_frames:
        # Trough too far — use the value at the cap boundary
        capped_f = peak_f + max_cut_frames
        # Find the local min within [peak_f, capped_f]
        capped_region = mn_s.loc[peak_f:capped_f]
        trough_f = int(capped_region.idxmin())
        trough_v = float(capped_region.loc[trough_f])
        print(f"    [CAP] Original trough at frame {trough_f_raw} ({trough_f_raw*fi:.2f}s) "
              f"capped to {trough_f} ({trough_f*fi:.2f}s), "
              f"max_cut={max_cut_duration_s}s", flush=True)
    else:
        trough_f = trough_f_raw
        trough_v = trough_v_raw

    drop = peak_v - trough_v
    drop_pct = drop / peak_v * 100

    if drop_pct < 0.5:
        print(f"    [WARN] Drop too small ({drop_pct:.2f}%), no cut applied", flush=True)
        return None

    return {
        'cut_start': peak_f,
        'cut_end':   trough_f,
        'peak_val':  peak_v,
        'trough_val': trough_v,
        'drop':      float(drop),
        'drop_pct':  float(drop_pct),
        'cut_duration_s': float((trough_f - peak_f) * fi),
        'cut_frames': trough_f - peak_f,
    }


# ---------- core splice ----------
def apply_splice_correction(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Per-cell thermal-drop excision + splice.

    Uses ae.cell_assign() for consistent cell labeling with the report.
    """
    fi = float(cfg['frame_interval'])
    if 'frame_raw' not in df.columns:
        df['frame_raw'] = df['frame'].astype(int)
    if 't_raw' not in df.columns:
        df['t_raw'] = df['frame_raw'] * fi
    phases = cfg['phases']
    stim_phases = [p for p in phases if is_stim_phase(p)]
    stim_start_s = float(stim_phases[0][0]) if stim_phases else 30.0

    target_cells = int(cfg.get('n_cells', 2))
    cell_map, cell_info = ae.cell_assign(df, target_cells, cfg=cfg)
    df['cell'] = df['track_id'].map(cell_map)
    print(f"  Cell assignment method: {cell_info.get('method', 'unknown')}", flush=True)
    for cid in sorted(set(cell_map.values())):
        tids = [t for t, c in cell_map.items() if c == cid]
        med_x = df[df.track_id.isin(tids)].groupby('track_id')['centroid_x'].mean().median()
        print(f"    Cell {cid}: {len(tids)} tracks, median_x={med_x:.1f}", flush=True)

    cell_ids = sorted(set(cell_map.values()))
    splice_info = {}
    splice_outlier_removed = {}
    result_parts = []
    edge_frames = 30

    ov = {}
    if SPLICE_PLAN_PATH.exists():
        try:
            plan = yaml.safe_load(SPLICE_PLAN_PATH.read_text())
            for d in plan.get("datasets", []):
                if str(d.get("dataset_id", "")) == "DS1W1":
                    ov = d.get("overrides", {}) or {}
                    break
        except Exception:
            ov = {}
    sr = ov.get("search_range_s", [2.0, 20.0])
    if not (isinstance(sr, (list, tuple)) and len(sr) == 2):
        sr = [2.0, 20.0]
    smooth_w = int(ov.get("smooth_window_frames", 200))
    max_cut_dur = float(ov.get("max_cut_duration_s", 8.0))

    for cid in cell_ids:
        mask = df.cell == cid
        df_cell = df[mask].copy()
        n_tracks = df_cell.track_id.nunique()
        print(f"\n  Cell {cid}: {n_tracks} tracks", flush=True)

        cut = detect_cut_window(
            df_cell, fi, stim_start_s,
            smooth_w=smooth_w,
            search_range_s=(float(sr[0]), float(sr[1])),
            max_cut_duration_s=max_cut_dur
        )
        if cut is None:
            print(f"    No cut applied, keeping original", flush=True)
            result_parts.append(df_cell)
            splice_info[cid] = {'cut_applied': False}
            continue

        print(f"    Cut window: frame {cut['cut_start']}..{cut['cut_end']} "
              f"({cut['cut_start']*fi:.2f}s..{cut['cut_end']*fi:.2f}s), "
              f"duration={cut['cut_duration_s']:.2f}s, drop={cut['drop']:.2f} ({cut['drop_pct']:.2f}%)",
              flush=True)

        cut_start = cut['cut_start']
        cut_end   = cut['cut_end']
        n_cut     = cut_end - cut_start

        # Per-track splice
        spliced = []
        shifts = []
        for tid, grp in df_cell.groupby('track_id'):
            grp = grp.sort_values('frame').copy()
            frames = grp['frame'].values

            pre_mask  = frames < cut_start
            cut_mask  = (frames >= cut_start) & (frames <= cut_end)
            post_mask = frames > cut_end

            n_pre  = pre_mask.sum()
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

            pre_part  = grp[pre_mask]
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
            if n_pre > 0:
                pre_use = pre_part
            else:
                pre_use = None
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
            'cut_start_frame': cut_start,
            'cut_end_frame': cut_end,
            'cut_start_s': float(cut_start * fi),
            'cut_end_s': float(cut_end * fi),
            'cut_duration_s': cut['cut_duration_s'],
            'n_cut_frames': n_cut,
            'peak_val': cut['peak_val'],
            'trough_val': cut['trough_val'],
            'drop_global': cut['drop'],
            'drop_pct': cut['drop_pct'],
            'per_track_shift_mean': float(shifts_arr.mean()),
            'per_track_shift_median': float(np.median(shifts_arr)),
            'per_track_shift_std': float(shifts_arr.std()),
            'n_tracks_spliced': len(shifts),
        }
        print(f"    Per-track shift: mean={shifts_arr.mean():.2f}, "
              f"median={np.median(shifts_arr):.2f}, std={shifts_arr.std():.2f}", flush=True)
        print(f"    Tracks spliced: {len(shifts)}", flush=True)

    df_out = pd.concat(result_parts, ignore_index=True)
    # per-cell minimum alignment on mean curves
    min_align_shift = {}
    if ALIGN_CELL_MINIMUM:
        df_out, min_align_shift = align_cell_minimum(df_out, cell_col='cell')

    # Phase adjustment: use the MAX cut duration across cells (conservative)
    max_cut_s = max((info.get('cut_duration_s', 0) for info in splice_info.values()), default=0)
    stim_end_s = float(stim_phases[0][1])
    new_phases = []
    for ph in phases:
        s, e, name, tag = ph[0], ph[1], ph[2], ph[3] if len(ph) > 3 else False
        if float(s) >= stim_end_s:
            new_phases.append((float(s) - max_cut_s, float(e) - max_cut_s, name, tag))
        elif float(e) > stim_start_s:
            new_phases.append((float(s), float(e) - max_cut_s, name, tag))
        else:
            new_phases.append((float(s), float(e), name, tag))

    return df_out, {
        'splice_info': splice_info,
        'new_phases': new_phases,
        'max_cut_s': max_cut_s,
        'cell_info': cell_info,
        'min_align_shift': min_align_shift,
        'splice_outlier_removed': splice_outlier_removed,
    }


# ---------- report ----------
def emit_report(df_corr, cfg, part_meta, splice_meta):
    fi = float(cfg['frame_interval'])

    # Reuse the SAME cell assignment from splice (stored in splice_meta)
    cell_info = splice_meta['cell_info']
    cell_map = cell_info['cell_map']
    # Ensure cell column is set in df_corr
    df_corr['cell'] = df_corr['track_id'].map(cell_map)

    print('\n  Running jump detection...', flush=True)
    t0 = time.time()
    if JUMP_METHOD == "stepfunction_legacy":
        jdf = run_jump_detection_stepfunction_legacy(df_corr, fi, splice_meta['new_phases'], min_frames=STEP_MIN_FRAMES)
    else:
        jdf = ae.run_jump_detection(df_corr, fi)
    print(f'  Jump detection: {time.time()-t0:.1f}s, {len(jdf)} jumps, '
          f'{jdf["track_id"].nunique() if len(jdf) else 0} tracks', flush=True)

    ds_dir = BASE_OUT / METHOD
    ensure_links(ds_dir)
    df_corr.to_csv(ds_dir / 'measurements.csv', index=False)

    cfg2 = dict(cfg)
    cfg2['dataset_name'] = f"{cfg['dataset_name']}_{METHOD}"
    cfg2['description'] = DESC
    cfg2['data_dir'] = str(ds_dir)
    cfg2['phases'] = splice_meta['new_phases']
    cfg2['n_cells'] = 2
    cfg2['cell_names'] = {'1': 'Cell 1', '2': 'Cell 2'}
    cfg2['jump_rate_bin_size_s'] = 3.0
    cfg2['jump_method'] = JUMP_METHOD
    cfg2['jump_method_min_frames'] = STEP_MIN_FRAMES
    cfg2['partition_method'] = 'adaptive_kmeans'
    cfg2['partition_meta'] = part_meta
    cfg2['splice_meta'] = {str(k): v for k, v in splice_meta['splice_info'].items()}
    cfg2['min_align_shift'] = {str(k): float(v) for k, v in splice_meta.get('min_align_shift', {}).items()}
    cfg2['splice_outlier_removed'] = {str(k): int(v) for k, v in splice_meta.get('splice_outlier_removed', {}).items()}

    cfg_path = BASE_OUT / f'config_{METHOD}.json'
    with open(cfg_path, 'w', encoding='utf-8') as f:
        json.dump(cfg2, f, indent=2, ensure_ascii=False, default=str)

    out_dir = ds_dir / 'report'
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / 'cell_mapping.pkl', 'wb') as f:
        pickle.dump(cell_info, f)
    jdf.to_csv(out_dir / 'jump_events.csv', index=False)

    if SKIP_REPORT_PLOTS:
        print('\n  [FAST] skip heavy report plot generation (SKIP_REPORT_PLOTS=1)', flush=True)
    else:
        print('\n  Generating report...', flush=True)
        overview = ae.gen_main_figures(df_corr, jdf, cfg2, str(out_dir))
        ae.gen_per_cell(df_corr, jdf, cfg2, cell_map, str(out_dir))
        ae.gen_temporal(df_corr, jdf, cfg2, cell_map, str(out_dir))
        ae.gen_per_phase(df_corr, jdf, cfg2, cell_map, str(out_dir))
        ae.gen_jump_examples(df_corr, jdf, cfg2, cell_map, str(out_dir))
        ae.gen_segmentation(df_corr, cfg2, cell_map, str(out_dir))
        ae.gen_report_md(df_corr, jdf, cfg2, cell_map, overview, str(out_dir))
        ae.gen_temporal_report_md(df_corr, jdf, cfg2, cell_map, str(out_dir))

    if RUN_JUMP_HEATMAPS:
        rc = os.system(f'/home/inspur/miniconda3/bin/python3 /data3/fa_analysis/gen_jump_heatmaps.py {cfg_path}')
        if rc: print(f'[WARN] heatmaps rc={rc}', flush=True)
    else:
        print('[INFO] skip gen_jump_heatmaps (RUN_JUMP_HEATMAPS=0)', flush=True)

    # always add 3s jump-rate demo heatmap for quick kinetics-style inspection
    gen_jumprate_3s_demo(df_corr, jdf, cfg2, out_dir, cell_map)
    if RUN_UNIFIED_HEATMAPS:
        rc2 = os.system(f'/home/inspur/miniconda3/bin/python3 /data3/fa_analysis/regen_heatmaps_unified_scale.py {cfg_path}')
        if rc2: print(f'[WARN] unified heatmaps rc={rc2}', flush=True)
    else:
        print('[INFO] skip regen_heatmaps_unified_scale (RUN_UNIFIED_HEATMAPS=0)', flush=True)
    gen_kinetics_bundle(ds_dir, out_dir)

    print(f'\n  [RESULT] jumps={len(jdf)}, jump_tracks={jdf["track_id"].nunique() if len(jdf) else 0}', flush=True)
    return {'method': METHOD, 'description': DESC,
            'jumps': int(len(jdf)),
            'jump_tracks': int(jdf['track_id'].nunique()) if len(jdf) else 0,
            'report_dir': str(out_dir)}


# ---------- main ----------
def main():
    t_start = time.time()
    print(f'[START] {METHOD}: {DESC}', flush=True)

    cfg = json.load(open(SRC_CFG, 'r', encoding='utf-8'))
    cfg['phases'] = [tuple(p) for p in cfg['phases']]

    print('\n  Loading measurements...', flush=True)
    df = pd.read_csv(SRC_DS / 'measurements.csv')
    print(f'  Loaded {len(df)} rows, {df.track_id.nunique()} tracks', flush=True)

    _, part_meta = build_adaptive_partitions(df)

    print('\n  Applying splice correction...', flush=True)
    df_corr, splice_meta = apply_splice_correction(df, cfg)
    print(f'\n  Splice summary:', flush=True)
    for cid, info in splice_meta['splice_info'].items():
        if info.get('cut_applied'):
            print(f'    Cell {cid}: cut {info["cut_start_s"]:.2f}-{info["cut_end_s"]:.2f}s '
                  f'({info["cut_duration_s"]:.2f}s, {info["n_cut_frames"]} frames), '
                  f'drop={info["drop_global"]:.2f} ({info["drop_pct"]:.2f}%)', flush=True)
        else:
            print(f'    Cell {cid}: no cut', flush=True)
    print(f'  New phases: {splice_meta["new_phases"]}', flush=True)
    print(f'  Output rows: {len(df_corr)}', flush=True)

    result = emit_report(df_corr, cfg, part_meta, splice_meta)
    print(f'\n[DONE] {METHOD} in {time.time()-t_start:.1f}s -> {result["report_dir"]}', flush=True)


if __name__ == '__main__':
    main()
