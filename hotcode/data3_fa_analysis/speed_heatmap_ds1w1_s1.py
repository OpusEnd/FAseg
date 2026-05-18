#!/usr/bin/env python3
import os
import json, pickle, gc, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, uniform_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

IMG_H, IMG_W = 1216, 1936
SPATIAL_BIN = 12
TIME_BIN_S = 3.0
PIXEL_SIZE = 0.0977
MSD_WINDOW = 20
MSD_MAX_LAG = 10

DATA_DIR = Path(os.getenv('DATA_DIR', '/data3/fa_analysis/DS1W1_additive_compare_20260328/s1_splice_excision'))
OUT_DIR = DATA_DIR / 'report' / 'kinetics'
DS_NAME = os.getenv('DS_NAME', 'DS1W1_post_splice')
DT = 0.01
TOTAL_S = 83.9
HEATMAP_PCT_LOW = float(os.getenv("HEATMAP_PCT_LOW", "5"))
HEATMAP_PCT_HIGH = float(os.getenv("HEATMAP_PCT_HIGH", "95"))
PANEL_MAX_COLS = int(os.getenv("PANEL_MAX_COLS", "10"))
PANEL_BINS_PER_PAGE = int(os.getenv("PANEL_BINS_PER_PAGE", "30"))
SAVE_SVG = os.getenv("SAVE_SVG", "0") == "1"


def compute_track_speed(centroids, dt):
    N = len(centroids)
    speed = np.full(N, np.nan, dtype=np.float32)
    if N < MSD_WINDOW:
        return speed
    sum_n_msd = np.zeros(N, dtype=np.float64)
    sum_n2 = np.zeros(N, dtype=np.float64)
    for lag in range(1, MSD_MAX_LAG + 1):
        if N - lag < MSD_WINDOW:
            break
        dy = centroids[lag:, 0] - centroids[:-lag, 0]
        dx = centroids[lag:, 1] - centroids[:-lag, 1]
        sd = (dy ** 2 + dx ** 2).astype(np.float64)
        rolling_msd = uniform_filter1d(sd, size=MSD_WINDOW, mode='nearest')
        L = N - lag
        sum_n_msd[:L] += lag * rolling_msd
        sum_n2[:L] += lag ** 2
    valid = sum_n2 > 0
    slope = np.zeros(N, dtype=np.float64)
    slope[valid] = sum_n_msd[valid] / sum_n2[valid]
    speed_um = np.sqrt(np.maximum(slope, 0)) / dt * PIXEL_SIZE
    speed[valid] = speed_um[valid].astype(np.float32)
    return speed


def _bin_field(pf, field, ny, nx, mask=None):
    df = pf[mask] if mask is not None else pf
    gs, gc_ = np.zeros((ny, nx)), np.zeros((ny, nx))
    if len(df) > 0:
        vals = df[field].values
        valid = ~np.isnan(vals)
        if valid.sum() > 0:
            yi = np.clip((df['y'].values[valid] / SPATIAL_BIN).astype(int), 0, ny - 1)
            xi = np.clip((df['x'].values[valid] / SPATIAL_BIN).astype(int), 0, nx - 1)
            np.add.at(gs, (yi, xi), vals[valid])
            np.add.at(gc_, (yi, xi), 1)
    gm = np.full((ny, nx), np.nan)
    v = gc_ > 0
    gm[v] = gs[v] / gc_[v]
    gs2 = gm.copy()
    gs2[np.isnan(gs2)] = 0
    gs2 = gaussian_filter(gs2, sigma=0.6)
    cs = gaussian_filter(gc_.astype(float), sigma=0.6)
    gs2[cs < 0.1] = np.nan
    return gs2


def main():
    t0 = time.time()
    with open(DATA_DIR / 'tracks.json', 'r', encoding='utf-8') as f:
        tracks = json.load(f)
    with open(DATA_DIR / 'report' / 'cell_mapping.pkl', 'rb') as f:
        cm = pickle.load(f)
    cell_map = cm['cell_map']
    cc = {}
    ys = {1: [], 2: []}
    xs = {1: [], 2: []}
    for trk in tracks:
        tid = trk['track_id']
        cid = cell_map.get(tid, cell_map.get(str(tid)))
        if cid not in (1, 2):
            continue
        c = np.asarray(trk['centroids'], dtype=np.float32)
        ys[cid].extend(c[:, 0].tolist())
        xs[cid].extend(c[:, 1].tolist())
    for cid in (1, 2):
        cc[cid] = (float(np.median(ys[cid])), float(np.median(xs[cid])))

    max_frame = int(TOTAL_S / DT)
    rows = []
    for i, trk in enumerate(tracks):
        if i % 10000 == 0:
            print(f'track {i}/{len(tracks)}', flush=True)
        tid = trk['track_id']
        cid = cell_map.get(tid, cell_map.get(str(tid)))
        if cid is None:
            continue
        frames = np.asarray(trk['frames'], dtype=np.int32)
        c = np.asarray(trk['centroids'], dtype=np.float32)
        m = frames < max_frame
        if m.sum() < 3:
            continue
        frames = frames[m]
        c = c[m]
        sp = compute_track_speed(c, DT)
        for fr, (y, x), s in zip(frames, c, sp):
            rows.append((tid, cid, fr, fr * DT, y, x, s))

    pf = pd.DataFrame(rows, columns=['track_id', 'cell_id', 'frame', 'time_s', 'y', 'x', 'speed_um_s'])
    del tracks, rows
    gc.collect()

    (OUT_DIR / 'speed_heatmaps').mkdir(parents=True, exist_ok=True)
    (OUT_DIR / 'demo_figures').mkdir(parents=True, exist_ok=True)
    ny, nx = IMG_H // SPATIAL_BIN, IMG_W // SPATIAL_BIN
    ntb = int(TOTAL_S / TIME_BIN_S)
    all_vals = []
    grids = []
    for tb in range(ntb):
        t0b, t1b = tb * TIME_BIN_S, (tb + 1) * TIME_BIN_S
        m = (pf['time_s'] >= t0b) & (pf['time_s'] < t1b)
        g = _bin_field(pf, 'speed_um_s', ny, nx, m)
        grids.append(g)
        pd.DataFrame(g).to_csv(OUT_DIR / 'speed_heatmaps' / f'{DS_NAME}_wholeFOV_speed_tbin{tb:02d}_{t0b:.0f}-{t1b:.0f}s.csv', index=False, float_format='%.4f')
        v = g[~np.isnan(g)]
        if len(v):
            all_vals.append(v)
        for cid in sorted(cc):
            cmask = m & (pf['cell_id'] == cid)
            gcid = _bin_field(pf, 'speed_um_s', ny, nx, cmask)
            if np.any(~np.isnan(gcid)):
                pd.DataFrame(gcid).to_csv(OUT_DIR / 'speed_heatmaps' / f'{DS_NAME}_cell{cid}_speed_tbin{tb:02d}_{t0b:.0f}-{t1b:.0f}s.csv', index=False, float_format='%.4f')

    if all_vals:
        vals = np.concatenate(all_vals)
        vmin = float(np.percentile(vals, HEATMAP_PCT_LOW))
        vmax = float(np.percentile(vals, HEATMAP_PCT_HIGH))
        if vmax <= vmin:
            vmin, vmax = 0.0, max(float(vals.max()), 1e-6)
    else:
        vmin, vmax = 0.0, 1.0
    per_page = max(1, int(PANEL_BINS_PER_PAGE))
    n_pages = int(np.ceil(len(grids) / per_page))
    first_png = None
    first_svg = None
    for page in range(n_pages):
        b0, b1 = page * per_page, min(len(grids), (page + 1) * per_page)
        idxs = list(range(b0, b1))
        n_this = len(idxs)
        ncols = min(max(1, PANEL_MAX_COLS), n_this)
        nrows = int(np.ceil(n_this / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 2.7 * nrows + 0.8), squeeze=False)
        im = None
        cmap = plt.cm.viridis.copy()
        cmap.set_bad('white')
        for i, tb in enumerate(idxs):
            ax = axes[i // ncols, i % ncols]
            bg = np.full((ny, nx, 3), 0.15)
            ax.imshow(bg, aspect='auto', extent=[0, IMG_W, IMG_H, 0])
            im = ax.imshow(grids[tb], cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto', extent=[0, IMG_W, IMG_H, 0], interpolation='nearest')
            ax.set_title(f'{tb * TIME_BIN_S:.0f}-{(tb + 1) * TIME_BIN_S:.0f}s', fontsize=7)
            ax.set_xticks([]); ax.set_yticks([])
        for i in range(n_this, nrows * ncols):
            axes[i // ncols, i % ncols].axis('off')
        fig.suptitle(f'{DS_NAME} speed', fontsize=10)
        cax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label('speed (um/s)', fontsize=7)
        fig.tight_layout(rect=[0, 0, 0.91, 0.94])
        suffix = f'_page{page+1:02d}' if n_pages > 1 else ''
        out_png = OUT_DIR / 'demo_figures' / f'demo_{DS_NAME}_wholeFOV_speed{suffix}.png'
        fig.savefig(out_png, dpi=200, bbox_inches='tight')
        if first_png is None:
            first_png = out_png
        if SAVE_SVG:
            out_svg = OUT_DIR / 'demo_figures' / f'demo_{DS_NAME}_wholeFOV_speed{suffix}.svg'
            fig.savefig(out_svg, bbox_inches='tight')
            if first_svg is None:
                first_svg = out_svg
        plt.close(fig)
    if n_pages > 1 and first_png is not None:
        alias = OUT_DIR / 'demo_figures' / f'demo_{DS_NAME}_wholeFOV_speed.png'
        if alias.exists() or alias.is_symlink():
            alias.unlink()
        alias.symlink_to(first_png.name)
        if SAVE_SVG and first_svg is not None:
            alias_svg = OUT_DIR / 'demo_figures' / f'demo_{DS_NAME}_wholeFOV_speed.svg'
            if alias_svg.exists() or alias_svg.is_symlink():
                alias_svg.unlink()
            alias_svg.symlink_to(first_svg.name)
    check_files = sorted((OUT_DIR / 'speed_heatmaps').glob(f'{DS_NAME}_wholeFOV_speed_tbin*.csv'))
    got = sorted({int(f.name.split('tbin')[1].split('_')[0]) for f in check_files})
    exp = list(range(ntb))
    missing = sorted(set(exp) - set(got))
    extra = sorted(set(got) - set(exp))
    pd.DataFrame([{
        'label': f'{DS_NAME}:speed:wholeFOV',
        'expected_bins': ntb,
        'found_unique_bins': len(got),
        'ok': (len(missing) == 0 and len(extra) == 0),
        'missing_bins': ','.join(str(v) for v in missing),
        'extra_bins': ','.join(str(v) for v in extra),
    }]).to_csv(OUT_DIR / 'speed_heatmaps' / 'csv_panel_check_speed_wholeFOV.csv', index=False)

    pf.to_csv(OUT_DIR / 'per_track_kinetics.csv', index=False)
    per_cell = pf.groupby('cell_id', as_index=False)['speed_um_s'].median().rename(columns={'speed_um_s':'median_speed_um_s'})
    per_cell.to_csv(OUT_DIR / 'per_cell_kinetics.csv', index=False)
    pf2 = pf.copy()
    pf2['phase_bin'] = (pf2['time_s'] // TIME_BIN_S).astype(int)
    per_phase = pf2.groupby('phase_bin', as_index=False)['speed_um_s'].median().rename(columns={'speed_um_s':'median_speed_um_s'})
    per_phase.to_csv(OUT_DIR / 'per_phase_kinetics.csv', index=False)

    print(f'DONE speed kinetics -> {OUT_DIR} ({time.time()-t0:.1f}s)', flush=True)

if __name__ == '__main__':
    main()
