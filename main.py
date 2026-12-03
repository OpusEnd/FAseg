
"""Segment focal adhesions, link instances, and measure raw-image properties."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from fa_tracking.config import Config
from fa_tracking.io_utils import (
    load_stack_from_npy,
    list_tiff_files,
    load_frames_from_tiff_files,
    save_labels_tiff_sequence,
    save_label_frames_to_dir,
    save_tracks_json,
    save_measurements_csv,
)
from fa_tracking.segmentation import segment_stack, load_stardist_model
from fa_tracking.temporal_linking import link_labels
from fa_tracking.measurements import compute_measurements, compute_measurements_from_tiff_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--input_npy", type=str, help="Path to input .npy stack (T, Y, X)")
    group.add_argument("--input_dir", type=str, help="Directory containing tiff image sequence")
    p.add_argument("--output_dir", type=str, required=True, help="Directory to save outputs")
    p.add_argument("--use_stardist", action="store_true", help="Use StarDist for segmentation")
    p.add_argument("--model_name", help="Name of a trained StarDist2D model (required with --use_stardist)")
    p.add_argument("--model_basedir", type=str, default="models", help="Base directory for StarDist model")
    p.add_argument("--prob_thresh", type=float, default=0.5, help="StarDist prob_thresh")
    p.add_argument("--nms_thresh", type=float, default=0.4, help="StarDist nms_thresh")
    p.add_argument("--apply_watershed", action="store_true", help="Apply watershed post-processing after segmentation")
    p.add_argument("--watershed_erosion", type=int, default=1, help="Watershed erosion radius for object separation")
    p.add_argument("--iou_thresh", type=float, default=0.1, help="IoU threshold for linking")
    p.add_argument("--max_disp", type=float, default=20.0, help="Max displacement (pixels) between frames")
    p.add_argument("--pixel_size", type=float, default=1.0, help="Pixel size in physical units")
    p.add_argument("--frame_rate", type=float, default=1.0, help="Frames per unit time")
    p.add_argument("--track_intensity", action="store_true", help="Track intensity changes")
    p.add_argument("--workers", type=int, default=1, help="Workers for simple segmentation")
    p.add_argument("--use_tqdm", action="store_true", help="Show tqdm progress bars")
    p.add_argument("--chunk_size", type=int, default=0, help="Chunk size for TIFF loading (0 = disable)")
    p.add_argument("--segment_only", action="store_true", help="Export labels without tracking or measuring")
    p.add_argument("--assign_cells", action="store_true",
                   help="Optionally cluster first-frame objects into cells; unassigned tracks are still measured")
    args = p.parse_args()
    if args.use_stardist and not args.model_name:
        p.error("--use_stardist requires --model_name")
    if args.frame_rate <= 0 or args.pixel_size <= 0 or args.chunk_size < 0 or args.workers < 1:
        p.error("require positive frame rate, pixel size and workers, and nonnegative chunk size")
    return args


def main() -> None:
    args = parse_args()
    cfg = Config()
    cfg.seg.prob_thresh = args.prob_thresh
    cfg.seg.nms_thresh = args.nms_thresh
    cfg.seg.use_stardist = args.use_stardist
    cfg.linking.iou_thresh = args.iou_thresh
    cfg.linking.max_displacement = args.max_disp

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    if getattr(args, "input_dir", None):
        print(f"[INFO] Loading stack from TIFF directory: {args.input_dir}")
        tiff_files = list_tiff_files(args.input_dir)
        if args.chunk_size and args.chunk_size > 0:
            first = load_frames_from_tiff_files([tiff_files[0]])[0]
            T = len(tiff_files)
            Y, X = first.shape
            stack = None
            print(f"[INFO] Stack shape: ({T}, {Y}, {X})")
        else:
            stack = load_frames_from_tiff_files(tiff_files)
            T, Y, X = stack.shape
            print(f"[INFO] Stack shape: {stack.shape}")
    elif getattr(args, "input_npy", None):
        print(f"[INFO] Loading stack from NPY file: {args.input_npy}")
        stack = load_stack_from_npy(args.input_npy)
        T, Y, X = stack.shape
    else:
        raise ValueError("No input data specified.")

    if args.track_intensity and stack is None:
        print("[WARN] track_intensity requested with chunked TIFF loading; intensity tracking during linking is disabled.")

    # --- Load model if using StarDist ---
    model = None
    if cfg.seg.use_stardist:
        print(f"[INFO] Loading StarDist model: {args.model_name}")
        model = load_stardist_model(args.model_name, args.model_basedir)

        metadata = Path(args.model_basedir) / args.model_name / "preprocessing.json"
        if metadata.is_file():
            cfg.seg.sigmas = tuple(json.loads(metadata.read_text())["sigmas"])

    # --- Segmentation ---
    print("[INFO] Running segmentation...")
    if stack is None:
        labels_path = out_dir / "labels.dat"
        labels_mem = np.memmap(
            labels_path,
            mode="w+",
            dtype=np.uint16,
            shape=(T, Y, X),
        )
        labels_seq_dir = out_dir / "labels_seq"

        # Watershed parameters
        watershed_params = {
            'erosion_radius': args.watershed_erosion,
            'gaussian_sigma': 1.0,
            'min_object_size': 3,
        } if args.apply_watershed else None

        for start in range(0, T, args.chunk_size):
            end = min(start + args.chunk_size, T)
            print(f"[INFO] Loading frames {start+1}-{end}/{T}")
            stack_chunk = load_frames_from_tiff_files(tiff_files[start:end])
            labels_chunk = segment_stack(
                stack_chunk,
                cfg.seg,
                model=model,
                num_workers=args.workers,
                use_tqdm=args.use_tqdm,
                apply_watershed=args.apply_watershed,
                watershed_params=watershed_params,
            )
            labels_mem[start:end] = labels_chunk.astype(np.uint16, copy=False)
            labels_mem.flush()
            save_label_frames_to_dir(labels_chunk, labels_seq_dir, start_index=start)
        labels = np.memmap(labels_path, mode="r", dtype=np.uint16, shape=(T, Y, X))
    else:
        # Watershed parameters
        watershed_params = {
            'erosion_radius': args.watershed_erosion,
            'gaussian_sigma': 1.0,
            'min_object_size': 3,
        } if args.apply_watershed else None

        labels = segment_stack(
            stack,
            cfg.seg,
            model=model,
            num_workers=args.workers,
            use_tqdm=args.use_tqdm,
            apply_watershed=args.apply_watershed,
            watershed_params=watershed_params,
        )
        save_labels_tiff_sequence(labels, out_dir / "labels_seq")
    print(f"[INFO] Saved labels to {out_dir}")
    if args.segment_only:
        return

    # --- Temporal linking ---
    print("[INFO] Linking in time...")
    tracks = link_labels(
        labels,
        cfg.linking,
        images=stack if args.track_intensity else None,
        assign_cells=args.assign_cells,
        use_tqdm=args.use_tqdm,
        num_workers=args.workers,
    )
    print(f"[INFO] Initial tracks: {len(tracks)}")

    # --- Measurements ---
    print("[INFO] Computing measurements...")
    if stack is None:
        rows = compute_measurements_from_tiff_dir(
            tiff_files,
            labels,
            tracks,
            pixel_size=args.pixel_size,
            frame_rate=args.frame_rate,
            chunk_size=args.chunk_size,
            exclude_outliers=False,
            use_tqdm=args.use_tqdm,
        )
    else:
        rows = compute_measurements(
            stack,
            labels,
            tracks,
            pixel_size=args.pixel_size,
            frame_rate=args.frame_rate,
            exclude_outliers=False,
        )

    # --- Save results ---
    print("[INFO] Saving results...")
    save_tracks_json(tracks, out_dir / "tracks.json")
    save_measurements_csv(rows, out_dir / "measurements.csv")

    print(f"\n[INFO] Done! Results saved to: {out_dir}")
    print("  - labels_seq/")
    print(f"  - tracks.json")
    print(f"  - measurements.csv")

if __name__ == "__main__":
    main()
