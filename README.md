# FAseg

Focal adhesion instance segmentation with StarDist, temporal linking, and
per-instance feature extraction. No example data or trained weights are bundled.

## Training

Install the dependencies in a virtual environment with
`pip install -r requirements.txt`. Supply paired
2D TIFF files with matching filenames. Masks are binary; disconnected components
are treated as separate instances. Hold out a whole image for validation by
providing its filename stem (without the extension).

```sh
python train_stardist.py --images_dir images --masks_dir masks \
  --val_stem VALIDATION_STEM --model_name MODEL_NAME
```

## Segmentation and measurements

Input is a directory of 2D TIFF frames sorted by filename, or a NumPy stack in
`(time, y, x)` order. Use frame rate and pixel size appropriate to the input.

```sh
python main.py --input_dir FRAMES --output_dir OUTPUT --use_stardist \
  --model_name MODEL_NAME --frame_rate FRAME_RATE --pixel_size PIXEL_SIZE
```

Use `--segment_only` to export labeled TIFFs without tracking. Otherwise the
command also exports `tracks.json` and, when tracks are found,
`measurements.csv` with per-frame
centroids, area, integrated and mean raw intensity, shape, and speed.
Use `--help` to list optional parameters.

## Intensity trajectories (MATLAB)

For a single extracted track, pass its intensity column and sampling rate
to `matlab/intensity_fft.m` for a one-sided amplitude spectrum. Use only a
contiguous and uniformly sampled trace. Alternatively, pass the frame numbers,
intensities, sampling rate, target frequency and window length to
`matlab/intensity_demodulate.m` for a Hann-weighted Fourier amplitude over
time. Windows crossing missing samples are not filled. Both functions return
tables and do not plot or apply dataset-specific processing.
