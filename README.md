# dashcam-pothole3d

Measure pothole **depth and area in real units from ordinary front-facing dashcam video**, with no LiDAR or stereo rig, and attach an honest confidence label to every measurement.

Road inspection systems usually stop at a 2D box around each pothole. Severity ratings (for example ASTM D6433) and repair planning need depth and size. This project recovers both from a few frames of the same video and validates them against LiDAR.

![Camera-only estimates vs LiDAR](docs/results.png)

## Results

Checked against LiDAR on the [CARD](https://huggingface.co/papers/2605.05014) driving dataset (Germany): 41 unique potholes on 7 roads. Settings were chosen on 2 roads, then frozen and run on 5 roads the method had never seen.

| | Original 2 roads | 5 held-out roads | All 7 roads |
|---|---|---|---|
| Potholes measured | 19 / 20 | 21 / 21 | 40 / 41 |
| Depth, median error | 0.56 cm | 0.32 cm | 0.42 cm |
| Depths off by more than 2 cm | 3 | 0 | 3 |
| Area, median error | 20% | 18% | 19% |
| Area within ±30% | 53% | 71% | 62% |

Every depth carries a confidence label:

| Label | Potholes | Median error | Worst |
|---|---|---|---|
| measured (plane sweep, confirmed by VGGT within 2 cm) | 24 | 0.24 cm | 1.3 cm |
| estimated (VGGT, or a sweep VGGT disagrees with) | 15 | 0.84 cm | 3.4 cm |
| low (weak sweep, VGGT failed) | 1 | 3.5 cm | 3.5 cm |

**Being honest about the numbers.** Three changes were made after seeing the held-out roads: keeping the sweep's value when VGGT disagrees, a 640 px VGGT crop, and a 15 x 5 px matching window. With settings exactly as frozen, the held-out roads gave 0.64 cm depth and 19% area. 41 potholes from one camera in one country is a small sample, so treat all numbers as directional. Per-pothole results are in [`results_summary/potholes_7_roads.csv`](results_summary/potholes_7_roads.csv).

## How it works

```mermaid
flowchart LR
    F[Dashcam frames<br/>reference 5-9 m ahead<br/>+ neighbours by distance] --> M[Camera motion<br/>SIFT + essential matrix<br/>scale from road plane]
    M --> S[Plane sweep<br/>test heights -3 to +10 cm<br/>ZNCC, 15x5 px window]
    S --> C{Matched >= 50%<br/>of pixels?}
    C -- yes --> D[Depth below road plane<br/>RANSAC plane around the mask<br/>95th percentile below it]
    C -- no --> V[VGGT fallback<br/>12 road crops, known K]
    V --> D
    F --> K[Pothole mask<br/>SAM 2 from box,<br/>or any detector's mask]
    K --> A[Area on road plane<br/>mask projected x 0.69]
    D --> O[Per pothole: depth, area,<br/>confidence label]
    A --> O
```

1. **Frames.** Each pothole is measured from up to 4 reference frames 5 to 9 m ahead, each with neighbours chosen by distance driven (not frame count).
2. **Camera motion.** SIFT matches on the road, essential matrix, then metric scale from the known camera height (calibrated once per vehicle).
3. **Plane sweep.** For every road pixel, test heights from -3 to +10 cm and keep the one where all views agree (zero-mean normalised cross-correlation). The window is 15 px wide and 5 px tall: at a shallow viewing angle that is roughly square on the road.
4. **VGGT fallback.** Where the road is too smooth for the sweep, [VGGT](https://github.com/facebookresearch/vggt) reconstructs a crop of the road from 12 frames, with the true camera intrinsics.
5. **Cross-check and labels.** A confident sweep is labelled `measured` if VGGT agrees within 2 cm, otherwise `estimated` (keeping the sweep's value).
6. **Depth.** Fit a road plane on the road around the pothole and take the 95th percentile of points below it.
7. **Area.** A pothole mask ([SAM 2](https://github.com/facebookresearch/sam2) from the box, or a detector's own segmentation) projected onto the road plane, times 0.69, a factor calibrated against LiDAR (SAM 2 draws the rim wider than LiDAR's 2 cm depth cut).

## What made the difference

- **Size the matching window in metres, not pixels.** At 7 m a pixel covers about 4.5 mm across the road but 1.7 cm along it, so a 15 x 15 window spans 7 x 26 cm of road and averages the deepest part with the edges. 15 x 5 halved the sweep's error (0.56 to 0.29 cm) and removed most of its shallow bias.
- **Test on roads you did not tune on.** Five new roads exposed a bug: OpenCV's SIFT keeps its strongest features over the whole image before applying the mask, so on forested roads tree branches used them all and camera motion failed. Cropping to the mask first fixed it.
- **Don't assume the learned model is right.** VGGT reads potholes about 1.4 cm too shallow, so when it disagrees with a confident sweep the pipeline keeps the sweep's value and lowers the label.
- **Check labels against LiDAR first.** On one road most boxes labelled "pothole" were grass strips or 1 cm patches; a quick LiDAR survey picks roads with real dips.

## Repository layout

```
pothole3d/        library
  card.py           CARD loader (images, LiDAR, poses, labels)
  sweep.py          camera motion and plane sweep
  recon.py          VGGT wrapper (crop, known intrinsics)
  geometry.py       road plane, depth and area measurement
  fusion.py         sweep vs VGGT decision and confidence labels
  sam_area.py       SAM 2 outlines and area on the road plane
  masks.py          mask files (one PNG per pothole per frame)
  tracks.py         unique potholes from LiDAR, reference frame selection
scripts/
  eval_potholes.py  full pipeline on one road, compared with LiDAR
  report_potholes.py summary tables across roads
  scan_labels.py, download_seq.py, download_more.py, calibrate_height.py, survey.py   data
  sweep_window_test.py, vggt_crop_test.py, show_vggt.py   experiments and inspection
  (other scripts are earlier probes kept for reference)
tests/            unit tests on synthetic scenes (pytest)
results_summary/  per-pothole results for the 7 roads
```

## Setup

Python 3.11. The plane sweep runs on CPU; VGGT and SAM 2 need a CUDA GPU (developed on an 8 GB RTX 5060).

```bash
pip install -r requirements.txt
# GPU parts
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install git+https://github.com/facebookresearch/vggt.git
pip install git+https://github.com/facebookresearch/sam2.git
pytest -q tests
```

CARD is a gated dataset on Hugging Face. Request access to `CARD-Data/CARD-Germany-Batch1`, then run `huggingface-cli login`.

## Reproduce

```bash
./get_data.sh      # Windows: get_data.bat   labels, LiDAR frames, video frames, camera height for 7 roads
./reproduce.sh     # Windows: reproduce.bat  full pipeline on each road, then the two result tables
```

About 2 GB of data, and roughly an hour on a laptop GPU.

## Limitations

- One dataset, one camera, one country; potholes 2.5 to 7 cm deep.
- Not tested on water-filled potholes, night, heavy rain, or above about 40 km/h.
- VGGT is the weak link: it tops out around 1 cm and reads shallow, which also downgrades some good sweeps.
- CARD's camera is global shutter. Typical dashcams are rolling shutter and heavily compressed, which still needs testing.

## Credits

- Data: CARD driving dataset ([paper](https://huggingface.co/papers/2605.05014)), Germany batch, CC BY 4.0. The images in `docs/` are derived from it.
- Models: [VGGT](https://github.com/facebookresearch/vggt) and [SAM 2](https://github.com/facebookresearch/sam2) by Meta, used under their own licenses.

## License

Copyright (c) 2026 Arunark Singh. All rights reserved.
The code is public to read. To use it in a product or project, contact me.
