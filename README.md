# Real-Time AR Word Search Solver

Computer Vision course project, Damascus University, Faculty of Informatics Engineering.

The program watches a printed word search through a camera, finds the grid, reads its letters,
searches for a list of words in eight directions, and draws a coloured line over every found
word on the live video. The lines stay on the paper as it moves.
It uses classical computer vision only (OpenCV and NumPy): no machine learning, no trained
classifiers, and no OCR engine.

| Task | Status |
|---|---|
| T1 Video pipeline and preprocessing | Done |
| T2 Grid detection and perspective transform | Done |
| T3 Letter recognition and word search | Done |
| T4 Tracking and robustness | Done, not yet tested on a live camera |
| T5 AR projection and final integration | Done, not yet tested on a live camera |

## Install and run

Python 3.13 was used. From the project folder:

```
python -m pip install -r requirements.txt
python -m ar_wordsearch --source 0 --words words.txt
```

`--source` accepts a camera number, a video file, an image, or a folder of images.
Each image counts as one frame, and reading starts only after the paper stays still for several
frames, so use a camera or a video to see letters and words.
The word list has one word per line; lines that start with `#` are ignored.

| Option | Meaning |
|---|---|
| `--denoise gaussian\|median\|bilateral\|none` | Noise filter (default `gaussian`) |
| `--threshold otsu\|adaptive\|adaptive_mean` | Method for the black and white debug image. Grid detection and letter reading use their own local thresholds |
| `--mirror` | For webcams that deliver a mirrored image: turns every frame back |
| `--debug` | Also show the grid, the timings and the intermediate images |
| `--no-display`, `--max-frames N` | Run without windows, or stop after N frames |

| Key | Action |
|---|---|
| `P` | Pause |
| `S` | Save a snapshot |
| `R` | Read the paper again from scratch and open the letters window |
| `C` | Reset: forget the paper and the statistics and start again |
| `X` | Save the letters window as PNG and JSON |
| `D` | Debug mode: show or hide the grid, the timings and the intermediate images |
| `Q` | Quit |

Hold the paper still for a moment so that it can be read. The bar at the top of the video shows
the current state, the median FPS and every word: a found word has the colour of its line, `?`
marks a word found with doubt, and a word that is not in the grid is grey and struck through.
Debug mode adds the time per stage and the share of frames with a full detection.

## How it works

1. **T1, preprocessing** (`video/`, `preprocessing/`, `validation/`). One `VideoSource` class
   reads cameras, videos and image folders. Each frame gets a Gaussian filter, background
   normalization, contrast stretching, CLAHE and sharpening. A smaller copy is used to look
   for the grid and the full frame to read letters. `QualityGate` marks blurred frames.
2. **T2, grid** (`grid/`). Convex quadrilaterals are candidates, and the one with regular rows
   and columns of letters wins, not the largest one. The size (8x8 to 16x16) comes from the
   projection profile. Corners are refined to sub-pixel accuracy. If the paper is bent or a
   finger touches the frame, the grid is rebuilt from the letters themselves. Frames without
   a grid are rejected.
3. **T3, letters and words** (`recognition/`, `search/`). Each letter is separated with
   connected components, scaled to 32x32 and compared with templates (NCC) in five OpenCV
   fonts and the Arial, Verdana and Tahoma system fonts. The three best candidates are kept.
   The orientation is the one in which most words are found. If an exact search fails, one or
   two low-confidence letters may be replaced by their other candidates, and the word is
   marked as doubtful.
4. **T4, tracking** (`tracking/`). Five states: `SEARCH`, `LOCK`, `READ`, `TRACK`, `LOST`.
   Lucas-Kanade optical flow with a RANSAC homography moves the grid, so detection does not
   run on every frame. Letters are decided by a vote over several reads, blurred frames are
   never read, and a different paper is noticed and read from scratch.
5. **T5, drawing** (`visualization/ar_overlay.py`, `visualization/status_bar.py`,
   `tracking/pose_smoother.py`, `tracking/occlusion.py`). The lines are drawn once on a canvas in
   the coordinates of the flat grid, and the inverse homography carries it into every frame. The
   canvas is redrawn only when the words or the covered cells change. For bent paper the bend is
   put into the canvas itself. The pose is smoothed with a gain that grows with the movement:
   shaking is removed, and the lag stays below 0.64 px per corner. Every cell is compared (NCC)
   with a remembered view of the paper, and cells covered by a hand get no line.

## Results

Every number comes from the scripts below; the full tables are in `results/`.
"Real" means the ten 640x480 snapshots in `snapshots/`, all of the same printed page.

**T1** (`results/preprocessing_evaluation`)

| Filter | Time at 720p | PSNR, noise 10 | Letters, no noise | Letters, noise 10 | Letters, noise 20 |
|---|---|---|---|---|---|
| None | - | 28.4 dB | 98.1% | 77.7% | 3.3% |
| **Gaussian** (used) | 0.5 to 0.9 ms | 33.4 dB | **99.5%** | **95.7%** | 21.5% |
| Median | 0.5 to 1.0 ms | 33.3 dB | 96.7% | 90.3% | 9.9% |
| Bilateral | 12 ms | **34.4 dB** | 98.2% | **95.7%** | **41.5%** |

- Bilateral is better under strong noise, but it takes more than ten times as long. Gaussian is best
  on the snapshots as they are.
- Threshold of the whole image under a strong side shadow: adaptive Gaussian reads 96.2% of the
  letters and Otsu 62.9%. Otsu is weak even without the shadow (65.3%), because one threshold
  has to fit both the paper and the dark background.
- Motion blur of 3 px leaves 97.9% of the letters, 5 px 84.9%, and 9 px 17.7%.

**T2** (`results/grid_detection_evaluation`)

- Correct number of rows and columns in 54 of 54 rendered scenes (8x8 to 16x16, any rotation,
  tilt, noise, uneven light), with a median corner error of 0.29 px and a largest one of 1.59 px.
- Correct on all ten real snapshots. On the most bent paper, the bend correction raises the
  letters read correctly from 84% to 97%.
- 0 of 24 pages without a grid were accepted (blank, table top, noise, text, empty tables).

**T3** (`results/letter_recognition_evaluation`)

- Real snapshots: 99.5% of the letters, 78 of 80 words, and 0 false alarms in 290 searches for
  words that are not in the grid.
- Single letters in six fonts without templates: 96.6% at 48 px per cell, 95.8% at 20 px and
  90.5% at 12 px.
- Most confused pairs in those fonts: W/N, M/N, D/O, M/H, Y/I. `error_analysis.csv` and
  `errors.png` show 18 errors.
- Second feature (holes, aspect ratio and similar): it lowers the snapshots from 99.5% to 97.7%,
  so it is off by default.

**T4** (`results/tracking_evaluation`, rendered 1280x720 scenes, worst of three papers)

| Requirement | Measured |
|---|---|
| Full detection on at most 20% of the frames, still scene | 4% of 100 frames |
| Smallest cell read correctly | 20 px |
| Largest tilt read correctly | 45 degrees top-bottom, 50 degrees left-right |
| Hand over 25% of the cells, moving paper | Tracked in every frame, 100% of the letters (also at 35%) |
| Side light and hard shadow, moving paper | Tracked in every frame, 100% of the letters |
| Largest corner error with a hand or shadow | 0.5 px |
| At least 15 FPS (median) at 1280x720 | 58 ms per frame, about 17 FPS, with the laptop on battery |

"Correctly" means at least 95% of the letters on every paper. The time covers T1 to T4 without
camera input and display. An earlier run of the same scene took 26 ms per frame (about 38 FPS);
the tracking code was the same, so the difference is probably the power state of the laptop.
Plug it in for the demo. The slowest 5% of frames, which detect or read, take 160 to 230 ms on battery.
Beyond the tilt limit the grid may be drawn in the wrong place.

**T5** (`results/projection_evaluation`, rendered 1280x720 scenes, three papers)

| Requirement | Measured |
|---|---|
| Reprojection error at the grid corners | Median 0.2 to 0.3 px, largest 0.95 px (fast motion, blur, shadow and a hand included) |
| Shaking of a still paper | 0.003 px per frame, against 0.020 px without smoothing |
| No line over the hand | 98% of the cells that are at least half covered |
| Free cells hidden by mistake | 0.00% |
| At least 15 FPS (median) at 1280x720 | 42 ms per frame (24 FPS), and 66 ms (15 FPS) in an earlier run while the laptop was slower |

Smoothing raises the largest error from 0.7 to 0.95 px, because the lines follow a moving paper
with a very small delay. The time covers T1 to T5 without camera input and display; drawing takes
5 to 8 ms of it. At its slowest the laptop is right at the limit, so plug it in for the demo.

## Known limits

- T4 and T5 were measured on rendered video and on the snapshots with added motion, not on a live camera.
- All real snapshots show the same page. A new puzzle, printer or font still has to be tested.
- Lines stop at whole cells, not at the exact outline of the hand. The hands in the measurements
  are drawn ones.
- Serif and monospaced fonts are read less well than Arial-like ones.
- Strong blur is refused instead of read. A few badly blurred images can still pass this check.
- Letters under a hand cannot be read until the hand moves away for the first time.
- The rejection limits were chosen on the same images they were measured on.

## Repeat the measurements

```
python -m experiments.evaluate_preprocessing
python -m experiments.evaluate_grid_detection
python -m experiments.letter_recognition_evaluation
python -m experiments.evaluate_tracking
python -m experiments.evaluate_projection
```

The first three take up to about a minute and a half each, `evaluate_tracking` about five minutes
and `evaluate_projection` about two.
They overwrite their own folder in `results/`. Times depend on the computer.

Other tools:

```
python -m scripts.validate_live_testing
python -m scripts.preview_prep snapshots/snapshot_20261222_195214_973408.jpg
python -m scripts.make_synthetic
```

Run the tests with `python -m pytest`.

## Folders

| Path | Content |
|---|---|
| `ar_wordsearch/` | The application |
| `ar_wordsearch/evaluation/` | True letters and measures used by the experiments |
| `experiments/` | One measuring script per task |
| `scripts/` | Test image generator, preprocessing preview, snapshot log check |
| `tests/` | Unit and end-to-end tests |
| `data/samples/` | The printed page and its true letters |
| `data/synthetic/` | 12 test images made from that page, with the true frame corners |
| `snapshots/` | Real camera images; `results/live_testing_log.csv` describes the ten used here |
| `results/` | Measurements. `results/old/` holds outdated ones, kept for comparison only |

How AI assistants were used is documented in [AI_LOG.md](AI_LOG.md).
