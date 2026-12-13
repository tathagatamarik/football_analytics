# Team match analysis (Team Match Lab), phase 1

Whole-team analysis from one fixed camera, processed on a laptop after the match. The report is a single HTML file
that opens on any phone.

## What it does

| Step | What happens | Where |
|---|---|---|
| 1. Source | Synthetic demo match, a video file on the laptop (full matches), an upload (up to 200 MB), or a saved match project | Team Match Lab, tab 1 |
| 2. Calibrate | Mark at least 4 pitch points (5 or more recommended) on one frame by dragging a small box on each; a homography maps image pixels to pitch metres | tab 2 |
| 3. Detect and track | Person detector at 5 frames per second, feet mapped to the pitch, off-pitch people dropped, tracking in pitch metres | tab 3, or `tools/process_match.py` for long videos |
| 4. Teams | Shirt-colour histograms per track, k-means into two teams plus "Other" (referee); goalkeepers assigned by staying in a penalty area; coach can rename, reassign and merge tracks | tab 4 |
| 5. Report | Tracking coverage, team shape (width, depth, compactness, defensive line, line gap), average positions, heatmaps, distance by speed band, top speed (guide only), downloads | tab 5 |
| 6. Events and clips | Coach tags events at a time; tracking suggests high-intensity runs and team-shape moments; annotated clips with a minimap | tab 6 |

## How it works

- **Calibration** (`match_analysis/calibration.py`). Landmarks are named pitch points (corners, halfway line ends, centre
  spot, penalty and goal areas, penalty spots), scaled to the pitch size entered, so smaller academy pitches work. With
  exactly 4 points any labelling fits exactly. Two physical checks therefore reject swapped names: the pitch must not
  appear mirrored, and it must lie wholly in front of the camera. With 5 or more points the error at each point is shown.
- **Tracking** (`match_analysis/tracker.py`). The method is ByteTrack-style: confident detections first, then weak
  detections extend existing tracks. Matching is Hungarian, in pitch metres, with a constant-velocity prediction. The
  gate grows with time unseen, capped by a 10 m/s player speed, and a shirt-colour cost keeps tracks from swapping
  teams when players cross. A track is confirmed after 3 hits and kept for 2.5 s without a detection.
- **Teams** (`match_analysis/teams.py`). Shirt pixels are the 20-50 % band of the box height, with grass pixels masked
  out. Histograms are averaged over the whole track, then clustered with k-means weighted by track length.
- **Metrics** (`match_analysis/metrics.py`). Tracks are split at gaps over 1.5 s and smoothed with a Savitzky-Golay
  filter (1 s window). Speeds use central differences. Steps above 10.5 m/s are discarded. Speed bands are the same
  absolute bands as the GPS pages. Team shape is computed per second on outfield players and skipped when fewer than 6
  are tracked.
- **Clips** (`match_analysis/events.py`). Clips are written as H.264 through Windows Media Foundation, so they play in
  the browser. Positions are interpolated across detection gaps of up to 1 s.

## Accuracy

Measured on the synthetic match (60 s, 22 players and a referee, detector stand-in with 8 % misses, false
detections, merged boxes and box jitter):

| Measure | Result |
|---|---|
| Calibration error at marked points (5 points marked by hand in the browser) | 0.03 m |
| Median position error | 0.16-0.32 m |
| Identity purity (share of each track's samples belonging to one player) | 99.9 % |
| Tracks per player (1.00 = no broken tracks) | 1.04 |
| Team assignment, goalkeepers included | 100 % |
| Distance error per player (median) | about 1 % |
| Top speed | underestimated by smoothing; shown as a guide only |

These are upper bounds. The synthetic scene has no lens distortion, motion blur, lighting changes, crowds or long
occlusions, and the detector stand-in is better than a real one on small far-side players. On real footage, expect:

- positions within 0.5-2 m, worse far from the camera;
- distances within about 5-15 % of GPS;
- more broken tracks after occlusions, which the coach merges in tab 4.

No real match footage has been tested yet.

## Camera

- Fixed and high, on the halfway line: a 4-6 m mast, a stand or a building. The view must not pan or zoom, because the
  calibration is for one view.
- The whole pitch in view if possible; at least both penalty areas.
- 1080p or higher at 25-30 fps. Turn on lens correction on action cameras; uncorrected wide lenses bend lines and add
  error at the frame edges.
- See `Camera_Recording_Streaming_Guide.xlsx` for camera options and positions.

## Processing a full match

```bash
python tools/process_match.py --video D:/matches/match.mp4 --calibration calibration.json --name "U17 v City" --fps 5 --imgsz 1280
```

Download `calibration.json` from tab 2 after marking the points on a frame of the same video. Rough CPU times for 90
minutes at 5 frames per second are 2-4 hours with yolo11n at 1280 px; an NVIDIA GPU takes about 15-30 minutes. Use
`--start` / `--end` (minutes) to process one half at a time. The result is a match project under `matches/`, which is
git-ignored. Open it in tab 1.

## Licence of the detector

`ultralytics` and its YOLO weights are AGPL-3.0. Internal club use is fine. A product sold to others, or a hosted
service, needs an Ultralytics enterprise licence or an Apache-2.0 detector, for example RT-DETR from Hugging Face
`transformers`, YOLOX, or the MediaPipe EfficientDet model already used in the Android app. The pipeline accepts any
object with a `predict(frame, ...)` method that returns boxes, so the detector can be swapped without touching tracking
or metrics.

## Consent and data

Filming and analysing players needs their agreement, and a parent's or guardian's for under-18s. Detections, names and
clips describe real people. Keep them on club devices, share reports only with staff and players, and delete them when
no longer needed. Match projects (`matches/`) and videos are never committed to git.

## Not in phase 1 (next phases)

- **Ball detection and tracking:** needed for possession, passes, shots and automatic event detection. Events are
  tagged by the coach for now.
- **Moving or broadcast cameras:** would need per-frame calibration from the pitch lines.
- **Jersey-number recognition:** players are named by hand in tab 4.
- **Multi-camera fusion.**
- **Report view inside the Android app:** the HTML report already opens in the phone browser.
