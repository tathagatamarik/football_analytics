# Team match analysis (Team Match Lab)

Whole-team analysis from one fixed camera, processed on a laptop after the match. The report is a single HTML file
that opens on any phone.

## What it does

| Step | What happens | Where |
|---|---|---|
| 1. Source | Synthetic demo match (3 min, with true positions and events), a video file on the laptop (full matches), an upload (up to 4 GB), or a saved match project | tab 1 |
| 2. Calibrate | Mark at least 4 pitch points (5 or more recommended) on one frame by dragging a small box on each; a homography maps image pixels to pitch metres | tab 2 |
| 3. Detect and track | Players and ball detected at 5 frames per second, feet mapped to the pitch, off-pitch people dropped, tracking in pitch metres. Up to 10 minutes runs in the page; any length runs in the background in 5-minute chunks that survive a restart. Several files (halves, 15-minute parts) can be added to one match | tab 3, or `tools/process_match.py` |
| 4. Teams | Shirt-colour histograms per track, k-means into two teams plus "Other" (referee); goalkeepers assigned by staying in a penalty area; coach can rename, reassign and merge tracks | tab 4 |
| 5. Coach summary | Key numbers per team and plain-language points: what was seen, what it means, a training idea, and a confidence level; a glossary; the phone report (HTML) | tab 5 |
| 6. Ball, passes and chances | Possession, passes, progressive passes, final-third and box entries, shots, xG, xT, xA, key passes, PPDA, counter-press regains, field tilt, shot maps, pass networks, where the ball was won and lost, players on the ball; the coach corrects detected events (for example confirms goals) | tab 6 |
| 7. Shape and running | Tracking coverage, team shape (width, depth, compactness, defensive line, line gap), average positions, heatmaps, distance by speed band, top speed (guide only) | tab 7 |
| 8. Events and clips | Coach tags events; clips around detected shots, key passes, high-intensity runs and team-shape moments, with player markers and a minimap | tab 8 |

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
- **Ball** (`match_analysis/ball.py`). The detector's "sports ball" class (COCO 32) is run with the players. Ball
  candidates are linked into one path: each step must be possible at 40 m/s or less, a lost path restarts only on two
  detections that agree, isolated points are dropped, and gaps up to 1.2 s are filled in a straight line. The ball is
  mapped as if on the ground, so lofted passes, crosses and high shots are placed too far from the camera while in
  the air.
- **Possession and events** (`match_analysis/possession.py`). A player controls the ball when nearest to it, within
  2 m, and the ball is slower than 9 m/s (or within 1 m). Spells of control give passes (to a team-mate: complete; to
  an opponent after the ball travelled more than 5 m: intercepted; off the pitch: out), tackles (the opponent takes it
  within 5 m and keeps it for 1 s), carries (5 m or more) and shots (from within 35 m, faster than 13 m/s, path
  projected within 10 m of the goal centre; shots whose shooter was hidden are traced back to the nearest attacker).
  Goals are marked "goal?" for the coach to confirm. Directions of play are found per period (teams swap ends at
  half-time).
- **xG, xT, xA** (`match_analysis/xmodels.py`, `match_analysis/match_stats.py`). Fitted by
  `tools/fit_expected_models.py` on StatsBomb open data (Premier League 2015/16, men's World Cups 2018 and 2022,
  Euro 2020 and 2024, FA Women's Super League 2020/21; 685 matches). xG uses only what one camera can measure:
  distance, goal-mouth angle, opponents between the ball and the posts, and the nearest opponent's distance (from
  player tracking at the moment of the shot). xT is Singh's 16 x 12 expected-threat grid. xA is the xG of the shot a
  pass set up. Only the fitted numbers are stored (config/expected_models/), not the event data.
- **Coach summary** (`match_analysis/insights.py`). Rules of thumb scaled to the analysed minutes, each with the
  numbers behind it, what it means and a training idea. Confidence drops when the ball was hard to see or few events
  were detected.
- **Clips** (`match_analysis/events.py`). Clips are written as H.264 through Windows Media Foundation, so they play in
  the browser. Positions are interpolated across detection gaps of up to 1 s.

## Accuracy

Measured on the synthetic match (22 players and a referee who pass, dribble, shoot and tackle; detector stand-in
with 8 % missed players, false detections, merged boxes and box jitter; the ball is missed in 30 % of frames when
rolling and 55 % when at a player's feet, plus false ball detections):

| Measure | Result |
|---|---|
| Calibration error at marked points (5 points marked by hand in the browser) | 0.03 m |
| Median player position error | 0.16-0.32 m |
| Identity purity (share of each track's samples belonging to one player) | 99.9 % |
| Team assignment, goalkeepers included | 100 % |
| Distance error per player (median) | about 1 % |
| Ball position known (seen or filled in) | 92-97 % of moments; median error 0.4 m seen, 0.5 m filled |
| Passes found / detections that were real / right passer (four 5-minute matches) | 72-87 % / 87-96 % / 82-96 % |
| Shots found (11 true shots) | 10 of 11, outcome right for all found |
| Possession share | within 5 percentage points |
| Tackles | unreliable (most real tackles missed, most detected ones false); not used in the coach summary scoring |
| Top speed | underestimated by smoothing; shown as a guide only |

xG model, cross-validated by match on 13,622 open-play shots: AUC 0.79 (StatsBomb's own xG on the same shots:
0.81), log loss 0.254 (0.243), Brier 0.072 (0.068); predicted and observed goal rates agree within 0.02 in every
xG band.

These are upper bounds. The synthetic scene has no lens distortion, motion blur, lighting changes, crowds, lofted
balls or long occlusions. On real footage, expect:

- player positions within 0.5-2 m, worse far from the camera;
- distances within about 5-15 % of GPS;
- more broken tracks after occlusions, which the coach merges in tab 4;
- the ball found much less often with the generic detector, especially far from the camera; passes and shots
  missed when the ball is not seen, and long balls and crosses misplaced. Check the "ball seen" figure in tab 5 and
  correct events in tab 6.

No real match footage has been tested yet.

## Camera

- Fixed and high, on the halfway line: a 4-6 m mast, a stand or a building. The view must not pan or zoom, because the
  calibration is for one view.
- The whole pitch in view if possible; at least both penalty areas.
- 1080p or higher at 25-30 fps. Turn on lens correction on action cameras; uncorrected wide lenses bend lines and add
  error at the frame edges.
- See `Camera_Recording_Streaming_Guide.xlsx` for camera options and positions.

## Processing a full match

In the app: tab 3, "In the background". Choose "A new match" or an existing match to add this file as another part
(for example "2nd half" or "15-30 min"); each part is placed after the previous one on the match clock unless a
starting match minute is given. Progress shows in the page; the run continues if the browser is closed, and a
stopped run continues where it stopped.

From a terminal:

```bash
python tools/process_match.py --video D:/matches/match.mp4 --calibration calibration.json --name "U17 v City" --part "1st half"
python tools/process_match.py --video D:/matches/match2.mp4 --calibration calibration2.json --name "U17 v City" --part "2nd half"
```

Download `calibration.json` from tab 2 after marking the points on a frame of the same video (mark again if the
camera moved between files). Rough CPU times for 90 minutes at 5 frames per second are 2-4 hours with yolo11n at
1280 px; an NVIDIA GPU takes about 15-30 minutes. The result is a match project under `matches/`, which is
git-ignored. Open it in tab 1.

## Refitting xG and xT

```bash
python tools/fit_expected_models.py --data <folder with one parquet file per match>
```

The folder layout is the one written by the StatsBomb download script used for the fitted files (one compact
parquet per match with passes, carries and shots). StatsBomb open data is free for non-commercial use with
attribution; a commercial product needs a StatsBomb licence or its own event data.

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

## Not yet done (next steps)

- **Ball in the air:** a second camera or ball-height estimation from the ball's apparent size, to place crosses,
  long balls and headers.
- **A football-specific ball and player detector**, trained on club footage, to find the ball far from the camera.
- **Moving or broadcast cameras:** would need per-frame calibration from the pitch lines.
- **Jersey-number recognition:** players are named by hand in tab 4.
- **Set pieces** (corners, free kicks, throw-ins) recognised automatically; they are tagged by the coach for now.
