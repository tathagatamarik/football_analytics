# Methodology

Every metric shown in the UI is defined here. Thresholds live in `config/thresholds.yaml` and `config/scoring.yaml`; nothing is hardcoded in pages. All data in this prototype is simulated unless labelled `video_derived`.

Provenance values: `simulated` (generator output), `video_derived` (computer-vision output), `algorithmic_estimate` (engine-computed feature or score), `sensor_measured` (reserved for future devices).

## 1. Simulation summary

- **Match model.** 1 Hz time-stepped team-shape model. Each team has a formation (HOM 4-3-3, AWY 4-2-3-1) expressed in a team-normalised frame. The block shifts with ball position and possession (higher and wider in possession, deeper and narrower out of possession) and slides toward the ball laterally. Each player steers toward their role anchor plus a slow personal wander; the 1-2 nearest defenders press the carrier.
- **Speed model.** Speed magnitude comes from a semi-Markov chain over modes walk / jog / run / HSR / sprint, with stationary distribution set by position profile; turnovers trigger transition bursts. Fatigue factor `F(t) = 1 - a*(t/T) - b*max(0, (t - (T - w))/w)` with `w` = last 15 minutes scaled to duration reduces high-intensity probabilities and maximum speed; aerobic capacity scales `a`.
- **GPS.** True positions + GNSS noise (white sigma 0.4 m plus an OU drift component), then Savitzky-Golay smoothing of positions (window 5 s, order 3) per period; speed is the central-difference gradient of the smoothed positions, clamped to 10.8 m/s; acceleration is the first difference of speed, clamped to +/-7.9 m/s^2 (both inside the validation limits of 11 m/s and 8 m/s^2).
- **IMU.** Trunk-mounted (upper back) unit at 100 Hz: gravity on the vertical axis, step-frequency vertical oscillation with amplitude rising with speed, mediolateral sway at half step frequency, forward acceleration from kinematics, yaw rate from heading change, sensor noise. Left/right step amplitude ratio encodes the asymmetry trait. Summarised per second.
- **Biomechanics.** Event features are generated from player traits, fatigue state and scenario modifiers, then IMU windows are synthesised to embed them.
- **Thermal.** Regional baseline skin temperature + exercise response proportional to session load + small L/R noise; scenario modifiers add localised asymmetry.
- **History.** 42 days per player with a weekly microcycle (MD+1 recovery, MD+2 off, MD-4 strength/deceleration emphasis, MD-3 volume, MD-2 speed, MD-1 activation, MD match), week-to-week intensity variation, and volumes scaled to the demo duration.

## 2. Performance (Module 2)

| Metric | Definition | Inputs | Threshold source |
|---|---|---|---|
| Total distance (m) | Sum of `dist_m` (Euclidean step between consecutive device positions) | gps | - |
| Distance per minute (m/min) | Total distance / minutes on pitch | gps | - |
| Max speed (m/s, km/h) | Maximum of smoothed speed | gps | - |
| Average speed (m/s) | Mean of smoothed speed | gps | - |
| Distance per band (m) | Sum of `dist_m` for samples whose speed falls in band | gps | `thresholds.yaml: presets` |
| HSR / sprint distance (m) | Distance in HSR band / sprint band | gps | presets |
| HSR / sprint efforts (count) | Runs of consecutive samples above the band floor lasting at least `min_dwell_s` (gaps shorter than `merge_gap_s` merged) | gps | `efforts` |
| Accel / decel events (count) | Runs where `accel_ms2 >= +threshold` (accel) or `<= -threshold` (decel) lasting at least `min_duration_s`; default 3 m/s^2, common variants 2 and 3 m/s^2 | gps | `accel_events` |
| Player-load proxy (AU) | `sum(sqrt(dax^2 + day^2 + daz^2)) / 100` over consecutive 100 Hz accelerometer samples (g). Accelerometer-based, vendor-agnostic **proxy** | imu_summary.player_load_inc | - |
| Interval trends | All of the above per 5 or 15 minute bin | gps | - |

Speed-band presets: `absolute_default` (km/h): walk < 7.2, jog 7.2-14.4, run 14.4-19.8, HSR 19.8-25.2, sprint >= 25.2. These are commonly used absolute bands in the football literature; providers differ. `relative_individual`: percentages of each player's profile maximum speed (HSR >= 70 %, sprint >= 85 %). Both are editable in the UI.

## 3. Biomechanics scorecard (Module 3)

Single trunk IMU supports trunk metrics, step/impact proxies and symmetry proxies only.

| Dimension | Features (session aggregate) | Reference band `[good, poor]` |
|---|---|---|
| Trunk stability | mean trunk pitch excursion during accel/decel (deg); RMS of trunk pitch angular velocity (deg/s) | [12, 28]; [60, 140] |
| Deceleration consistency | CV of peak deceleration; CV of trunk pitch during decelerations | [0.10, 0.40]; [0.12, 0.45] |
| Movement symmetry | mean L/R step-impact asymmetry (%) | [3, 14] |
| COD quality | mean exit/entry speed retention; mean trunk yaw rate during COD (deg/s) | [0.85, 0.50]; [90, 200] |
| Landing consistency | CV of landing impact (g); CV of ground-contact proxy | [0.08, 0.35]; [0.08, 0.35] |

Mapping: each feature is transformed piecewise linearly to 0-100 (100 at `good`, 0 at `poor`, clipped); the dimension score is the mean of its feature scores. Consistency dimensions use the coefficient of variation (SD / mean). Each score carries the label: "Simulated indicator, not a clinically validated measurement."

Fatigue-related change: the first-15-minute and last-15-minute event-feature distributions within a session are compared (for sessions shorter than 45 minutes the window is a third of the session, so the two windows never overlap) (means, difference, Mann-Whitney U p-value as a descriptive statistic), and session aggregates are compared against the player's 28-day baseline from `biomech_daily`.

**Multi-segment features** (`ms_knee_flexion_landing_deg`, `ms_shank_peak_angvel_dps`) require additional shank/thigh IMUs and are shown only as "simulated multi-segment features". No joint angles, ground reaction forces, muscle forces or tissue loading are derived from the trunk IMU.

## 4. Fatigue and injury-related monitoring (Module 4)

- **Acute / chronic load:** 7-day and 28-day rolling sums of player-load proxy (and distance), plus EWMA with spans 7 and 28. The acute:chronic ratio is shown only as a workload-change descriptor; its predictive value is debated in the literature.
- **Individual baseline deviation:** load variables compare the current 7-day sum against the distribution of 7-day rolling sums over the prior 28 days (days -34..-7); session-level variables (biomechanics, thermal) compare the current 7-day mean of sessions against the distribution of individual session values over the same prior 28 days. `z = (current - mean) / max(sd, sd_floor_cv * |mean|)`.
- Monitored variables: HSR distance, sprint distance, deceleration count, asymmetry proxy, deceleration/landing variability CV, thermal L/R difference. Each has a direction (`up` or `both`) in `scoring.yaml`; only deviations in the monitored direction trigger.
- **Classification:**
  - *Normal monitoring*: no variable with directional z >= 1.5 and no qualifying trend.
  - *Attention required*: one variable with z >= 1.5, or a monotonic trend over 5+ consecutive sessions whose total change is >= 1 baseline SD.
  - *Sports-science review recommended*: any variable with z >= 2.0, or 2+ variables with z >= 1.5.
- Every flag carries `{variable, current_value, baseline_mean, baseline_sd, z, rule_triggered, plain_language_text}`.
- The system outputs monitoring flags only. It produces no probability, percentage or forecast of injury, and contains no ML injury model.

## 5. Thermal (Module 5)

Per region (quadriceps, hamstring, calf, knee, adductor; left/right): pre, post, delta (post - pre) and L/R difference (this side minus contralateral side, post-session). An absolute L/R difference >= 0.5 degC (configurable) is an "observation for review". Trends use per-session maxima across regions. Caption: "Simulated surface-temperature research indicator. Skin temperature cannot establish injury, inflammation or tissue temperature."

## 6. Positioning and heatmaps (Module 6)

Positions are normalised so each team attacks +x in both halves. 2-D binned heatmaps (21 x 14 bins by default) per player, team and period. Average positions, movement trails over a time window, zone occupancy (defensive / middle / attacking thirds x left / centre / right channels), and per-minute team centroid, width (y range of outfield players), depth (x range of outfield players) and compactness (mean distance of outfield players to the centroid).

## 7. Tactical (Module 7)

- Passing network from completed passes; edges shown when count >= 3 (configurable). The Tactical page scales this default with match duration (3 x duration / 90, minimum 1) so the 20-minute demo match still shows a network. Node position = mean of the player's location when passing and receiving; node size = involvement (passes made + received). Edge width = count; colour = success rate of attempts on that pair.
- Centrality (networkx): weighted degree, betweenness (distance = 1 / pass count), eigenvector (weights = pass count).
- Progressive pass: moves the ball at least 10 m closer to the centre of the opponent goal **and** at least 25 % closer than its start distance.
- Pass completion = completed / attempted.
- Rule-based insights: most influential (highest betweenness), strongest connection (max pair count), low involvement (below 20th percentile of involvement among outfield starters), connectivity (graph density), attacking progression (progressive passes per possession).

## 8. Recommendations (Modules 3 and 10)

Rule protocol `evaluate(context) -> list[Recommendation]` with a registry. Each recommendation carries category, severity, observation, triggering metrics with values, why it matters, suggested intervention, monitoring plan, provenance and disclaimer. Interventions stay in performance development (technique, conditioning, load-management discussion). Anything touching health is routed to qualified medical / sports-science staff. Rules:

| Rule | Trigger | Category |
|---|---|---|
| R1 HSR workload increase | HSR 7-day z >= 1.5 | workload |
| R2 Consistency reduction | consistency CV z >= 1.5 and a deceleration or landing consistency score <= 55 | biomechanics |
| R3 Asymmetry increase | asymmetry z >= 1.5 (thermal L/R observation attached when present) | biomechanics + thermal_observation |
| R4 Declining sprint output | sprint 7-day z <= -1.5 and a negative slope of weekly peak speed over the last 4 weeks | performance |
| R5 Low tactical involvement | involvement below the team 20th percentile and below 50 % of the median of the same line (defence / midfield / attack), and betweenness below the team median | tactical |
| R6 Post-intervention improvement | trunk-stability and COD scores both up >= 8 points (days -13..0 vs days -34..-15) | biomechanics |

## 9. Sensor fusion

`FusionInput` holds GNSS and video-like positions on their own clocks. Alignment: resample both to 1 Hz, estimate lag by maximising the cross-correlation of speed. Fusion: constant-velocity Kalman filter with per-source measurement noise (GNSS 0.4 m, video 1.0 m), skipping missing video samples. Reported: RMSE against simulated ground truth for GNSS-only, video-only and fused tracks. Video positions and GNSS positions are not equivalent measurements.

## 10. Computer vision

COCO `person` (0) and `sports ball` (32) detection with YOLO nano weights, ByteTrack via `model.track(tracker="bytetrack.yaml", persist=True)`, IoU fallback tracker. Team identification: per-track HSV histograms (12 x 4 x 4 bins) of the upper-torso crop (15-50 % of box height, central 60 % of width), k-means with k = 3: the two largest clusters are the teams and the smallest is the outlier cluster (referees / goalkeepers); the user can relabel clusters or tracks. Per-track distance and speed use the bottom-centre of the box mapped through the homography, a 3-sample centred moving average (raw endpoints kept), and discard steps implying more than 11 m/s. Pitch mapping with `cv2.findHomography` from >= 4 user correspondences; without calibration outputs stay in pixel space and are labelled as such. Distances and speeds are reported only when calibrated.

## 11. Data sources and provenance in the UI

Every metric block in the UI carries a provenance caption (`Simulated`, `Algorithmic estimate`, `Video-derived`). The bundled sample in `data/sample/` (default seed, demo duration) is trimmed to stay under 10 MB: full-resolution GPS / IMU / event tables are kept for the selected match only, and one 100 Hz IMU window per event type per player. Selecting "Bundled sample CSVs" on the Data & Simulation Control page loads it through `CSVSource`, the same path a real-sensor export would use.
