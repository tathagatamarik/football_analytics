# Hardware integration

How real GNSS, IMU and thermal devices replace `SimulatedSource`. Everything downstream of the `DataSource` boundary (bundle build, validation, analytics, pages, reports) stays unchanged.

## 1. Replacing the simulator

Implement a `DeviceSource(DataSource)` in `core/sources.py` (or a new module) that returns the same tables as `SimulatedSource`, with the column specs in `core/schema.py: TABLE_SPECS` and `provenance = "sensor_measured"`:

| Method | Returns | Device input |
|---|---|---|
| `load_players()` | roster with position and profile max speed | club roster / squad management export |
| `load_sessions()` | one row per session, `has_full_res` for sessions with raw streams | device session list or calendar |
| `load_gps(session_id)` | 1 Hz (or resampled 10 Hz -> 1 Hz) positions, speed, acceleration | GNSS unit export |
| `load_imu(session_id)` | `imu_summary` (per second), `imu_windows` (100 Hz windows around events), `movement_events` | trunk IMU raw stream |
| `load_biomech(session_id)` | per-event features | computed from IMU windows by the feature extractor (section 5) |
| `load_thermal(session_id)` | region x side pre/post temperatures | thermal camera software export |
| `load_events(session_id)` | passes, shots, duels | event-data provider or video tagging |
| `load_history()` | 42-day daily load | device daily summaries |

Then select it in `core/state.py` (`_cached_bundle`) by data source name. The fastest route for a pilot is to write the device exports into the CSV layout of `DataBundle.export_csv()` and use the existing `CSVSource` unchanged.

## 2. Ingestion formats

- **GNSS / GPS units:** vendor CSV exports (typically 10 Hz latitude / longitude or local x / y, speed, HDOP, satellite count) or the vendor cloud API. Convert to pitch coordinates (section 3), keep HDOP / satellite count for quality filtering, and drop or interpolate samples with poor quality (gaps <= 3 s are interpolated by `utils/preprocessing.fill_short_gaps`, longer gaps stay missing and are flagged).
- **IMU:** raw accelerometer (g) and gyroscope (deg/s) at 100 Hz or higher, in the device frame, as CSV, binary vendor files or BLE stream logs. Store the device-to-body rotation from the calibration (section 4).
- **Thermal:** per-region temperatures from the camera software (CSV / JSON), with capture time, ambient temperature, humidity and time since exercise ended.
- **Events:** provider JSON (pass start / end, receiver, outcome) mapped to `match_events`; coordinate frames converted to the 105 x 68 m pitch with x along the length.

## 3. Time synchronisation and coordinates

- Use a common UTC clock. GNSS units carry GPS time; IMUs on the same device share its clock. Separate devices (external IMUs, thermal camera, video) need a sync event at the start (a vertical jump or three taps visible in all streams) plus drift correction at the end of the session.
- Video and wearables can be aligned automatically by cross-correlating speed, as in `analytics/fusion.py` (`estimate_lag`). The fusion demo shows why this matters: an unaligned 2 s offset roughly doubles the position error.
- Convert latitude / longitude to pitch coordinates with a per-venue calibration: survey the four corner flags (or use the stadium's published pitch coordinates), build a local tangent-plane transform, then a 2-D similarity transform so the halfway line and touchlines match the 105 x 68 model. Store which end each team attacks per period.

## 4. Sensor placement and calibration

### Trunk-only setup (what the prototype models)

- One IMU in the vest pocket between the shoulder blades (upper thoracic spine), as in most GNSS vests.
- Supports: trunk orientation and angular velocity, step-impact and ground-contact proxies, left/right step-impact symmetry proxy, accelerometer load, event detection (acceleration, deceleration, change of direction, landing).
- Does **not** support joint angles, ground reaction forces, muscle forces or tissue loading. The app never derives them from the trunk IMU.
- Calibration: static standing trial (5 s) to estimate gravity direction and the device-to-trunk rotation; a short straight-line jog to align the forward axis with the direction of travel. Repeat when the vest is refitted.

### Multi-segment setup (required for the "simulated multi-segment features")

- Additional IMUs on each shank (antero-medial tibia, about one third from the knee) and each thigh (lateral, mid-thigh), fixed with elastic straps or tape to limit soft-tissue movement.
- Functional calibration per session: static pose, then hip / knee flexion-extension movements to estimate joint axes; sensor-to-segment alignment before deriving knee flexion at landing or shank peak angular velocity.
- Synchronisation between body-worn IMUs must be below 5 ms (shared radio clock or hardware sync line).
- Until such a setup is validated, the fields `ms_knee_flexion_landing_deg` and `ms_shank_peak_angvel_dps` remain simulated and labelled as such.

### Thermal

- Standardised protocol: 10-15 minutes of acclimatisation in a room at 18-22 degC, consistent distance and angle, no ice / massage / compression before capture, pre-session and a fixed post-session delay (for example 10 minutes). Record ambient conditions.
- Region masks for quadriceps, hamstring, calf, knee and adductor on each side, drawn consistently (template-based segmentation).

## 5. Feature extraction on real IMU data

1. Rotate raw signals into the trunk frame using the calibration.
2. Detect events from GNSS speed and IMU (acceleration / deceleration >= 3 m/s^2 for >= 0.5 s, sprint entries, heading change >= 45 deg above 3 m/s, flight-then-impact for landings).
3. Cut 100 Hz windows of +/-1.5 s around each event and compute the features in `analytics/biomechanics_engine.features_from_window` (trunk pitch excursion, trunk angular velocity, impact peak, ground-contact proxy, left/right step-impact asymmetry, change-of-direction yaw rate).
4. Write per-event rows to `biomech_features` and session aggregates to `biomech_daily`.

## 6. Edge versus cloud processing

| Stage | Where | Why |
|---|---|---|
| Sampling, timestamping, on-device filtering | Device | Bandwidth; devices already do this |
| Event detection, IMU window cutting, per-second summaries | Edge (pitch-side laptop or device app) | Raw 100 Hz streams are large; windows plus summaries cut the volume by about 95 % |
| Feature extraction, bundle build, validation | Cloud or club server | Consistent versions of the algorithms; audit trail |
| Monitoring rules, recommendations, reports | Cloud / club server | Needs the 28-day history; staff access through the dashboard |
| Computer vision | GPU server (batch) | Detection and tracking at full frame rate are too heavy for Streamlit Community Cloud |

Personal data (health-adjacent workload and movement data) must stay in the club's controlled environment, with access by role and a retention policy.

## 7. Validation study plan (required before any injury-related or clinical claim)

The prototype makes no clinical claim. Before using real data for decisions:

1. **Technical validity.** Compare GNSS distance, speed and acceleration against a reference system (for example a timing-gate course and an optical / radio tracking system) over standardised drills; report bias and limits of agreement per speed band. Compare trunk-IMU event features with laboratory motion capture and force plates for the same trials.
2. **Reliability.** Test-retest of each biomechanics feature and score within players across days (ICC, typical error, smallest worthwhile change). Thresholds such as `sd_floor_cv` and the score bands should be re-set from these numbers.
3. **Sensitivity to change.** Controlled fatigue protocols (repeated-sprint or match-simulation) to check that within-session change indicators move in the expected direction beyond the typical error.
4. **Prospective observational study.** At least one or two full seasons across several squads, with injury definitions and exposure recorded by medical staff following consensus statements for football injury surveillance. Pre-register the monitoring variables and the analysis, account for repeated measures and the coupling problems known for workload ratios, and report discrimination and calibration of any model with uncertainty. Only after external validation could a statement about association with injury be made.
5. **Governance.** Ethics approval, informed consent, data protection impact assessment, and a clear rule that flags support but never replace the judgement of qualified medical and sports-science staff.
