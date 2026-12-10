# Architecture

Football Performance Intelligence Platform (prototype). All sensor data is simulated; computer vision runs on user-uploaded video.

## Data flow

```mermaid
flowchart LR
    subgraph Sources["core/sources.py (DataSource boundary)"]
        SIM["SimulatedSource<br/>simulation/*"]
        CSV["CSVSource<br/>exported CSV folder"]
        DEV["DeviceSource (future)<br/>GNSS / IMU / thermal"]
    end
    SIM --> BUILD
    CSV --> BUILD
    DEV -.-> BUILD
    BUILD["core/data_bundle.py<br/>build_bundle()"] --> VAL["utils/data_validation.py"]
    VAL --> BUNDLE[("DataBundle<br/>(cached, read-only)")]
    BUNDLE --> AN["analytics/*<br/>performance, biomechanics, fatigue,<br/>injury monitoring flags, thermal,<br/>positioning, tactical, fusion,<br/>recommendations"]
    AN --> VIS["visualizations/*<br/>Plotly template + pitch"]
    VIS --> UI["dashboard/* pages<br/>app.py (st.navigation)"]
    AN --> REP["reports/* (PDF + CSV)"]
    VIDEO["Uploaded video"] --> CV["computer_vision/*<br/>YOLO + ByteTrack (lazy)"]
    CV --> UI
    UI --> DB[("SQLite data/app.db<br/>runs + report history")]
```

## Layers and responsibilities

| Layer | Package | Responsibility | May import |
|---|---|---|---|
| Configuration | `config/` | Dataclass settings, YAML thresholds and scoring rules | stdlib, yaml |
| Core | `core/` | Schema and enums, `DataSource` interface, `DataBundle`, Streamlit session helpers (`state.py`), SQLite persistence (`persistence.py`) | config, utils |
| Simulation | `simulation/` | Seeded generation of a coherent match, training sessions, history, IMU, biomechanics, thermal, events, scenarios | config, core.schema, utils |
| Analytics | `analytics/` | Pure functions over `DataBundle` tables. No Streamlit, no simulation imports | config, core, utils |
| Computer vision | `computer_vision/` | Guarded ultralytics import, video I/O, detection, tracking, team clustering, homography | config, core.schema |
| Visualisation | `visualizations/` | Plotly figures and the pitch drawing | config, core.schema |
| Presentation | `dashboard/`, `app.py` | Streamlit pages, sidebar filters, caching wrappers | everything above |
| Reports | `reports/` | Structured report content rendered to PDF (fpdf2) and CSV; the same content drives the in-app preview | analytics, config |

Rule enforced by a test: **`analytics/` never imports from `simulation/`.** Analytics consume `DataBundle` tables only, so a real device source can replace the simulator.

## The DataSource boundary

`core/sources.py` defines an abstract `DataSource`:

- `load_players()`, `load_sessions()`, `load_history()`
- `load_gps(session_id)`, `load_imu(session_id)`, `load_biomech(session_id)`, `load_thermal(session_id)`, `load_events(session_id)`
- extras: `load_biomech_daily()`, `load_scenario_log()`, `load_fusion_demo()`, `load_meta()`

`SimulatedSource` generates the full dataset once (deterministically from seed, scenario and duration) and serves slices. `CSVSource` reads a folder exported by `DataBundle.export_csv()`. A future `DeviceSource` implements the same methods over ingested device files (see `HARDWARE_INTEGRATION.md`).

## Caching and state

- The `DataBundle` is built once per `(seed, scenario, duration, targets)` and held with `st.cache_resource` (one shared, read-only copy; avoids pickling ~50 MB on each rerun).
- Heavy analytics are wrapped with `st.cache_data`, keyed by `(bundle key, threshold preset hash, session/player)`.
- Sidebar filters (team, session, position, player, period) live in `core/state.py`. Each page calls `state.page(title, body)`, which renders the banner and the filters, then runs the page body inside an error boundary (`st.error` with an expandable traceback instead of a crash). Widget keys are shared, so selections persist across pages.
- Threshold edits are stored as overrides in session state and applied on top of the YAML files; the override set is part of every analytics cache key, so a change propagates to all pages.

## Determinism

`simulation/rng.py` derives every generator from the master seed via `numpy.random.SeedSequence` with a spawn key built from stable string labels (for example `("training", "HOM-08", "T027")`). Per-player streams make scenario injection local: non-targeted players receive byte-identical data (exceptions for the three match-altering scenarios are listed in DECISIONS.md D7 and covered by tests).

## Computer vision pipeline

`computer_vision/pipeline.py` takes an injected model object, so the same code runs with YOLO or with a test double. Steps: `video_io.iter_frames` (range, stride, resize, frame cap) -> `player_detection.track` (ByteTrack via ultralytics) or `detect` + `player_tracking.IoUTracker` -> torso-crop HSV histograms -> `team_identification.cluster_tracks` -> annotated frames. `pitch_mapping` adds a homography from user correspondences. `model_loader` never imports ultralytics at module import time; the model is loaded with `st.cache_resource` only after the user presses Run on the CV Lab page.
