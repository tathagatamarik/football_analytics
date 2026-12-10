# Progress log

Status per phase of the execution prompt. Dates are 2026-12-10 (single build session).

| Phase | Scope | Status | Gate evidence |
|---|---|---|---|
| 0 | Scaffold, config (dataclasses + YAML), schema, DataSource / DataBundle, validation, theme | Done | `tests/test_data_foundation.py`, `tests/test_architecture.py` |
| 1 | Simulation: coupled match, GPS / IMU / biomechanics / thermal, history, events, determinism | Done | Byte-identical CSVs for the same seed; bounds and consistency tests |
| 2 | Scenarios (6 injectors + combined_demo), scenario log, non-target invariance | Done | `tests/test_scenarios.py` (direction and size per injector; non-targets unchanged) |
| 3 | Analytics engines (performance, positioning, biomechanics, monitoring, thermal, tactical, fusion, recommendations) and pages 01-07, 09-11 | Done | Unit tests per engine; AppTest page smoke tests |
| 4 | Computer Vision Lab (guarded ultralytics, ByteTrack + IoU fallback, team clustering, homography) and fusion demo | Done, except a manual run on real video | `tests/test_computer_vision.py` (import-absent path, mocked pipeline, homography round trip) |
| 5 | Reports (PDF + CSV), SQLite persistence, threshold propagation | Done | `tests/test_integration.py`, preset propagation test in `tests/test_pages.py` |
| 6 | Deliverables, docs, performance gates | Done | See below |

## Gate 6 measurements (this machine, Windows 11, Python 3.11, CPU)

- Cold start (demo duration, 20 min): bundle build 9.7 s; plus monitoring and recommendations 10.1 s. Under the 20 s target.
- Bundle memory (pandas deep size): 39 MB in demo mode; 97 MB for a 90-minute match (build 20 s).
- Sample CSVs in `data/sample/`: 8.2 MB (under 10 MB), load through `CSVSource` and validate.
- README walkthrough: `streamlit run app.py` was run and the pages were checked in a browser (Executive, Tactical, Thermal, Biomechanics, CV Lab fusion tab); the sample CSVs were loaded through `CSVSource` from a script; all 11 pages render under AppTest for 4 scenarios. A fresh `pip install -r requirements.txt` into a new venv was not repeated (development used the venv described in DECISIONS D1).

## Scenario reproduction (default seed 42, demo duration)

| Scenario | Rule results |
|---|---|
| baseline | R5 low tactical involvement for HOM-05 only |
| high_workload | R1 HSR workload increase for HOM-08 |
| declining_sprint | R4 declining sprint output for HOM-09 |
| tactical_underperformance | R5 for HOM-03 and HOM-10 |
| combined_demo | R2 HOM-06, R3 HOM-07 (with thermal L/R observation), R1 HOM-08, R4 HOM-09 and HOM-10, R5 HOM-10, R6 HOM-05 |

## Not done / deviations

- No manual computer-vision run on real footage: no clip was provided and videos must not be committed (DECISIONS D16). ultralytics 8.4 and CPU torch are installed and the pipeline is covered by mocked tests.
- Monotonic-trend rule uses 5 sessions instead of 3 (DECISIONS D18).
- Nothing was pushed, published or deployed.
