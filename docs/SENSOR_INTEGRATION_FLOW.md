# From purchased sensors to dashboards (football)

This is the plan for the weeks after the Phase 1 parts arrive (see `Lean_Prototype_Budget_INR_1L.xlsx`). The app
already has a slot for every sensor in the **Sensor Hub** page. Each slot runs the sensor's real wire format through
the real parser on synthetic packets ("placeholder mode"). Wiring a sensor means switching its slot to device mode.
No dashboard code changes.

```mermaid
flowchart TD
    A[Parts arrive: L76K GNSS, MPU-6050, ESP32-S3, microSD, battery, vest] --> B[Bench test each module on USB]
    B --> C[Flash firmware/vest_logger]
    C --> D[Assemble 2 units, then all 6]
    D --> E{How the data leaves the unit}
    E -->|after the session| F[microSD CSV upload]
    E -->|bench or laptop link| G[USB serial NMEA]
    E -->|optional, Phase 2| H[Wi-Fi MQTT or BLE]
    F --> I[Sensor Hub connector: parse, checksum, timestamps]
    G --> I
    H --> I
    I --> J[Map to app tables: gps, imu_summary, thermal]
    J --> K{Quality checks: fix, satellites, gaps, clock sync}
    K -->|fail| B
    K -->|pass| L[DataBundle: CSV source now, DeviceSource next]
    L --> M[Analytics: load, biomechanics, monitoring, tactics]
    M --> N[Dashboards, reports, recommendations]
    V[Phone video] --> P[Video Biomechanics Lab: pose, angles, rules] --> N
```

## The layers

| Layer | What it is | Where in the code |
|---|---|---|
| Sensor + firmware | ESP32-S3 reads the L76K over UART and the MPU-6050 over I2C, and writes a 100 Hz CSV to microSD | `firmware/vest_logger/vest_logger.ino` (starting point, not yet run on hardware) |
| Transport | microSD after the session (default); USB serial for bench tests; Wi-Fi MQTT later | `connectors/base.py` |
| Parser | NMEA 0183 with checksum, BLE heart rate (0x2A37), IMU packets, log CSV, thermal matrix CSV | `connectors/protocols.py` (unit-tested) |
| Mapping | Records turn into rows with exactly the columns in `core/schema.py`, labelled `measured` in device mode and `simulated` in placeholder mode | `connectors/registry.py` |
| Data source | Today: download the mapped CSVs and load them as the CSV source. Next: a `DeviceSource` in `core/sources.py` that calls the connectors | `core/sources.py` |
| Analytics and pages | Unchanged | `analytics/`, `dashboard/` |

## Week-by-week

1. **Bench test (week 1).**
   - GNSS: connect the L76K to a laptop with a USB-UART adapter. Use the Sensor Hub "GNSS" slot in device mode (port, 9600 baud) and check that RMC/GGA sentences parse with a fix.
   - IMU: lying flat, the magnitude should read about 1 g.
2. **Two units (week 2).**
   - Flash the logger and wear the units on two staff members.
   - Validate on a measured course: a 100 m straight line, 4 laps of a coned rectangle, and 5 x 30 m sprints. Compare app distance against the tape. Aim for about 5 % at 1 Hz, and note the error.
   - Do a clap-and-jump at the start of each recording, so the IMU spike lines up the clock with the video.
3. **Pilot session (week 3).** Five players plus one spare unit:
   - Before: thermal images.
   - During: the session with the units running, plus phone video of 2-3 drills.
   - After: post-session thermal images.
   - Then upload the SD cards in the Sensor Hub and check the quality flags.
4. **Club report (week 4).**
   - Use the Reports page plus Video Lab findings.
   - Ask staff which three numbers they would use weekly. That decides what Phase 2 buys.

## Known limits of the Phase 1 hardware
- The L76K gives one position per second, so distance and speed are fine but sprint and acceleration counts are coarse. The MAX-M10S (10 Hz) is the upgrade.
- The MPU-6050 is noisy and saturates at 16 g, so treat impact peaks as indicative.
- Device-mode code for serial, BLE and MQTT follows the published protocols but has not been run against hardware yet. Expect small fixes in week 1.
