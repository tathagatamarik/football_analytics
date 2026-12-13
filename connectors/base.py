"""Sensor connector interface and the generic connectors (serial GNSS, BLE heart rate, BLE IMU, SD-card log,
thermal export, MQTT gateway).

Every connector has two modes:
- "placeholder" (default): generates realistic synthetic packets in the sensor's real wire format and runs them
  through the same parser, so the whole chain (packet -> parser -> app table) can be shown and tested before the
  hardware arrives. Output is labelled simulated.
- "device": talks to real hardware through pyserial / bleak / paho-mqtt. These paths are written against the
  documented protocols but have NOT been tested with hardware yet; see docs/SENSOR_INTEGRATION_FLOW.md.

To add a sensor: subclass SensorConnector, implement _placeholder() and _device(), and register it in registry.py.
"""
from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from connectors import protocols as P


class DeviceUnavailable(RuntimeError):
    """Raised when a device-mode dependency or the device itself is not available."""


@dataclass
class ConnectorConfig:
    params: dict = field(default_factory=dict)
    mode: str = "placeholder"  # placeholder / device
    seed: int = 1


class SensorConnector(ABC):
    name = "sensor"
    transport = ""
    hardware = ""
    library = ""        # python package needed for device mode
    param_help: dict[str, str] = {}

    def __init__(self, config: ConnectorConfig | None = None):
        self.config = config or ConnectorConfig()
        self.rng = np.random.default_rng(self.config.seed)

    def read(self, seconds: float = 5.0) -> list[dict]:
        """Collect parsed records for about `seconds` (placeholder: instantly generated)."""
        if self.config.mode == "device":
            return self._device(seconds)
        return self._placeholder(seconds)

    def status(self) -> dict:
        lib_ok = True
        if self.library:
            try:
                __import__(self.library)
            except Exception:
                lib_ok = False
        return {"sensor": self.name, "transport": self.transport, "hardware": self.hardware, "mode": self.config.mode,
                "device_library": self.library or "none", "library_installed": lib_ok}

    @abstractmethod
    def _placeholder(self, seconds: float) -> list[dict]: ...

    @abstractmethod
    def _device(self, seconds: float) -> list[dict]: ...

    def _need(self, module: str):
        try:
            return __import__(module)
        except Exception as exc:
            raise DeviceUnavailable(f"Device mode needs the '{module}' package: pip install {module}") from exc


# ---------------------------------------------------------------- GNSS over UART (NMEA)
class GnssSerialConnector(SensorConnector):
    name, transport, hardware, library = "GNSS (positions, speed)", "USB / UART serial, NMEA 0183", \
        "Quectel L76K or u-blox MAX-M10S", "serial"
    param_help = {"port": "Serial port, e.g. COM5 or /dev/ttyUSB0", "baud": "9600 for L76K default"}

    def _placeholder(self, seconds: float) -> list[dict]:
        hz, lat0, lon0 = 10, 22.5726, 88.3639  # a pitch somewhere; only relative positions matter
        out, x, y, hdg = [], 0.0, 0.0, 0.0
        for i in range(int(seconds * hz)):
            t = 36000 + i / hz
            spd = max(0.0, 3.5 + 2.5 * np.sin(i / 25) + self.rng.normal(0, 0.2))
            hdg += self.rng.normal(0, 4)
            x += spd / hz * np.cos(np.radians(hdg))
            y += spd / hz * np.sin(np.radians(hdg))
            lat = lat0 + y / 6371000 * 180 / np.pi
            lon = lon0 + x / (6371000 * np.cos(np.radians(lat0))) * 180 / np.pi
            hh, mm, ss = int(t // 3600), int(t % 3600 // 60), t % 60
            la, lo = abs(lat), abs(lon)
            body = (f"GNRMC,{hh:02d}{mm:02d}{ss:05.2f},A,{int(la):02d}{(la % 1) * 60:07.4f},N,"
                    f"{int(lo):03d}{(lo % 1) * 60:07.4f},E,{spd / P.KNOT_MS:.2f},{hdg % 360:.1f},101226,,,A")
            rec = P.parse_nmea(P.make_nmea(body))
            if rec:
                out.append(rec)
        return out

    def _device(self, seconds: float) -> list[dict]:
        serial = self._need("serial")
        port = self.config.params.get("port")
        if not port:
            raise DeviceUnavailable("Set the serial port first.")
        out, end = [], time.time() + seconds
        with serial.Serial(port, int(self.config.params.get("baud", 9600)), timeout=1) as s:
            while time.time() < end:
                line = s.readline().decode("ascii", errors="ignore")
                rec = P.parse_nmea(line)
                if rec:
                    out.append(rec)
        return out


# ---------------------------------------------------------------- BLE (heart rate, IMU)
async def _ble_collect(address: str, char_uuid: str, seconds: float, parse) -> list[dict]:
    from bleak import BleakClient
    out: list[dict] = []
    async with BleakClient(address) as client:
        await client.start_notify(char_uuid, lambda _h, d: out.append(parse(bytes(d))))
        await asyncio.sleep(seconds)
        await client.stop_notify(char_uuid)
    return out


class HeartRateBleConnector(SensorConnector):
    name, transport, hardware, library = "Heart rate", "Bluetooth LE, standard Heart Rate service 0x180D", \
        "Any BLE chest strap (Coospo, Polar H9/H10, Garmin HRM)", "bleak"
    param_help = {"address": "BLE address (Windows: XX:XX:XX:XX:XX:XX), found with a BLE scanner app"}

    def _placeholder(self, seconds: float) -> list[dict]:
        out = []
        hr = 120
        for i in range(int(seconds)):
            hr = int(np.clip(hr + self.rng.normal(0, 3), 60, 200))
            rr = int(60 / hr * 1024)
            pkt = bytes([0x16, hr]) + rr.to_bytes(2, "little")  # flags: uint8 HR, contact supported+ok, RR present
            rec = P.parse_heart_rate(pkt)
            rec["t_s"] = float(i)
            out.append(rec)
        return out

    def _device(self, seconds: float) -> list[dict]:
        self._need("bleak")
        addr = self.config.params.get("address")
        if not addr:
            raise DeviceUnavailable("Set the strap's BLE address first.")
        return asyncio.run(_ble_collect(addr, P.HR_MEASUREMENT, seconds, P.parse_heart_rate))


class ImuBleConnector(SensorConnector):
    name, transport, hardware, library = "IMU (acceleration, rotation)", "Bluetooth LE notify, 20-byte packets", \
        "Seeed XIAO nRF52840 Sense (+ LSM6DSO32 for high-g impacts)", "bleak"
    param_help = {"address": "BLE address of the unit", "rate_hz": "Sample rate set in the firmware (default 200)"}

    def _placeholder(self, seconds: float) -> list[dict]:
        hz = int(self.config.params.get("rate_hz", 200))
        n = int(seconds * hz)
        t = np.arange(n) / hz
        out = []
        events = np.arange(0.8, seconds, 2.2)  # a "stroke" or "impact" every 2.2 s
        for i in range(n):
            burst = sum(np.exp(-((t[i] - e) / 0.04) ** 2) for e in events)
            acc = (self.rng.normal(0, 0.05), self.rng.normal(0, 0.05) + 6 * burst, 1 + self.rng.normal(0, 0.05))
            gyr = (self.rng.normal(0, 3) + 1400 * burst, self.rng.normal(0, 3), self.rng.normal(0, 3) + 300 * burst)
            out.append(P.parse_imu(P.pack_imu(int(t[i] * 1000), acc, gyr, i)))
        return out

    def _device(self, seconds: float) -> list[dict]:
        self._need("bleak")
        addr = self.config.params.get("address")
        if not addr:
            raise DeviceUnavailable("Set the unit's BLE address first.")
        return asyncio.run(_ble_collect(addr, P.IMU_NOTIFY, seconds, P.parse_imu))


# ---------------------------------------------------------------- files (SD card, thermal export)
class SdCardLogConnector(SensorConnector):
    name, transport, hardware, library = "SD-card session log", "microSD card, CSV file (upload after the session)", \
        "Vest or wrist unit running firmware/ logger", ""
    param_help = {"file": "CSV written by the firmware (columns in connectors/protocols.LOG_COLUMNS)"}

    def _placeholder(self, seconds: float) -> list[dict]:
        hz = 10
        gn = GnssSerialConnector(ConnectorConfig(seed=self.config.seed))._placeholder(seconds)
        out = []
        for i, g in enumerate(gn):
            out.append({"t_ms": int(i * 1000 / hz), "lat": g["lat"], "lon": g["lon"], "speed_kmh": g["speed_ms"] * 3.6,
                        "fix": 1, "sats": 14, "ax": self.rng.normal(0, 0.3), "ay": self.rng.normal(0, 0.3),
                        "az": 1 + self.rng.normal(0, 0.3), "gx": self.rng.normal(0, 40), "gy": self.rng.normal(0, 40),
                        "gz": self.rng.normal(0, 40)})
        return out

    def _device(self, seconds: float) -> list[dict]:
        data = self.config.params.get("file_bytes")
        if not data:
            raise DeviceUnavailable("Upload the CSV from the SD card.")
        return P.read_log_csv(data).to_dict("records")


class ThermalExportConnector(SensorConnector):
    name, transport, hardware, library = "Thermal camera", "Temperature-matrix CSV exported from the camera app", \
        "HIKMICRO Mini2 / TOPDON TC001 (phone USB-C)", ""
    param_help = {"file": "CSV temperature matrix exported per image", "region": "Body region in the image"}

    def _placeholder(self, seconds: float) -> list[dict]:
        m = 31.5 + self.rng.normal(0, 0.25, (192, 256))
        m[:, 128:] += 0.4  # small right-side warmth
        s = P.thermal_stats(m)
        return [s.__dict__]

    def _device(self, seconds: float) -> list[dict]:
        data = self.config.params.get("file_bytes")
        if not data:
            raise DeviceUnavailable("Upload a temperature-matrix CSV.")
        return [P.thermal_stats(P.read_thermal_matrix(data)).__dict__]


class MqttGatewayConnector(SensorConnector):
    name, transport, hardware, library = "Wi-Fi gateway (live, optional)", "MQTT over Wi-Fi (units publish JSON)", \
        "ESP32-S3 units + a laptop running Mosquitto", "paho"
    param_help = {"host": "Broker host, e.g. 192.168.1.10", "topic": "e.g. club/+/imu"}

    def _placeholder(self, seconds: float) -> list[dict]:
        return [{"topic": f"club/P0{i % 3 + 1}/summary", "t_s": float(i), "player_load": float(self.rng.gamma(2, 0.6)),
                 "speed_ms": float(abs(self.rng.normal(3, 1.5)))} for i in range(int(seconds * 3))]

    def _device(self, seconds: float) -> list[dict]:
        mqtt = self._need("paho.mqtt.client")
        import json
        host = self.config.params.get("host")
        if not host:
            raise DeviceUnavailable("Set the broker host first.")
        out: list[dict] = []
        client = mqtt.Client()
        client.on_message = lambda _c, _u, msg: out.append({"topic": msg.topic, **json.loads(msg.payload or b"{}")})
        client.connect(host, int(self.config.params.get("port", 1883)))
        client.subscribe(self.config.params.get("topic", "club/#"))
        client.loop_start()
        time.sleep(seconds)
        client.loop_stop()
        client.disconnect()
        return out


def records_frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if "rr_ms" in df:
        df["rr_ms"] = df["rr_ms"].apply(lambda v: ", ".join(f"{x:.0f}" for x in v))
    return df
