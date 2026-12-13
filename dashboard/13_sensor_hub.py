"""Sensor Hub: one slot per prototype sensor, each with a placeholder connection that runs the real wire-format
parser on synthetic packets, and a device mode for when the hardware arrives. Shows the raw records and the app
tables they map to."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from connectors import base as B
from connectors import registry as R
from core import state

FLOW = """
digraph G {
  rankdir=TB; nodesep=0.5; ranksep=0.3; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#161B22", color="#2A313C",
  fontcolor="#D6DCE4", fontname="Helvetica", fontsize=12]; edge [color="#8B949E"];
  s [label="Sensors\\n(GNSS, IMU, HR strap,\\nthermal camera, phone video)"];
  f [label="Firmware\\n(firmware/ sketches)"];
  t [label="Transport\\nSD card CSV | USB serial |\\nBLE notify | Wi-Fi MQTT"];
  c [label="Connector\\n(parser, this page)", fillcolor="#2A2418"];
  m [label="Mapping\\nto app tables\\n(core/schema.py)", fillcolor="#2A2418"];
  d [label="DataBundle\\n(CSV source today,\\nDevice source next)"];
  a [label="Analytics\\nload, biomechanics,\\nmonitoring, tactics"];
  p [label="Pages, reports,\\nrecommendations"];
  v [label="Phone video\\n(Video Biomechanics Lab)", fillcolor="#2A1E28"];
  s -> f -> t -> c -> m -> d -> a -> p; v -> a;
}
"""


def slot_panel(slot) -> None:
    conn_cls = slot.connector
    with st.expander(f"{conn_cls.name}  |  {slot.phase}  |  {slot.budget_item}", expanded=False):
        st.caption(f"Transport: {conn_cls.transport}. Hardware: {conn_cls.hardware}. Feeds: {slot.feeds}.")
        mode = st.radio("Mode", ["placeholder", "device"], horizontal=True, key=f"sh_mode_{slot.key}",
                        help="Placeholder runs the real parser on synthetic packets. Device talks to the hardware.")
        params: dict = {}
        file_based = conn_cls in (B.SdCardLogConnector, B.ThermalExportConnector)
        for p, h in conn_cls.param_help.items():
            if p == "file":
                if mode == "device" and file_based:
                    up = st.file_uploader(h, type=["csv", "txt"], key=f"sh_file_{slot.key}")
                    if up is not None:
                        params["file_bytes"] = up.getvalue()
                continue
            v = st.text_input(f"{p}: {h}", key=f"sh_{slot.key}_{p}")
            if v.strip():
                params[p] = v.strip()
        c1, c2 = st.columns(2)
        player = c1.text_input("Player id", "P01", key=f"sh_pl_{slot.key}")
        seconds = c2.slider("Seconds to read", 1, 30, 6, key=f"sh_sec_{slot.key}")
        if st.button("Test connection", key=f"sh_go_{slot.key}"):
            conn = conn_cls(B.ConnectorConfig(params=params, mode=mode))
            try:
                recs = conn.read(float(seconds))
            except B.DeviceUnavailable as exc:
                st.error(str(exc))
                return
            except Exception as exc:  # hardware errors: port busy, BLE timeout, bad file
                st.error(f"{type(exc).__name__}: {exc}")
                return
            st.success(f"{len(recs)} records read in {mode} mode.")
            st.markdown("**Raw records (parsed from the wire format)**")
            st.dataframe(B.records_frame(recs).head(20), hide_index=True, width="stretch")
            tables = R.map_records(slot.key, recs, mode, player_id=player)
            for name, df in tables.items():
                st.markdown(f"**Mapped to `{name}`** ({len(df)} rows)")
                st.dataframe(df.head(20).astype(str), hide_index=True, width="stretch")
                st.download_button(f"Download {name}.csv", df.to_csv(index=False).encode("utf-8"),
                                   file_name=f"{name}.csv", mime="text/csv", key=f"sh_dl_{slot.key}_{name}")
            state.provenance("measured" if mode == "device" else "simulated",
                             note="Placeholder packets are synthetic." if mode == "placeholder" else
                             "Read from the device.")


def main() -> None:
    st.title("Sensor Hub")
    st.caption("Placeholder connections for the prototype sensors. Each slot runs the sensor's real wire format "
               "through the real parser on synthetic packets, so the chain from packet to app table works before the "
               "hardware arrives. Switch a slot to device mode once its sensor is wired up.")
    st.graphviz_chart(FLOW)
    status = []
    for s in R.SLOTS:
        st_ = s.connector().status()
        status.append({"Slot": s.key, "Sensor": st_["sensor"], "Transport": st_["transport"], "Feeds": s.feeds,
                       "Phase": s.phase, "Device library": st_["device_library"],
                       "Library installed": "yes" if st_["library_installed"] else "no"})
    st.dataframe(pd.DataFrame(status), hide_index=True, width="stretch")
    st.caption("Device-mode libraries are optional: pyserial (serial), bleak (Bluetooth LE), paho-mqtt (Wi-Fi). "
               "Install them on the laptop that talks to the sensors; the hosted app only needs the file uploads.")
    st.markdown("#### Sensor slots")
    for s in R.SLOTS:
        slot_panel(s)
    st.markdown("#### From mapped tables to the dashboards")
    st.markdown("Download the mapped tables, put them in one folder with a `meta.json` (copy it from `data/sample/`), "
                "and choose that folder as the CSV source in Data & Simulation Control. The next step is a "
                "DeviceSource in `core/sources.py` that calls these connectors directly; nothing downstream changes.")


main()
