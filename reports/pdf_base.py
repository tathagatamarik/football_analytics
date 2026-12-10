"""Shared PDF building blocks (fpdf2, core fonts). Text is sanitised to Latin-1 for the core fonts."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
from fpdf import FPDF

REPORT_DISCLAIMER = ("Prototype report on simulated sensor data. Monitoring flags and recommendations are rule-based "
                     "observations for qualified performance, medical and sports-science staff; they are not a medical "
                     "assessment and do not estimate the chance of injury.")
SECTIONS = ("Observed / simulated data", "Algorithmic estimates", "Interpretation & recommendations")

_REPL = {"—": "-", "–": "-", "→": "->", "°": " deg", "≥": ">=", "≤": "<=", "±": "+/-",
         "’": "'", "‘": "'", "“": '"', "”": '"', "·": "-", "…": "..."}


def clean(text) -> str:
    s = str(text)
    for k, v in _REPL.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


class ReportPDF(FPDF):
    def __init__(self, title: str, meta: dict):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.title_text = clean(title)
        self.meta = meta
        self.set_auto_page_break(True, margin=16)
        self.set_margins(14, 14, 14)
        self.add_page()

    def header(self):
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(120, 120, 120)
        self.cell(0, 5, clean(f"Football Intelligence prototype - simulated sensor data - seed {self.meta.get('seed')} - "
                              f"scenario {self.meta.get('scenario')}"), new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 7)
        self.set_text_color(130, 130, 130)
        self.cell(0, 5, clean(f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC - page {self.page_no()}"), align="C")

    def h1(self, text: str):
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(20, 20, 20)
        self.multi_cell(0, 8, clean(text), new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def section(self, text: str):
        self.ln(2)
        self.set_fill_color(30, 60, 70)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 11)
        self.cell(0, 7, clean(" " + text), fill=True, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(20, 20, 20)
        self.ln(1)

    def h2(self, text: str):
        self.set_font("Helvetica", "B", 10)
        self.multi_cell(0, 6, clean(text), new_x="LMARGIN", new_y="NEXT")

    def para(self, text: str, size: int = 9, italic: bool = False):
        self.set_font("Helvetica", "I" if italic else "", size)
        self.multi_cell(0, 4.6, clean(text), new_x="LMARGIN", new_y="NEXT")
        self.ln(0.5)

    def kv(self, items: list[tuple[str, str]]):
        self.set_font("Helvetica", "", 9)
        w = (self.w - self.l_margin - self.r_margin) / 2
        for i, (k, v) in enumerate(items):
            self.set_font("Helvetica", "B", 9)
            self.cell(w * 0.45, 5, clean(k))
            self.set_font("Helvetica", "", 9)
            self.cell(w * 0.55, 5, clean(v), new_x="LMARGIN" if i % 2 else "RIGHT", new_y="NEXT" if i % 2 else "TOP")
        if len(items) % 2:
            self.ln(5)
        self.ln(1)

    def table(self, df: pd.DataFrame, col_widths: list[float] | None = None, font: int = 7, max_rows: int = 40):
        if df.empty:
            self.para("(no rows)", italic=True)
            return
        df = df.head(max_rows)
        width = self.w - self.l_margin - self.r_margin
        cw = col_widths or [width / len(df.columns)] * len(df.columns)
        self.set_font("Helvetica", "B", font)
        self.set_fill_color(225, 230, 235)
        for c, w in zip(df.columns, cw):
            self.cell(w, 5, clean(c)[:24], border=1, fill=True)
        self.ln()
        self.set_font("Helvetica", "", font)
        for row in df.itertuples(index=False):
            for v, w in zip(row, cw):
                txt = f"{v:,.2f}" if isinstance(v, float) else str(v)
                self.cell(w, 4.6, clean(txt)[:int(w / 1.5)], border=1)
            self.ln()
        self.ln(1)

    def output_bytes(self) -> bytes:
        return bytes(self.output())
