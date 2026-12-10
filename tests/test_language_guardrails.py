"""Scientific-claims guardrails: forbidden phrases in UI, reports, recommendation engine and docs."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN = ["diagnose", "diagnosis", "injury probability", "injury risk %", "predicts injury",
             "clinically validated", "medical-grade", "live sensor data"]

# Exact disclaimer sentences in which a forbidden phrase appears only in negated form.
ALLOWLIST = [
    "Simulated indicator, not a clinically validated measurement.",
    "This prototype does not use live sensor data.",
    "No result in this prototype is clinically validated or medical-grade, and nothing here can diagnose a condition.",
    "Language guardrails: the UI, reports and docs never claim to diagnose, never show an injury probability or an "
    "injury risk %, never say a model predicts injury, and never describe outputs as clinically validated, medical-grade "
    "or live sensor data.",
]


def _files() -> list[Path]:
    out = []
    for d in ("dashboard", "reports", "docs"):
        out += [p for p in (ROOT / d).rglob("*") if p.suffix in (".py", ".md")]
    out.append(ROOT / "analytics" / "recommendation_engine.py")
    out.append(ROOT / "README.md")
    return [p for p in out if p.exists()]


def _strip_allowed(text: str) -> str:
    for s in ALLOWLIST:
        text = text.replace(s, "")
    return text


def test_no_forbidden_phrases():
    hits = []
    for p in _files():
        text = _strip_allowed(p.read_text(encoding="utf-8"))
        low = text.lower()
        for ph in FORBIDDEN:
            for m in re.finditer(re.escape(ph), low):
                line = low.count("\n", 0, m.start()) + 1
                hits.append(f"{p.relative_to(ROOT)}:{line}: '{ph}'")
    assert not hits, "Forbidden phrases found:\n" + "\n".join(hits)


def test_guardrail_detects_violation(tmp_path):
    bad = "The model predicts injury with an injury probability of 30%."
    assert any(ph in _strip_allowed(bad).lower() for ph in FORBIDDEN)
    assert not any(ph in _strip_allowed(ALLOWLIST[0]).lower() for ph in FORBIDDEN)


def test_no_emojis_in_ui():
    emoji = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]")
    for p in list((ROOT / "dashboard").glob("*.py")) + [ROOT / "app.py"]:
        assert not emoji.search(p.read_text(encoding="utf-8")), p
