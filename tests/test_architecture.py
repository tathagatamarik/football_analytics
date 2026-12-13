"""Layer boundaries: analytics never imports simulation; CV never imports simulation."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
    return out


def test_analytics_does_not_import_simulation():
    for pkg in ("analytics", "computer_vision", "visualizations", "reports", "match_analysis"):
        for p in (ROOT / pkg).glob("*.py"):
            bad = [m for m in _imports(p) if m == "simulation" or m.startswith("simulation.")]
            assert not bad, f"{p.relative_to(ROOT)} imports {bad}"


def test_simulation_import_is_lazy_in_sources():
    """core.sources must import the simulator lazily, so a CSV/real-sensor deployment never loads it."""
    tree = ast.parse((ROOT / "core" / "sources.py").read_text(encoding="utf-8"))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert not any(getattr(n, "module", "") and n.module.startswith("simulation") for n in top)
