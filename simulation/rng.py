"""Seeded child generators.

Every random draw in the simulator flows from one master seed. A child generator is
identified by a tuple of stable string labels, hashed with CRC32 into the SeedSequence
spawn key, so the same labels always yield the same stream regardless of call order.
"""
from __future__ import annotations

import zlib

import numpy as np


def _label_key(labels: tuple) -> tuple[int, ...]:
    return tuple(zlib.crc32(str(lbl).encode("utf-8")) for lbl in labels)


def child_rng(master_seed: int, *labels: object) -> np.random.Generator:
    """Return an independent Generator for (master_seed, labels)."""
    ss = np.random.SeedSequence(entropy=int(master_seed), spawn_key=_label_key(labels))
    return np.random.default_rng(ss)
