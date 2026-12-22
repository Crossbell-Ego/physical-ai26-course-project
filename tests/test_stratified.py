"""Coverage-aware sampling and the report statistics (no simulator needed)."""

from __future__ import annotations

import importlib.util
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("analyze", Path(__file__).parents[1] / "scripts/analyze_experiment.py")
an = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(an)
st = an.stratified


@pytest.mark.parametrize("seed", range(20))
def test_stratified_starts_are_even_and_apart(seed):
    rng = random.Random(seed)
    decks = [st.CellDeck(a, an.GRID, rng) for a in (an.BLUE, an.PINK)]
    counts = [Counter(), Counter()]
    for _ in range(96):
        points = st.deal_apart(*decks, an.MIN_DISTANCE)
        assert math.dist(*points) >= an.MIN_DISTANCE
        for c, p, area in zip(counts, points, (an.BLUE, an.PINK)):
            c[st.cell_of(p, area, an.GRID)] += 1
    assert min(counts[0].values()) == 6 and len(counts[0]) == 16
    assert min(counts[1].values()) >= 4 and len(counts[1]) == 16


def test_cell_of_edges():
    area = ((0.0, 1.0), (0.0, 1.0))
    assert st.cell_of((0.0, 0.0), area, (4, 4)) == 0
    assert st.cell_of((1.0, 1.0), area, (4, 4)) == 15
    assert st.cell_of((1.01, 0.5), area, (4, 4)) is None


def _log(path, results):
    lines = [{"type": "header"}] + [
        {"type": "episode", "episode": i, "status": s, "factors": {"object_position": {"cup": [x, y, 1.0]}}}
        for i, (x, y, s) in enumerate(results)]
    path.write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
    return path


def test_focus_weights_follow_failures(tmp_path):
    area = ((0.0, 1.0), (0.0, 1.0))
    runs = [(0.1, 0.1, "failed")] * 8 + [(0.9, 0.9, "succeeded")] * 8 + [(5, 5, "failed"), (0.1, 0.1, "aborted")]
    w = st.focus_weights(_log(tmp_path / "a.jsonl", runs), "cup", area, (2, 2))
    assert w[0] > w[1] == w[2] > w[3] >= 1
    with pytest.raises(ValueError):
        st.focus_weights(_log(tmp_path / "b.jsonl", [(5, 5, "failed")]), "cup", area, (2, 2))


def test_statistics():
    low, high = an.wilson(40, 50)
    assert (round(low, 3), round(high, 3)) == (0.670, 0.888)
    assert an.mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert an.mcnemar_exact(0, 0) == 1.0


def test_sparc_prefers_smooth_motion():
    t = np.linspace(0, 1, 120)
    bell = 30 * t**2 * (1 - t) ** 2
    assert an.sparc(bell, 60) > an.sparc(np.abs(bell + 0.5 * np.sin(2 * np.pi * 8 * t)), 60)


def test_paired_rollouts_need_same_starts(tmp_path):
    a = _log(tmp_path / "a.jsonl", [(0.1, 0.1, "failed")])
    b = _log(tmp_path / "b.jsonl", [(0.3, 0.1, "succeeded")])
    with pytest.raises(SystemExit):
        an.rollout(str(a), str(b))
