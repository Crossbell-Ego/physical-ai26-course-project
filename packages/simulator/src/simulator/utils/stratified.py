"""Coverage-aware start conditions for data collection (no simulator import, so it is unit-tested).

Uniform sampling needs many episodes before every grid cell is filled. Here each factor (start position of
an object, lighting) is split into cells, and episodes are dealt from shuffled decks that hold every cell
once, so any N episodes are spread as evenly as possible. Factors have independent decks: every value of
each factor is covered without enumerating all combinations.

After a rollout, ``focus_weights`` turns the log into cell weights: cells where the policy failed more get
more copies in the deck, and every cell keeps at least one.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

Range = tuple[float, float]


def cell_of(xy, area: tuple[Range, Range], grid: tuple[int, int]) -> int | None:
    """Row-major cell index (j * nx + i), or None outside ``area``."""
    ij = []
    for value, (low, high), n in zip(xy, area, grid):
        if not low <= value <= high:
            return None
        ij.append(min(n - 1, int((value - low) / (high - low) * n)))
    return ij[1] * grid[0] + ij[0]


class CellDeck:
    """Deals cells of a 2-D area; a deck holds each cell ``weights[cell]`` times and is reshuffled when empty."""

    def __init__(self, area: tuple[Range, Range], grid: tuple[int, int], rng: random.Random, weights=None):
        self.area, self.grid, self.rng = area, grid, rng
        self.weights = list(weights) if weights is not None else [1] * (grid[0] * grid[1])
        if len(self.weights) != grid[0] * grid[1] or min(self.weights) < 1:
            raise ValueError("weights needs one whole number >= 1 per cell")
        self._cards: list[int] = []

    def refill(self) -> None:
        if not self._cards:
            self._cards = [cell for cell, n in enumerate(self.weights) for _ in range(n)]
            self.rng.shuffle(self._cards)

    def cards(self) -> list[int]:
        self.refill()
        return list(dict.fromkeys(self._cards))

    def take(self, cell: int) -> None:
        self._cards.remove(cell)

    def point(self, cell: int) -> tuple[float, float]:
        """Uniform random point inside ``cell``."""
        result = []
        for index, (low, high), n in zip((cell % self.grid[0], cell // self.grid[0]), self.area, self.grid):
            width = (high - low) / n
            result.append(low + (index + self.rng.random()) * width)
        return result[0], result[1]


def deal_apart(first: CellDeck, second: CellDeck, min_distance: float, tries: int = 40):
    """Deal one start position from each deck, at least ``min_distance`` apart.

    Some cell pairs cannot be that far apart; then another remaining cell is paired. Only when no remaining
    pair fits is the second position drawn from its whole area.
    """
    for a in first.cards():
        for b in second.cards():
            for _ in range(tries):
                p, q = first.point(a), second.point(b)
                if math.dist(p, q) >= min_distance:
                    first.take(a)
                    second.take(b)
                    return p, q
    a = first.cards()[0]
    first.take(a)
    n = len(second.weights)
    for _ in range(10_000):
        p, q = first.point(a), second.point(second.rng.randrange(n))
        if math.dist(p, q) >= min_distance:
            return p, q
    raise ValueError("the two areas cannot hold both objects min_distance apart")


def focus_weights(log_path: str | Path, name: str, area, grid, factor: str = "object_position",
                  max_weight: int = 4) -> list[int]:
    """Cell weights 1..max_weight that grow with the failure rate of the rollout runs starting in each cell.

    The rate is smoothed with one success and one failure, so a single run cannot dominate. Cells without
    runs get the middle value (unknown is neither good nor bad). Runs outside ``area`` are ignored.
    """
    cells = grid[0] * grid[1]
    failed, runs = [0] * cells, [0] * cells
    for line in Path(log_path).read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("type") != "episode" or record["status"] not in ("succeeded", "failed"):
            continue
        cell = cell_of(record["factors"][factor][name][:2], area, grid)
        if cell is not None:
            runs[cell] += 1
            failed[cell] += record["status"] == "failed"
    if not sum(runs):
        raise ValueError(f"{log_path} has no finished run of '{name}' inside the area")
    rates = [(f + 1) / (n + 2) for f, n in zip(failed, runs)]
    return [1 + round((max_weight - 1) * rate) for rate in rates]
