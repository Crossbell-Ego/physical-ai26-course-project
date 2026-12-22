"""Numbers and figures for the report, from real files only (general environment).

  uv run python scripts/analyze_experiment.py sampling                     episodes needed: uniform vs. stratified
  uv run python scripts/analyze_experiment.py smooth  <dataset folder>     smoothness (SPARC), pauses, odd episodes
  uv run python scripts/analyze_experiment.py rollout <A.jsonl> [B.jsonl]  success rate with 95% interval; paired A/B test
  uv run python scripts/analyze_experiment.py loss    <job.log> [...]      training loss curves

Figures go to outputs/report/.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "report"
_spec = importlib.util.spec_from_file_location(
    "stratified", ROOT / "packages/simulator/src/simulator/utils/stratified.py")
stratified = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stratified)

BLUE, PINK = ((8.78, 9.02), (6.36, 6.60)), ((8.98, 9.22), (6.36, 6.60))
GRID, MIN_DISTANCE = (4, 4), 0.11


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = successes / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (mid - half) / d), min(1.0, (mid + half) / d)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact p-value: are the runs solved by only one of the two policies split evenly?"""
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n)


def sparc(speed: np.ndarray, fps: float, cutoff: float = 10.0, threshold: float = 0.05) -> float:
    """Spectral arc length of a speed profile (closer to 0 = smoother)."""
    if speed.max() <= 0:
        return 0.0
    n = 2 ** (math.ceil(math.log2(len(speed))) + 4)
    freq, mag = np.fft.rfftfreq(n, 1 / fps), np.abs(np.fft.rfft(speed, n))
    mag = mag / mag[0]
    freq, mag = freq[freq <= cutoff], mag[freq <= cutoff]
    last = np.nonzero(mag >= threshold)[0][-1] + 1
    freq, mag = freq[:last], mag[:last]
    if len(freq) < 2:
        return 0.0
    return -float(np.sum(np.hypot(np.diff(freq) / (freq[-1] - freq[0]), np.diff(mag))))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    OUT.mkdir(parents=True, exist_ok=True)
    return plt


def _save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    print("figure:", OUT / name)


def episodes_until_covered(mode: str, k: int, rng: random.Random) -> int:
    decks = [stratified.CellDeck(area, GRID, rng) for area in (BLUE, PINK)]
    counts, n = [[0] * 16, [0] * 16], 0
    while min(map(min, counts)) < k:
        if mode == "stratified":
            points = stratified.deal_apart(*decks, MIN_DISTANCE)
        else:
            while True:
                points = [tuple(rng.uniform(*axis) for axis in area) for area in (BLUE, PINK)]
                if math.dist(*points) >= MIN_DISTANCE:
                    break
        n += 1
        for c, p, area in zip(counts, points, (BLUE, PINK)):
            c[stratified.cell_of(p, area, GRID)] += 1
    return n


def sampling(repeats: int = 300):
    rng, ks, rows = random.Random(0), range(1, 9), {}
    for mode in ("uniform", "stratified"):
        rows[mode] = [sorted(episodes_until_covered(mode, k, rng) for _ in range(repeats)) for k in ks]
        for k, r in zip(ks, rows[mode]):
            print(f"{mode:10s} >= {k} per cell: median {r[repeats // 2]:4d}, 95% of runs within {r[int(repeats * .95)]:4d}")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for mode, color in (("uniform", "#b5532a"), ("stratified", "#1f6f8b")):
        ax.plot(ks, [r[repeats // 2] for r in rows[mode]], "o-", color=color, label=mode)
        ax.fill_between(ks, [r[int(repeats * .05)] for r in rows[mode]], [r[int(repeats * .95)] for r in rows[mode]],
                        color=color, alpha=.2, lw=0)
    ax.set(xlabel="required episodes per cell (16 cells per cup)", ylabel="episodes to record", ylim=0)
    ax.legend(frameon=False)
    _save(fig, "sampling.png")


def smooth(folder: str):
    import pyarrow.parquet as pq
    folder = Path(folder)
    fps = json.loads((folder / "meta/info.json").read_text())["fps"]
    episodes: dict[int, list] = {}
    for file in sorted((folder / "data").rglob("*.parquet")):
        table = pq.read_table(file, columns=["episode_index", "frame_index", "observation.state"])
        for e, f, s in zip(*(table[c].to_pylist() for c in table.column_names)):
            episodes.setdefault(e, []).append((f, s))
    scores = {}
    for e, frames in sorted(episodes.items()):
        state = np.array([s for _, s in sorted(frames)])[:, :7]
        speed = np.linalg.norm(np.diff(state, axis=0), axis=1) * fps
        scores[e] = (sparc(speed, fps), float(np.mean(speed < 0.02 * speed.max())), len(state) / fps)
    values = [s[0] for s in scores.values()]
    mid = statistics.median(values)
    mad = statistics.median(abs(v - mid) for v in values) or 1e-9
    odd = [e for e, s in scores.items() if s[0] < mid - 5 * 1.4826 * mad]
    print(f"{len(scores)} episodes | SPARC median {mid:.2f} (min {min(values):.2f}, max {max(values):.2f}) | "
          f"still {100 * statistics.mean(s[1] for s in scores.values()):.1f}% of the time | "
          f"length {statistics.mean(s[2] for s in scores.values()):.1f} s")
    print("watch these episodes (much less smooth than the rest):", odd or "none")


def read_log(path: str) -> dict[int, bool]:
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return {r["episode"]: (r["status"] == "succeeded", r["factors"]) for r in records
            if r.get("type") == "episode" and r["status"] in ("succeeded", "failed")}


def rollout(*paths: str):
    logs = [read_log(p) for p in paths]
    for path, log in zip(paths, logs):
        s, n = sum(ok for ok, _ in log.values()), len(log)
        low, high = wilson(s, n)
        print(f"{Path(path).name}: {s}/{n} = {100 * s / n:.1f}% (95% interval {100 * low:.1f}-{100 * high:.1f}%)")
    if len(logs) == 2:
        a, b = logs
        shared = sorted(a.keys() & b.keys())
        for e in shared:  # a paired test is only valid when both policies had the same start conditions
            for name, xyz in a[e][1]["object_position"].items():
                if math.dist(xyz[:2], b[e][1]["object_position"][name][:2]) > 1e-3:
                    sys.exit(f"episode {e} starts differently in the two logs: same seed and eval file needed")
        only_a = sum(a[e][0] and not b[e][0] for e in shared)
        only_b = sum(b[e][0] and not a[e][0] for e in shared)
        print(f"paired on {len(shared)} identical starts: only first solves {only_a}, only second solves {only_b}, "
              f"exact McNemar p = {mcnemar_exact(only_a, only_b):.4g}")


def loss(*paths: str):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    unit = {"": 1, "K": 1e3, "M": 1e6}
    for path in paths:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        points = [(float(s) * unit[u], float(v))
                  for s, u, v in re.findall(r"\bstep:([\d.]+)([KM]?)\b.*?\bloss:([\d.]+)", text)]
        if not points:
            sys.exit(f"no loss lines in {path}")
        ax.plot(*zip(*points), lw=1, label=Path(path).stem)
        print(f"{path}: {len(points)} points, last loss {points[-1][1]}")
    ax.set(xlabel="training step", ylabel="training loss", yscale="log")
    ax.legend(frameon=False)
    _save(fig, "loss.png")


if __name__ == "__main__":
    commands = {"sampling": sampling, "smooth": smooth, "rollout": rollout, "loss": loss}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](*sys.argv[2:])
