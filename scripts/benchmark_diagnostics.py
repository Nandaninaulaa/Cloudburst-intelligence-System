#!/usr/bin/env python3
"""Measure local diagnostics overhead with diagnostics disabled vs enabled.

Run from the repository root:

    python scripts/benchmark_diagnostics.py

The benchmark uses only the Python standard library plus the in-repo
diagnostics module. It does not call weather APIs or load models.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.prediction.diagnostics import configure, reset_diagnostics, span  # noqa: E402


def _workload(iterations: int) -> None:
    total = 0
    for index in range(iterations):
        with span("benchmark.span", step=index % 7):
            total += index
    if total < 0:
        raise RuntimeError("unreachable guard to keep the loop from being optimized away")


def _time_workload(iterations: int, repeats: int) -> list:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        _workload(iterations)
        samples.append(time.perf_counter() - start)
    return samples


def measure(iterations: int = 20000, repeats: int = 7) -> dict:
    """Return disabled/enabled timings for the same span workload."""
    reset_diagnostics()
    configure(enabled=False)
    disabled = _time_workload(iterations, repeats)

    reset_diagnostics()
    configure(enabled=True, max_events=256, max_metric_keys=32)
    enabled = _time_workload(iterations, repeats)
    reset_diagnostics()

    disabled_median = statistics.median(disabled)
    enabled_median = statistics.median(enabled)
    overhead = enabled_median - disabled_median
    return {
        "iterations": iterations,
        "repeats": repeats,
        "disabled_median_s": disabled_median,
        "enabled_median_s": enabled_median,
        "overhead_s": overhead,
        "disabled_us_per_span": (disabled_median / iterations) * 1_000_000,
        "enabled_us_per_span": (enabled_median / iterations) * 1_000_000,
        "overhead_us_per_span": (overhead / iterations) * 1_000_000,
        "overhead_ratio": (
            enabled_median / disabled_median if disabled_median else float("inf")
        ),
    }


def format_report(result: dict) -> str:
    return "\n".join([
        "CloudBurst local diagnostics overhead",
        f"iterations: {result['iterations']}  repeats: {result['repeats']}",
        (
            "disabled median: "
            f"{result['disabled_median_s']:.6f}s "
            f"({result['disabled_us_per_span']:.3f} us/span)"
        ),
        (
            "enabled median:  "
            f"{result['enabled_median_s']:.6f}s "
            f"({result['enabled_us_per_span']:.3f} us/span)"
        ),
        (
            "overhead:        "
            f"{result['overhead_s']:.6f}s "
            f"({result['overhead_us_per_span']:.3f} us/span, "
            f"{result['overhead_ratio']:.2f}x)"
        ),
    ])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args(argv)
    print(format_report(measure(args.iterations, args.repeats)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
