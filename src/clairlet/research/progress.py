"""Lightweight console progress bar utility compatible with interactive and background logs."""

from __future__ import annotations

import sys
import time
from collections.abc import Iterable, Iterator
from typing import TypeVar

T = TypeVar("T")


def _fmt_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, s = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m{s:02d}s"
    hrs, m = divmod(mins, 60)
    return f"{hrs}h{m:02d}m"


def format_progress_line(
    step: int,
    total: int,
    elapsed_s: float,
    *,
    desc: str = "",
    bar_width: int = 24,
) -> str:
    """Render an ASCII/Unicode progress bar with percent, elapsed time, ETA, and rate."""
    safe_total = max(1, total)
    frac = min(1.0, max(0.0, step / safe_total))
    filled = int(round(frac * bar_width))
    bar = "\u2588" * filled + "\u2591" * (bar_width - filled)
    rate = step / max(1e-6, elapsed_s)
    eta_s = (safe_total - step) / max(1e-6, rate) if step > 0 and step < safe_total else 0.0
    prefix = f"[{desc}] " if desc else ""
    return (
        f"{prefix}[{bar}] {step}/{safe_total} ({frac * 100:5.1f}%) | "
        f"{_fmt_duration(elapsed_s)} elapsed | ETA {_fmt_duration(eta_s)} | {rate:.2f} it/s"
    )


def progress_iter(
    items: Iterable[T],
    *,
    desc: str,
    total: int | None = None,
    min_interval_s: float = 2.0,
    every: int | None = None,
    bar_width: int = 24,
) -> Iterator[T]:
    """Iterate over items while periodically flushing visual progress lines to stdout."""
    if total is None:
        try:
            total = len(items)  # type: ignore[arg-type]
        except TypeError:
            items = list(items)
            total = len(items)

    t0 = time.perf_counter()
    last_print = -1e9
    step_every = every if every is not None else max(1, total // 20)
    for idx, item in enumerate(items, start=1):
        yield item
        now = time.perf_counter()
        elapsed = now - t0
        should_print = (
            idx == 1
            or idx == total
            or idx % step_every == 0
            or (now - last_print) >= min_interval_s
        )
        if should_print:
            sys.stdout.write(
                format_progress_line(idx, total, elapsed, desc=desc, bar_width=bar_width) + "\n"
            )
            sys.stdout.flush()
            last_print = now
