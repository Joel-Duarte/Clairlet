"""Phase 17 exact-token schedule construction and admission manifest verification.

Selectively integrated from independent research (`research/surgery@72f376a`,
`scripts/surgery/phase16_mixtures.py`), preserving deterministic exact-token
matching by field type, observability status, and language across paired arms.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PHASE17_SEEDS: tuple[int, ...] = (17017, 17018, 17019)
PHASE17_MILESTONE_TOKENS: int = 6000
PHASE17_MILESTONES: tuple[int, ...] = (6000, 12000, 18000, 24000)
PHASE17_UPDATES_PER_MILESTONE: int = 75
PHASE17_TOTAL_UPDATES: int = PHASE17_UPDATES_PER_MILESTONE * len(PHASE17_MILESTONES)
PHASE17_TYPES: tuple[str, ...] = (
    "text",
    "number",
    "date",
    "time",
    "duration",
    "boolean",
    "enum",
    "object",
    "list",
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    """Stable unique slot identifier `(record_id, field_name)`."""
    return str(row["record_id"]), str(row["field_name"])


def read_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    """Read newline-delimited JSON objects."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def token_sum(rows: list[dict[str, Any]]) -> int:
    """Sum exact supervised tokens (value + closing brace + EOS) over rows."""
    return sum(int(row["supervised_tokens"]) for row in rows)


def type_status(row: dict[str, Any]) -> tuple[str, str]:
    """Return `(field_type, effective_status)` splitting present booleans into `true`/`false`."""
    status = str(row["expected_status"])
    if row["field_type"] == "boolean" and status == "present":
        status = str(row["expected_value"]).lower()
    return str(row["field_type"]), status


def take_exact(
    rows: list[dict[str, Any]],
    target: int,
    rng: random.Random,
    spent: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Select an exact sum of whole completion lengths without cycling the input."""
    available = [row for row in rows if row_key(row) not in spent]
    rng.shuffle(available)
    possible = 1
    mask = (1 << (target + 1)) - 1
    previous: dict[int, tuple[int, dict[str, Any]]] = {}
    for row in available:
        weight = int(row["supervised_tokens"])
        if weight <= 0:
            raise ValueError(f"Zero-weight row in schedule input: {row_key(row)}")
        added = ((possible << weight) & mask) & ~possible
        possible |= added
        while added:
            bit = added & -added
            total = bit.bit_length() - 1
            previous[total] = (total - weight, row)
            added ^= bit
        if target in previous:
            break
    chosen: list[dict[str, Any]] = []
    remaining = target
    while remaining:
        if remaining not in previous:
            raise ValueError(f"No exact subset for {target} supervised tokens")
        remaining, row = previous[remaining]
        chosen.append(row)
        spent.add(row_key(row))
    return chosen


def reserve_typed(
    rows: list[dict[str, Any]],
    rng: random.Random,
    spent: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Reserve guaranteed per-milestone coverage across all 9 field types and boolean polarities."""
    reserve: list[dict[str, Any]] = []
    keys = [(kind, "present") for kind in PHASE17_TYPES if kind != "boolean"] + [
        ("boolean", "true"),
        ("boolean", "false"),
        ("boolean", "missing"),
    ]
    for key in keys:
        eligible = [r for r in rows if type_status(r) == key and row_key(r) not in spent]
        amount = {"true": 12, "false": 12, "missing": 5}.get(key[1], 1)
        chosen = rng.sample(eligible, amount)
        reserve.extend(chosen)
        spent.update(map(row_key, chosen))
    return reserve


def text_cell(rows: list[dict[str, Any]], language: str, status: str) -> list[dict[str, Any]]:
    """Filter text rows matching a specific language and observability status."""
    return [
        r
        for r in rows
        if r["field_type"] == "text"
        and r["language"] == language
        and r["expected_status"] == status
    ]


def interleave(
    common: list[dict[str, Any]],
    replacement: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Distribute replacement rows evenly by supervised tokens while preserving common order."""
    result: list[dict[str, Any]] = []
    offset = 0
    replacement_elapsed = 0
    replacement_total = token_sum(replacement)
    common_total = token_sum(common)
    common_elapsed = 0
    for row in common:
        while (
            offset < len(replacement)
            and replacement_elapsed * common_total <= common_elapsed * replacement_total
        ):
            result.append(replacement[offset])
            replacement_elapsed += int(replacement[offset]["supervised_tokens"])
            offset += 1
        result.append(row)
        common_elapsed += int(row["supervised_tokens"])
    result.extend(replacement[offset:])
    return result


def update_boundaries(
    rows: list[dict[str, Any]],
    *,
    milestone_tokens: int = PHASE17_MILESTONE_TOKENS,
    updates_per_milestone: int = PHASE17_UPDATES_PER_MILESTONE,
) -> list[int]:
    """Partition a milestone block into exact 1-based inclusive ending row indexes per update."""
    if token_sum(rows) != milestone_tokens:
        raise ValueError("Update plan requires a complete milestone")
    boundaries: list[int] = []
    running = 0
    for index, row in enumerate(rows, 1):
        running += int(row["supervised_tokens"])
        threshold = (len(boundaries) + 1) * milestone_tokens // updates_per_milestone
        if running >= threshold:
            boundaries.append(index)
    if len(boundaries) != updates_per_milestone or boundaries[-1] != len(rows):
        raise ValueError(
            f"Could not partition milestone into {updates_per_milestone} nonempty optimizer steps"
        )
    return boundaries


def slice_update_batches(
    rows: list[dict[str, Any]],
    end_rows: list[int],
) -> list[list[dict[str, Any]]]:
    """Slice a milestone's ordered rows into contiguous optimizer-update batches."""
    if not end_rows:
        raise ValueError("optimizer_update_end_rows cannot be empty")
    if end_rows[-1] != len(rows):
        raise ValueError(
            f"Final update boundary {end_rows[-1]} does not match row count {len(rows)}"
        )
    batches: list[list[dict[str, Any]]] = []
    start = 0
    for end in end_rows:
        if end <= start:
            raise ValueError(f"Non-increasing optimizer update boundary: {start} -> {end}")
        batches.append(rows[start:end])
        start = end
    return batches


def matched_primary(
    synthetic: list[dict[str, Any]],
    natural: list[dict[str, Any]],
    seed: int,
) -> dict[str, list[list[dict[str, Any]]]]:
    """Construct matched 4x6,000-token A (synthetic-only) and C (natural substitution) schedules."""
    rng = random.Random(seed)
    spent_synthetic: set[tuple[str, str]] = set()
    spent_natural: set[tuple[str, str]] = set()
    swapped: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
    for _ in range(4):
        old = take_exact(text_cell(synthetic, "en", "present"), 432, rng, spent_synthetic)
        old += take_exact(text_cell(synthetic, "en", "missing"), 18, rng, spent_synthetic)
        new = take_exact(text_cell(natural, "en", "present"), 432, rng, spent_natural)
        new += take_exact(text_cell(natural, "en", "missing"), 18, rng, spent_natural)
        swapped.append((old, new))

    arms: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    reserved = [reserve_typed(synthetic, rng, spent_synthetic) for _ in swapped]
    for (old, new), common in zip(swapped, reserved, strict=True):
        common += take_exact(
            synthetic, PHASE17_MILESTONE_TOKENS - 450 - token_sum(common), rng, spent_synthetic
        )
        rng.shuffle(common)
        for arm, replacement in (("A", old), ("C", new)):
            schedule = interleave(common, replacement)
            if token_sum(schedule) != PHASE17_MILESTONE_TOKENS:
                raise ValueError(f"Token target drifted in arm {arm}")
            arms[arm].append(schedule)
    return arms


def family_cap(rows: list[dict[str, Any]], count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Cap rows per family key after shuffling."""
    ranked = list(rows)
    rng.shuffle(ranked)
    seen: Counter[str] = Counter()
    capped: list[dict[str, Any]] = []
    for row in ranked:
        family = str(row["family_key"])
        if seen[family] < count:
            capped.append(row)
            seen[family] += 1
    return capped


def matched_multilingual(
    synthetic: list[dict[str, Any]],
    natural: list[dict[str, Any]],
    provisional: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Construct deferred D/E comparison pools (kept non-training-ready)."""
    rng = random.Random(PHASE17_SEEDS[0])
    english = [r for r in synthetic if r["language"] == "en"]
    spent_synthetic: set[tuple[str, str]] = set()
    shared = reserve_typed(english, rng, spent_synthetic)
    shared += take_exact(english, 12000 - token_sum(shared), rng, spent_synthetic)
    spent_natural: set[tuple[str, str]] = set()
    present = family_cap(text_cell(natural, "en", "present"), 12, rng)
    english_shared = take_exact(present, 6000, rng, spent_natural)
    english_extra = take_exact(present, 6000, rng, spent_natural)
    other_languages = sorted({str(r["language"]) for r in provisional} - {"en"})
    if len(other_languages) != 8:
        raise ValueError("Expected the eight Phase 16 non-English candidate languages")
    multilingual: list[dict[str, Any]] = []
    spent_provisional: set[tuple[str, str]] = set()
    for lang in other_languages:
        rows = family_cap(text_cell(provisional, lang, "present"), 3, rng)
        multilingual += take_exact(rows, 750, rng, spent_provisional)
    return {
        "D": shared + english_shared + english_extra,
        "E": shared + english_shared + multilingual,
    }


def tiny_fixture(
    synthetic: list[dict[str, Any]],
    natural: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Construct the frozen 27-slot tiny-overfit fixture spanning all 9 types and key statuses."""
    rng = random.Random(PHASE17_SEEDS[0])
    rows: list[dict[str, Any]] = []
    for kind in PHASE17_TYPES:
        if kind == "text":
            rows.extend(rng.sample(text_cell(natural, "en", "present"), 1))
            rows.extend(rng.sample(text_cell(natural, "en", "missing"), 1))
            rows.extend(rng.sample(text_cell(synthetic, "en", "present"), 1))
        elif kind == "boolean":
            for state in ("true", "false", "missing"):
                rows.extend(rng.sample([r for r in synthetic if type_status(r) == (kind, state)], 1))
        else:
            rows.extend(rng.sample([r for r in synthetic if type_status(r) == (kind, "present")], 3))
    rng.shuffle(rows)
    return rows


def summarize_pool(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize row counts, supervised/prompt tokens, families, and type/status/source breakdown."""
    result: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        kind, state = type_status(row)
        for key in (
            f"type_language_status/{kind}/{row['language']}/{state}",
            f"type_status/{kind}/{state}",
            f"source/{row['source_dataset']}",
        ):
            result[key]["rows"] += 1
            result[key]["supervised_tokens"] += int(row["supervised_tokens"])
            result[key]["prompt_tokens"] += int(row["prompt_tokens"])
    return {
        "rows": len(rows),
        "unique_slots": len({row_key(r) for r in rows}),
        "supervised_tokens_including_eos": token_sum(rows),
        "prompt_tokens": sum(int(row["prompt_tokens"]) for row in rows),
        "families": len({row["family_key"] for row in rows}),
        "natural_document_families": len(
            {
                row["family_key"]
                for row in rows
                if row["source_dataset"] in {"rajpurkar/squad_v2", "google-research-datasets/tydiqa"}
            }
        ),
        "breakdown": {k: dict(v) for k, v in sorted(result.items())},
    }


def distribution_by_type_status_language(
    rows: list[dict[str, Any]],
) -> Counter[tuple[str, str, str]]:
    """Aggregate supervised tokens by `(field_type, effective_status, language)`."""
    totals: Counter[tuple[str, str, str]] = Counter()
    for row in rows:
        totals[(*type_status(row), str(row["language"]))] += int(row["supervised_tokens"])
    return totals
