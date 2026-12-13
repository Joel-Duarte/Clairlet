"""CPU-only audits for native-head supervision contracts.

Checks Phase46 evidence against tokenizer offsets and summarizes labels. It
does not infer negatives, adjudicate rights, or train.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Protocol


class OffsetTokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> Any: ...


DEFAULT_TOKENIZER = Path.home() / ".cache/clairlet-phase34/C-text/tokenizer.json"
EXPECTED_TOKENIZER_SHA256 = "a5cd9732badce41de57e6efce8302930ded1c1188c5f81feb2bd6c24c4a1941f"


def span_token_alignment(
    document: str, span: tuple[int, int], offsets: list[tuple[int, int]]
) -> dict[str, Any]:
    """Report exact boundary alignment and non-whitespace token coverage."""
    start, end = span
    if start < 0 or end <= start or end > len(document):
        raise ValueError("invalid character span")
    active = [(a, b) for a, b in offsets if b > a and a < end and b > start]
    covered = {position for a, b in active for position in range(max(a, start), min(b, end))}
    required = {i for i in range(start, end) if not document[i].isspace()}
    return {
        "exact_token_boundaries": any(a == start for a, _ in offsets)
        and any(b == end for _, b in offsets),
        "all_nonspace_chars_covered": required <= covered,
        "overlapping_token_indices": [
            i for i, (a, b) in enumerate(offsets) if b > a and a < end and b > start
        ],
    }


def _encoded_offsets(tokenizer: OffsetTokenizer, text: str) -> list[tuple[int, int]]:
    encoded = tokenizer.encode(text, add_special_tokens=False)
    return [(int(a), int(b)) for a, b in encoded.offsets]


def audit_rows(
    rows: list[dict[str, Any]],
    tokenizer: OffsetTokenizer,
    *,
    ambiguous_rows: list[dict[str, Any]] | None = None,
    folds: int = 5,
) -> dict[str, Any]:
    """Summarize labels; ambiguous rows are not converted to negatives."""
    if folds < 2:
        raise ValueError("folds must be at least 2")
    families = sorted({str(r.get("source_family", "")) for r in rows if r.get("source_family")})
    if not families:
        raise ValueError("no source_family values")
    ordered = sorted(families, key=lambda x: hashlib.sha256(x.encode()).hexdigest())
    fold_families = [ordered[i::folds] for i in range(folds)]
    family_to_fold = {family: i for i, group in enumerate(fold_families) for family in group}

    statuses = Counter(str(r.get("status", "unlabeled")) for r in rows)
    field_types = Counter(str(r.get("field_type", "unknown")) for r in rows)
    list_cardinality: Counter[int] = Counter()
    alignment = Counter()
    list_order_violations = 0
    span_count = 0
    explicit_hard_negative = 0
    list_alignment_mismatches = 0
    rights_approved = 0
    rights_unresolved = 0
    license_rows: Counter[str] = Counter()

    for row in rows:
        license_rows[str(row.get("license", "unknown"))] += 1
        approved = (
            row.get("training_rights_approved") is True
            or row.get("rights_eligibility") == "approved"
        )
        rights_approved += int(approved)
        rights_unresolved += int(not approved)
        explicit_hard_negative += int(row.get("label_role") == "hard_negative")
        document = row.get("document", "")
        spans = row.get("evidence", [])
        value = row.get("value")
        if row.get("status") == "present" and isinstance(spans, list):
            offsets = _encoded_offsets(tokenizer, document)
            prev_end = -1
            for raw in spans:
                if not isinstance(raw, (list, tuple)) or len(raw) != 2:
                    continue
                start, end = int(raw[0]), int(raw[1])
                span_count += 1
                result = span_token_alignment(document, (start, end), offsets)
                alignment["token_boundary_exact"] += int(result["exact_token_boundaries"])
                alignment["token_overlap_covered"] += int(result["all_nonspace_chars_covered"])
                alignment["span_count"] += 1
                if start < prev_end:
                    list_order_violations += 1
                prev_end = end
            if row.get("field_type") == "list" and isinstance(value, list):
                list_cardinality[len(value)] += 1
                list_alignment_mismatches += int(len(value) != len(spans))

    return {
        "rows": len(rows),
        "source_families": len(families),
        "fold_family_counts": [len(x) for x in fold_families],
        "family_to_fold": family_to_fold,
        "status_counts": dict(statuses),
        "quarantined_ambiguous_rows": len(ambiguous_rows or []),
        "field_type_counts": dict(field_types),
        "list_cardinality_rows": {str(k): v for k, v in sorted(list_cardinality.items())},
        "list_rows_over_16": sum(v for k, v in list_cardinality.items() if k > 16),
        "evidence_span_count": span_count,
        "token_alignment": dict(alignment),
        "source_order_violations": list_order_violations,
        "list_value_evidence_count_mismatches": list_alignment_mismatches,
        "explicit_hard_negative_rows": explicit_hard_negative,
        "unlabeled_candidates_are_negatives": False,
        "rights_approved_rows": rights_approved,
        "rights_unresolved_rows": rights_unresolved,
        "license_row_counts": dict(license_rows),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified", type=Path, default=Path("data/phase46/reservoir/verified.jsonl"))
    parser.add_argument("--ambiguous", type=Path, default=Path("data/phase46/reservoir/ambiguous.jsonl"))
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    digest = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    if digest != EXPECTED_TOKENIZER_SHA256:
        raise SystemExit(f"unexpected tokenizer SHA-256: {digest}")
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    result = audit_rows(
        _read_jsonl(args.verified),
        tokenizer,
        ambiguous_rows=_read_jsonl(args.ambiguous),
        folds=args.folds,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
