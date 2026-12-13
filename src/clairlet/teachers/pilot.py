"""Stratified representative 20-record selector for teacher pilots."""

from __future__ import annotations

from collections import defaultdict

from clairlet.schemas.canonical import CanonicalRecord, VerificationTier


def select_representative_20(records: list[CanonicalRecord]) -> list[CanonicalRecord]:
    """Select 20 stratified independently verified (Gold + Silver) records spanning all families/types."""
    by_group: dict[str, list[CanonicalRecord]] = defaultdict(list)
    for rec in records:
        if rec.quarantined or rec.verification_tier not in {VerificationTier.GOLD, VerificationTier.SILVER}:
            continue
        key = rec.generator_family or rec.source_dataset
        by_group[key].append(rec)

    selected: list[CanonicalRecord] = []
    for fam in (
        "invoices_and_pos",
        "travel_reservations",
        "emails_and_requests",
        "tables_and_specs",
        "contracts_and_policies",
    ):
        pool = by_group.get(fam, [])
        en = [r for r in pool if r.language == "en"]
        pt = [r for r in pool if r.language == "pt"]
        picks = (en[:2] + pt[:1]) if (len(en) >= 2 and pt) else pool[:3]
        selected.extend(picks)

    selected.extend(by_group.get("tasksource/procedural-extraction", [])[:3])
    selected.extend(by_group.get("LocalLLaMA/typed-extraction", [])[:2])
    return selected[:20]
