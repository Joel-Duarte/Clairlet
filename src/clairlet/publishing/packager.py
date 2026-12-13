"""Licensing-aware dataset packaging and dry-run publication checks (never uploads externally)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field

from clairlet.constants import ATTRIBUTION_TEXT, DATASET_NAME
from clairlet.schemas.canonical import CanonicalRecord


class PublishDryRunReport(BaseModel):
    dataset_name: str
    dry_run: bool = True
    external_upload_performed: bool = False
    total_records: int
    full_redistribution_eligible: int
    share_alike_cc_by_sa_records: int
    annotation_only_restricted_records: int
    quarantined_excluded: int
    licenses_breakdown: dict[str, int] = Field(default_factory=dict)
    generated_card_path: str


def prepare_publish_dry_run(
    records: list[CanonicalRecord], artifacts_dir: Path
) -> PublishDryRunReport:
    """Validate licensing/redistribution rules and write a draft dataset card locally."""
    licenses: Counter[str] = Counter()
    full_ok = 0
    sa_count = 0
    ann_only = 0
    quarantined = 0

    for rec in records:
        if rec.quarantined:
            quarantined += 1
            continue
        licenses[rec.source_license] += 1
        if not rec.redistribution_allowed:
            ann_only += 1
        elif "cc-by-sa" in rec.source_license.lower():
            sa_count += 1
        else:
            full_ok += 1

    card_path = artifacts_dir / "DRAFT_DATASET_CARD.md"
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_text = (
        f"# {DATASET_NAME} (Provisional Staging Draft)\n\n"
        f"> {ATTRIBUTION_TEXT}\n\n"
        "## Summary\n"
        f"- Total records inspected: {len(records)}\n"
        f"- Permissive full redistribution (MIT / Apache-2.0): {full_ok}\n"
        f"- Share-Alike (CC-BY-SA-4.0): {sa_count}\n"
        f"- Annotation-only (restricted source text): {ann_only}\n"
        f"- Quarantined / rejected excluded: {quarantined}\n\n"
        "## License Breakdown\n"
        + "\n".join(f"- `{k}`: {v}" for k, v in sorted(licenses.items()))
        + "\n\n*Dry-run only: no external repository or Hugging Face dataset was published.*\n"
    )
    card_path.write_text(card_text, encoding="utf-8")

    return PublishDryRunReport(
        dataset_name=DATASET_NAME,
        total_records=len(records),
        full_redistribution_eligible=full_ok,
        share_alike_cc_by_sa_records=sa_count,
        annotation_only_restricted_records=ann_only,
        quarantined_excluded=quarantined,
        licenses_breakdown=dict(licenses),
        generated_card_path=str(card_path),
    )
