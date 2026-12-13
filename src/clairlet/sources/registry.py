"""Pinned metadata, licensing, and schema profiles for upstream public datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SourceDatasetSpec:
    key: str
    repo_id: str
    revision: str
    license: str
    commercial_allowed: bool
    redistribution_allowed: bool
    share_alike: bool
    default_config: str
    splits: tuple[str, ...]
    label_provenance: str
    has_source_spans: bool
    known_limitations: str
    pilot_weight: float = 0.0


DATASET_SPECS: dict[str, SourceDatasetSpec] = {
    "tasksource/procedural-extraction": SourceDatasetSpec(
        key="tasksource-procedural",
        repo_id="tasksource/procedural-extraction",
        revision="96209870c704",
        license="MIT",
        commercial_allowed=True,
        redistribution_allowed=True,
        share_alike=False,
        default_config="business_document_extraction",
        splits=("train", "validation", "test"),
        label_provenance="Deterministic procedural world-state + executable solver with exact char spans.",
        has_source_spans=True,
        known_limitations="13 separate subset configs; template structure can cause leakage if split randomly.",
        pilot_weight=0.30,
    ),
    "tasksource/synthetic-extraction": SourceDatasetSpec(
        key="tasksource-synthetic",
        repo_id="tasksource/synthetic-extraction",
        revision="084a7cef1519",
        license="Apache-2.0",
        commercial_allowed=True,
        redistribution_allowed=True,
        share_alike=False,
        default_config="default",
        splits=("train", "validation", "test"),
        label_provenance="Synthetically generated domain documents with character-span extraction targets.",
        has_source_spans=True,
        known_limitations="LLM-assisted synthesis may contain occasional span boundary noise or paraphrase drift.",
        pilot_weight=0.25,
    ),
    "LiquidAI/structured-extraction": SourceDatasetSpec(
        key="liquidai-structured",
        repo_id="LiquidAI/structured-extraction",
        revision="8e75ddc465f0",
        license="Apache-2.0",
        commercial_allowed=True,
        redistribution_allowed=True,
        share_alike=False,
        default_config="default",
        splits=("train", "test", "test_unseen", "showcase"),
        label_provenance="JSON-schema extraction pairs across emails/notices/forms without explicit character spans.",
        has_source_spans=False,
        known_limitations="No character offsets in source rows; nested objects and nullables use JSON Schema syntax.",
        pilot_weight=0.25,
    ),
    "LocalLLaMA/typed-extraction": SourceDatasetSpec(
        key="localllama-typed",
        repo_id="LocalLLaMA/typed-extraction",
        revision="00fc13e7b8d1",
        license="CC-BY-SA-4.0",
        commercial_allowed=True,
        redistribution_allowed=True,
        share_alike=True,
        default_config="default",
        splits=("train", "test"),
        label_provenance="Converted public benchmarks (e.g. SQuAD2) + typed gold answers, alts, and spans.",
        has_source_spans=True,
        known_limitations="CC-BY-SA-4.0 share-alike applies to redistributed derivatives; fields/gold stored as JSON strings.",
        pilot_weight=0.15,
    ),
    "tasksource/tasksource-jev-typed-decisions": SourceDatasetSpec(
        key="tasksource-jev",
        repo_id="tasksource/tasksource-jev-typed-decisions",
        revision="8df2e5c9a33f",
        license="other (mixed per-row)",
        commercial_allowed=False,
        redistribution_allowed=False,
        share_alike=False,
        default_config="extraction",
        splits=("train", "validation", "test"),
        label_provenance="Harmonized NLP corpora (e.g. UD-EWT) mapped to typed extraction lists and spans.",
        has_source_spans=True,
        known_limitations="Mixed per-row licenses (some non-commercial / SA); check license & license_use per row before redistribution.",
        pilot_weight=0.05,
    ),
    "HiTZ/GuideX_pre-training_data": SourceDatasetSpec(
        key="hitz-guidex",
        repo_id="HiTZ/GuideX_pre-training_data",
        revision="852ff86658b1",
        license="Apache-2.0",
        commercial_allowed=True,
        redistribution_allowed=True,
        share_alike=False,
        default_config="default",
        splits=("train", "validation"),
        label_provenance="Python dataclass schema + instantiated GoLLIE-style entity objects over web text.",
        has_source_spans=False,
        known_limitations="Uses Python dataclass code syntax rather than JSON Schema; labels require AST/regex parsing.",
        pilot_weight=0.00,
    ),
}


def inspect_sources() -> list[dict[str, Any]]:
    """Return structured metadata summary for all registered public datasets."""
    rows: list[dict[str, Any]] = []
    for spec in DATASET_SPECS.values():
        rows.append(
            {
                "repo_id": spec.repo_id,
                "revision": spec.revision,
                "license": spec.license,
                "commercial_allowed": spec.commercial_allowed,
                "redistribution_allowed": spec.redistribution_allowed,
                "share_alike": spec.share_alike,
                "default_config": spec.default_config,
                "splits": list(spec.splits),
                "has_source_spans": spec.has_source_spans,
                "pilot_weight": spec.pilot_weight,
                "limitations": spec.known_limitations,
            }
        )
    return rows
