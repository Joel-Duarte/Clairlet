"""Clairlet Forge v2 — Hard structured generation suite targeting Phase 4 validation weaknesses."""

from __future__ import annotations

from clairlet.generators.base import GeneratorRegistry
from clairlet.generators.v2.abstention_hard import AbstentionHardGenerator
from clairlet.generators.v2.computation_hard import ComputationHardGenerator
from clairlet.generators.v2.generalization_hard import GeneralizationHardGenerator
from clairlet.generators.v2.lists_objects_hard import ListsObjectsHardGenerator
from clairlet.generators.v2.numerical_hard import NumericalHardGenerator
from clairlet.generators.v2.temporal_hard import TemporalHardGenerator
from clairlet.schemas.canonical import CanonicalRecord

V2_REGISTRY = GeneratorRegistry()
for _cls in (
    NumericalHardGenerator,
    TemporalHardGenerator,
    ComputationHardGenerator,
    AbstentionHardGenerator,
    ListsObjectsHardGenerator,
    GeneralizationHardGenerator,
):
    V2_REGISTRY.register(_cls())


def generate_v2_batch(
    count: int = 1000,
    seed: int = 200000,
    languages: tuple[str, ...] = ("en", "pt"),
) -> list[CanonicalRecord]:
    """Generate a Forge v2 batch with source_revision='forge-2.0.0'."""
    records = V2_REGISTRY.generate_batch(count=count, seed=seed, languages=languages)
    for rec in records:
        rec.source_revision = "forge-2.0.0"
        rec.record_id = rec.record_id.replace("forge::", "forge_v2::", 1)
        rec.source_record_id = rec.record_id
        rec.provenance["forge_version"] = "2.0.0"
    return records


__all__ = [
    "AbstentionHardGenerator",
    "ComputationHardGenerator",
    "GeneralizationHardGenerator",
    "ListsObjectsHardGenerator",
    "NumericalHardGenerator",
    "TemporalHardGenerator",
    "V2_REGISTRY",
    "generate_v2_batch",
]
