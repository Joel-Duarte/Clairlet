"""Clairlet Phase 19 Parallel Dataset Factory & Forge v2 package.

Frozen canonical data interface (`schema.py`, `contracts.py`) shared across:
- `external/`: Sub-agent A external dataset acquisition & conversion
- `forge_v2/`: Sub-agent B procedural world-state synthetic dataset engine
- `qa/`: Sub-agent C independent quality assurance, verification, and admission
- `registry.py`, `sampler.py`: Agent 1 unified streaming registry and balanced sampler
"""

from __future__ import annotations

from clairlet.data_factory.schema import (
    ADMISSION_TIERS,
    ANNOTATION_PROVENANCES,
    OBSERVABILITY_STATES,
    PARTITION_ROLES,
    PHASE19_SCHEMA_VERSION,
    RESERVOIR_CATEGORIES,
    SEMANTIC_SKILLS,
    SUPPORTED_FIELD_TYPES,
    TRAINING_COMPATIBLE_OBSERVABILITY,
    Phase19SlotRecord,
    infer_observability_state,
)

__all__ = [
    "ADMISSION_TIERS",
    "ANNOTATION_PROVENANCES",
    "OBSERVABILITY_STATES",
    "PARTITION_ROLES",
    "PHASE19_SCHEMA_VERSION",
    "RESERVOIR_CATEGORIES",
    "SEMANTIC_SKILLS",
    "SUPPORTED_FIELD_TYPES",
    "TRAINING_COMPATIBLE_OBSERVABILITY",
    "Phase19SlotRecord",
    "infer_observability_state",
]
