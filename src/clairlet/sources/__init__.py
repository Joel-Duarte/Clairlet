"""Public extraction dataset registry and ingestion adapters."""

from clairlet.sources.adapters import (
    ADAPTER_REGISTRY,
    GuideXAdapter,
    LiquidAIStructuredAdapter,
    LocalLlamaTypedAdapter,
    TasksourceJevAdapter,
    TasksourceProceduralAdapter,
    TasksourceSyntheticAdapter,
    ingest_expanded_sources,
    ingest_pilot_sources,
)
from clairlet.sources.base import BaseSourceAdapter, IngestionResult
from clairlet.sources.registry import DATASET_SPECS, SourceDatasetSpec, inspect_sources

__all__ = [
    "ADAPTER_REGISTRY",
    "BaseSourceAdapter",
    "DATASET_SPECS",
    "GuideXAdapter",
    "IngestionResult",
    "LiquidAIStructuredAdapter",
    "LocalLlamaTypedAdapter",
    "SourceDatasetSpec",
    "TasksourceJevAdapter",
    "TasksourceProceduralAdapter",
    "TasksourceSyntheticAdapter",
    "ingest_expanded_sources",
    "ingest_pilot_sources",
    "inspect_sources",
]
