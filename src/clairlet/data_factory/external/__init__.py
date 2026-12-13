"""Clairlet Phase 19 External Dataset Acquisition and Conversion package (Sub-agent A)."""

from __future__ import annotations

from clairlet.data_factory.external.boolq import (
    BOOLQ_DATASET,
    BOOLQ_REVISION,
    convert_boolq_records,
)
from clairlet.data_factory.external.common import (
    ExternalSourceResult,
    HistoricalEvalScreen,
    SourceConversionStats,
)
from clairlet.data_factory.external.cord_v2 import (
    CORD_DATASET,
    CORD_REVISION,
    convert_cord_v2_records,
    parse_receipt_number,
    reconstruct_receipt_text,
)
from clairlet.data_factory.external.drop import (
    DROP_DATASET,
    DROP_REVISION,
    convert_drop_records,
)
from clairlet.data_factory.external.extract0_guidex import (
    EXTRACT0_DATASET,
    EXTRACT0_REVISION,
    GUIDEX_DATASET,
    GUIDEX_REVISION,
    convert_extract0_records,
    convert_guidex_records,
    parse_guidex_dataclass_schema,
    parse_guidex_labels_ast,
)
from clairlet.data_factory.external.pipeline import (
    ALL_EXTERNAL_SOURCES,
    apply_contract_verification,
    run_external_pipeline,
)
from clairlet.data_factory.external.specialized import (
    CONTRACTNLI_DATASET,
    CONTRACTNLI_REVISION,
    MULTISPANQA_DATASET,
    MULTISPANQA_REVISION,
    QASPER_DATASET,
    QASPER_REVISION,
    TIMEQA_DATASET,
    TIMEQA_REVISION,
    build_preserved_quarantine_results,
    convert_multispanqa_records,
    convert_qasper_records,
    convert_squad_v2_local,
    convert_timeqa_records,
    convert_tydiqa_local,
    detokenize_bio_tokens,
    repair_tydi_offset,
)

__all__ = [
    "ALL_EXTERNAL_SOURCES",
    "BOOLQ_DATASET",
    "BOOLQ_REVISION",
    "CONTRACTNLI_DATASET",
    "CONTRACTNLI_REVISION",
    "CORD_DATASET",
    "CORD_REVISION",
    "DROP_DATASET",
    "DROP_REVISION",
    "EXTRACT0_DATASET",
    "EXTRACT0_REVISION",
    "GUIDEX_DATASET",
    "GUIDEX_REVISION",
    "MULTISPANQA_DATASET",
    "MULTISPANQA_REVISION",
    "QASPER_DATASET",
    "QASPER_REVISION",
    "TIMEQA_DATASET",
    "TIMEQA_REVISION",
    "ExternalSourceResult",
    "HistoricalEvalScreen",
    "SourceConversionStats",
    "apply_contract_verification",
    "build_preserved_quarantine_results",
    "convert_boolq_records",
    "convert_cord_v2_records",
    "convert_drop_records",
    "convert_extract0_records",
    "convert_guidex_records",
    "convert_multispanqa_records",
    "convert_qasper_records",
    "convert_squad_v2_local",
    "convert_timeqa_records",
    "convert_tydiqa_local",
    "detokenize_bio_tokens",
    "parse_guidex_dataclass_schema",
    "parse_guidex_labels_ast",
    "parse_receipt_number",
    "reconstruct_receipt_text",
    "repair_tydi_offset",
    "run_external_pipeline",
]
