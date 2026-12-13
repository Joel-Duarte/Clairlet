"""Dataset deduplication, leakage-free splitting, Qwen tokenizer stats, and training views."""

from clairlet.preparation.dedup import DedupReport, analyze_duplicates
from clairlet.preparation.formatters import (
    export_all_splits,
    format_clairic_field_prompt,
    to_distillation,
    to_field_level,
    to_head_targets,
    to_sft,
)
from clairlet.preparation.splitting import (
    EVAL_ONLY_DATASETS,
    LeakageAuditReport,
    assign_splits,
    check_split_leakage,
)
from clairlet.preparation.tokenizer_stats import (
    TokenizerStatsReport,
    compute_tokenizer_stats,
    load_qwen_tokenizer,
)

__all__ = [
    "DedupReport",
    "EVAL_ONLY_DATASETS",
    "LeakageAuditReport",
    "TokenizerStatsReport",
    "analyze_duplicates",
    "assign_splits",
    "check_split_leakage",
    "compute_tokenizer_stats",
    "export_all_splits",
    "format_clairic_field_prompt",
    "load_qwen_tokenizer",
    "to_distillation",
    "to_field_level",
    "to_head_targets",
    "to_sft",
]
