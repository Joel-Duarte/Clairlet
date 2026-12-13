"""Teacher model abstractions, spend guards, neuron ledger, and resumable annotation pipeline."""

from clairlet.teachers.base import (
    BaseTeacher,
    SpendGuard,
    SpendLimitError,
    TeacherSpec,
    compute_request_hash,
)
from clairlet.teachers.cloudflare import (
    CloudflareHostedTeacher,
    parse_workers_ai_clairic_response,
)
from clairlet.teachers.local_flash import LocalClairicFlashTeacher
from clairlet.teachers.mock import MockTeacher
from clairlet.teachers.neuron_budget import (
    CONSERVATIVE_DAILY_NEURON_BUDGET,
    DailyNeuronBudgetExhausted,
    SharedDailyNeuronLedger,
    compute_billed_neurons,
    estimate_daily_capacity,
    neuron_rate_per_million,
    verify_cloudflare_account_status,
)
from clairlet.teachers.pilot import select_representative_20
from clairlet.teachers.pipeline import AnnotationPipeline, AnnotationSummary

__all__ = [
    "AnnotationPipeline",
    "AnnotationSummary",
    "BaseTeacher",
    "CONSERVATIVE_DAILY_NEURON_BUDGET",
    "CloudflareHostedTeacher",
    "DailyNeuronBudgetExhausted",
    "LocalClairicFlashTeacher",
    "MockTeacher",
    "SharedDailyNeuronLedger",
    "SpendGuard",
    "SpendLimitError",
    "TeacherSpec",
    "compute_billed_neurons",
    "compute_request_hash",
    "estimate_daily_capacity",
    "neuron_rate_per_million",
    "parse_workers_ai_clairic_response",
    "select_representative_20",
    "verify_cloudflare_account_status",
]
