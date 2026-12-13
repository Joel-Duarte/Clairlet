"""Tests for teacher adapters, Cloudflare free-tier neuron ledger, multi-day resume, and response parsing."""

from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from clairlet.config import ClairletSettings, PathsConfig, SpendPolicyConfig, TeacherDefaultsConfig
from clairlet.generators import generate_batch
from clairlet.schemas import ValueStatus
from clairlet.teachers import (
    AnnotationPipeline,
    CloudflareHostedTeacher,
    LocalClairicFlashTeacher,
    MockTeacher,
    SharedDailyNeuronLedger,
    SpendLimitError,
    compute_billed_neurons,
    neuron_rate_per_million,
)


def test_resumable_mock_annotation_pipeline(tmp_path: Path) -> None:
    records = generate_batch(count=10, seed=7)
    pipeline = AnnotationPipeline(tmp_path)
    teacher = MockTeacher(seed=42, error_rate=0.2)

    s1 = pipeline.annotate(records, teacher)
    assert s1.executed_new == 10
    assert s1.already_attached == 0

    s2 = pipeline.annotate(records, teacher)
    assert s2.executed_new == 0
    assert s2.already_attached == 10
    assert all(len(r.teacher_runs) == 1 for r in records)

    fresh_records = generate_batch(count=10, seed=7)
    s3 = pipeline.annotate(fresh_records, teacher)
    assert s3.executed_new == 0
    assert s3.resumed_from_cache == 10
    assert all(len(r.teacher_runs) == 1 for r in fresh_records)


def test_cloudflare_spend_guard_and_neuron_pricing_dates() -> None:
    pre = datetime(2026, 11, 27, 20, 0, tzinfo=timezone.utc)
    post = datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc)
    assert neuron_rate_per_million("cloudflare-27b", pre) == 9091
    assert neuron_rate_per_million("cloudflare-27b", post) == 21818
    assert neuron_rate_per_million("cloudflare-flash-9b", post) == 9091
    assert compute_billed_neurons("cloudflare-27b", 1_000_000, pre) == 9091.0

    # Paid mode blocked unless explicitly allowed
    settings = ClairletSettings(
        paths=PathsConfig(cache_dir=Path("/tmp")),
        teachers=TeacherDefaultsConfig(
            spend_policy=SpendPolicyConfig(allow_paid_api=False, free_tier_only=False)
        ),
    )
    cf = CloudflareHostedTeacher("cloudflare-27b", settings)
    rec = generate_batch(count=1, seed=1)[0]
    dry = cf.predict(rec, dry_run=True)
    assert dry.raw_response["dry_run"] is True
    with pytest.raises(SpendLimitError):
        cf.predict(rec, dry_run=False)


def test_shared_neuron_ledger_graceful_stop_and_multiday_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAIRLET_CLOUDFLARE_ACCOUNT_ID", "acct_test")
    monkeypatch.setenv("CLAIRLET_CLOUDFLARE_API_TOKEN", "tok_test")

    current_day = [datetime(2026, 11, 27, 22, 0, tzinfo=timezone.utc)]
    # Small shared budget (50 neurons) so 1st request passes and 2nd stops cleanly
    ledger = SharedDailyNeuronLedger(tmp_path, daily_budget=50, clock=lambda: current_day[0])

    def handler(request: httpx.Request) -> httpx.Response:
        body = {
            "success": True,
            "result": {
                "answers": {
                    "vendor_name": {
                        "value": "Northwind Supply",
                        "confidence": 0.94,
                        "p_null": 0.02,
                        "span": [0, 7],
                    },
                    "purchase_order": {
                        "value": None,
                        "confidence": 0.88,
                        "p_null": 0.91,
                    },
                },
                "usage": {"state_tokens": 200, "schema_tokens": 100, "input_tokens": 600_000, "passes": 2},
                "truncated": False,
            },
        }
        return httpx.Response(200, json=body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = ClairletSettings(
        paths=PathsConfig(cache_dir=tmp_path),
        teachers=TeacherDefaultsConfig(
            spend_policy=SpendPolicyConfig(free_tier_only=True, daily_neuron_budget=50)
        ),
    )
    cf27 = CloudflareHostedTeacher("cloudflare-27b", settings, ledger=ledger, http_client=client)
    cf_flash = CloudflareHostedTeacher("cloudflare-flash-9b", settings, ledger=ledger, http_client=client)

    records = generate_batch(count=3, seed=5)
    # Adjust first record fields so vendor_name / purchase_order exist on record[0]
    from clairlet.generators import DEFAULT_REGISTRY, GeneratorConfig

    inv_records = [
        DEFAULT_REGISTRY.get("invoices_and_pos").generate_one(GeneratorConfig(seed=50 + i))
        for i in range(3)
    ]
    pipeline = AnnotationPipeline(tmp_path)

    # Day 1: 1st request consumes 5454.6 neurons (>10 budget remaining -> stops before 2nd!)
    s_day1 = pipeline.annotate(inv_records, cf27, concurrency=1)
    assert s_day1.executed_new == 1
    assert s_day1.stopped_for_daily_budget is True
    assert ledger.get_today().total_neurons > 5000

    # Calling Flash on the SAME UTC day also respects shared budget and stops immediately
    s_flash_same_day = pipeline.annotate(inv_records[1:], cf_flash, concurrency=1)
    assert s_flash_same_day.executed_new == 0
    assert s_flash_same_day.stopped_for_daily_budget is True

    # Verify raw response & parsed fields preserved on record 0
    run0 = inv_records[0].teacher_runs[0]
    assert run0.input_tokens == 600_000
    assert run0.billed_neurons == 5454.6
    assert run0.predictions["vendor_name"].confidence == 0.94
    assert run0.predictions["purchase_order"].status == ValueStatus.EXPLICIT_NULL
    assert run0.raw_response["result"]["usage"]["passes"] == 2

    # Advance to next UTC day (00:00 UTC reset): resumes with 0 duplicate requests on record 0!
    current_day[0] = datetime(2026, 11, 28, 0, 5, tzinfo=timezone.utc)
    s_day2 = pipeline.annotate(inv_records[:2], cf27, concurrency=1)
    assert s_day2.already_attached == 1
    assert s_day2.executed_new == 1
    assert len(records) == 3


def test_concurrent_in_flight_neuron_reservation(tmp_path: Path) -> None:
    import concurrent.futures

    from clairlet.teachers import DailyNeuronBudgetExhausted

    # Budget allows ~2 reservations of 500k tokens (~4545.5 neurons each -> 9091 > 9000 -> max 1!)
    ledger = SharedDailyNeuronLedger(
        tmp_path,
        daily_budget=9000,
        clock=lambda: datetime(2026, 11, 27, 21, 0, tzinfo=timezone.utc),
    )

    def try_reserve() -> bool:
        try:
            ledger.reserve_in_flight("cloudflare-27b", 550_000)  # ~5000 neurons each
            return True
        except DailyNeuronBudgetExhausted:
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: try_reserve(), range(4)))
    assert sum(results) == 1


def test_build_clairic_payload_forwards_duration_and_compute_units() -> None:
    from clairlet.generators import DEFAULT_REGISTRY, GeneratorConfig
    from clairlet.teachers.base import build_clairic_payload

    travel_rec = DEFAULT_REGISTRY.get("travel_reservations").generate_one(GeneratorConfig(seed=4204))
    payload = build_clairic_payload(travel_rec, "@cf/cloudflare/clairic")
    assert payload["fields"]["trip_duration_days"]["unit"] == "days"
    assert payload["fields"]["trip_duration_days"]["integer"] is True


def test_local_flash_dry_run_vram_estimate() -> None:
    rec = generate_batch(count=2, seed=3)
    local = LocalClairicFlashTeacher()
    est = local.dry_run_estimate(rec)
    assert est["verified_w4a16_peak_vram_mib"] > 12288
    assert est["fits_rtx3060_12gb_without_offload"] is False
    assert "stuchapin/Clairic-Flash-W4A16-AutoRound" in est["quantized_candidate_with_head"]
