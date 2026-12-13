"""Deterministic tests for Cloudflare neuron pricing and ledger dates."""

from datetime import datetime, timezone
from pathlib import Path

import httpx

from clairlet.config import (
    ClairletSettings,
    PathsConfig,
    SpendPolicyConfig,
    TeacherDefaultsConfig,
    load_settings,
)
from clairlet.generators import DEFAULT_REGISTRY, GeneratorConfig
from clairlet.teachers import (
    CONSERVATIVE_DAILY_NEURON_BUDGET,
    CloudflareHostedTeacher,
    SharedDailyNeuronLedger,
)
from clairlet.teachers.neuron_budget import (
    compute_billed_neurons,
    estimate_daily_capacity,
    neuron_rate_per_million,
)


def test_ledger_clock_is_utc_and_prices_at_its_date(tmp_path: Path) -> None:
    promo_time = datetime(2026, 11, 27, 22, 0, tzinfo=timezone.utc)
    ledger = SharedDailyNeuronLedger(tmp_path, clock=lambda: promo_time)

    assert ledger.now_utc() == promo_time
    assert neuron_rate_per_million("cloudflare-27b", ledger.now_utc()) == 9091


def test_default_ledger_budget_preserves_two_thousand_neurons(monkeypatch) -> None:
    assert CONSERVATIVE_DAILY_NEURON_BUDGET == 8_000
    assert 10_000 - CONSERVATIVE_DAILY_NEURON_BUDGET == 2_000
    settings = ClairletSettings()
    assert settings.teachers.spend_policy.daily_neuron_budget == 8_000
    monkeypatch.delenv("CLAIRLET_DAILY_NEURON_BUDGET", raising=False)
    assert load_settings().teachers.spend_policy.daily_neuron_budget == 8_000
    estimates = estimate_daily_capacity(avg_billed_tokens_per_req=200_000)
    assert estimates["cloudflare-27b_standard_post_2026_12_01"][
        "max_requests_per_day_at_8000"
    ] == 1
    override = estimate_daily_capacity(
        avg_billed_tokens_per_req=200_000,
        daily_budget=9_000,
    )
    assert override["cloudflare-27b_standard_post_2026_12_01"][
        "max_requests_per_day_at_9000"
    ] == 2


def test_cloudflare_teacher_billed_neurons_use_ledger_clock(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("CLAIRLET_CLOUDFLARE_ACCOUNT_ID", "acct_test")
    monkeypatch.setenv("CLAIRLET_CLOUDFLARE_API_TOKEN", "tok_test")
    promo_time = datetime(2026, 11, 27, 22, 0, tzinfo=timezone.utc)
    ledger = SharedDailyNeuronLedger(tmp_path, daily_budget=10_000, clock=lambda: promo_time)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "result": {
                    "answers": {},
                    "usage": {
                        "input_tokens": 600_000,
                        "passes": 2,
                    },
                }
            },
        )

    settings = ClairletSettings(
        paths=PathsConfig(cache_dir=tmp_path),
        teachers=TeacherDefaultsConfig(
            spend_policy=SpendPolicyConfig(
                free_tier_only=True,
                daily_neuron_budget=10_000,
            )
        ),
    )
    teacher = CloudflareHostedTeacher(
        "cloudflare-27b",
        settings,
        ledger=ledger,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    record = DEFAULT_REGISTRY.get("invoices_and_pos").generate_one(
        GeneratorConfig(seed=50)
    )

    run = teacher.predict(record, dry_run=False)

    assert run.error is None
    assert run.billed_neurons == 5454.6
    assert ledger.get_today().total_neurons == 5454.6
    assert compute_billed_neurons(
        "cloudflare-27b", 600_000, now_utc=ledger.now_utc()
    ) == 5454.6
