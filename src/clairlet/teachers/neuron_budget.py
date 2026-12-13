"""Shared UTC daily neuron budget ledger with concurrency-safe in-flight reservations."""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
from pydantic import BaseModel, Field

PROMO_CUTOFF_UTC = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
CLOUDFLARE_FREE_ALLOWANCE_NEURONS = 10_000
CONSERVATIVE_DAILY_NEURON_BUDGET = 8_000


class DailyNeuronBudgetExhausted(RuntimeError):
    """Raised before making a request that would exceed the shared daily free-tier neuron cap."""


def neuron_rate_per_million(teacher_key: str, now_utc: datetime | None = None) -> int:
    """Return official Cloudflare Workers AI neurons per 1M billed input tokens."""
    now = now_utc or datetime.now(timezone.utc)
    if teacher_key == "cloudflare-27b":
        return 9091 if now < PROMO_CUTOFF_UTC else 21818
    if teacher_key == "cloudflare-flash-9b":
        return 9091
    raise ValueError(f"Unknown Cloudflare teacher key: {teacher_key}")


def compute_billed_neurons(
    teacher_key: str, billed_input_tokens: int, now_utc: datetime | None = None
) -> float:
    rate = neuron_rate_per_million(teacher_key, now_utc=now_utc)
    return round((max(0, billed_input_tokens) / 1_000_000.0) * rate, 4)


class ModelDayUsage(BaseModel):
    requests: int = 0
    passes: int = 0
    billed_input_tokens: int = 0
    neurons: float = 0.0


class DayLedger(BaseModel):
    utc_date: str
    daily_budget_neurons: int = CONSERVATIVE_DAILY_NEURON_BUDGET
    total_neurons: float = 0.0
    total_requests: int = 0
    by_model: dict[str, ModelDayUsage] = Field(default_factory=dict)


class SharedDailyNeuronLedger:
    """Thread-safe, disk-persisted UTC daily neuron ledger shared across 27B and Flash."""

    def __init__(
        self,
        cache_dir: Path,
        daily_budget: int = CONSERVATIVE_DAILY_NEURON_BUDGET,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.ledger_path = cache_dir / "neuron_usage_ledger.json"
        self.daily_budget = daily_budget
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.RLock()
        self._in_flight: dict[str, tuple[str, float]] = {}

    def _today_key(self) -> str:
        return self._clock().astimezone(timezone.utc).strftime("%Y-%m-%d")

    def now_utc(self) -> datetime:
        """Return the ledger clock in UTC for consistent dated accounting."""
        now = self._clock()
        if now.tzinfo is None:
            raise ValueError("Neuron ledger clock must return a timezone-aware datetime")
        return now.astimezone(timezone.utc)

    def _in_flight_sum(self, utc_date: str) -> float:
        return sum(amt for dt, amt in self._in_flight.values() if dt == utc_date)

    def _load_all(self) -> dict[str, DayLedger]:
        if not self.ledger_path.exists():
            return {}
        raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        return {k: DayLedger.model_validate(v) for k, v in raw.items()}

    def _save_all(self, data: dict[str, DayLedger]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({k: v.model_dump(mode="json") for k, v in data.items()}, indent=2)
        fd, tmp = tempfile.mkstemp(prefix=".ledger_", suffix=".json", dir=str(self.ledger_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.ledger_path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def get_today(self) -> DayLedger:
        with self._lock:
            key = self._today_key()
            all_days = self._load_all()
            return all_days.get(key, DayLedger(utc_date=key, daily_budget_neurons=self.daily_budget))

    def remaining_neurons(self) -> float:
        with self._lock:
            today = self.get_today()
            pending = self._in_flight_sum(today.utc_date)
            return round(max(0.0, self.daily_budget - today.total_neurons - pending), 4)

    def reserve_in_flight(self, teacher_key: str, estimated_input_tokens: int) -> str:
        """Atomically reserve estimated neurons so concurrent workers cannot overshoot the cap."""
        with self._lock:
            now = self._clock()
            key = now.astimezone(timezone.utc).strftime("%Y-%m-%d")
            est_neurons = compute_billed_neurons(teacher_key, estimated_input_tokens, now_utc=now)
            today = self.get_today()
            in_flight = self._in_flight_sum(key)
            if today.total_neurons + in_flight + est_neurons > self.daily_budget:
                raise DailyNeuronBudgetExhausted(
                    f"Shared UTC daily neuron budget ({self.daily_budget}) would be exceeded on {key}: "
                    f"used={today.total_neurons:.2f} + in_flight={in_flight:.2f} + est={est_neurons:.2f}. "
                    "Stopping gracefully until 00:00 UTC reset."
                )
            token = uuid.uuid4().hex
            self._in_flight[token] = (key, est_neurons)
            return token

    def release_reservation(self, reservation_token: str) -> None:
        with self._lock:
            self._in_flight.pop(reservation_token, None)

    def commit_reservation(
        self,
        reservation_token: str,
        teacher_key: str,
        billed_input_tokens: int,
        passes: int = 1,
        actual_neurons: float | None = None,
    ) -> DayLedger:
        with self._lock:
            self._in_flight.pop(reservation_token, None)
            return self.record_usage(
                teacher_key,
                billed_input_tokens=billed_input_tokens,
                passes=passes,
                actual_neurons=actual_neurons,
            )

    def reserve_or_raise(self, teacher_key: str, estimated_input_tokens: int) -> float:
        """Legacy helper returning estimated neurons if budget permits."""
        tok = self.reserve_in_flight(teacher_key, estimated_input_tokens)
        est = self._in_flight[tok][1]
        self.release_reservation(tok)
        return est

    def record_usage(
        self,
        teacher_key: str,
        billed_input_tokens: int,
        passes: int = 1,
        actual_neurons: float | None = None,
    ) -> DayLedger:
        with self._lock:
            now = self._clock()
            key = now.astimezone(timezone.utc).strftime("%Y-%m-%d")
            neurons = (
                actual_neurons
                if actual_neurons is not None
                else compute_billed_neurons(teacher_key, billed_input_tokens, now_utc=now)
            )
            all_days = self._load_all()
            day = all_days.get(key, DayLedger(utc_date=key, daily_budget_neurons=self.daily_budget))
            m = day.by_model.get(teacher_key, ModelDayUsage())
            m.requests += 1
            m.passes += max(1, passes)
            m.billed_input_tokens += max(0, billed_input_tokens)
            m.neurons = round(m.neurons + neurons, 4)
            day.by_model[teacher_key] = m
            day.total_requests += 1
            day.total_neurons = round(sum(v.neurons for v in day.by_model.values()), 4)
            all_days[key] = day
            self._save_all(all_days)
            return day


def verify_cloudflare_account_status() -> dict[str, Any]:
    """Verify Cloudflare token and check whether free-plan subscription status is API-accessible (never logs secrets)."""
    account_id = os.environ.get("CLAIRLET_CLOUDFLARE_ACCOUNT_ID", "")
    api_token = os.environ.get("CLAIRLET_CLOUDFLARE_API_TOKEN", "")
    if not account_id or not api_token:
        return {"credentials_present": False, "token_active": False, "plan_verified_free": False}

    headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}
    out: dict[str, Any] = {"credentials_present": True, "token_active": False, "plan_verified_free": None}
    try:
        with httpx.Client(timeout=15.0) as client:
            r_tok = client.get("https://api.cloudflare.com/client/v4/user/tokens/verify", headers=headers)
            if r_tok.status_code == 200:
                out["token_active"] = r_tok.json().get("result", {}).get("status") == "active"
            r_sub = client.get(f"https://api.cloudflare.com/client/v4/accounts/{account_id}/subscriptions", headers=headers)
            if r_sub.status_code == 200:
                subs = r_sub.json().get("result") or []
                paid = [s for s in subs if (s.get("price") or 0) > 0]
                out["plan_verified_free"] = len(paid) == 0
                out["subscriptions_count"] = len(subs)
            else:
                out["subscriptions_http_status"] = r_sub.status_code
                out["plan_verified_note"] = (
                    "Token lacks billing/subscriptions read scope (HTTP 403); confirm Free plan in Cloudflare Dashboard."
                )
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}"
    return out


def estimate_daily_capacity(
    avg_billed_tokens_per_req: float,
    daily_budget: int = CONSERVATIVE_DAILY_NEURON_BUDGET,
) -> dict[str, dict[str, float | int]]:
    """Compute requests/day and days for 700 and 20,000 records across 27B promo, 27B post-Dec-1, and Flash."""
    out: dict[str, dict[str, float | int]] = {}
    for label, rate in (
        ("cloudflare-27b_promo_pre_2026_12_01", 9091),
        ("cloudflare-27b_standard_post_2026_12_01", 21818),
        ("cloudflare-flash-9b", 9091),
    ):
        neurons_per_req = (avg_billed_tokens_per_req / 1_000_000.0) * rate
        reqs_per_day = int(daily_budget // max(neurons_per_req, 1e-9))
        out[label] = {
            "neurons_per_1m_tokens": rate,
            "neurons_per_request": round(neurons_per_req, 4),
            f"max_requests_per_day_at_{daily_budget}": reqs_per_day,
            "days_for_700_records": math.ceil(700 / max(1, reqs_per_day)),
            "days_for_20000_records": math.ceil(20000 / max(1, reqs_per_day)),
        }
    return out
