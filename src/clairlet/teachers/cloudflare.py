"""Cloudflare Workers AI Clairic teacher adapter with free-tier neuron accounting and full response parsing."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from clairlet.config import ClairletSettings
from clairlet.constants import TEACHER_MODELS
from clairlet.schemas.canonical import (
    CanonicalRecord,
    NumericDistribution,
    SourceSpan,
    TeacherFieldPrediction,
    TeacherRun,
    ValueStatus,
)
from clairlet.teachers.base import (
    BaseTeacher,
    SpendGuard,
    TeacherSpec,
    build_clairic_payload,
    compute_request_hash,
)
from clairlet.teachers.neuron_budget import (
    SharedDailyNeuronLedger,
    compute_billed_neurons,
    neuron_rate_per_million,
)


def parse_workers_ai_clairic_response(
    record: CanonicalRecord, body: dict[str, Any]
) -> tuple[dict[str, TeacherFieldPrediction], dict[str, Any]]:
    """Parse Cloudflare Workers AI Clairic response preserving answers, scores, spans, quantiles, and usage."""
    payload = body.get("result") if isinstance(body.get("result"), dict) else body
    raw_answers = payload.get("answers") or {}
    usage = payload.get("usage") or {}
    preds: dict[str, TeacherFieldPrediction] = {}

    for fname in record.fields:
        ans = raw_answers.get(fname)
        if not isinstance(ans, dict):
            preds[fname] = TeacherFieldPrediction(
                value=None,
                status=ValueStatus.MISSING,
                raw_field_output=None,
            )
            continue

        val = ans.get("value")
        p_null = ans.get("p_null")
        conf = ans.get("confidence")
        spans: list[SourceSpan] = []
        raw_span = ans.get("span")
        if (
            isinstance(raw_span, (list, tuple))
            and len(raw_span) == 2
            and isinstance(raw_span[0], int)
            and isinstance(raw_span[1], int)
            and 0 <= raw_span[0] <= raw_span[1] <= len(record.document_text)
        ):
            spans.append(
                SourceSpan(
                    start=raw_span[0],
                    end=raw_span[1],
                    text=record.document_text[raw_span[0] : raw_span[1]],
                )
            )
        elif isinstance(ans.get("spans"), list):
            for sp in ans["spans"]:
                if (
                    isinstance(sp, (list, tuple))
                    and len(sp) == 2
                    and isinstance(sp[0], int)
                    and isinstance(sp[1], int)
                    and 0 <= sp[0] <= sp[1] <= len(record.document_text)
                ):
                    spans.append(
                        SourceSpan(
                            start=sp[0],
                            end=sp[1],
                            text=record.document_text[sp[0] : sp[1]],
                        )
                    )

        dist = None
        if isinstance(ans.get("quantiles"), dict):
            dist = NumericDistribution(quantiles=ans["quantiles"])

        status = ValueStatus.EXPLICIT_NULL if val is None else ValueStatus.PRESENT
        preds[fname] = TeacherFieldPrediction(
            value=val,
            status=status,
            confidence=float(conf) if conf is not None else None,
            p_null=float(p_null) if p_null is not None else None,
            evidence_spans=spans,
            distribution=dist,
            raw_field_output=ans,
        )

    return preds, usage


class CloudflareHostedTeacher(BaseTeacher):
    """Hosted Cloudflare Workers AI adapter for @cf/cloudflare/clairic and @cf/cloudflare/clairic-flash."""

    def __init__(
        self,
        teacher_key: str,
        settings: ClairletSettings,
        ledger: SharedDailyNeuronLedger | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        if teacher_key not in {"cloudflare-27b", "cloudflare-flash-9b"}:
            raise ValueError(f"Unsupported Cloudflare hosted teacher key: {teacher_key}")
        meta = TEACHER_MODELS[teacher_key]
        self.settings = settings
        self.spend_guard = SpendGuard(settings.teachers.spend_policy)
        self.ledger = ledger or SharedDailyNeuronLedger(
            settings.paths.cache_dir,
            daily_budget=settings.teachers.spend_policy.daily_neuron_budget,
        )
        self._http_client = http_client
        self.spec = TeacherSpec(
            name=teacher_key,
            model_id=str(meta["serving_alias"]),
            revision=str(meta["revision"]),
            backend="cloudflare_workers_ai",
            quantization="bf16_hosted",
            is_paid_api=True,
        )

    def _estimate_tokens(self, record: CanonicalRecord) -> tuple[int, int, int]:
        # Measured in 20-request Workers AI pilot: Clairic executes ~1.8 passes per field
        # (avg 11.55 passes/req across 5.5 fields), re-billing state_tokens + schema_tokens per pass.
        state_toks = max(1, len(record.document_text) // 4)
        schema_toks = max(16, len(record.fields) * 28)
        passes = max(1, round(len(record.fields) * 1.8))
        if self.spec.name == "cloudflare-flash-9b":
            # Measured Flash input_tokens averaged ~2.29x 27B on identical payloads
            billed_input = int((state_toks * passes + schema_toks * passes) * 1.8)
        else:
            billed_input = state_toks * passes + schema_toks * max(1, passes // 2)
        return billed_input, 0, passes

    def dry_run_estimate(self, records: list[CanonicalRecord]) -> dict[str, Any]:
        total_in = 0
        total_passes = 0
        for rec in records:
            i_tok, _, passes = self._estimate_tokens(rec)
            total_in += i_tok
            total_passes += passes
        est_neurons = compute_billed_neurons(
            self.spec.name, total_in, now_utc=self.ledger.now_utc()
        )
        today = self.ledger.get_today()
        has_creds = bool(
            os.environ.get("CLAIRLET_CLOUDFLARE_ACCOUNT_ID")
            and os.environ.get("CLAIRLET_CLOUDFLARE_API_TOKEN")
        )
        return {
            "teacher": self.spec.name,
            "serving_alias": self.spec.model_id,
            "upstream_revision": self.spec.revision,
            "records": len(records),
            "estimated_billed_input_tokens": total_in,
            "estimated_passes": total_passes,
            "estimated_output_tokens": 0,
            "current_neuron_rate_per_1m": neuron_rate_per_million(self.spec.name),
            "estimated_neurons": est_neurons,
            "daily_free_budget_neurons": self.ledger.daily_budget,
            "daily_neurons_used_today_utc": today.total_neurons,
            "daily_neurons_remaining_utc": self.ledger.remaining_neurons(),
            "credentials_present": has_creds,
            "free_tier_only": self.settings.teachers.spend_policy.free_tier_only,
            "allow_paid_api": self.settings.teachers.spend_policy.allow_paid_api,
            "bulk_hosted_authorized": self.settings.teachers.spend_policy.bulk_hosted_authorized,
        }

    def predict(self, record: CanonicalRecord, *, dry_run: bool = True) -> TeacherRun:
        req_hash = compute_request_hash(record, self.spec)
        payload = build_clairic_payload(record, self.spec.model_id)
        in_tok, out_tok, est_passes = self._estimate_tokens(record)

        if dry_run:
            return TeacherRun(
                run_id=f"dryrun_{self.spec.name}_{req_hash[:12]}",
                teacher_name=self.spec.name,
                teacher_model_id=self.spec.model_id,
                teacher_revision=self.spec.revision,
                backend=self.spec.backend,
                quantization=self.spec.quantization,
                request_hash=req_hash,
                latency_ms=0.0,
                input_tokens=in_tok,
                output_tokens=out_tok,
                billed_neurons=compute_billed_neurons(
                    self.spec.name, in_tok, now_utc=self.ledger.now_utc()
                ),
                estimated_cost_usd=0.0,
                raw_response={"dry_run": True, "payload_preview": payload},
            )

        policy = self.settings.teachers.spend_policy
        reservation_tok: str | None = None
        if policy.free_tier_only:
            # Concurrency-safe in-flight reservation against shared 8,000-neuron UTC ledger
            reservation_tok = self.ledger.reserve_in_flight(self.spec.name, in_tok)
        else:
            self.spend_guard.check_allowed(0.001, is_paid_api=True, dry_run=False)

        account_id = os.environ.get("CLAIRLET_CLOUDFLARE_ACCOUNT_ID")
        api_token = os.environ.get("CLAIRLET_CLOUDFLARE_API_TOKEN")
        if not account_id or not api_token:
            if reservation_tok:
                self.ledger.release_reservation(reservation_tok)
            raise RuntimeError(
                "Missing Cloudflare credentials in environment (CLAIRLET_CLOUDFLARE_ACCOUNT_ID / CLAIRLET_CLOUDFLARE_API_TOKEN)."
            )

        url = self.settings.teachers.cloudflare_endpoint.format(
            account_id=account_id, model=self.spec.model_id
        )
        headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}
        t0 = time.perf_counter()
        last_err: Exception | None = None

        try:
            for attempt in range(self.settings.teachers.max_retries):
                try:
                    if self._http_client is not None:
                        resp = self._http_client.post(url, headers=headers, json=payload)
                    else:
                        with httpx.Client(timeout=self.settings.teachers.request_timeout_seconds) as client:
                            resp = client.post(url, headers=headers, json=payload)

                    if resp.status_code == 429 or resp.status_code >= 500:
                        retry_after = resp.headers.get("Retry-After")
                        delay = (
                            float(retry_after)
                            if retry_after and retry_after.replace(".", "", 1).isdigit()
                            else self.settings.teachers.backoff_base_seconds * (2**attempt)
                        )
                        time.sleep(min(delay, 30.0))
                        continue

                    resp.raise_for_status()
                    body = resp.json()
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    preds, usage = parse_workers_ai_clairic_response(record, body)

                    actual_passes = int(usage.get("passes") or est_passes)
                    if usage.get("input_tokens") is not None:
                        actual_in_tokens = int(usage["input_tokens"])
                    elif usage.get("state_tokens") is not None:
                        actual_in_tokens = int(usage["state_tokens"]) * actual_passes + int(usage.get("schema_tokens") or 0)
                    else:
                        actual_in_tokens = in_tok

                    billed_neurons = compute_billed_neurons(
                        self.spec.name,
                        actual_in_tokens,
                        now_utc=self.ledger.now_utc(),
                    )
                    if reservation_tok:
                        self.ledger.commit_reservation(
                            reservation_tok,
                            self.spec.name,
                            billed_input_tokens=actual_in_tokens,
                            passes=actual_passes,
                            actual_neurons=billed_neurons,
                        )
                        reservation_tok = None
                    else:
                        self.ledger.record_usage(
                            self.spec.name,
                            billed_input_tokens=actual_in_tokens,
                            passes=actual_passes,
                            actual_neurons=billed_neurons,
                        )

                    return TeacherRun(
                        run_id=f"run_{self.spec.name}_{req_hash[:12]}",
                        teacher_name=self.spec.name,
                        teacher_model_id=self.spec.model_id,
                        teacher_revision=self.spec.revision,
                        backend=self.spec.backend,
                        quantization=self.spec.quantization,
                        request_hash=req_hash,
                        latency_ms=latency_ms,
                        input_tokens=actual_in_tokens,
                        output_tokens=int(usage.get("output_tokens") or 0),
                        billed_neurons=billed_neurons,
                        estimated_cost_usd=0.0,
                        predictions=preds,
                        raw_response=body,
                    )
                except Exception as exc:
                    last_err = exc
                    time.sleep(self.settings.teachers.backoff_base_seconds * (2**attempt))
        finally:
            if reservation_tok:
                self.ledger.release_reservation(reservation_tok)

        return TeacherRun(
            run_id=f"err_{self.spec.name}_{req_hash[:12]}",
            teacher_name=self.spec.name,
            teacher_model_id=self.spec.model_id,
            teacher_revision=self.spec.revision,
            backend=self.spec.backend,
            quantization=self.spec.quantization,
            request_hash=req_hash,
            error=f"cloudflare_api_error: {last_err}",
        )
