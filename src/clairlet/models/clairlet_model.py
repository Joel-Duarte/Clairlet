"""End-to-end Clairlet architecture integrating Qwen3.5-0.8B with ClairletHead.

Adapts Cloudflare's Clairic encoding, field routing, lexical slot priors,
deterministic numeric/temporal target decompositions, and staged teacher
projection adaptation without fabricating missing internal distributions.
"""

from __future__ import annotations

import calendar
import datetime as dt
import math
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from clairlet.models.clairlet_head import (
    EXPONENT_CLASSES,
    MAX_EXPONENT,
    MAX_SPAN,
    MIN_EXPONENT,
    NUMBER_DIGITS,
    ROUTE_KINDS,
    ClairletHead,
    ClairletHeadConfig,
    init_clairlet_head_from_teacher,
)
from clairlet.preparation.formatters import CLAIRIC_SYSTEM_PREAMBLE, _field_line
from clairlet.schemas.canonical import CanonicalRecord, FieldSpec, FieldType, ValueStatus
from clairlet.verification.verifiers import normalize_date, normalize_number

HEAD_ROUTE_TYPES = {
    FieldType.TEXT,
    FieldType.NUMBER,
    FieldType.DURATION,
    FieldType.DATE,
}
GEN_ROUTE_TYPES = {
    FieldType.BOOLEAN,
    FieldType.ENUM,
    FieldType.TIME,
    FieldType.DATETIME,
    FieldType.COMPUTE,
    FieldType.LIST,
    FieldType.OBJECT,
}
ENABLED_HEAD_TYPES = HEAD_ROUTE_TYPES | {FieldType.COMPUTE}
DISABLED_HEAD_TYPES = {
    FieldType.ESTIMATE,
    FieldType.FORECAST,
    FieldType.TIME,
    FieldType.DATETIME,
    FieldType.LIST,
    FieldType.OBJECT,
    FieldType.ENUM,
    FieldType.BOOLEAN,
}
UNSUPPORTED_ROUTE_TYPES = {
    FieldType.ESTIMATE,
    FieldType.FORECAST,
}

_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
_YEAR_LOW, _YEAR_HIGH = 1800, 2199


def field_route_kind(spec: FieldSpec) -> str | None:
    """Map CanonicalRecord FieldType to supported ClairletHead route kind."""
    if spec.type == FieldType.TEXT:
        return "text"
    if spec.type in {FieldType.NUMBER, FieldType.DURATION, FieldType.COMPUTE}:
        return "number"
    if spec.type == FieldType.DATE:
        return "date"
    return None


def number_to_components(value: float) -> tuple[int, int, list[int]] | None:
    """Decompose finite float into (sign, exponent_class, 12 mantissa digits)."""
    value = float(value)
    if not math.isfinite(value):
        return None
    if value == 0.0:
        return (0, 0, [0] * NUMBER_DIGITS)
    mantissa, exponent = f"{abs(value):.{NUMBER_DIGITS - 1}e}".split("e")
    power = int(exponent)
    if not (MIN_EXPONENT <= power <= MAX_EXPONENT):
        return None
    sign = 1 if value < 0 else 0
    exp_cls = power - MIN_EXPONENT + 1
    digits = [int(ch) for ch in mantissa.replace(".", "")]
    return (sign, exp_cls, digits)


def components_to_number(sign: int, exp_cls: int, digits: list[int]) -> float:
    """Reconstruct float from (sign, exponent_class, 12 mantissa digits)."""
    if exp_cls <= 0:
        return 0.0
    power = exp_cls - 1 + MIN_EXPONENT
    mantissa_str = f"{digits[0]}.{''.join(str(d) for d in digits[1:])}"
    val = float(mantissa_str) * (10.0**power)
    return -val if sign == 1 else val


def parse_iso_date_parts(value: Any) -> tuple[list[int], int, int] | None:
    """Parse YYYY-MM-DD (or date/datetime) into (year_digits[4], month_0_11, day_0_30)."""
    if isinstance(value, dt.datetime):
        value = value.date()
    if isinstance(value, dt.date):
        y, m, d = value.year, value.month, value.day
    elif isinstance(value, str):
        m_obj = _ISO_DATE_RE.match(value.strip())
        if not m_obj:
            return None
        y, m, d = int(m_obj.group(1)), int(m_obj.group(2)), int(m_obj.group(3))
    else:
        return None
    if not (_YEAR_LOW <= y <= _YEAR_HIGH) or not (1 <= m <= 12) or not (1 <= d <= 31):
        return None
    return ([int(ch) for ch in f"{y:04d}"], m - 1, d - 1)


def char_span_to_token_span(
    offsets: list[tuple[int, int]],
    char_start: int,
    char_end: int,
) -> tuple[int, int] | None:
    """Convert character offsets into inclusive (first_tok, last_tok) indices."""
    if not offsets or char_end <= char_start:
        return None
    starts = [o[0] for o in offsets]
    ends = [o[1] for o in offsets]
    first = bisect_right(ends, char_start)
    last = bisect_left(starts, char_end) - 1
    if first >= len(offsets) or last < first or last >= len(offsets):
        return None
    return (first, last)


@dataclass
class EncodedClairletField:
    name: str
    kind: str
    query_pos: int
    spec: FieldSpec


@dataclass
class EncodedClairletRecord:
    record_id: str
    input_ids: list[int]
    input_start: int
    input_stop: int
    offsets: list[tuple[int, int]]
    doc_text: str
    fields: list[EncodedClairletField]
    skipped_fields: list[str]
    record: CanonicalRecord


def encode_clairlet_record(
    tokenizer: Any,
    record: CanonicalRecord,
    *,
    max_length: int = 1536,
    head_only_compute: bool = True,
) -> EncodedClairletRecord | None:
    """Encode a CanonicalRecord into Clairic field-routed layout with exact offset mapping."""
    routable: list[tuple[str, FieldSpec, str]] = []
    skipped: list[str] = []
    for fname, spec in record.fields.items():
        if not head_only_compute and spec.type == FieldType.COMPUTE:
            skipped.append(fname)
            continue
        kind = field_route_kind(spec)
        if kind is None:
            skipped.append(fname)
        else:
            routable.append((fname, spec, kind))

    if not routable:
        return None

    def _tok(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    prefix_lines = "".join(f"- {_field_line(fn, sp)}\n" for fn, sp, _ in routable)
    ref_line = f"Reference date: {record.reference_date}\n" if record.reference_date else ""
    prefix_text = (
        "<|im_start|>system\n"
        f"{CLAIRIC_SYSTEM_PREAMBLE}\nFields:\n{prefix_lines}{ref_line}"
        "<|im_end|>\n<|im_start|>user\n"
    )
    prefix_ids = _tok(prefix_text)
    suffix_ids = _tok("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n")

    query_blocks: list[tuple[str, FieldSpec, str, list[int]]] = []
    for fn, sp, kind in routable:
        q_ids = _tok(f"\n{_field_line(fn, sp)}\nAnswer:")
        query_blocks.append((fn, sp, kind, q_ids))

    budget = max_length - len(prefix_ids) - len(suffix_ids) - sum(len(q[3]) for q in query_blocks)
    if budget < 16:
        return None

    enc = tokenizer(record.document_text, add_special_tokens=False, return_offsets_mapping=True)
    doc_ids = list(enc["input_ids"])
    offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
    # Remove zero-width trailing artifacts if any and clamp budget cleanly
    if len(doc_ids) > budget:
        doc_ids = doc_ids[:budget]
        offsets = offsets[:budget]
    if not doc_ids or not offsets:
        return None

    doc_text = record.document_text[: offsets[-1][1]]
    input_ids = list(prefix_ids)
    input_start = len(input_ids)
    input_ids.extend(doc_ids)
    input_stop = len(input_ids)
    input_ids.extend(suffix_ids)

    encoded_fields: list[EncodedClairletField] = []
    for fn, sp, kind, q_ids in query_blocks:
        input_ids.extend(q_ids)
        encoded_fields.append(
            EncodedClairletField(
                name=fn,
                kind=kind,
                query_pos=len(input_ids) - 1,
                spec=sp,
            )
        )

    return EncodedClairletRecord(
        record_id=record.record_id,
        input_ids=input_ids,
        input_start=input_start,
        input_stop=input_stop,
        offsets=offsets,
        doc_text=doc_text,
        fields=encoded_fields,
        skipped_fields=skipped,
        record=record,
    )


def build_head_views(
    encoded: EncodedClairletRecord,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Construct ClairletHead.forward_lexical views dict for an encoded record."""
    query_positions = torch.tensor([f.query_pos for f in encoded.fields], dtype=torch.long, device=device)
    kind_to_idx = {k: i for i, k in enumerate(ROUTE_KINDS)}
    query_kinds = torch.tensor([kind_to_idx[f.kind] for f in encoded.fields], dtype=torch.long, device=device)

    views: dict[str, torch.Tensor] = {
        "query_positions": query_positions,
        "query_kinds": query_kinds,
        "text_rows": torch.tensor([i for i, f in enumerate(encoded.fields) if f.kind == "text"], dtype=torch.long, device=device),
        "tags_rows": torch.empty(0, dtype=torch.long, device=device),
        "number_rows": torch.tensor([i for i, f in enumerate(encoded.fields) if f.kind == "number"], dtype=torch.long, device=device),
        "date_rows": torch.tensor([i for i, f in enumerate(encoded.fields) if f.kind == "date"], dtype=torch.long, device=device),
        "estimate_rows": torch.empty(0, dtype=torch.long, device=device),
    }
    return views


def _find_exact_value_span(encoded: EncodedClairletRecord, text_val: str) -> tuple[int, int] | None:
    if not text_val:
        return None
    pos = encoded.doc_text.find(text_val)
    if pos < 0:
        pos = encoded.doc_text.lower().find(text_val.lower())
    if pos < 0:
        return None
    return char_span_to_token_span(encoded.offsets, pos, pos + len(text_val))


def encode_clairlet_targets(
    encoded: EncodedClairletRecord,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Encode verified deterministic supervision tensors aligned with active routes only."""
    labels = encoded.record.effective_labels()
    doc_tok_len = len(encoded.offsets)
    span_w = min(MAX_SPAN, doc_tok_len)

    null_targets: list[float] = []
    text_span_targets: list[int] = []
    num_signs: list[int] = []
    num_exps: list[int] = []
    num_digits: list[list[int]] = []
    num_valid_mask: list[bool] = []
    date_year_digits: list[list[int]] = []
    date_months: list[int] = []
    date_days: list[int] = []
    date_valid_mask: list[bool] = []

    for f in encoded.fields:
        lbl = labels.get(f.name)
        is_null = lbl is None or lbl.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or lbl.value is None
        null_targets.append(1.0 if is_null else 0.0)

        if f.kind == "text":
            if is_null:
                text_span_targets.append(-100)
            else:
                span = None
                for sp in lbl.evidence_spans:
                    if sp.end <= len(encoded.doc_text):
                        span = char_span_to_token_span(encoded.offsets, sp.start, sp.end)
                        if span is not None:
                            break
                if span is None and isinstance(lbl.value, str):
                    span = _find_exact_value_span(encoded, lbl.value)
                if span is not None and 0 <= span[1] - span[0] < span_w:
                    text_span_targets.append(span[0] * span_w + (span[1] - span[0]))
                else:
                    text_span_targets.append(-100)

        elif f.kind == "number":
            comp = None
            if not is_null:
                dec_val, num_err = normalize_number(lbl.value, decimals=f.spec.decimals)
                if not num_err and dec_val is not None:
                    comp = number_to_components(float(dec_val))
            if comp is None:
                num_valid_mask.append(False)
                num_signs.append(0)
                num_exps.append(0)
                num_digits.append([0] * NUMBER_DIGITS)
            else:
                num_valid_mask.append(True)
                num_signs.append(comp[0])
                num_exps.append(comp[1])
                num_digits.append(comp[2])

        elif f.kind == "date":
            dparts = None
            if not is_null:
                iso_str, date_err = normalize_date(lbl.value, reference_date=encoded.record.reference_date)
                if not date_err and iso_str is not None:
                    dparts = parse_iso_date_parts(iso_str)
            if dparts is None:
                date_valid_mask.append(False)
                date_year_digits.append([2, 0, 2, 6])
                date_months.append(0)
                date_days.append(0)
            else:
                date_valid_mask.append(True)
                date_year_digits.append(dparts[0])
                date_months.append(dparts[1])
                date_days.append(dparts[2])

    return {
        "null": torch.tensor(null_targets, dtype=torch.float32, device=device),
        "text_span": torch.tensor(text_span_targets, dtype=torch.long, device=device),
        "number_valid": torch.tensor(num_valid_mask, dtype=torch.bool, device=device),
        "number_sign": torch.tensor(num_signs, dtype=torch.long, device=device),
        "number_exp": torch.tensor(num_exps, dtype=torch.long, device=device),
        "number_digits": torch.tensor(num_digits, dtype=torch.long, device=device),
        "date_valid": torch.tensor(date_valid_mask, dtype=torch.bool, device=device),
        "date_year_digits": torch.tensor(date_year_digits, dtype=torch.long, device=device),
        "date_month": torch.tensor(date_months, dtype=torch.long, device=device),
        "date_day": torch.tensor(date_days, dtype=torch.long, device=device),
    }


def compute_clairlet_loss(
    out: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute normalized multi-route loss over active supervised signals."""
    null_loss = F.binary_cross_entropy_with_logits(out["null"], targets["null"])
    total_loss = null_loss
    breakdown = {"null": float(null_loss.detach().cpu())}

    if "text" in out and (targets["text_span"] != -100).any():
        text_loss = F.cross_entropy(out["text"].flatten(1), targets["text_span"], ignore_index=-100)
        total_loss = total_loss + text_loss
        breakdown["text"] = float(text_loss.detach().cpu())

    if "number" in out and targets["number_valid"].any():
        mask = targets["number_valid"]
        num_logits = out["number"][mask]
        sign_logits = num_logits[:, :2]
        exp_logits = num_logits[:, 2 : 2 + EXPONENT_CLASSES]
        digit_logits = num_logits[:, 2 + EXPONENT_CLASSES :].view(-1, NUMBER_DIGITS, 10)

        l_sign = F.cross_entropy(sign_logits, targets["number_sign"][mask])
        l_exp = F.cross_entropy(exp_logits, targets["number_exp"][mask])
        digit_ce = F.cross_entropy(
            digit_logits.flatten(0, 1),
            targets["number_digits"][mask].flatten(),
            reduction="none",
        ).view(-1, NUMBER_DIGITS)
        slot_weights = torch.tensor(
            [2.5, 2.0, 1.5, 1.25, 1.0, 1.0, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25],
            dtype=digit_ce.dtype,
            device=digit_ce.device,
        )
        l_digits = (digit_ce * slot_weights).sum(dim=-1).mean() / slot_weights.sum()
        num_loss = 1.5 * l_sign + 2.0 * l_exp + 2.5 * l_digits
        total_loss = total_loss + num_loss
        breakdown["number"] = float(num_loss.detach().cpu())

    if "date" in out and targets["date_valid"].any():
        mask = targets["date_valid"]
        d_logits = out["date"][mask]
        y_digits = d_logits[:, :40].view(-1, 4, 10)
        m_logits = d_logits[:, 40:52]
        day_logits = d_logits[:, 52:83]

        l_y = F.cross_entropy(y_digits.flatten(0, 1), targets["date_year_digits"][mask].flatten())
        l_m = F.cross_entropy(m_logits, targets["date_month"][mask])
        l_d = F.cross_entropy(day_logits, targets["date_day"][mask])
        date_loss = 1.5 * l_y + 1.5 * l_m + 1.5 * l_d
        total_loss = total_loss + date_loss
        breakdown["date"] = float(date_loss.detach().cpu())

    return total_loss, breakdown


def decode_clairlet_outputs(
    out: dict[str, torch.Tensor],
    encoded: EncodedClairletRecord,
    *,
    null_threshold: float = 0.5,
    null_temperature: float = 1.0,
    per_type_null_threshold: dict[str, float] | None = None,
    per_type_null_temperature: dict[str, float] | None = None,
    include_raw_signals: bool = False,
) -> dict[str, dict[str, Any]]:
    """Decode ClairletHead logits back into structured typed predictions, calibrated p_null, and raw signals."""
    raw_null_logits = out["null"].float().detach().cpu().tolist()
    preds: dict[str, dict[str, Any]] = {}

    text_row_map = {i: pos for pos, i in enumerate(i for i, f in enumerate(encoded.fields) if f.kind == "text")}
    num_row_map = {i: pos for pos, i in enumerate(i for i, f in enumerate(encoded.fields) if f.kind == "number")}
    date_row_map = {i: pos for pos, i in enumerate(i for i, f in enumerate(encoded.fields) if f.kind == "date")}

    for idx, f in enumerate(encoded.fields):
        ftype = f.spec.type.value
        raw_logit = float(raw_null_logits[idx])
        t_val = (per_type_null_temperature or {}).get(ftype, null_temperature)
        temp = max(0.05, float(t_val))
        p_null = float(torch.sigmoid(torch.tensor(raw_logit / temp)).item())
        thr = float((per_type_null_threshold or {}).get(ftype, null_threshold))

        raw_sig: dict[str, Any] = {"raw_null_logit": round(raw_logit, 4)}
        val: Any = None
        span_bounds: list[int] | None = None
        if f.kind == "text" and "text" in out:
            r = text_row_map[idx]
            scores = out["text"][r].float()
            w = scores.shape[-1]
            probs = torch.softmax(scores.flatten(), dim=-1)
            top2 = torch.topk(probs, k=min(2, probs.numel()))
            top1_p = float(top2.values[0].item())
            top2_p = float(top2.values[1].item()) if top2.values.numel() > 1 else 0.0
            raw_sig["slot_top1_prob"] = round(top1_p, 4)
            raw_sig["slot_margin"] = round(top1_p - top2_p, 4)

            flat_idx = int(top2.indices[0].item())
            t_start = flat_idx // w
            t_end = min(len(encoded.offsets) - 1, t_start + (flat_idx % w))
            c_start = encoded.offsets[t_start][0]
            c_end = encoded.offsets[t_end][1]
            val = encoded.doc_text[c_start:c_end].strip()
            span_bounds = [c_start, c_end]

        elif f.kind == "number" and "number" in out:
            r = num_row_map[idx]
            logits = out["number"][r].float()
            sign_probs = torch.softmax(logits[:2], dim=-1)
            exp_probs = torch.softmax(logits[2 : 2 + EXPONENT_CLASSES], dim=-1)
            dig_probs = torch.softmax(logits[2 + EXPONENT_CLASSES :].view(NUMBER_DIGITS, 10), dim=-1)

            sign = int(sign_probs.argmax().item())
            exp_top2 = torch.topk(exp_probs, k=2)
            exp_cls = int(exp_top2.indices[0].item())
            digits = dig_probs.argmax(dim=-1).tolist()

            lead_min_p = float(dig_probs[:4].max(dim=-1).values.min().item())
            exp_p = float(exp_top2.values[0].item())
            raw_sig["slot_top1_prob"] = round(min(float(sign_probs.max().item()), exp_p, lead_min_p), 4)
            raw_sig["slot_margin"] = round(float(exp_top2.values[0].item() - exp_top2.values[1].item()), 4)
            raw_sig["exp_prob"] = round(exp_p, 4)
            raw_sig["lead_digit_min_prob"] = round(lead_min_p, 4)

            raw_num = components_to_number(sign, exp_cls, digits)
            if f.spec.integer:
                val = int(round(raw_num))
            elif f.spec.decimals is not None:
                val = round(raw_num, f.spec.decimals)
            else:
                val = round(raw_num, 6)

        elif f.kind == "date" and "date" in out:
            r = date_row_map[idx]
            logits = out["date"][r].float()
            y_probs = torch.softmax(logits[:40].view(4, 10), dim=-1)
            m_probs = torch.softmax(logits[40:52], dim=-1)
            d_probs = torch.softmax(logits[52:83], dim=-1)

            y_digs = y_probs.argmax(dim=-1).tolist()
            year = max(_YEAR_LOW, min(_YEAR_HIGH, int("".join(str(d) for d in y_digs))))
            month = max(1, min(12, int(m_probs.argmax().item()) + 1))
            max_day = calendar.monthrange(year, month)[1]
            day = max(1, min(max_day, int(d_probs.argmax().item()) + 1))
            val = f"{year:04d}-{month:02d}-{day:02d}"

            y_min_p = float(y_probs.max(dim=-1).values.min().item())
            m_p = float(m_probs.max().item())
            d_p = float(d_probs.max().item())
            raw_sig["slot_top1_prob"] = round(min(y_min_p, m_p, d_p), 4)
            raw_sig["slot_margin"] = round((y_min_p + m_p + d_p) / 3.0, 4)

        if p_null >= thr:
            preds[f.name] = {
                "value": None,
                "status": ValueStatus.EXPLICIT_NULL.value,
                "p_null": round(p_null, 4),
                "confidence": round(p_null, 4),
                "route_used": f"clairlet_head:{f.kind}",
                **({"raw_candidate": val} if include_raw_signals else {}),
                **({"raw_signals": raw_sig} if include_raw_signals else {}),
                **({"unit": f.spec.unit} if f.spec.unit else {}),
            }
        else:
            preds[f.name] = {
                "value": val,
                "status": ValueStatus.PRESENT.value,
                "p_null": round(p_null, 4),
                "confidence": round(1.0 - p_null, 4),
                "route_used": f"clairlet_head:{f.kind}",
                **({"span": span_bounds} if span_bounds is not None else {}),
                **({"raw_signals": raw_sig} if include_raw_signals else {}),
                **({"unit": f.spec.unit} if f.spec.unit else {}),
            }

    return preds


@torch.no_grad()
def populate_lexical_buffers(backbone: Any, tokenizer: Any, head: ClairletHead) -> None:
    """Populate ClairletHead frozen lexical anchor buffers from the student backbone embeddings."""
    out_emb = backbone.get_output_embeddings()
    if out_emb is None:
        out_emb = backbone.get_input_embeddings()
    weight = out_emb.weight

    def _mean_vecs(words: list[str]) -> torch.Tensor:
        vecs = []
        for w in words:
            ids = tokenizer(w, add_special_tokens=False)["input_ids"]
            if not ids:
                raise ValueError(f"Tokenizer returned empty IDs for lexical anchor {w!r}")
            idx_t = torch.tensor(ids, dtype=torch.long, device=weight.device)
            vecs.append(weight[idx_t].float().mean(dim=0))
        return torch.stack(vecs, dim=0)

    digit_vecs = _mean_vecs([str(d) for d in range(10)])
    month_vecs = _mean_vecs([f" {name}" for name in calendar.month_name[1:]])
    sign_vecs = _mean_vecs([" ", " -"])
    head.set_lexical_rows(digit_vecs, month_vecs, sign_vecs)


class ClairletModel(nn.Module):
    """Complete hybrid model attaching ClairletHead directly to Qwen3.5-0.8B hidden states."""

    def __init__(self, backbone: Any, tokenizer: Any, head_cfg: ClairletHeadConfig) -> None:
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.head = ClairletHead(head_cfg)
        self.head.to(next(backbone.parameters()).device)
        populate_lexical_buffers(backbone, tokenizer, self.head)

    def extract_hidden_states(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Obtain last-layer hidden states from Qwen3.5 without computing vocab LM logits."""
        base = self.backbone.get_base_model() if hasattr(self.backbone, "get_base_model") else self.backbone
        core = getattr(base, "model", base)
        lm = getattr(core, "language_model", core)
        outputs = lm(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        return outputs.last_hidden_state

    def forward_encoded(self, encoded: EncodedClairletRecord) -> dict[str, torch.Tensor]:
        device = next(self.head.parameters()).device
        input_ids = torch.tensor([encoded.input_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        hidden = self.extract_hidden_states(input_ids, attention_mask)[0]
        views = build_head_views(encoded, device)
        return self.head.forward_lexical(hidden, encoded.input_start, encoded.input_stop, views)

    def configure_stage(
        self,
        stage: str,
        *,
        freeze_teacher_decoder: bool = False,
        teacher_frozen_names: set[str] | None = None,
    ) -> dict[str, int]:
        """Configure trainable parameters for staged C1/C2/C3 training."""
        teacher_frozen_names = teacher_frozen_names or set()
        if stage == "stage1_head_only":
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            for name, p in self.head.named_parameters():
                is_frozen = freeze_teacher_decoder and (
                    name in teacher_frozen_names or name.startswith("route_layers.") or name.startswith("route_norm.")
                )
                p.requires_grad_(not is_frozen)
        elif stage == "stage2_lora_and_head":
            # Expect PeftModel on backbone where LoRA weights already have requires_grad=True
            for name, p in self.head.named_parameters():
                is_frozen = freeze_teacher_decoder and (
                    name in teacher_frozen_names or name.startswith("route_layers.") or name.startswith("route_norm.")
                )
                p.requires_grad_(not is_frozen)
        elif stage == "stage3_unfreeze_all_head":
            for p in self.head.parameters():
                p.requires_grad_(True)
        else:
            raise ValueError(f"Unknown training stage: {stage}")

        return {
            "backbone_trainable_params": sum(p.numel() for p in self.backbone.parameters() if p.requires_grad),
            "head_trainable_params": sum(p.numel() for p in self.head.parameters() if p.requires_grad),
            "head_frozen_params": sum(p.numel() for p in self.head.parameters() if not p.requires_grad),
        }

    def save_head_checkpoint(self, out_dir: Path, *, extra_meta: dict[str, Any] | None = None) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "head_config": self.head.cfg.model_dump(),
                "head_state_dict": self.head.state_dict(),
                "extra_meta": extra_meta or {},
            },
            out_dir / "clairlet_head.pt",
        )
        return out_dir / "clairlet_head.pt"

    @classmethod
    def load_head_checkpoint(cls, backbone: Any, tokenizer: Any, ckpt_path: Path) -> ClairletModel:
        device = next(backbone.parameters()).device
        payload = torch.load(ckpt_path, map_location=device)
        cfg = ClairletHeadConfig(**payload["head_config"])
        model = cls(backbone, tokenizer, cfg)
        model.head.load_state_dict(payload["head_state_dict"], strict=True)
        return model


def build_head_config(route_width: int) -> ClairletHeadConfig:
    """Standard Phase 4 ClairletHeadConfig with unsupported/noise routes explicitly disabled."""
    return ClairletHeadConfig(
        hidden_size=1024,
        route_width=route_width,
        estimate_lexical=False,
        span_trim=False,
        answer_slots=False,
        answer_slot_routing=False,
        number_groups=False,
        number_pointer=False,
    )


def init_c3_from_downloaded_teacher(head: ClairletHead, *, freeze_copied_decoder: bool = True) -> dict[str, Any]:
    """Load Cloudflare/clairic-flash clair_head.safetensors from local HF cache into ClairletHead."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    ckpt = hf_hub_download(
        "Cloudflare/clairic-flash",
        "clair_head.safetensors",
        revision="36ad68b999560f56b57ef16a22180f8cb83c6d77",
        local_files_only=True,
    )
    teacher_state = load_file(ckpt)
    return init_clairlet_head_from_teacher(
        head,
        teacher_state,
        freeze_copied_decoder=freeze_copied_decoder,
    )


def record_supervised_signal_counts(record: CanonicalRecord) -> dict[str, int]:
    """Count enabled vs disabled route supervision targets on a CanonicalRecord."""
    counts = {"enabled_fields": 0, "disabled_fields": 0, "text": 0, "number": 0, "date": 0}
    for _fn, sp in record.fields.items():
        rk = field_route_kind(sp)
        if rk is None:
            counts["disabled_fields"] += 1
        else:
            counts["enabled_fields"] += 1
            counts[rk] += 1
    return counts
