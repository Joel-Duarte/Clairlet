"""Local inference runtime (`Extractor`) for Clairlet Hybrid and Clairlet Adaptive extraction."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import torch

from clairlet.evaluation.student_eval import parse_generated_json
from clairlet.models.clairlet_head import ClairletHeadConfig
from clairlet.models.clairlet_model import (
    GEN_ROUTE_TYPES,
    HEAD_ROUTE_TYPES,
    UNSUPPORTED_ROUTE_TYPES,
    ClairletModel,
    decode_clairlet_outputs,
    encode_clairlet_record,
    field_route_kind,
)
from clairlet.models.native_specialists import (
    BOOL_CLASS_NULL,
    BOOL_CLASS_TRUE,
    NativeSpecialistBundle,
    NativeSpecialistConfig,
    encode_specialist_queries,
)
from clairlet.preparation.formatters import format_clairic_field_prompt, serialize_sft_record
from clairlet.runtime.adaptive import (
    AdaptiveRoutingPolicy,
    RouteCalibration,
    coerce_batch_field_value,
    phase5_static_policy,
)
from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldSpec,
    FieldType,
    ValueStatus,
    VerificationTier,
)
from clairlet.verification.verifiers import (
    normalize_boolean,
    normalize_date,
    normalize_number,
    normalize_time,
)

SUPPORTED_FIELD_TYPES = tuple(sorted(t.value for t in (HEAD_ROUTE_TYPES | GEN_ROUTE_TYPES)))
UNSUPPORTED_FIELD_TYPES = tuple(sorted(t.value for t in UNSUPPORTED_ROUTE_TYPES))


def _coerce_field_spec(name: str, raw: FieldSpec | dict[str, Any]) -> FieldSpec:
    if isinstance(raw, FieldSpec):
        return raw
    payload = dict(raw)
    payload.setdefault("name", name)
    return FieldSpec(**payload)


def _mean_seq_token_prob(gen_out: Any, prompt_len: int, eos_token_id: int | None) -> tuple[float | None, float | None]:
    """Compute genuine mean and min generated-token probability from transition scores."""
    scores = getattr(gen_out, "scores", None)
    sequences = getattr(gen_out, "sequences", None)
    if not scores or sequences is None or sequences.shape[1] <= prompt_len:
        return None, None
    gen_tokens = sequences[0, prompt_len:]
    logprobs: list[float] = []
    for step_idx, step_logits in enumerate(scores):
        if step_idx >= gen_tokens.shape[0]:
            break
        tok_id = int(gen_tokens[step_idx].item())
        lp = torch.log_softmax(step_logits[0].float(), dim=-1)[tok_id].item()
        logprobs.append(float(lp))
        if eos_token_id is not None and tok_id == eos_token_id:
            break
    if not logprobs:
        return None, None
    mean_p = round(float(math.exp(sum(logprobs) / len(logprobs))), 4)
    min_p = round(float(math.exp(min(logprobs))), 4)
    return mean_p, min_p


def _parse_field_generation_answer(raw_text: str, spec: FieldSpec, reference_date: str | None) -> tuple[Any, ValueStatus]:
    cleaned = raw_text.strip()
    if "<|im_end|>" in cleaned:
        cleaned = cleaned.split("<|im_end|>", 1)[0].strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    if cleaned.lower().startswith("answer:"):
        cleaned = cleaned[len("answer:") :].strip()

    if not cleaned or cleaned.lower() in {"null", "none", "n/a", "unknown", "not stated"}:
        return None, ValueStatus.EXPLICIT_NULL

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except json.JSONDecodeError:
                parsed = cleaned
        else:
            parsed = cleaned

    if parsed is None:
        return None, ValueStatus.EXPLICIT_NULL

    if spec.type == FieldType.BOOLEAN:
        b, err = normalize_boolean(parsed)
        return (b, ValueStatus.PRESENT) if not err else (parsed, ValueStatus.FAILED_EXTRACTION)
    if spec.type == FieldType.COMPUTE:
        dec, err = normalize_number(parsed, decimals=spec.decimals)
        if not err and dec is not None:
            val: int | float = int(round(float(dec))) if spec.integer else float(dec)
            return val, ValueStatus.PRESENT
        return None, ValueStatus.FAILED_EXTRACTION
    if spec.type == FieldType.TIME:
        t_iso, err = normalize_time(str(parsed))
        return (t_iso, ValueStatus.PRESENT) if not err else (str(parsed), ValueStatus.PRESENT)
    if spec.type == FieldType.DATETIME:
        return str(parsed).strip(), ValueStatus.PRESENT
    if spec.type == FieldType.DATE:
        d_iso, err = normalize_date(parsed, reference_date=reference_date)
        return (d_iso, ValueStatus.PRESENT) if not err else (str(parsed), ValueStatus.PRESENT)
    if spec.type == FieldType.ENUM:
        s_val = str(parsed).strip()
        if spec.enum and s_val not in spec.enum:
            match = next((opt for opt in spec.enum if str(opt).lower() == s_val.lower()), None)
            if match is not None:
                return match, ValueStatus.PRESENT
        return s_val, ValueStatus.PRESENT
    if spec.type == FieldType.LIST:
        if isinstance(parsed, list):
            return parsed, ValueStatus.PRESENT if parsed else ValueStatus.EMPTY
        return [parsed], ValueStatus.PRESENT
    if spec.type == FieldType.OBJECT:
        if isinstance(parsed, dict):
            return parsed, ValueStatus.PRESENT
        return None, ValueStatus.FAILED_EXTRACTION
    return parsed, ValueStatus.PRESENT


class Extractor:
    """Unified local hybrid/adaptive inference interface combining ClairletHead and shared-backbone generation."""

    def __init__(
        self,
        model: ClairletModel,
        *,
        model_id: str,
        revision: str | None,
        calibration: dict[str, Any] | None = None,
        routing_policy: AdaptiveRoutingPolicy | dict[str, Any] | None = None,
        native_specialists: NativeSpecialistBundle | None = None,
        checkpoint_dir: Path | None = None,
        max_seq_len: int = 2048,
    ) -> None:
        self.model = model
        self.model_id = model_id
        self.revision = revision
        self.checkpoint_dir = checkpoint_dir
        self.max_seq_len = max_seq_len
        self.route_calibration = RouteCalibration(**(calibration or {}))
        self.null_threshold = self.route_calibration.null_threshold
        self.null_temperature = self.route_calibration.null_temperature
        self.confidence_temperature = self.route_calibration.confidence_temperature
        self.native_specialists = native_specialists
        if self.native_specialists is not None:
            self.native_specialists.eval()
        if isinstance(routing_policy, AdaptiveRoutingPolicy):
            self.routing_policy = routing_policy
        elif isinstance(routing_policy, dict):
            self.routing_policy = AdaptiveRoutingPolicy(**routing_policy)
        else:
            self.routing_policy = phase5_static_policy()
        self.model.eval()

    @classmethod
    def save_checkpoint(
        cls,
        model: ClairletModel,
        out_dir: str | Path,
        *,
        model_id: str = "Qwen/Qwen3.5-0.8B",
        revision: str = "2fc06364715b",
        calibration: dict[str, Any] | None = None,
        routing_policy: AdaptiveRoutingPolicy | dict[str, Any] | None = None,
        native_specialists: NativeSpecialistBundle | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        """Persist complete hybrid/adaptive checkpoint (config.json, clairlet_head.pt, lora_adapter/, calibration.json)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        model.save_head_checkpoint(out, extra_meta=extra_meta)

        has_lora = hasattr(model.backbone, "peft_config")
        if has_lora:
            adapter_dir = out / "lora_adapter"
            model.backbone.save_pretrained(str(adapter_dir))

        if native_specialists is not None:
            torch.save(
                {
                    "config": native_specialists.cfg.model_dump(),
                    "state_dict": native_specialists.state_dict(),
                },
                out / "native_specialists.pt",
            )

        policy_obj = (
            routing_policy
            if isinstance(routing_policy, AdaptiveRoutingPolicy)
            else (AdaptiveRoutingPolicy(**routing_policy) if isinstance(routing_policy, dict) else None)
        )
        cfg_payload = {
            "architecture": "clairlet_adaptive_v1" if policy_obj is not None else "clairlet_hybrid_v1",
            "backbone_model_id": model_id,
            "backbone_revision": revision,
            "has_lora_adapter": has_lora,
            "has_native_specialists": native_specialists is not None,
            **({"native_specialist_config": native_specialists.cfg.model_dump()} if native_specialists is not None else {}),
            "head_config": model.head.cfg.model_dump(),
            "supported_field_types": list(SUPPORTED_FIELD_TYPES),
            "head_routed_types": sorted(t.value for t in HEAD_ROUTE_TYPES),
            "generation_routed_types": sorted(t.value for t in GEN_ROUTE_TYPES),
            "unsupported_types": list(UNSUPPORTED_FIELD_TYPES),
            **({"routing_policy": policy_obj.model_dump()} if policy_obj is not None else {}),
            **(extra_meta or {}),
        }
        (out / "config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
        cal_payload = RouteCalibration(**(calibration or {})).model_dump()
        (out / "calibration.json").write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str | None = None,
        local_files_only: bool = True,
        max_seq_len: int = 2048,
        routing_policy: AdaptiveRoutingPolicy | dict[str, Any] | None = None,
    ) -> Extractor:
        """Load a saved Clairlet hybrid or adaptive checkpoint."""
        from peft import PeftModel
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        ckpt_dir = Path(checkpoint_path)
        cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        cal = json.loads((ckpt_dir / "calibration.json").read_text(encoding="utf-8")) if (ckpt_dir / "calibration.json").exists() else {}

        model_id = cfg["backbone_model_id"]
        revision = cfg.get("backbone_revision")
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=local_files_only)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_id, revision=revision, dtype=dtype, local_files_only=local_files_only
        ).to(dev)
        adapter_dir = ckpt_dir / "lora_adapter"
        if cfg.get("has_lora_adapter") and adapter_dir.exists():
            backbone = PeftModel.from_pretrained(backbone, str(adapter_dir))

        head_cfg = ClairletHeadConfig(**cfg["head_config"])
        clairlet_model = ClairletModel(backbone, tokenizer, head_cfg)
        head_payload = torch.load(ckpt_dir / "clairlet_head.pt", map_location=dev)
        clairlet_model.head.load_state_dict(head_payload["head_state_dict"], strict=True)

        native_specialists: NativeSpecialistBundle | None = None
        spec_path = ckpt_dir / "native_specialists.pt"
        if cfg.get("has_native_specialists") and spec_path.exists():
            spec_payload = torch.load(spec_path, map_location=dev)
            spec_cfg = NativeSpecialistConfig(**spec_payload["config"])
            native_specialists = NativeSpecialistBundle(spec_cfg).to(dev)
            native_specialists.load_state_dict(spec_payload["state_dict"], strict=True)

        loaded_policy = routing_policy or cfg.get("routing_policy")
        return cls(
            clairlet_model,
            model_id=model_id,
            revision=revision,
            calibration=cal,
            routing_policy=loaded_policy,
            native_specialists=native_specialists,
            checkpoint_dir=ckpt_dir,
            max_seq_len=max_seq_len,
        )

    def _run_head_route(
        self,
        rec: CanonicalRecord,
        fields: dict[str, FieldSpec],
        *,
        allow_compute_head: bool,
        include_raw_signals: bool,
    ) -> dict[str, dict[str, Any]]:
        if not fields:
            return {}
        head_rec = rec.model_copy(update={"fields": fields})
        encoded = encode_clairlet_record(
            self.model.tokenizer,
            head_rec,
            max_length=self.max_seq_len,
            head_only_compute=allow_compute_head,
        )
        if encoded is None:
            return {
                fn: {
                    "value": None,
                    "status": ValueStatus.FAILED_EXTRACTION.value,
                    "route_used": "clairlet_head:encoding_budget_exceeded",
                    "confidence": None,
                    "p_null": None,
                }
                for fn in fields
            }
        out = self.model.forward_encoded(encoded)
        preds = decode_clairlet_outputs(
            out,
            encoded,
            null_threshold=self.route_calibration.null_threshold,
            null_temperature=self.route_calibration.null_temperature,
            per_type_null_threshold=self.route_calibration.per_type_null_threshold,
            per_type_null_temperature=self.route_calibration.per_type_null_temperature,
            include_raw_signals=include_raw_signals,
        )
        for fn, sp in fields.items():
            if fn not in preds:
                preds[fn] = {
                    "value": None,
                    "status": ValueStatus.FAILED_EXTRACTION.value,
                    "route_used": "clairlet_head:skipped_type",
                    "confidence": None,
                    "p_null": None,
                }
                continue
            p = preds[fn]
            sig = (p.get("raw_signals") or {}).get("slot_top1_prob")
            pred_null = p["status"] in {ValueStatus.MISSING.value, ValueStatus.EXPLICIT_NULL.value} or p["value"] is None
            cal_conf = self.route_calibration.calibrate_correctness(
                p["route_used"],
                p_null=p.get("p_null"),
                slot_signal=sig,
                predicted_null=pred_null,
            )
            if cal_conf is not None:
                p["confidence"] = cal_conf
                p["raw_confidence"] = round(p["p_null"] if pred_null else (sig if sig is not None else 1.0 - p["p_null"]), 4)
        return preds

    def _run_native_specialists(
        self,
        rec: CanonicalRecord,
        null_fields: dict[str, FieldSpec],
        bool_fields: dict[str, FieldSpec],
    ) -> dict[str, dict[str, Any]]:
        """Run one prefill pass to score optional native null & boolean specialists."""
        if self.native_specialists is None or (not null_fields and not bool_fields):
            return {}
        ordered_names = list(dict.fromkeys([*null_fields.keys(), *bool_fields.keys()]))
        encoded = encode_specialist_queries(
            self.model.tokenizer,
            rec,
            ordered_names,
            max_length=self.max_seq_len,
        )
        if encoded is None:
            return {}
        device = next(self.native_specialists.parameters()).device
        input_ids = torch.tensor([encoded.input_ids], dtype=torch.long, device=device)
        hidden = self.model.extract_hidden_states(input_ids, torch.ones_like(input_ids))[0]

        out: dict[str, dict[str, Any]] = {}
        t_null = max(0.05, float(self.route_calibration.native_null_temperature))
        t_bool = max(0.05, float(self.route_calibration.native_boolean_temperature))

        if null_fields and self.native_specialists.null_head is not None:
            null_names = [fn for fn in null_fields if fn in encoded.query_positions]
            if null_names:
                q_null = torch.stack([hidden[encoded.query_positions[fn]] for fn in null_names], dim=0)
                raw_logits = self.native_specialists.forward_null(q_null).float().cpu()
                p_nulls = torch.sigmoid(raw_logits / t_null).tolist()
                for fn, raw_l, pn in zip(null_names, raw_logits.tolist(), p_nulls, strict=True):
                    out[fn] = {
                        "kind": "null",
                        "raw_null_logit": float(raw_l),
                        "p_null": float(pn),
                        "confidence": float(pn),
                    }

        if bool_fields and self.native_specialists.boolean_head is not None:
            bool_names = [fn for fn in bool_fields if fn in encoded.query_positions]
            if bool_names:
                q_bool = torch.stack([hidden[encoded.query_positions[fn]] for fn in bool_names], dim=0)
                raw_logits = self.native_specialists.forward_boolean(q_bool).float().cpu()
                probs = torch.softmax(raw_logits / t_bool, dim=-1)
                for row_idx, fn in enumerate(bool_names):
                    p_row = probs[row_idx]
                    pred_cls = int(p_row.argmax().item())
                    max_p = float(p_row[pred_cls].item())
                    p_null_b = float(p_row[BOOL_CLASS_NULL].item())
                    if pred_cls == BOOL_CLASS_NULL:
                        b_val: bool | None = None
                        b_status = ValueStatus.EXPLICIT_NULL.value
                    elif pred_cls == BOOL_CLASS_TRUE:
                        b_val = True
                        b_status = ValueStatus.PRESENT.value
                    else:
                        b_val = False
                        b_status = ValueStatus.PRESENT.value
                    out[fn] = {
                        "kind": "boolean",
                        "value": b_val,
                        "status": b_status,
                        "raw_logits": [float(x) for x in raw_logits[row_idx].tolist()],
                        "probs": [float(x) for x in p_row.tolist()],
                        "p_null": p_null_b,
                        "confidence": max_p,
                    }
        return out

    def _run_gen_batch_route(
        self,
        rec: CanonicalRecord,
        fields: dict[str, FieldSpec],
        *,
        max_new_tokens: int,
        collect_scores: bool = False,
    ) -> dict[str, dict[str, Any]]:
        if not fields:
            return {}
        sub_rec = rec.model_copy(update={"fields": fields})
        prompt = serialize_sft_record(sub_rec)["prompt"]
        device = next(self.model.head.parameters()).device
        tok = self.model.tokenizer
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        gen_out = self.model.backbone.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
            return_dict_in_generate=True,
            output_scores=collect_scores,
        )
        seq_ids = gen_out.sequences[0, enc["input_ids"].shape[1] :]
        raw_txt = tok.decode(seq_ids, skip_special_tokens=False)
        parsed, s_ok, f_ok = parse_generated_json(raw_txt)
        mean_p, min_p = _mean_seq_token_prob(gen_out, enc["input_ids"].shape[1], tok.eos_token_id) if collect_scores else (None, None)

        out: dict[str, dict[str, Any]] = {}
        for fn, sp in fields.items():
            if not f_ok or not isinstance(parsed, dict):
                val, st = None, ValueStatus.FAILED_EXTRACTION
            elif fn not in parsed:
                val, st = None, ValueStatus.MISSING
            else:
                val, st = coerce_batch_field_value(parsed[fn], sp, rec.reference_date)
            pred_null = st in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or val is None
            cal_conf = self.route_calibration.calibrate_correctness(
                "gen_batch",
                p_null=None,
                slot_signal=mean_p,
                predicted_null=pred_null,
            )
            out[fn] = {
                "value": val,
                "status": st.value,
                "route_used": "gen_batch",
                "confidence": cal_conf,
                "raw_confidence": mean_p,
                "p_null": None,
                "strict_json_valid": s_ok,
                "raw_text": raw_txt.split("<|im_end|>", 1)[0].strip(),
                **({"raw_signals": {"gen_mean_token_prob": mean_p, "gen_min_token_prob": min_p}} if collect_scores else {}),
                **({"unit": sp.unit} if sp.unit else {}),
            }
        return out

    def _run_gen_field_route(
        self,
        rec: CanonicalRecord,
        fields: dict[str, FieldSpec],
        *,
        max_new_tokens: int,
        collect_scores: bool = False,
    ) -> dict[str, dict[str, Any]]:
        if not fields:
            return {}
        device = next(self.model.head.parameters()).device
        tok = self.model.tokenizer
        out: dict[str, dict[str, Any]] = {}
        for fn, sp in fields.items():
            prompt, _ = format_clairic_field_prompt(rec, fn, sp, None)
            enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            gen_out = self.model.backbone.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
                return_dict_in_generate=True,
                output_scores=collect_scores,
            )
            gen_txt = tok.decode(gen_out.sequences[0, enc["input_ids"].shape[1] :], skip_special_tokens=False)
            val, status = _parse_field_generation_answer(gen_txt, sp, rec.reference_date)
            mean_p, min_p = _mean_seq_token_prob(gen_out, enc["input_ids"].shape[1], tok.eos_token_id) if collect_scores else (None, None)
            pred_null = status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or val is None
            cal_conf = self.route_calibration.calibrate_correctness(
                "field_generation",
                p_null=None,
                slot_signal=mean_p,
                predicted_null=pred_null,
            )
            out[fn] = {
                "value": val,
                "status": status.value,
                "route_used": "field_generation",
                "confidence": cal_conf,
                "raw_confidence": mean_p,
                "p_null": None,
                "raw_text": gen_txt.split("<|im_end|>", 1)[0].strip(),
                **({"raw_signals": {"gen_mean_token_prob": mean_p, "gen_min_token_prob": min_p}} if collect_scores else {}),
                **({"unit": sp.unit} if sp.unit else {}),
            }
        return out

    @torch.no_grad()
    def extract(
        self,
        *,
        state: str,
        fields: dict[str, dict[str, Any] | FieldSpec],
        reference_date: str | None = None,
        max_new_tokens: int = 128,
        use_head_for_compute: bool = False,
        routing_policy: AdaptiveRoutingPolicy | None = None,
        enable_fallback: bool = True,
        collect_scores: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Run typed hybrid/adaptive extraction with optional secondary fallback and calibrated signals."""
        specs = {k: _coerce_field_spec(k, v) for k, v in fields.items()}
        policy = routing_policy or self.routing_policy
        rec = CanonicalRecord(
            record_id="inference_request",
            document_id="inference_doc",
            source_dataset="local_inference",
            source_record_id="inference_request",
            source_revision="runtime",
            source_license="Apache-2.0",
            verification_tier=VerificationTier.BRONZE,
            document_text=state,
            reference_date=reference_date,
            fields=specs,
        )

        results: dict[str, dict[str, Any]] = {}
        head_fields: dict[str, FieldSpec] = {}
        gen_batch_fields: dict[str, FieldSpec] = {}
        gen_field_fields: dict[str, FieldSpec] = {}
        null_veto_fields: dict[str, FieldSpec] = {}

        need_raw = collect_scores or enable_fallback or bool(self.route_calibration.correctness_calibrators)

        for fname, sp in specs.items():
            if sp.type in UNSUPPORTED_ROUTE_TYPES:
                results[fname] = {
                    "value": None,
                    "status": ValueStatus.UNSUPPORTED.value,
                    "route_used": "unsupported",
                    "confidence": None,
                    "p_null": None,
                }
                continue

            if use_head_for_compute and sp.type == FieldType.COMPUTE:
                chosen_route = "head"
            else:
                chosen_route = policy.primary_route(sp.type.value)

            # Safeguard: if a field type has no head implementation yet, fall back to gen_batch cleanly
            if chosen_route == "head" and field_route_kind(sp) is None:
                chosen_route = "gen_batch"

            if chosen_route == "head":
                head_fields[fname] = sp
            elif chosen_route == "gen_batch":
                gen_batch_fields[fname] = sp
                if sp.type.value in policy.null_veto_types and field_route_kind(sp) is not None:
                    null_veto_fields[fname] = sp
            else:
                gen_field_fields[fname] = sp
                if sp.type.value in policy.null_veto_types and field_route_kind(sp) is not None:
                    null_veto_fields[fname] = sp

        if head_fields or null_veto_fields:
            combined_head = {**head_fields, **null_veto_fields}
            head_res = self._run_head_route(
                rec,
                combined_head,
                allow_compute_head=use_head_for_compute or any(sp.type == FieldType.COMPUTE for sp in combined_head.values()),
                include_raw_signals=need_raw,
            )
            for fn in head_fields:
                results[fn] = head_res[fn]
        else:
            head_res = {}

        spec_res: dict[str, dict[str, Any]] = {}
        if self.native_specialists is not None and (policy.selective_null_prefilter or policy.selective_boolean_specialist) and gen_batch_fields:
            sel_null_fields = (
                {
                    fn: sp
                    for fn, sp in gen_batch_fields.items()
                    if sp.type.value in policy.selective_null_types and self.native_specialists.null_head is not None
                }
                if policy.selective_null_prefilter
                else {}
            )
            sel_bool_fields = (
                {
                    fn: sp
                    for fn, sp in gen_batch_fields.items()
                    if sp.type == FieldType.BOOLEAN and self.native_specialists.boolean_head is not None
                }
                if policy.selective_boolean_specialist
                else {}
            )
            spec_res = self._run_native_specialists(rec, sel_null_fields, sel_bool_fields)
            for fn in list(sel_null_fields):
                sr = spec_res.get(fn)
                if sr is not None and sr["kind"] == "null" and float(sr["p_null"]) >= policy.selective_null_accept_threshold:
                    pn = round(float(sr["p_null"]), 4)
                    results[fn] = {
                        "value": None,
                        "status": ValueStatus.EXPLICIT_NULL.value,
                        "route_used": "native_null_specialist",
                        "confidence": pn,
                        "raw_confidence": pn,
                        "p_null": pn,
                        "specialist_accepted": True,
                    }
                    gen_batch_fields.pop(fn, None)
            for fn in list(sel_bool_fields):
                sr = spec_res.get(fn)
                if sr is not None and sr["kind"] == "boolean" and float(sr["confidence"]) >= policy.selective_boolean_accept_threshold:
                    conf_b = round(float(sr["confidence"]), 4)
                    results[fn] = {
                        "value": sr["value"],
                        "status": sr["status"],
                        "route_used": "native_boolean_specialist",
                        "confidence": conf_b,
                        "raw_confidence": conf_b,
                        "p_null": round(float(sr["p_null"]), 4),
                        "specialist_accepted": True,
                    }
                    gen_batch_fields.pop(fn, None)

        if gen_batch_fields:
            # Larger token budget for full-schema JSON across multiple fields
            batch_budget = max(max_new_tokens, min(512, 96 + 48 * len(gen_batch_fields)))
            batch_out = self._run_gen_batch_route(
                rec,
                gen_batch_fields,
                max_new_tokens=batch_budget,
                collect_scores=need_raw,
            )
            for fn, br in batch_out.items():
                if fn in spec_res and br.get("p_null") is None:
                    br["p_null"] = round(float(spec_res[fn]["p_null"]), 4)
            results.update(batch_out)

        if gen_field_fields:
            results.update(
                self._run_gen_field_route(
                    rec,
                    gen_field_fields,
                    max_new_tokens=max_new_tokens,
                    collect_scores=need_raw,
                )
            )

        # Apply optional calibrated head null-veto on gen-routed fields
        for fn in null_veto_fields:
            hr = head_res.get(fn)
            gr = results.get(fn)
            if hr and gr and hr["status"] == ValueStatus.EXPLICIT_NULL.value:
                results[fn] = {
                    **gr,
                    "value": None,
                    "status": ValueStatus.EXPLICIT_NULL.value,
                    "p_null": hr.get("p_null"),
                    "null_veto_applied": True,
                    "raw_gen_candidate": gr.get("value"),
                    "route_used": f"{gr['route_used']}+head_null_veto",
                }
            elif hr and gr:
                gr["p_null"] = hr.get("p_null")

        # Optional secondary fallback triggered ONLY on genuine invalid state or low calibrated confidence
        if enable_fallback and policy.fallback_map:
            fb_head: dict[str, FieldSpec] = {}
            fb_batch: dict[str, FieldSpec] = {}
            fb_field: dict[str, FieldSpec] = {}
            for fn, sp in specs.items():
                if fn not in results or results[fn]["status"] == ValueStatus.UNSUPPORTED.value:
                    continue
                sec = policy.fallback_route(sp.type.value)
                if not sec:
                    continue
                cur = results[fn]
                # Skip fallback if primary already triggered null veto intentionally
                if cur.get("null_veto_applied"):
                    continue
                conf_thr = float(policy.fallback_conf_threshold.get(sp.type.value, 0.0))
                is_failed = cur["status"] == ValueStatus.FAILED_EXTRACTION.value
                low_conf = cur.get("confidence") is not None and float(cur["confidence"]) < conf_thr and conf_thr > 0.0
                if not (is_failed or low_conf):
                    continue
                if sec == "head" and field_route_kind(sp) is not None:
                    fb_head[fn] = sp
                elif sec == "gen_batch":
                    fb_batch[fn] = sp
                elif sec == "gen_field":
                    fb_field[fn] = sp

            fb_preds: dict[str, dict[str, Any]] = {}
            if fb_head:
                fb_preds.update(
                    self._run_head_route(rec, fb_head, allow_compute_head=True, include_raw_signals=need_raw)
                )
            if fb_batch:
                batch_budget = max(max_new_tokens, min(512, 96 + 48 * len(fb_batch)))
                fb_preds.update(
                    self._run_gen_batch_route(rec, fb_batch, max_new_tokens=batch_budget, collect_scores=need_raw)
                )
            if fb_field:
                fb_preds.update(
                    self._run_gen_field_route(rec, fb_field, max_new_tokens=max_new_tokens, collect_scores=need_raw)
                )

            for fn, sec_pred in fb_preds.items():
                pri_pred = results[fn]
                results[fn] = {
                    **sec_pred,
                    "fallback_invoked": True,
                    "primary_route": pri_pred.get("route_used"),
                    "primary_value": pri_pred.get("value"),
                    "primary_confidence": pri_pred.get("confidence"),
                    "route_used": f"{pri_pred.get('route_used')}->{sec_pred.get('route_used')}",
                }

        return {fname: results[fname] for fname in specs}
