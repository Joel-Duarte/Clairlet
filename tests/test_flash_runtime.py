"""Unit and CPU grammar-contract tests for Clairlet Flash runtime and Nano+Flash cascade."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from clairlet.research.gpu_ledger import Phase12GpuLedger, read_gpu_ledger_summary
from clairlet.runtime.cascade import (
    CascadePolicy,
    select_calibration_quantile,
    select_fields_for_correction,
)
from clairlet.runtime.flash import (
    FLASH_MODEL_ID,
    FLASH_MODEL_REVISION,
    BoundedGrammarCache,
    FlashConfig,
    FlashExtractor,
    build_field_json_schema,
    compute_cache_bytes,
    describe_field_contract,
    extract_finite_candidates,
    find_evidence_offsets,
    find_literal_spans,
    format_fair_full_json_prompt,
    format_flash_slot_completion,
    format_flash_slot_prompt,
    lane_confidence_from_logprobs,
    match_flash_prediction,
    parse_strict_json,
    safe_field_json_schema,
    score_flash_result,
    typed_values_equal,
)
from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldLabel,
    FieldSpec,
    FieldType,
    MediaRef,
    SourceSpan,
    ValueStatus,
)


def test_ml_extra_declares_runtime_jsonschema_dependency() -> None:
    project_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(project_path.read_text(encoding="utf-8"))
    ml_dependencies = project["project"]["optional-dependencies"]["ml"]

    assert any(dependency.startswith("jsonschema>=") for dependency in ml_dependencies)


def _sample_record() -> CanonicalRecord:
    doc = (
        "Vendor: Oak Studio.\n"
        "Issued 15 April 2026.\n"
        "Revised total EUR 42.79.\n"
        "Payment was explicitly declined.\n"
        "Delivery zone: north.\n"
        "Items: pen; notebook; pen.\n"
        "Courier UPS, tracking ID PR002."
    )
    return CanonicalRecord(
        record_id="test::flash-001",
        document_id="test::flash-doc-001",
        source_dataset="local/test",
        source_record_id="flash-001",
        source_revision="1",
        source_license="Apache-2.0",
        document_text=doc,
        schema_family="test-invoice",
        fields={
            "vendor": FieldSpec(name="vendor", type=FieldType.TEXT, instructions="Vendor name."),
            "total": FieldSpec(
                name="total",
                type=FieldType.NUMBER,
                instructions="Revised total.",
                unit="EUR",
                decimals=2,
            ),
            "issue_date": FieldSpec(name="issue_date", type=FieldType.DATE, instructions="Issue date."),
            "paid": FieldSpec(name="paid", type=FieldType.BOOLEAN, instructions="Was it paid?"),
            "zone": FieldSpec(
                name="zone",
                type=FieldType.ENUM,
                instructions="Delivery zone.",
                enum=["south", "north", "east"],
            ),
            "items": FieldSpec(
                name="items",
                type=FieldType.LIST,
                instructions="Item names in order.",
                items="text",
            ),
            "shipment": FieldSpec(
                name="shipment",
                type=FieldType.OBJECT,
                instructions="Shipment details.",
                properties={
                    "courier": FieldSpec(name="courier", type=FieldType.TEXT, instructions="Courier."),
                    "tracking_id": FieldSpec(
                        name="tracking_id", type=FieldType.TEXT, instructions="Tracking ID."
                    ),
                },
            ),
            "duration": FieldSpec(
                name="duration",
                type=FieldType.DURATION,
                instructions="Transit duration.",
            ),
        },
        verified_labels={
            "vendor": FieldLabel(
                value="Oak Studio",
                evidence_spans=[
                    SourceSpan(
                        start=doc.index("Oak Studio"),
                        end=doc.index("Oak Studio") + len("Oak Studio"),
                        text="Oak Studio",
                    )
                ],
            ),
            "total": FieldLabel(value=42.79),
            "issue_date": FieldLabel(value="2026-04-15"),
            "paid": FieldLabel(value=False),
            "zone": FieldLabel(value="north"),
            "items": FieldLabel(value=["pen", "notebook", "pen"]),
            "shipment": FieldLabel(value={"courier": "UPS", "tracking_id": "PR002"}),
            "duration": FieldLabel(value=None, status=ValueStatus.MISSING),
        },
    )


def test_parse_strict_json_rejects_duplicates_and_nonfinite() -> None:
    assert parse_strict_json('{"a": 1, "b": [true, null]}') == {"a": 1, "b": [True, None]}
    assert parse_strict_json(' "Oak Studio"') == "Oak Studio"
    with pytest.raises(ValueError, match="duplicate"):
        parse_strict_json('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="nonfinite"):
        parse_strict_json("NaN")
    with pytest.raises(ValueError, match="nonfinite"):
        parse_strict_json("Infinity")


def test_cache_bytes_supports_legacy_nested_past_key_values() -> None:
    class Tensor:
        def __init__(self, elements: int, size: int) -> None:
            self.elements = elements
            self.size = size

        def numel(self) -> int:
            return self.elements

        def element_size(self) -> int:
            return self.size

    legacy_cache = ((Tensor(4, 2), Tensor(6, 2)), (Tensor(3, 4), Tensor(2, 4)))
    assert compute_cache_bytes(legacy_cache) == 40


def test_field_schema_compilation_and_validation() -> None:
    rec = _sample_record()
    date_strict = build_field_json_schema(rec.fields["issue_date"], strict_date_pattern=True)
    assert date_strict["pattern"] == r"^\d{4}-\d{2}-\d{2}$"
    assert date_strict["type"] == ["string", "null"]

    date_relaxed = build_field_json_schema(rec.fields["issue_date"], strict_date_pattern=False)
    assert "pattern" not in date_relaxed

    obj_schema = build_field_json_schema(rec.fields["shipment"])
    assert obj_schema["additionalProperties"] is False
    assert set(obj_schema["required"]) == {"courier", "tracking_id"}

    assert safe_field_json_schema(rec.fields["duration"]) is None
    assert "EUR" in describe_field_contract(
        rec.fields["total"], build_field_json_schema(rec.fields["total"])
    )

    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        return

    assert Draft202012Validator(date_strict).is_valid("2026-04-15")
    assert not Draft202012Validator(date_strict).is_valid("15/04/2026")
    assert Draft202012Validator(date_strict).is_valid(None)
    assert Draft202012Validator(date_relaxed).is_valid("15 April 2026")
    assert Draft202012Validator(obj_schema).is_valid({"courier": "UPS", "tracking_id": "PR002"})
    assert not Draft202012Validator(obj_schema).is_valid({"courier": "UPS"})


def test_flash_slot_and_fair_json_prompt_boundaries() -> None:
    rec = _sample_record()
    slot_prompt = format_flash_slot_prompt(rec, "shipment", rec.fields["shipment"])
    assert slot_prompt.endswith('{"shipment":')
    assert "tracking_id" in slot_prompt
    assert "<|im_start|>assistant\n<think>\n\n</think>\n" in slot_prompt

    date_prompt = format_flash_slot_prompt(rec, "issue_date", rec.fields["issue_date"])
    assert date_prompt.endswith('{"issue_date":')
    assert "YYYY-MM-DD" in date_prompt

    comp_str = format_flash_slot_completion("Oak Studio")
    assert comp_str == ' "Oak Studio"}'
    assert parse_strict_json(comp_str[:-1]) == "Oak Studio"
    assert format_flash_slot_completion(None) == " null}"

    fair_prompt = format_fair_full_json_prompt(rec)
    assert "tracking_id" in fair_prompt
    assert "YYYY-MM-DD" in fair_prompt
    assert fair_prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n")


def test_evidence_offsets_and_recursive_matching() -> None:
    rec = _sample_record()
    assert find_literal_spans(rec.document_text, "Oak Studio") == [
        (rec.document_text.index("Oak Studio"), rec.document_text.index("Oak Studio") + 10)
    ]
    assert find_evidence_offsets(rec, rec.fields["issue_date"], "2026-04-15")
    assert find_evidence_offsets(rec, rec.fields["total"], 42.79)

    assert match_flash_prediction(
        rec.fields["items"],
        rec.verified_labels["items"],
        {"value": ["pen", "notebook", "pen"], "state": "present"},
    )
    assert not match_flash_prediction(
        rec.fields["items"],
        rec.verified_labels["items"],
        {"value": ["pen", "notebook"], "state": "present"},
    )
    assert match_flash_prediction(
        rec.fields["shipment"],
        rec.verified_labels["shipment"],
        {"value": {"courier": "UPS", "tracking_id": "PR002"}, "state": "present"},
    )
    assert not match_flash_prediction(
        rec.fields["shipment"],
        rec.verified_labels["shipment"],
        {"value": {"courier": "UPS", "tracking_id": "WRONG"}, "state": "present"},
    )

    dummy_result = {
        "fields": {
            "vendor": {"value": "Oak Studio", "state": "present", "spans": [(8, 18)]},
            "total": {"value": 42.79, "state": "present", "spans": []},
            "issue_date": {"value": "2026-04-15", "state": "present", "spans": []},
            "paid": {"value": False, "state": "present", "spans": []},
            "zone": {"value": "north", "state": "present", "spans": []},
            "items": {"value": ["pen", "notebook", "pen"], "state": "present", "spans": []},
            "shipment": {
                "value": {"courier": "UPS", "tracking_id": "PR002"},
                "state": "present",
                "spans": [],
            },
            "duration": {"value": None, "state": "unsupported", "spans": []},
        }
    }
    scored = score_flash_result(rec, dummy_result)
    by_key = {row["key"]: row for row in scored["scores"]}
    assert by_key["vendor"]["correct"] and by_key["vendor"]["source_overlap"] is True
    assert by_key["items"]["correct"]
    assert by_key["shipment"]["correct"]
    assert not by_key["duration"]["correct"]


def test_finite_candidates_and_confidence_helpers() -> None:
    rec = _sample_record()
    assert extract_finite_candidates(rec, rec.fields["paid"]) == [False, True, None]
    assert extract_finite_candidates(rec, rec.fields["zone"]) == ["south", "north", "east", None]
    assert "2026-04-15" in extract_finite_candidates(rec, rec.fields["issue_date"])
    assert 42.79 in extract_finite_candidates(rec, rec.fields["total"])

    mean_p, min_p = lane_confidence_from_logprobs([-0.1, -0.5])
    assert mean_p is not None and min_p is not None
    assert 0.5 < min_p < mean_p < 1.0
    assert FlashConfig.from_dict(FlashConfig(date_route="finite_qwen").to_dict()).date_route == "finite_qwen"
    composed = FlashConfig(inherited_adapter_path="artifacts/p7d_corrective_out/final_adapter")
    assert FlashConfig.from_dict(composed.to_dict()).inherited_adapter_path == composed.inherited_adapter_path


def test_cascade_confidence_selection_and_caps() -> None:
    rec = _sample_record()
    nano_fields = {
        "vendor": {"confidence": 0.25, "valid": True, "state": "present"},
        "total": {"confidence": 0.90, "valid": True, "state": "present"},
        "issue_date": {"confidence": 0.10, "valid": True, "state": "present"},
        "paid": {"confidence": 0.85, "valid": False, "state": "invalid"},
        "zone": {"confidence": 0.30, "valid": True, "state": "present"},
    }
    pol = CascadePolicy(confidence_threshold=0.35, max_corrections_per_doc=3)
    # paid is invalid (conf 0.85), issue_date 0.10, vendor 0.25, zone 0.30 -> sorted by conf -> top 3
    selected = select_fields_for_correction(rec, nano_fields, pol)
    assert selected == ["issue_date", "vendor", "zone"]

    # With preserve_nano_dates=True, issue_date is skipped so paid (invalid) enters top 3
    pol_dates = CascadePolicy(
        confidence_threshold=0.35,
        max_corrections_per_doc=3,
        preserve_nano_dates=True,
    )
    assert select_fields_for_correction(rec, nano_fields, pol_dates) == ["vendor", "zone", "paid"]

    # Type-aware thresholds
    pol_typed = CascadePolicy(
        confidence_threshold=0.10,
        per_type_thresholds={"text": 0.40, "enum": 0.20},
        max_corrections_per_doc=3,
    )
    assert select_fields_for_correction(rec, nano_fields, pol_typed) == ["issue_date", "vendor", "paid"]
    assert select_calibration_quantile([0.1, 0.2, 0.4, 0.8, 0.9], 0.40) == pytest.approx(0.2)


def test_phase12_gpu_ledger_records_and_enforces_cap(tmp_path: Path) -> None:
    ledger_path = tmp_path / "phase12_gpu_ledger.json"
    with Phase12GpuLedger("smoke_job", ledger_path=ledger_path, budget_gpu_hours=4.0).track() as meta:
        meta["extra"] = {"ok": True}
    summary = read_gpu_ledger_summary(ledger_path)
    assert summary["job_count"] == 1
    assert summary["budget_gpu_hours"] == 4.0
    assert summary["remaining_gpu_hours"] <= 4.0

    with pytest.raises(RuntimeError, match="GPU budget reached"):
        with Phase12GpuLedger("over_cap", ledger_path=ledger_path, budget_gpu_hours=0.0).track():
            pass


def test_xgrammar_repaired_boundary_tokens_on_real_qwen_tokenizer() -> None:
    """Verify repaired object_close XGrammar accepts real Qwen leading-space tokens & rejects premature EOS."""
    xgr = pytest.importorskip("xgrammar")
    transformers = pytest.importorskip("transformers")

    tok = transformers.AutoTokenizer.from_pretrained(
        FLASH_MODEL_ID,
        revision=FLASH_MODEL_REVISION,
        local_files_only=True,
    )
    vocab = len(tok)
    compiler = xgr.GrammarCompiler(
        xgr.TokenizerInfo.from_huggingface(tok, vocab_size=vocab, stop_token_ids=[tok.eos_token_id])
    )
    rec = _sample_record()
    cases = [
        (rec.fields["vendor"], ' "Oak Studio"}'),
        (rec.fields["vendor"], " null}"),
        (rec.fields["total"], " 42.79}"),
        (rec.fields["issue_date"], ' "2026-04-15"}'),
        (rec.fields["items"], ' ["pen", "notebook"]}'),
        (rec.fields["shipment"], ' {"courier": "UPS", "tracking_id": "PR002"}}'),
    ]
    for spec, completion in cases:
        contract = build_field_json_schema(spec)
        encoded = __import__("json").dumps(contract, sort_keys=True, ensure_ascii=False)
        scalar = xgr.Grammar.from_json_schema(encoded, any_whitespace=True)
        compiled = compiler.compile_grammar(
            f'{scalar}\nslot_value ::= [ \\t\\r\\n]* root [ \\t\\r\\n]* "}}"',
            root_rule_name="slot_value",
        )
        matcher = xgr.GrammarMatcher(compiled)
        # Premature EOS must be rejected before any value/closing delimiter
        assert not matcher.accept_token(tok.eos_token_id)
        token_ids = tok(completion, add_special_tokens=False)["input_ids"]
        assert len(token_ids) >= 2
        for tid in token_ids:
            assert matcher.accept_token(tid), f"Rejected token {tok.decode([tid])!r} in {completion!r}"
        assert matcher.is_completed()


def test_bounded_grammar_cache_lru_and_stats() -> None:
    cache = BoundedGrammarCache(max_entries=2)
    assert cache.get(("k1",)) is None
    cache.put(("k1",), "g1")
    cache.put(("k2",), "g2")
    assert cache.get(("k1",)) == "g1"  # k1 becomes MRU
    cache.put(("k3",), "g3")  # evicts k2
    assert ("k2",) not in cache
    assert ("k1",) in cache and ("k3",) in cache
    st = cache.stats()
    assert st == {"entries": 2, "max_entries": 2, "hits": 1, "misses": 1, "evictions": 1}


def test_unordered_list_comparison_preserves_multiplicity() -> None:
    unordered = FieldSpec(name="tags", type=FieldType.LIST, items="text", ordered=False)
    ordered = FieldSpec(name="tags", type=FieldType.LIST, items="text", ordered=True)
    assert typed_values_equal(unordered, ["a", "b", "a"], ["b", "a", "a"])
    assert not typed_values_equal(unordered, ["a", "b", "a"], ["a", "b", "b"])
    assert not typed_values_equal(ordered, ["a", "b", "a"], ["b", "a", "a"])


def test_targeted_boolean_prompt_only_changes_boolean_fields() -> None:
    rec = _sample_record()
    for fname in ("vendor", "total", "issue_date", "zone", "items"):
        p_rich = format_flash_slot_prompt(rec, fname, rec.fields[fname], boolean_prompt_mode="rich")
        p_targ = format_flash_slot_prompt(
            rec, fname, rec.fields[fname], boolean_prompt_mode="targeted_boolean"
        )
        assert p_rich == p_targ
    p_bool_rich = format_flash_slot_prompt(rec, "paid", rec.fields["paid"], boolean_prompt_mode="rich")
    p_bool_targ = format_flash_slot_prompt(
        rec, "paid", rec.fields["paid"], boolean_prompt_mode="targeted_boolean"
    )
    assert p_bool_rich != p_bool_targ
    assert "explicitly negates" in p_bool_targ


def test_text_only_runtime_rejects_media_inputs() -> None:
    rec_with_media = _sample_record().model_copy(
        update={"media": [MediaRef(media_type="image", uri="file:///tmp/page1.png")]}
    )
    dummy = object.__new__(FlashExtractor)
    dummy.text_only = True
    with pytest.raises(ValueError, match="no multimodal processor path.*non-empty media"):
        dummy.extract(rec_with_media)
    with pytest.raises(ValueError, match="no multimodal processor path.*image/video"):
        dummy.extract(_sample_record(), images=["fake"])
    dummy.text_only = False
    with pytest.raises(ValueError, match="no multimodal processor path.*non-empty media"):
        dummy.extract(rec_with_media)
