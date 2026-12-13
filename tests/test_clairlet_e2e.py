"""End-to-end integration tests for Qwen3.5-0.8B + ClairletHead (C1/C2/C3)."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def test_deterministic_number_and_date_roundtrip() -> None:
    from clairlet.models.clairlet_model import (
        components_to_number,
        number_to_components,
        parse_iso_date_parts,
    )

    for num in (0.0, 42.5, -1999.25, 0.00314, 1234567.89):
        comp = number_to_components(num)
        assert comp is not None
        rec = components_to_number(*comp)
        assert rec == pytest.approx(num, rel=1e-6, abs=1e-9)

    dp = parse_iso_date_parts("2026-04-19")
    assert dp == ([2, 0, 2, 6], 3, 18)


def test_full_backbone_clairlet_forward_backward_save_load_and_c3_freeze(tmp_path: Path) -> None:
    """Real Qwen/Qwen3.5-0.8B + ClairletHead forward/backward/decode/save/load on real dataset rows."""
    import os

    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    from clairlet.models.clairlet_model import (
        ClairletModel,
        build_head_config,
        compute_clairlet_loss,
        decode_clairlet_outputs,
        encode_clairlet_record,
        encode_clairlet_targets,
        init_c3_from_downloaded_teacher,
    )
    from clairlet.schemas.canonical import (
        CanonicalRecord,
        FieldLabel,
        FieldSpec,
        FieldType,
        SourceSpan,
        SplitName,
        ValueStatus,
        VerificationTier,
    )

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    # Self-contained synthetic fixture (avoids relying on untracked data/ files or canonical splits).
    doc_text = (
        "Invoice #INV-2026-0419\n"
        "Vendor: Northwind Optical Supply\n"
        "Issue Date: 2026-04-19\n"
        "Total Due: USD 1425.50\n"
    )
    vendor_start = doc_text.index("Northwind Optical Supply")
    date_start = doc_text.index("2026-04-19")
    amount_start = doc_text.index("1425.50")
    sample_rec = CanonicalRecord(
        record_id="test::c3-e2e-synthetic-001",
        document_id="test::c3-e2e-doc-001",
        source_dataset="local/test-fixture",
        source_record_id="c3-e2e-001",
        source_revision="1",
        source_license="Apache-2.0",
        split=SplitName.TRAIN,
        verification_tier=VerificationTier.GOLD,
        schema_family="test-invoice",
        document_text=doc_text,
        fields={
            "vendor_name": FieldSpec(name="vendor_name", type=FieldType.TEXT, instructions="Vendor name."),
            "issue_date": FieldSpec(name="issue_date", type=FieldType.DATE, instructions="Invoice issue date."),
            "total_due": FieldSpec(
                name="total_due",
                type=FieldType.NUMBER,
                instructions="Invoice total due in USD.",
                unit="USD",
                decimals=2,
            ),
        },
        verified_labels={
            "vendor_name": FieldLabel(
                value="Northwind Optical Supply",
                status=ValueStatus.PRESENT,
                verification_tier=VerificationTier.GOLD,
                evidence_spans=[
                    SourceSpan(
                        start=vendor_start,
                        end=vendor_start + len("Northwind Optical Supply"),
                        text="Northwind Optical Supply",
                    )
                ],
            ),
            "issue_date": FieldLabel(
                value="2026-04-19",
                status=ValueStatus.PRESENT,
                verification_tier=VerificationTier.GOLD,
                evidence_spans=[
                    SourceSpan(start=date_start, end=date_start + len("2026-04-19"), text="2026-04-19")
                ],
            ),
            "total_due": FieldLabel(
                value=1425.50,
                status=ValueStatus.PRESENT,
                verification_tier=VerificationTier.GOLD,
                evidence_spans=[
                    SourceSpan(start=amount_start, end=amount_start + len("1425.50"), text="1425.50")
                ],
            ),
        },
    )

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", revision="2fc06364715b", local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
        "Qwen/Qwen3.5-0.8B", revision="2fc06364715b", dtype=dtype, local_files_only=True
    ).to(device)

    model = ClairletModel(backbone, tok, build_head_config(route_width=1024))
    audit = init_c3_from_downloaded_teacher(model.head, freeze_copied_decoder=True)
    assert audit["copied_params"] > 30_000_000
    counts = model.configure_stage(
        "stage1_head_only",
        freeze_teacher_decoder=True,
        teacher_frozen_names=set(audit["frozen_names"]),
    )
    assert counts["backbone_trainable_params"] == 0
    assert counts["head_frozen_params"] == audit["frozen_params"] > 30_000_000

    enc = encode_clairlet_record(tok, sample_rec, max_length=1024)
    assert enc is not None and len(enc.fields) >= 3
    out = model.forward_encoded(enc)
    targets = encode_clairlet_targets(enc, device)
    loss, breakdown = compute_clairlet_loss(out, targets)
    assert torch.isfinite(loss) and "null" in breakdown

    loss.backward()
    assert model.head.route_in.weight.grad is not None
    assert float(model.head.route_in.weight.grad.abs().sum().item()) > 0.0
    assert model.head.route_layers[0].self_attn.in_proj_weight.grad is None

    # Verify Stage 2 PEFT LoRA unwrapping + gradient flow with frozen C3 decoder
    from peft import LoraConfig, get_peft_model

    model.backbone = get_peft_model(
        model.backbone,
        LoraConfig(r=8, lora_alpha=16, bias="none", task_type="FEATURE_EXTRACTION", target_modules=["q_proj", "v_proj"]),
    )
    s2_counts = model.configure_stage(
        "stage2_lora_and_head",
        freeze_teacher_decoder=True,
        teacher_frozen_names=set(audit["frozen_names"]),
    )
    assert s2_counts["backbone_trainable_params"] > 0
    model.zero_grad(set_to_none=True)
    out_s2 = model.forward_encoded(enc)
    loss_s2, _ = compute_clairlet_loss(out_s2, targets)
    loss_s2.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.backbone.parameters() if p.requires_grad)
    assert model.head.route_layers[0].self_attn.in_proj_weight.grad is None

    decoded = decode_clairlet_outputs(out, enc)
    assert set(decoded.keys()) == {f.name for f in enc.fields}

    ckpt = model.save_head_checkpoint(tmp_path / "ckpt")
    model.eval()
    with torch.no_grad():
        out_before = model.forward_encoded(enc)
    reloaded = ClairletModel.load_head_checkpoint(backbone, tok, ckpt)
    reloaded.eval()
    with torch.no_grad():
        out_after = reloaded.forward_encoded(enc)
    assert torch.allclose(out_before["null"], out_after["null"], atol=1e-5)
