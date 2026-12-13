"""Unit tests for all 6 public dataset adapters and malformed-row rejection."""

from clairlet.sources import (
    GuideXAdapter,
    LiquidAIStructuredAdapter,
    LocalLlamaTypedAdapter,
    TasksourceJevAdapter,
    TasksourceProceduralAdapter,
    TasksourceSyntheticAdapter,
)


def test_tasksource_procedural_and_synthetic_adapters() -> None:
    proc = TasksourceProceduralAdapter()
    row = {
        "id": "p1",
        "source": "business_document_extraction",
        "split": "train",
        "state": "Policy deductible is two months notice.",
        "fields": [{"name": "notice", "type": "text", "instruction": "Notice period"}],
        "answers": [{"null": False, "values": [{"text": "two months", "start": 21, "end": 31}]}],
        "metadata": '{"family": "insurance_policy"}',
        "level": "0",
    }
    rec, err = proc.convert_row(row)
    assert err is None and rec is not None
    assert rec.original_labels["notice"].value == "two months"

    synth = TasksourceSyntheticAdapter()
    rec2, err2 = synth.convert_row({
        "id": "s1",
        "state": "Vessel: NORDIC STAR",
        "fields": [{"name": "vessel", "type": "text", "instruction": "Vessel"}],
        "answers": [{"null": False, "values": [{"text": "NORDIC STAR", "start": 8, "end": 19}]}],
        "metadata": '{"domain": "maritime"}',
    })
    assert err2 is None and rec2 is not None and rec2.document_category == "maritime"


def test_liquidai_localllama_jev_guidex_and_rejections() -> None:
    liq = LiquidAIStructuredAdapter()
    rec_l, err_l = liq.convert_row({
        "id": "ext-1",
        "doc_type": "medical",
        "language": "en",
        "schema": '{"type":"object","properties":{"name":{"type":"string"},"notes":{"type":["string","null"]}}}',
        "document": "Patient: Eleanor Okafor",
        "extraction": '{"name":"Eleanor Okafor","notes":null}',
    })
    assert err_l is None and rec_l is not None
    assert rec_l.original_labels["notes"].value is None

    llama = LocalLlamaTypedAdapter()
    rec_ll, err_ll = llama.convert_row({
        "id": "sq-1",
        "family": "squad2",
        "state": "Sanskrit began in an oral tradition.",
        "reference_date": "None",
        "fields": '{"tradition": {"type": "text", "instructions": "Which tradition?"}}',
        "gold": '{"tradition": {"value": "oral tradition", "alts": [], "spans": [[21, 35]]}}',
    })
    assert err_ll is None and rec_ll is not None and rec_ll.reference_date is None

    jev = TasksourceJevAdapter()
    rec_j, err_j = jev.convert_row({
        "id": "jev1",
        "source": "ud/ewt",
        "state": "He tried.",
        "fields": [{"name": "subj", "type": "list", "instruction": "Subjects"}],
        "answers": [{"null": False, "values": [{"text": "He", "start": 0, "end": 2}]}],
        "license": "cc-by-sa-4.0",
        "license_use": "commercial",
    })
    assert err_j is None and rec_j is not None and rec_j.commercial_allowed

    gx = GuideXAdapter()
    rec_g, err_g = gx.convert_row({
        "ids": "u1",
        "task_id": "fineweb",
        "unlabelled_sentence": "Alice works at Northwind.",
        "text": "class Person:\n    name: str",
        "labels": '[Person(name="Alice")]',
    })
    assert err_g is None and rec_g is not None and rec_g.original_labels["Person"].value == ["Alice"]

    # Reject malformed rows cleanly
    bad_rec, bad_err = liq.convert_row({"id": "bad", "document": "", "schema": "{}", "extraction": "{}"})
    assert bad_rec is None and bad_err == "empty_document"
