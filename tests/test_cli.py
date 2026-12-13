"""End-to-end offline CLI smoke tests using Typer CliRunner."""

from pathlib import Path

from typer.testing import CliRunner

from clairlet.cli import app

runner = CliRunner()


def test_offline_cli_workflow(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CLAIRLET_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CLAIRLET_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("CLAIRLET_CACHE_DIR", str(tmp_path / "cache"))

    for args in [
        ["doctor"],
        ["sources", "inspect"],
        ["generate", "--count", "15", "--seed", "42"],
        ["validate"],
        ["annotate", "--teacher", "mock", "--limit", "10"],
        ["annotate", "--teacher", "local-flash", "--dry-run"],
        ["annotate", "--teacher", "cloudflare-27b", "--dry-run"],
        ["audit", "--sample-size", "10"],
        ["prepare", "--format", "sft"],
        ["prepare", "--format", "field-level"],
        ["benchmark"],
        ["publish", "--dry-run"],
    ]:
        res = runner.invoke(app, args)
        assert res.exit_code == 0, f"CLI failed for {args}: {res.stdout}\n{res.stderr}"

    assert (tmp_path / "data" / "canonical.parquet").exists()
    for sp in ("train", "validation", "calibration", "test"):
        assert (tmp_path / "artifacts" / f"{sp}_sft.jsonl").exists()
        assert (tmp_path / "artifacts" / f"{sp}_field_level.jsonl").exists()
    assert (tmp_path / "artifacts" / "DRAFT_DATASET_CARD.md").exists()
