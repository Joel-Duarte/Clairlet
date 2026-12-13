"""Unified Typer CLI for Clairlet."""

from __future__ import annotations

import json
import platform
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from clairlet.config import ClairletSettings, load_settings
from clairlet.constants import ATTRIBUTION_TEXT, PROJECT_NAME, TAGLINE
from clairlet.evaluation import evaluate_teacher_runs
from clairlet.generators import generate_batch
from clairlet.models import student_architecture_specs
from clairlet.preparation import (
    analyze_duplicates,
    assign_splits,
    check_split_leakage,
    compute_tokenizer_stats,
    export_all_splits,
)
from clairlet.publishing import prepare_publish_dry_run
from clairlet.schemas import (
    CanonicalRecord,
    read_jsonl,
    write_jsonl_atomic,
    write_parquet_atomic,
)
from clairlet.sources import ingest_pilot_sources, inspect_sources
from clairlet.teachers import (
    AnnotationPipeline,
    CloudflareHostedTeacher,
    LocalClairicFlashTeacher,
    MockTeacher,
    select_representative_20,
)
from clairlet.teachers.local_flash import probe_gpu_vram
from clairlet.verification import export_audit_sample, sample_for_audit, validate_dataset

app = typer.Typer(
    name="clairlet",
    help=f"{PROJECT_NAME} — {TAGLINE}",
    no_args_is_help=True,
)
sources_app = typer.Typer(help="Inspect and ingest public extraction datasets.")
app.add_typer(sources_app, name="sources")

console = Console()


def _settings(config: Optional[Path] = None) -> ClairletSettings:
    cfg = load_settings(config)
    cfg.ensure_dirs()
    return cfg


def _load_or_merge_canonical(settings: ClairletSettings) -> list[CanonicalRecord]:
    canon_path = settings.paths.data_dir / "canonical.jsonl"
    if canon_path.exists():
        return read_jsonl(canon_path)
    records: list[CanonicalRecord] = []
    for fname in ("ingested.jsonl", "generated.jsonl"):
        p = settings.paths.data_dir / fname
        if p.exists():
            records.extend(read_jsonl(p))
    return records


def _save_canonical(settings: ClairletSettings, records: list[CanonicalRecord]) -> None:
    write_jsonl_atomic(settings.paths.data_dir / "canonical.jsonl", records)
    write_parquet_atomic(settings.paths.data_dir / "canonical.parquet", records)


def _refresh_canonical_from_parts(settings: ClairletSettings) -> list[CanonicalRecord]:
    existing = {r.record_id: r for r in read_jsonl(settings.paths.data_dir / "canonical.jsonl")}
    merged: list[CanonicalRecord] = []
    for fname in ("ingested.jsonl", "generated.jsonl"):
        p = settings.paths.data_dir / fname
        if p.exists():
            for rec in read_jsonl(p):
                if rec.record_id in existing and existing[rec.record_id].teacher_runs:
                    rec.teacher_runs = existing[rec.record_id].teacher_runs
                merged.append(rec)
    _save_canonical(settings, merged)
    return merged


@app.command()
def doctor(config: Optional[Path] = typer.Option(None, "--config", help="Optional YAML config path.")) -> None:
    """Inspect environment, hardware, paths, and spend guards."""
    cfg = _settings(config)
    gpu = probe_gpu_vram()

    table = Table(title=f"{PROJECT_NAME} Doctor ({TAGLINE})")
    table.add_column("Check", style="cyan")
    table.add_column("Status / Value", style="white")
    table.add_row("Python", f"{sys.version.split()[0]} ({platform.platform()})")
    table.add_row("Data Dir", str(cfg.paths.data_dir.resolve()))
    table.add_row("Artifacts Dir", str(cfg.paths.artifacts_dir.resolve()))
    table.add_row("Cache Dir", str(cfg.paths.cache_dir))
    table.add_row("Model Weights", "Not bundled; configure a compatible checkpoint separately")
    table.add_row("Paid API Allowed", str(cfg.teachers.spend_policy.allow_paid_api))
    table.add_row("Max Daily / Total USD", f"${cfg.teachers.spend_policy.max_daily_spend_usd:.2f} / ${cfg.teachers.spend_policy.max_total_spend_usd:.2f}")
    if gpu.get("gpu_detected"):
        table.add_row("GPU", f"{gpu['gpu_name']} ({gpu['vram_free_mb']} / {gpu['vram_total_mb']} MB free)")
    else:
        table.add_row("GPU", f"Not detected ({gpu.get('reason', 'unknown')})")
    console.print(table)
    console.print(f"[dim]{ATTRIBUTION_TEXT}[/dim]")


@sources_app.command("inspect")
def sources_inspect() -> None:
    """List registered public datasets, pinned revisions, licenses, and known limitations."""
    rows = inspect_sources()
    table = Table(title="Registered Public Extraction Datasets")
    table.add_column("Dataset", style="cyan")
    table.add_column("Revision")
    table.add_column("License")
    table.add_column("Commercial")
    table.add_column("Spans")
    table.add_column("Weight")
    for r in rows:
        table.add_row(
            r["repo_id"],
            r["revision"],
            r["license"],
            "yes" if r["commercial_allowed"] else "restricted",
            "yes" if r["has_source_spans"] else "no",
            f"{r['pilot_weight']:.2f}",
        )
    console.print(table)


@sources_app.command("ingest")
def sources_ingest(
    limit: int = typer.Option(500, "--limit", min=1, help="Total records to ingest across public datasets."),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Ingest and normalize public datasets into canonical format."""
    cfg = _settings(config)
    records, results = ingest_pilot_sources(total_limit=limit)
    write_jsonl_atomic(cfg.paths.data_dir / "ingested.jsonl", records)
    write_parquet_atomic(cfg.paths.data_dir / "ingested.parquet", records)
    merged = _refresh_canonical_from_parts(cfg)

    report_path = cfg.paths.artifacts_dir / "ingestion_report.json"
    report_path.write_text(
        json.dumps([r.model_dump(exclude={"records"}) for r in results], indent=2),
        encoding="utf-8",
    )

    table = Table(title=f"Ingestion Summary (Total ingested: {len(records)}, Canonical: {len(merged)})")
    table.add_column("Source Dataset", style="cyan")
    table.add_column("Accepted", justify="right")
    table.add_column("Rejected", justify="right")
    table.add_column("Error / Notes")
    for r in results:
        note = r.error or (json.dumps(r.rejected_reasons) if r.rejected_reasons else "ok")
        table.add_row(r.source_dataset, str(r.accepted), str(r.rejected), note)
    console.print(table)


@app.command()
def generate(
    count: int = typer.Option(200, "--count", min=1),
    seed: int = typer.Option(42, "--seed"),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Generate reproducible synthetic extraction records using Clairlet Forge."""
    cfg = _settings(config)
    records = generate_batch(count=count, seed=seed)
    write_jsonl_atomic(cfg.paths.data_dir / "generated.jsonl", records)
    write_parquet_atomic(cfg.paths.data_dir / "generated.parquet", records)
    merged = _refresh_canonical_from_parts(cfg)

    by_fam = Counter(r.generator_family or "unknown" for r in records)
    by_lang = Counter(r.language for r in records)
    quarantined = sum(1 for r in records if r.quarantined)
    console.print(
        f"[green]Generated {len(records)} records (seed={seed}, quarantined={quarantined}). "
        f"Canonical corpus: {len(merged)} records.[/green]"
    )
    console.print(f"Families: {dict(by_fam)} | Languages: {dict(by_lang)}")


@app.command()
def validate(config: Optional[Path] = typer.Option(None, "--config")) -> None:
    """Run deterministic verification, adjudication tiers, and group-aware splitting."""
    cfg = _settings(config)
    records = _load_or_merge_canonical(cfg)
    if not records:
        console.print("[red]No canonical records found. Run `clairlet sources ingest` or `clairlet generate` first.[/red]")
        raise typer.Exit(1)

    validated, summary = validate_dataset(records)
    splits = assign_splits(validated)
    leakage = check_split_leakage(validated)
    if leakage.has_leakage:
        console.print(f"[red]Split leakage detected: {leakage.model_dump()}[/red]")
        raise typer.Exit(1)
    _save_canonical(cfg, validated)

    summary["splits"] = splits
    summary["leakage_audit"] = leakage.model_dump()
    (cfg.paths.artifacts_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    console.print(f"[green]Validated {summary['total']} records: valid={summary['valid']}, quarantined={summary['quarantined']}[/green]")
    console.print(f"Tiers: {summary['tier_counts']} | Splits: {splits}")


@app.command()
def annotate(
    teacher: str = typer.Option("mock", "--teacher", help="mock | local-flash | cloudflare-27b | cloudflare-flash-9b"),
    limit: Optional[int] = typer.Option(None, "--limit", min=1),
    dry_run: bool = typer.Option(False, "--dry-run"),
    pilot_20: bool = typer.Option(False, "--pilot-20", help="Restrict to 20 stratified pilot records."),
    concurrency: int = typer.Option(2, "--concurrency", min=1, max=8),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Run resumable, cached teacher annotation (or dry-run inspection)."""
    cfg = _settings(config)
    records = _load_or_merge_canonical(cfg)
    if not records:
        console.print("[red]No canonical records found.[/red]")
        raise typer.Exit(1)

    if teacher == "mock":
        adapter = MockTeacher(seed=cfg.pilot.generate_seed)
    elif teacher == "local-flash":
        adapter = LocalClairicFlashTeacher()
    elif teacher in {"cloudflare-27b", "cloudflare-flash-9b"}:
        adapter = CloudflareHostedTeacher(teacher, cfg)
    else:
        console.print(f"[red]Unknown teacher: {teacher}[/red]")
        raise typer.Exit(2)

    if pilot_20:
        target = select_representative_20(records)
        limit = len(target)
    else:
        target = records[:limit] if limit is not None else records
    if dry_run or teacher != "mock":
        estimate = adapter.dry_run_estimate(target)
        if not dry_run and teacher != "mock":
            console.print("[yellow]Running safety-checked teacher preflight:[/yellow]")
        console.print_json(data=estimate)
        if dry_run:
            return

    if teacher in {"cloudflare-27b", "cloudflare-flash-9b"}:
        policy = cfg.teachers.spend_policy
        if len(target) > policy.pilot_max_requests and not policy.bulk_hosted_authorized:
            console.print(
                f"[red]Bulk hosted annotation (> {policy.pilot_max_requests} requests) is disabled until "
                "terms review & CLAIRLET_BULK_HOSTED_AUTHORIZED=true.[/red]"
            )
            raise typer.Exit(1)

    pipeline = AnnotationPipeline(cfg.paths.cache_dir)
    summary = pipeline.annotate(target, adapter, limit=limit, dry_run=dry_run, concurrency=concurrency)
    validated, _ = validate_dataset(records)
    _save_canonical(cfg, validated)
    console.print(
        f"[green]Teacher `{summary.teacher_name}` complete: considered={summary.total_considered}, "
        f"new={summary.executed_new}, cache_resumed={summary.resumed_from_cache}, "
        f"already_attached={summary.already_attached}, errors={summary.errors}, "
        f"stopped_for_daily_budget={summary.stopped_for_daily_budget}[/green]"
    )


@app.command()
def audit(
    sample_size: int = typer.Option(100, "--sample-size", min=1),
    seed: int = typer.Option(42, "--seed"),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Create a stratified human-review audit sample across agreements and disagreements."""
    cfg = _settings(config)
    records = _load_or_merge_canonical(cfg)
    rows = sample_for_audit(records, sample_size=sample_size, seed=seed)
    out_path = cfg.paths.artifacts_dir / "audit_sample.jsonl"
    export_audit_sample(rows, out_path)
    console.print(f"[green]Exported {len(rows)} stratified audit records to {out_path}[/green]")


@app.command()
def stats(config: Optional[Path] = typer.Option(None, "--config")) -> None:
    """Compute deduplication, overlap, category, and real Qwen3.5 tokenizer statistics."""
    cfg = _settings(config)
    records = _load_or_merge_canonical(cfg)
    if not records:
        console.print("[red]No canonical records found.[/red]")
        raise typer.Exit(1)

    dedup = analyze_duplicates(records)
    leakage = check_split_leakage(records)
    tok_stats = compute_tokenizer_stats(
        records,
        model_id=cfg.tokenizer.primary_student_model,
        cache_dir=cfg.paths.cache_dir,
    )
    lang_counts = dict(Counter(r.language for r in records))
    diff_counts = dict(Counter(r.difficulty.value for r in records))
    source_counts = dict(Counter(r.source_dataset for r in records))
    type_counts: Counter[str] = Counter()
    for r in records:
        for f in r.fields.values():
            type_counts[f.type.value] += 1

    payload = {
        "total_records": len(records),
        "train_records": tok_stats.train_record_count,
        "sources": source_counts,
        "languages": lang_counts,
        "difficulties": diff_counts,
        "field_types": dict(type_counts),
        "dedup": dedup.model_dump(),
        "leakage_audit": leakage.model_dump(),
        "tokenizer": tok_stats.model_dump(),
        "student_head_budgets": student_architecture_specs(),
    }
    stats_path = cfg.paths.artifacts_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    console.print(f"[green]Dataset Stats ({len(records)} records, train={tok_stats.train_record_count}) saved to {stats_path}[/green]")
    console.print(
        f"Unique docs: {dedup.unique_documents} | Redundant dups: {dedup.redundant_duplicate_records} | "
        f"Multi-schema same-doc: {dedup.multi_schema_same_doc_records} | Near-dup pairs: {dedup.near_duplicate_pairs} | "
        f"Leakage: {leakage.has_leakage}"
    )
    console.print(
        f"Tokenizer ({tok_stats.tokenizer_id}, real={tok_stats.measured_with_real_tokenizer}): "
        f"Train-only SFT tokens/epoch={tok_stats.train_only_sft_tokens_per_epoch:,} (all={tok_stats.estimated_sft_tokens_per_epoch:,}), "
        f"Train-only Field-level tokens/epoch={tok_stats.train_only_field_level_tokens_per_epoch:,} (all={tok_stats.estimated_field_level_tokens_per_epoch:,})"
    )


@app.command()
def prepare(
    format: str = typer.Option("sft", "--format", help="sft | field-level | head-targets | distill"),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Export split-aware training, validation, calibration, and test views."""
    cfg = _settings(config)
    records = _load_or_merge_canonical(cfg)
    if not records:
        console.print("[red]No canonical records found.[/red]")
        raise typer.Exit(1)
    leakage = check_split_leakage(records)
    if leakage.has_leakage:
        console.print(f"[red]Refusing export due to split leakage: {leakage.model_dump()}[/red]")
        raise typer.Exit(1)

    fmt = format.strip().lower()
    try:
        summary = export_all_splits(records, cfg.paths.artifacts_dir, fmt)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2)
    for sp, (path, count) in summary.items():
        console.print(f"[green]Exported {count} `{fmt}` rows ({sp}) -> {path}[/green]")


@app.command()
def benchmark(
    teacher: str = typer.Option("mock", "--teacher"),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Evaluate recorded teacher predictions against verified/original ground truth."""
    cfg = _settings(config)
    records = _load_or_merge_canonical(cfg)
    report = evaluate_teacher_runs(records, teacher_name=teacher)
    out = cfg.paths.artifacts_dir / f"benchmark_{teacher}.json"
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    console.print(
        f"[green]Benchmark ({teacher}): records={report.records_evaluated}, "
        f"norm_acc={report.normalized_accuracy:.4f}, exact={report.exact_match:.4f}, "
        f"missing_f1={report.missing_value_f1:.4f}, brier={report.brier_score}, ece={report.expected_calibration_error}[/green]"
    )
    console.print(f"Saved detailed benchmark report to {out}")


@app.command()
def publish(
    dry_run: bool = typer.Option(True, "--dry-run/--no-dry-run"),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Validate licensing/redistribution rules and stage dataset card (dry-run only)."""
    if not dry_run:
        console.print("[red]External publishing is disabled until explicit user approval.[/red]")
        raise typer.Exit(1)
    cfg = _settings(config)
    records = _load_or_merge_canonical(cfg)
    report = prepare_publish_dry_run(records, cfg.paths.artifacts_dir)
    out = cfg.paths.artifacts_dir / "publish_dry_run.json"
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    console.print_json(data=report.model_dump())


if __name__ == "__main__":
    app()
