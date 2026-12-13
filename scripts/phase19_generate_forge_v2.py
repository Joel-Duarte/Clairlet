#!/usr/bin/env python3
"""Generate and verify the Phase 19 Clairlet Forge v2 synthetic dataset.

Examples:
    # Full 100,000-candidate run with full Flash tokenizer/BPE/XGrammar verification:
    .venv-ml/bin/python scripts/phase19_generate_forge_v2.py --target-candidates 100000 --seed 19000

    # Fast smoke test (pure Python or ML venv):
    .venv/bin/python scripts/phase19_generate_forge_v2.py --quick-smoke --skip-flash-contract
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from clairlet.data_factory.forge_v2.engine import ForgeV2Config, ForgeV2Engine


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clairlet Phase 19 Forge v2 procedural world-state dataset generator."
    )
    parser.add_argument(
        "--target-candidates",
        type=int,
        default=100_000,
        help="Target total extraction-field candidates to generate (default: 100000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=19000,
        help="Deterministic master generation seed (default: 19000).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/phase19/forge_v2"),
        help="Output directory for JSONL & Parquet artifacts.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("artifacts/phase19_cache/forge_v2_report.json"),
        help="Output path for the JSON telemetry and checksum report.",
    )
    parser.add_argument(
        "--quick-smoke",
        action="store_true",
        help="Run a fast ~900-candidate smoke generation instead of full scale.",
    )
    parser.add_argument(
        "--skip-flash-contract",
        action="store_true",
        help="Skip Qwen3.5 tokenizer/BPE/XGrammar FlashContractChecker verification (pure-Python mode).",
    )
    parser.add_argument(
        "--no-grammar-check",
        action="store_true",
        help="Run tokenizer/BPE/cap checks without XGrammar acceptance (faster debug mode).",
    )
    parser.add_argument(
        "--no-parquet",
        action="store_true",
        help="Skip writing admitted.parquet.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target = 900 if args.quick_smoke else int(args.target_candidates)
    cfg = ForgeV2Config(
        target_candidates=target,
        seed=int(args.seed),
        output_dir=args.output_dir,
        report_path=args.report_path,
        verify_flash_contract=not args.skip_flash_contract,
        check_grammar=not args.no_grammar_check,
        write_parquet=not args.no_parquet,
    )
    engine = ForgeV2Engine(cfg)
    report = engine.run()
    print(json.dumps(report["counts"], indent=2))
    print(f"Elapsed: {report['elapsed_seconds']}s | Report: {cfg.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
