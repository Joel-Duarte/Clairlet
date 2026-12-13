# Data and training

## Licensed data archive

The source repository does not contain model weights or corpus payloads. A separate `Clairlet-Data-v0.1.0.tar.gz` archive is prepared as a release asset, outside Git history, to keep large data out of the source tree. It contains:

- 73,041 original Forge v2 synthetic train rows and 7,499 family-held-out validation rows, each explicitly marked Apache-2.0 and redistribution-allowed.
- 12,004 separately labeled synthetic counterfactual diagnostics. These are a mining-reserve partition, not a standard evaluation set.
- 16 CC BY 4.0 article-derived supervision rows from 11 articles, with the full author/title/DOI/source/license attribution join.

No other data is included. The Phase 46 reservoir, Phase 47B/48 cohorts, raw predictions, private or protected payloads, and canonical tests are excluded. The article-derived rows have an article-level CC BY 4.0 grant and full attribution; maintain that attribution and the license notice when redistributing. Their inclusion does not create one blanket license for the bundle. See the archive's README, `DATA_PROVENANCE.md`, per-row license text, and `attributions.jsonl`.

After the owner approves publication and the asset is available, download and verify the archive:

```bash
gh release download v0.1.0 --repo Joel-Duarte/Clairlet --pattern Clairlet-Data-v0.1.0.tar.gz
printf '%s  %s\n' '0305996204963cc6328f127ae4b22ff6236c624266349a54b2ba81c47e74b82c' 'Clairlet-Data-v0.1.0.tar.gz' | sha256sum --check
mkdir -p datasets
tar -xzf Clairlet-Data-v0.1.0.tar.gz -C datasets
```

The expected v0.1.0 asset URL is <https://github.com/Joel-Duarte/Clairlet/releases/download/v0.1.0/Clairlet-Data-v0.1.0.tar.gz>; it is not published yet. `SHA256SUMS` inside the extracted data directory verifies each included file. A limited privacy scan found only `.invalid` synthetic email examples; it is not a general privacy guarantee.

## Forge v2 generation

The implementation and generation entry point are in `src/clairlet/data_factory/forge_v2/` and `scripts/phase19_generate_forge_v2.py`. The release data was not regenerated for this packaging. The data manifest records the original revision, seed scheme, files, splits, and hashes. Use the pinned source/dependencies in this release when attempting regeneration; exact byte-for-byte regeneration is not claimed.

## Small LoRA SFT example

Python 3.11+ is required. Install the optional ML dependencies and obtain the exact compatible model weights separately under their own license:

```bash
uv sync --extra dev --extra ml
python examples/train_sft.py \
  --data-root datasets/clairlet-data-v0.1.0 \
  --output artifacts/sft-pilot \
  --steps 5 \
  --train-limit 16 \
  --validation-limit 8
```

This example uses the packaged Forge train/validation JSONL, the Qwen3.5-0.8B model configuration in `SFTTrainConfig`, BF16 when CUDA is available, and LoRA. Defaults are a tiny 5-step pilot over 16 train and 8 validation rows. The example creates an adapter and training metrics under the requested output directory. It does not configure or claim a release checkpoint. Running the example requires model access, adequate local memory, and authorization for any accelerator use.

The CLI can also export existing verified canonical records into split-aware SFT, field-level, head-target, or distillation views:

```bash
uv run clairlet prepare --format sft
uv run clairlet prepare --format field-level
```

Those commands require canonical data in the configured data directory and refuse export when split leakage is detected. Review every source license before using ingested records for training or redistribution.

## Reproducibility limits

The exact Phase 43 Arm C training rows are not fully reproducible from the available per-row lineage. This release does not claim to reproduce the Compact adapter or any historical checkpoint. Compact weights, 4B weights, adapters, GGUF files, and rejected exports are not included. Do not reconstruct training data from private recovery artifacts or infer missing rows from aggregate reports.
