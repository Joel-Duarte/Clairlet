# Clairlet

**Experimental research software for typed information extraction.**

Clairlet provides Python and CLI tools for schema-aware extraction, evidence handling, dataset preparation, and deterministic computation. It is an independent project inspired by Cloudflare Clairic. It is not affiliated with, endorsed by, or sponsored by Cloudflare.

## Release status

Clairlet is **not production-qualified**. The project’s 85% All-Requested natural-accuracy release target has **not been achieved**. Historical benchmark results below are development evidence from their stated cohorts, not an independent release qualification. The Phase 51 native-head rescue did not pass its tiny-fit gate and its checkpoint is not a release model.

No model weights or third-party model snapshots are included. Compact Arm C is the current local packaging candidate, but public redistribution is on hold pending inherited CC BY-SA obligations and complete row-level training lineage. It is not publicly releasable. The Qwen4B checkpoint is not included. First-party source and licensed dataset artifacts have separate scopes and notices.

**Local research candidate:** Compact Arm C, loaded with its original Qwen3.5-0.8B base and PEFT adapter in BF16 Transformers. The candidate is not included here and redistribution remains on hold while inherited CC BY-SA obligations and row-level training lineage are resolved. It is not production-qualified: on the latest diagnostic cohort it had the strongest local All-Requested score, but reached only 10/48 exact requests. Its merged/GGUF export failed Phase 44 typed-output parity (60/64 fields); the Phase 48 GGUF result is historical, unqualified diagnostic evidence. The Phase 52 result used the qualified adapter inference path.

## Install

Python 3.11 or newer is required. With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev
```

For local PyTorch/Transformers inference and training utilities:

```bash
uv sync --extra dev --extra ml
```

The `ml` extra does not install model weights. Check the separate model card for the exact base model, adapter compatibility, and inference requirements.

## SDK and CLI

The Python SDK provides a backend-neutral `QueryRequest` with `state` and typed `fields`. Engines declare supported field types; unsupported requests fail before inference. Results retain status and evidence. Deterministic calculations use a versioned allowlist instead of executing model-generated code. See the runnable CPU-only contract example at [`examples/query_contract.py`](examples/query_contract.py). It uses a fixture engine; it does not load a neural checkpoint.

## CLI

```bash
uv run clairlet --help
uv run clairlet sources inspect
uv run clairlet generate --count 10 --seed 42
uv run clairlet validate
```

The CLI can also prepare split-aware training data and report dataset statistics. Source ingestion may download third-party data; review its license and redistribution terms before use. Paid teachers are disabled by default. `clairlet publish` only prepares a local dry-run report and does not publish.

## Python API

`QueryRequest` and `run_query` provide a backend-neutral `state` + typed `fields` contract. Adapters declare their supported field types; unsupported requests fail before inference. Results retain field status and source evidence. Deterministic computation uses a versioned, allowlisted expression format rather than executing generated code.

Run the CPU-only contract example:

```bash
uv run python examples/query_contract.py
```

This example uses a deterministic fixture engine to demonstrate request validation, evidence offsets, and date computation. It does not run a neural model. Model-backed use requires an engine-compatible, separately licensed checkpoint manifest. Checkpoint compatibility is engine-specific.

## Runtime limits

Capabilities are adapter-specific. The current Flash query adapter supports its declared text, numeric, date, boolean, enum, object, and list routes; time and duration are available only with supported route settings. The native System 1 runtime explicitly marks unsupported types. Inspect `supported_field_types` and the selected model card before sending requests. Flash is text-only; it rejects image and video inputs.

## Research record

The [research archive index](docs/research/ARCHIVE_INDEX.md) summarizes selected development phases and labels their evidence. Historical metrics must be interpreted with their cohort and limitations. The latest natural All-Requested result reported in the historical development record is below the release target and is not a release confirmation.

### Diagnostic comparison

Phase 52/53 compared seven extraction systems on the same frozen diagnostic cohort: 48 CC BY 4.0 biomedical/life-sciences abstracts, four typed requests each (192 fields). The cohort is single-domain and is not independent release confirmation. Overlap with earlier Clairlet cohorts could not be fully certified. Results are development measurements, not a ranking beyond this cohort.

| Candidate | Exact fields | All requests exact | Ordered lists; member F1 | Missing P / R | Structure valid | p50 / p95 per four-field document | Runtime and peak memory |
|---|---:|---:|---:|---:|---:|---:|---|
| **Compact Arm C** | **137/192 (71.4%)** | **10/48 (20.8%)** | 26/48; 69.8% | 98.6% / 91.9% | 192/192 | 1.213 / 2.286 s | Local RTX 3060, BF16 + PEFT; 4,024 MiB total |
| Clairlet 4B Q8_0 | 100/192 (52.1%) | 0/48 | 35/48; 86.4% | 4.3% / 100% | 192/192 | 1.430 / 2.027 s | Local RTX 3060, llama.cpp; 6,208 MiB total |
| NuExtract3 W4A16 | 141/192 (73.4%) | 9/48 (18.8%) | 20/48; 56.7% | 95.8% / 98.6% | 192/192 | 3.999 / 5.550 s | Local RTX 3060; 11,702 MiB total |
| Cloudflare Clairic Flash | 160/192 (83.3%) | 23/48 (47.9%) | 30/48; 82.4% | 100% / 100% | 192/192 | 1.089 / 2.611 s | Hosted native route; memory not exposed |
| Cloudflare Clairic 27B | 116/192 (60.4%) | 0/48 | 34/48; 86.4% | 31.9% / 100% | 191/192; one truncated result | 1.269 / 2.503 s | Hosted native route; memory not exposed |
| GLiNER2.5-Multi, structured record | 85/192 (44.3%) | 0/48 | 0/48; 6.9% | 100% / 69.7% | 192/192 | 1.346 / 2.312 s | CPU; 287M parameters, 3.81 GiB peak RSS |
| UltraBERT-150M Clairic extraction | 103/192 (53.6%) | 1/48 (2.1%) | 5/48; 33.3% | 62.3% / 95.7% | 192/192 | 1.764 / 2.911 s | CPU native BIO; 151M parameters, 1.70 GiB peak RSS |

Compact was strongest among the tested local routes for All-Requested exactness and had lower measured memory and latency than NuExtract3. NuExtract3 had slightly higher exact-field accuracy; Clairic Flash led this cohort overall. GLiNER ran its documented structured-record API on CPU; its numeric slots are not natively supported and were evaluated with a deterministic numeric parser. Candidate-span reachability is not exact extraction: 24/123 present fields had a candidate matching the gold value, while only 16 present fields were strictly exact. Hosted memory and document-encoding counts were unavailable. These modes and latency measurements are not directly interchangeable.

All seven candidates missed the 85% All-Requested natural-accuracy release target. This does not establish production readiness. LingDT Extract/Fast and Chinese Decision Unified remain untested or runtime-blocked; no score is claimed for them. LFM2-350M and LFM2-1.2B were not tested on V1.5; their actual Phase 48 diagnostics and the invalid Phase 48 Compact export are documented separately in [competitive benchmark history](docs/research/COMPETITIVE_BENCHMARKS.md). Detailed Phase 52 measurements and accounting are in [Phase 52 benchmark results](docs/research/PHASE52_BENCHMARK.md). GLiNER raw output SHA-256: `27ff815cfe8d120533b393ba2bbfae556c35970d3b3a2980eabd29e28a94d3fb`; metrics SHA-256: `d882c940cce5ec9996ca37560a7b2f1f298d13fb0bf07cdf8d53524208831b2e`. UltraBERT CPU native BIO raw output SHA-256: `0365364a249fc799c56784fae6b8be66e6b26359d138985db7c23edeaad3a48c`; metrics SHA-256: `0db1e4a3102d9cb7b8337ab08937b20a9e20c9d9437d854aeac6aabf62dd7782`.

The Cloudflare hosted runs cost $0.156477 gross; local Phase 52 inference used 6.743 of the 75 authorized GPU minutes. No training occurred. Local-output heuristic scans found no tested email, phone, street-address, or checked Clairlet-training n-gram matches. NuExtract3's own training lineage was unavailable, hosted outputs were not scanned, and privacy/memorization remain unverified. The benchmark was not independently confirmed.

## Data release asset

The licensed data archive is prepared as a separate Release asset and is not included in Git history. It is not published yet. Expected [v0.1.0 asset](https://github.com/Joel-Duarte/Clairlet/releases/download/v0.1.0/Clairlet-Data-v0.1.0.tar.gz): `Clairlet-Data-v0.1.0.tar.gz` (31,165,674 bytes), SHA-256 `0305996204963cc6328f127ae4b22ff6236c624266349a54b2ba81c47e74b82c`. See [data download and verification instructions](docs/DATA_AND_TRAINING.md).

## Tests

See [testing notes](docs/TESTING.md) for the release checks and the scope of the historical test baseline.

## Training and data

Training and dataset preparation code is included under `src/clairlet/training`, `src/clairlet/preparation`, `src/clairlet/data_factory`, and `scripts/`. The licensed Forge v2 synthetic data and a 16-row, 11-article CC BY 4.0 supervision subset are packaged separately as a checksummed release archive; source articles have a full attribution join. The archive is not published yet. See [data and training instructions](docs/DATA_AND_TRAINING.md). The historical Phase 43 Arm C training rows cannot be exactly reconstructed from the available per-row provenance; this release does not claim to reproduce that checkpoint.

## License and notices

First-party source is Apache-2.0; see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The data archive contains Apache-2.0 synthetic examples and CC BY 4.0 article-derived examples with per-article attribution; each component's terms remain applicable. See [licensing and attribution](docs/LICENSING.md). No model weights are bundled.
