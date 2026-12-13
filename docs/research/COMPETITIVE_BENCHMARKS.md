# Competitive benchmark history

Clairlet remains experimental research software. Its 85% All-Requested natural-accuracy release target has not been reached. These are development diagnostics, not independent release confirmation or production qualification. Aggregate metrics are included; benchmark source documents, private payloads, and raw predictions are not.

## Phase 48: previously scored Phase 47B cohort

This diagnostic used 40 documents and 106 typed queries. The cohort had already been scored in Phase 44. Candidate interfaces differed; unsupported fields counted as failures. No nested grouping cases were present. The cohort included medical and legal documents whose source terms do not allow redistribution, so only aggregate results are reported.

| Candidate | Supported / unsupported | Exact fields | All-query exact docs | Common slice exact |
|---|---:|---:|---:|---:|
| Clairlet Qwen4B-72k | 106 / 0 | 80/106 (75.5%) | 19/40 | 28/52 (53.8%) |
| Compact Arm C, Phase 44 BF16 GGUF | 106 / 0 | 70/106 (66.0%) | 11/40 | 25/52 (48.1%) |
| GLiNER2.5-Multi | 52 text/list supported; 54 unsupported | 3/52 strict exact; 11/52 candidate-span reachable | 0/40 | 3/52 strict exact |
| LFM2-350M-Extract | 106 requested | 0/106 | 0/40 | 0/52 |
| UltraBERT-150M Clairic | 70 / 36 | 25/106 (23.6%) | 0/40 | 10/52 (19.2%) |
| LFM2-1.2B-Extract | 106 requested; 8 parse/cap failures | 29/106 (27.4%) | 1/40 | 12/52 (23.1%) |
| NuExtract3 W4A16 | 106 / 0 | 69/106 (65.1%) | 13/40 | 28/52 (53.8%) |

The LFM2-350M route parsed 16/40 document outputs; 24 failed JSON parsing and 23 requests hit its 512-token generation cap. LFM2-1.2B parsed 32/40 outputs, with eight parse/cap failures and only 22/40 exact output-key sets. These are failure-sensitive results with no repair or retry. Latency granularity varied by candidate and is not rankable across routes.

**Compact qualification warning:** Phase 44 measured 60/64 exact fields and 9/12 exact documents for the merged/BF16 GGUF export. This failed the typed-output parity gate. The Phase 48 Compact numbers above are therefore historical diagnostics for an unqualified export; they are not valid release evidence and are not compared as a qualified Compact path.

The Phase 48 report and raw outputs remain in private recovery storage. LFM2-350M raw output SHA-256: `832148b7854a50be2cb696f19e147bc36bb9443222b3f14067142721b3c0095c`; LFM2-1.2B raw output SHA-256: `8248fd3f61e30c69d26c5445eb2a6d1d7d2f71fcb549425dc96255e3f48e38a3`. Neither model was run on the Phase 52/53 V1.5 cohort.

## Phase 52/53: frozen V1.5 diagnostic cohort

The frozen cohort has 48 CC BY 4.0 biomedical/life-sciences abstracts from one research domain and four typed requests per abstract (192 fields). It is not independent release confirmation. Exact overlap with earlier Clairlet cohorts could not be fully certified. The seven candidates used different local, CPU, and hosted routes; interpret latency and memory within each route only.

| Candidate / route | Exact fields | All-Requested exact | Ordered lists; member F1 | Missing P / R | Structural validity | p50 / p95 per four-field document | Peak memory |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clairlet 4B Q8_0, local RTX 3060 llama.cpp | 100/192 (52.1%) | 0/48 | 35/48; 86.4% | 4.3% / 100% | 192/192 | 1.430 / 2.027 s | 6,208 MiB total GPU |
| **Compact Arm C, BF16 + PEFT, local RTX 3060** | **137/192 (71.4%)** | **10/48 (20.8%)** | 26/48; 69.8% | 98.6% / 91.9% | 192/192 | 1.213 / 2.286 s | 4,024 MiB total GPU |
| Cloudflare Clairic Flash, hosted native route | 160/192 (83.3%) | 23/48 (47.9%) | 30/48; 82.4% | 100% / 100% | 192/192 | 1.089 / 2.611 s | Not exposed |
| Cloudflare Clairic 27B, hosted native route | 116/192 (60.4%) | 0/48 | 34/48; 86.4% | 31.9% / 100% | 191/192; one truncated result | 1.269 / 2.503 s | Not exposed |
| NuExtract3 W4A16, local RTX 3060 | 141/192 (73.4%) | 9/48 (18.8%) | 20/48; 56.7% | 95.8% / 98.6% | 192/192 | 3.999 / 5.550 s | 11,702 MiB total GPU |
| GLiNER2.5-Multi structured-record API, CPU | 85/192 (44.3%) | 0/48 | 0/48; 6.9% | 100% / 69.7% | 192/192 | 1.346 / 2.312 s | 3.81 GiB RSS; 287M params |
| UltraBERT-150M Clairic native BIO, CPU | 103/192 (53.6%) | 1/48 (2.1%) | 5/48; 33.3% | 62.3% / 95.7% | 192/192 | 1.764 / 2.911 s | 1.70 GiB RSS; 151M params |

All seven missed the 85% target. Compact is the strongest tested **local** route on All-Requested exactness on this cohort, but it reached only 10/48 and its redistribution remains on hold pending inherited CC BY-SA and row-lineage review. It is not production-qualified. The 4B result is metrics only; this source repository includes no 4B checkpoint. LFM2-350M and LFM2-1.2B were not tested on V1.5; their only results here are the non-comparable Phase 48 diagnostics above.

GLiNER's API does not natively support numeric fields; a deterministic parser was applied to its candidate spans. Candidate reachability is not exact extraction: 24/123 present fields had a candidate matching the gold value, while 16 present fields were strictly exact. UltraBERT emitted 45 of 226 gold spans exactly (19.9% span recall), although 223/226 gold evidence spans were token-boundary representable. Hosted memory and encoding counts were not exposed. The Cloudflare hosted runs cost $0.156477 gross; local Phase 52 inference used 6.743 of the 75 authorized GPU minutes. No training was performed.

### Reproduction and evidence

- Frozen V1.5 manifest SHA-256: `c50b4a94b1b35711b2b11b64e5f86c85741240a656a18f7bcfeb225bea1b8b14`.
- Query SHA-256: `3d82c936960a98768527b6b12c9c455f65edad19af372aace9dd931fd30c0097`.
- Gold SHA-256: `a7d51a672adbd9794c69587737ec65b944e00a9e440f90594daaaaccbe6f8e62`.
- Scoring contract SHA-256: `d218792bdef083d0516d3e1ce9535790a981ee55add8d90d3d37bccd65ae2c12`.
- Detailed Phase 52 methods and resource accounting: [PHASE52_BENCHMARK.md](PHASE52_BENCHMARK.md).
- Phase 48 LFM2 raw predictions are retained privately; their hashes above identify the existing artifacts. The V1.5 CPU outputs are also retained privately; they are not included in this repository.

These are diagnostic development results, not an independent release set or a privacy audit. Earlier-cohort overlap is incompletely known. Hosted outputs were not scanned; NuExtract3's own training lineage was unavailable. No candidate meets the release target. LingDT Extract/Fast and Chinese Decision Unified remain untested or runtime-blocked; no score is claimed.
