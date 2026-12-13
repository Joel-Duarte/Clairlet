# Phase 52 diagnostic benchmark

## Scope

Inference-only comparison on a frozen cohort of 48 CC BY 4.0 biomedical and life-sciences article abstracts, with four typed requests per abstract (192 fields). All documents come from one research domain; all 48 article families were evaluation-only in this cohort. This is a development diagnostic, not independent release confirmation. The 85% All-Requested natural release target was not achieved.

The cohort freeze manifest is SHA-256 `c50b4a94b1b35711b2b11b64e5f86c85741240a656a18f7bcfeb225bea1b8b14`. It reports no exact PMCID/PMID/DOI matches in the authorized Phase 19/21/22/45 registries or available Phase 25 seed identity metadata. Phase 25/26 natural evaluation membership is available only as aggregate hashes/source categories, so exact document-level exclusion from those cohorts cannot be certified. Do not describe this result as independent confirmation.

## Results

| Candidate / route | Exact fields | All-Requested exact | Ordered lists | List member P / R / F1 | Structural validity | Missing P / R | p50 / p95 per 4-field request (s) | Peak GPU memory | Generated tokens | Forward / model passes | Document encodings | Gross cost (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clairlet 4B Q8_0, local | 100/192 (52.1%) | 0/48 (0%) | 35/48 (72.9%) | 86.7% / 86.1% / 86.4% | 192/192 (100%) | 4.3% / 100% | 1.430 / 2.027, local | 6,208 MiB total (984 baseline) | 1,926 | Not instrumented | 192 | — |
| Compact Arm C, BF16 + LoRA, local | 137/192 (71.4%) | 10/48 (20.8%) | 26/48 (54.2%) | 70.0% / 69.5% / 69.8% | 192/192 (100%) | 98.6% / 91.9% | 1.213 / 2.286, local | 4,024 MiB total (991 baseline) | 1,363 | 829 forward steps | 192 | — |
| Cloudflare Clairic Flash, hosted | 160/192 (83.3%) | 23/48 (47.9%) | 30/48 (62.5%) | 84.1% / 80.8% / 82.4% | 192/192 (100%) | 100% / 100% | 1.089 / 2.611, hosted | Not exposed | 4,554 | 502 reported model passes | Not exposed | 0.080269 |
| Cloudflare Clairic 27B, hosted | 116/192 (60.4%) | 0/48 (0%) | 34/48 (70.8%) | 86.7% / 86.1% / 86.4% | 191/192 valid (99.5%); 1 truncated doc | 31.9% / 100% | 1.269 / 2.503, hosted | Not exposed | 2,532 | 610 reported model passes | Not exposed | 0.076208 |
| NuExtract3 W4A16, local | 141/192 (73.4%) | 9/48 (18.8%) | 20/48 (41.7%) | 62.9% / 51.7% / 56.7% | 192/192 (100%) | 95.8% / 98.6% | 3.999 / 5.550, local | 11,702 MiB total (1,081 baseline) | 2,854 | 2,854 forward calls | 192 | — |

All five candidates completed 48 documents × 4 requests (192 fields); all hosted requests returned HTTP 200 and all requested fields were supported. Structural validity means the output parsed and met the typed schema. It does not imply semantic completeness. The 27B hosted path had one invalid/truncated document result; NuExtract3 had no truncations. No candidate reached the 85% All-Requested target.

Present-field exact accuracy was 78.9% for Qwen, 56.1% for Compact, 74.0% for Flash, 76.4% for 27B, and 59.3% for NuExtract3. By type (number / text / list), exactness was Qwen 62.5% / 36.5% / 72.9%, Compact 93.8% / 68.8% / 54.2%, Flash 100% / 85.4% / 62.5%, 27B 100% / 35.4% / 70.8%, and NuExtract3 97.9% / 77.1% / 41.7%. Evidence overlap relevance was 68.3% for Qwen, 49.6% for Compact, 63.4% for Flash, and 65.0% for 27B under the frozen evidence scorer. NuExtract3 returns no evidence spans in this interface, so evidence relevance was not measurable for it.

All three local model runs report 192 document encodings across 48 documents (four per document), so none reused one document encoding across the four fields. The Qwen serving summary serializes zero forward steps despite nonzero generated tokens; this is unavailable instrumentation, not zero model work. Peak local GPU figures include the measured baseline (984 MiB for Qwen, 991 MiB for Compact, 1,081 MiB for NuExtract3). NuExtract3 CUDA peak allocated/reserved memory was 9,586/10,580 MiB. Latency is per complete four-field document request. These are measurements from different inference paths on the same local RTX 3060, not a claim that implementations have identical execution mechanics.

Hosted p50/p95 latencies include the remote service route and should not be compared as if measured on the local RTX 3060. The Workers AI API exposes neither peak hosted memory nor document-encoding counts; per-field latency is also unavailable for the hosted candidates.

## Models and run accounting

- **Clairlet 4B:** `Qwen/Qwen3.5-4B`, revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, 4,205,751,296 parameters, Q8_0 GGUF SHA-256 `0eab9278538437f25385a6f58c4c41190629615d30d98eb9ad6bb33849cd5a6a`; adapter SHA-256 `4b38511f0200938835897c54faeebce2b2182fd8e5291cc881a4bb866b0478c0`.
- **Compact Arm C:** `Qwen/Qwen3.5-0.8B-Base`, revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`, 763,215,680 parameters, BF16 with PEFT LoRA; research comparator only.
- **NuExtract3:** `numind/NuExtract3-W4A16`, revision `b5028670152c8130a3f362b66981eee16612b7f6`, approximately 4B published parameters, W4A16 weights with BF16 runtime. Used its cached official chat template, structured JSON mode, and one field per prompt; no unsupported fields or errors. Generation used `max_new_tokens=384`, sampling temperature 0.2, and seed base 52026. This is a comparator result; NuExtract weights are not included in Clairlet releases.
- **Initial Qwen+Compact local resource charge:** 3.335 of the 75 authorized GPU minutes charged, 71.665 minutes unused at that stage. This includes 4 seconds for readiness and teardown. Qwen's measured candidate interval was 122.420 seconds (51.054 load + 71.366 sequential document requests); Compact's was 73.679 seconds (6.441 load + 67.238 requests). The 371.4-second ledger-start-to-last-completion wall interval includes 171.301 seconds classified as CPU-only setup/gaps and is not GPU usage.
- Raw local prediction traces and summaries are retained outside this source repository. Raw prediction SHA-256: Qwen `a21b3d57fad6ad7dca773e34ef37f7945208e1f8d6345a14e264d94e525decc4`; Compact `a33ed97ce38eece26046bdbd5beba76f752718365531325270d75d6e08c4ea45`. Summary SHA-256: Qwen `16dc60075eb233b1dbcb3c50dcb66056850b37e8f121168abd4d77a30cd8d3c5`; Compact `a549e979509a58d9dea8bb2625442ccffb4790d6c52e36f79589d2b2e624ed43`. Reconciled ledger SHA-256 `1783505802a84edf9ef3b3542e6af1fae5a051bfc90eb64ac33bdf52430d9bba`.
- Hosted candidates were the native Cloudflare Clairic Flash (`@cf/cloudflare/clairic-flash`) and Clairic 27B (`@cf/cloudflare/clairic`) routes. Hosted raw prediction SHA-256: Flash `74c2cc9088f8d0940c65c753f447e4ce61e18be3d195eaff2abb8fffc16cd1e9`; 27B `3f08f50c74b84aad7d5a4f754261deea7442fb812c99ef4c065fd4576ce8b708`. Hosted metrics SHA-256 `caab92493c4799b0627f8d39c3b20a918e9e4c247ec5aa014ab0710181e19d7e`; spend ledger SHA-256 `ba97f28e422035045cf86157c420fb622f427e1bfc31b6a64a96385cf56b59e6`.
- The ledger contains 96 settled hosted requests (48 per candidate). Rounded per-request charges sum to **$0.156477 gross**: $0.080269 for Flash and $0.076208 for 27B, below the $5 cap. Aggregate usage-token pricing before per-request ledger rounding sums to $0.156477480.
- NuExtract3 raw trace SHA-256 `76017496e9b81d259ae53d61f773fc842a829aeb019d47d33673c1fa96ed2e5c`; metrics SHA-256 `7723094eb63a14a1b0828f7a9354325e6d7a6d9f239bf9f37e5ecaf24c850a23`; finish audit SHA-256 `c01ac374c03e7d01cd849a498a4a4dcabb568681210cea51d3dc657ea44486d1`; final summary SHA-256 `2f9926545b19938f0259c638eec4ee6d30ca0a6768caa2de0348f8e245bb96b1`; resource ledger SHA-256 `b0b983c87f0a2e0512093059bad6b8568dc0bc5e0826fb3aecb61651a3872673`.
- NuExtract3 charged 3.408 conservative GPU minutes (200.469 seconds for load and sequential inference, plus a 4-second readiness/teardown reserve). Cumulative Phase 52 local GPU charge is 6.743 of 75 minutes; 68.257 minutes remained under the hard cap. No training was performed. The inference environment used `compressed-tensors==0.15.1a20260503` (Apache-2.0) and `loguru==0.8.0` (MIT); these were isolated runtime dependencies, not added to the Clairlet package. Cloudflare usage was billed per its [Workers AI pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/) page; the separate gross hosted charge is $0.156477.

## Non-results and limits

- **Cloudflare local-mode preflight:** Wrangler 4.151.1 `wrangler dev --local` could start a loopback worker but its AI binding rejected `remote=true`; that local-mode check stopped before a model request. The successful Phase 52 results above used the hosted remote AI binding. No worker was deployed.
- **NuExtract3 limits:** it used a model-native one-field JSON prompt, with a separate document encoding for every requested field. It emitted no evidence spans. A local heuristic scan found zero email, phone, or address regex hits and zero of 65 generated-value 8+ word n-grams matching available Clairlet training text outside the current source/query. NuExtract3's own training corpus was not available for comparison; this does not establish privacy. The raw record's legacy finish classifier compared the wrong EOS source; the independent audit used the pinned checkpoint's `generation_config.json` (`eos_token_id=248044`): all 192 completions ended with that ID, parsed, and were untruncated. The original trace/token IDs were not changed.
- No scores are inferred for either system, and no Phase 48 or authored-fixture result is substituted for this cohort.
- This one-domain, 48-document diagnostic is small and may not represent other source families or extraction tasks. The benchmark does not establish production readiness, generalization, or independent release qualification.
- Clairlet-4B publication remains **HOLD** pending rights review. The training lineage includes sources with distinct terms, including CC BY-SA; no Clairlet model redistribution license is declared.

## Limited privacy screen

A heuristic scan of the 192 raw completions for each local candidate found zero email, phone, or street-address regex matches (Qwen, Compact, and NuExtract3). Hosted outputs were not scanned. For Qwen and Compact, the screen also checked 140 and 68 generated-value 8+ word n-grams against available Phase 25 training seeds (5,400 rows) and Phase 43 Arm C training rows (1,371 rows), excluding n-grams present in the current abstract/query; zero were found. For NuExtract3, 65 generated-value 8+ word n-grams were compared to those same available Clairlet training sources; zero matched outside the current source/query. NuExtract3's own training corpus was unavailable, so this is not a membership or memorization test against its training lineage. Qwen/Compact privacy-screen SHA-256: `455476e38a820ebae4ee16612050573d5f108690a12e8c3e3503b150e0f49d68`; NuExtract3 screen SHA-256: `d4216271467ef4e54db547a0c1ad577908173c2e9ec25acabfc7e98afde74ad9`.

This is not a formal privacy or membership-inference audit. The available corpus does not cover the complete Qwen training lineage; no canary probe, names/face/biometric scan, or model membership-inference test was run. Zero matches do not establish that the models cannot reproduce training material.

## Publication state

Neither the local GitHub source repository nor the Clairlet-4B model repository has a configured Git remote. No publication target IDs were found. The owner must provide the GitHub namespace and Hugging Face namespace/repository identity and approve the final inventory. These are drafts only; do not run before that approval:

```sh
# From the Clairlet source repository, after approval
git remote add origin https://github.com/<GITHUB_NAMESPACE>/Clairlet.git
git push origin main

# From the Clairlet-4B model repository, after separate publication approval
git remote add origin https://huggingface.co/<HF_NAMESPACE>/Clairlet-4B.git
git lfs install --local
git push origin main
git lfs push origin main
```

The model remains **HOLD** pending rights review; approval of the source repository alone does not authorize model publication. No credentials were inspected, and no push was made.
