# Historical research archive

See [competitive benchmark history](COMPETITIVE_BENCHMARKS.md) for the public Phase 48 and Phase 52/53 aggregate results. Private raw cohorts, predictions, and checkpoints are excluded from this source release.

These summaries describe development experiments. Their cohorts and controls differ, and they are not release qualification. Raw datasets, locked evaluation payloads, checkpoints, and detailed private ledgers are kept outside this source release.

## Architecture and runtime

- **Phase 24 — native specialist heads:** the tested frozen-backbone specialist did not establish exact-list or evidence gains over constrained Flash. Flash remained the development baseline.
- **Phase 25 — backbone tournament:** expanded model-family runtime interfaces and evaluated a fixed development slate. Results did not justify replacing the existing trained Flash reference.
- **Phase 35 — llama.cpp integration:** added an optional independent-slot runtime and compared quantized exports on a fixed screen. This did not qualify every export or establish a production backend.

## Natural extraction and generation

- **Phase 45 — Qwen4B-72k targeted continuation:** neither matched continuation arm improved exact results on the 100-document development panel. Keep Qwen4B-72k as the selected general research checkpoint; the result is not a capacity-limit conclusion.
- **Phase 47B — generation diagnosis:** cap truncation dominated syntax failures in the captured list traces, while closed outputs still had semantic misses. The run did not complete the key competitor tournament.
- **Phase 48 — capability ladder:** on a 40-document/106-query diagnostic that had prior development exposure, Qwen4B-72k reached 80/106 exact fields and 19/40 fully exact requests. Treat it as diagnostic evidence, not independent confirmation.

## Native extraction

- **Phase 50B — positive-only tiny fit:** 4/32 lists were exact after 768 updates. Cardinality and deterministic assembly were correct, but gold spans were poorly ranked. The available explicit negatives did not map to the tokenizer.
- **Phase 51 — relative-span rescue:** a verified candidate mask raised the matched positive-only control to 20/32 exact; relative ranking reached 24/32 after 640 updates. The 24 Parameters-doc rows fit exactly, while German-LER remained 0/8. This missed the 31/32 gate, so no native checkpoint was promoted and no matched generalization run followed.

## Release interpretation

The Phase 51 native diagnostic is not a natural-document release result. The 85% All-Requested natural-accuracy target remains unmet. The project is experimental research software, not a production-qualified extraction system.
