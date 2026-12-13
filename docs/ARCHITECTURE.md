# Architecture

Clairlet separates a typed request contract from model-specific engines.

## Request contract

`clairlet.runtime.query.QueryRequest` accepts source text and named field specifications. `run_query` validates requested types against an engine’s declared capabilities, forwards supported fields, preserves status and source evidence, and evaluates optional deterministic computations through a versioned allowlist. It does not infer a computation program from natural language.

## Engines

- **Flash** performs independent, schema-constrained field-slot decoding with deterministic assembly. It is text-only. `FlashQueryAdapter` exposes it through the neutral query contract when paired with a compatible Flash checkpoint manifest.
- **System 1** provides a separate native extraction runtime with shared document encoding, typed readouts, explicit evidence, status, and route accounting. Unsupported types remain explicit.
- **Legacy `Extractor`** supports older hybrid/adaptive checkpoints. It requires its own Clairlet checkpoint format, including its head configuration; it is not a generic loader for arbitrary LoRA adapters.

An adapter’s `supported_field_types` and the checkpoint’s own model card are authoritative. The code does not imply that one checkpoint supports every engine or field type.

## Data flow

The canonical schema stores field definitions, verification state, source provenance, and optional evidence offsets. Runtime results keep field status distinct from value, so missing, explicit-null, empty, ambiguous, failed, and unsupported states are not silently conflated. The `compute` module evaluates explicit typed programs and carries input evidence and operation provenance into results.

## Limits

Clairlet is experimental research software. List completeness, ambiguity handling, and nested object extraction depend on the selected engine and its qualified supervision. The project has not met its 85% All-Requested natural-accuracy release target. See the [research archive index](research/ARCHIVE_INDEX.md) for historical results and limitations.
