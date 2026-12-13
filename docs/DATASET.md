# Dataset preparation

This source repository contains dataset schemas, synthetic-data generators, source adapters, validation, deduplication, splitting, and training-view preparation code. It does not contain model weights or raw extraction datasets.

The CLI can generate synthetic examples, inspect registered sources, ingest a bounded source sample, validate records, check family leakage, and export split-aware training views. Source-specific licensing and redistribution flags are carried with records. A training permission does not imply a redistribution permission.

The checksummed `clairlet-data-v0.1.0.tar.gz` release asset is the inventory for the currently cleared examples. Its dataset card and per-source notices govern reuse. Unresolved or restricted sources are omitted; acquisition instructions are provided only when source terms permit them. See [data and training](DATA_AND_TRAINING.md).

Do not treat development, calibration, confirmation, or canonical test partitions as interchangeable. This repository’s research utilities include historical evaluation code; no sealed canonical-test payload is distributed here.
