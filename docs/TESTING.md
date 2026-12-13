# Testing

Run the release suite with:

```bash
uv run ruff check src tests
uv run pytest -q
```

Validation on this sanitized candidate tree: Ruff passed; pytest passed with
354 tests and 2 skips. The skips require the omitted Phase 7 manifest and
private lineage inputs. This test count differs from the 1,060-test
pre-release development baseline because the public candidate excludes
private datasets, model files, and historical development artifacts.
