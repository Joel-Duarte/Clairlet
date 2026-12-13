from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.request import urlopen

import pytest

from clairlet.runtime import llama_cpp
from clairlet.runtime.flash import FlashLane


def _lane() -> FlashLane:
    return FlashLane("invoice_id", [1, 2, 3], 'root ::= ""', 44, object_close=True)


def _requester(monkeypatch, response: dict[str, Any]):
    runtime = object.__new__(llama_cpp.LlamaCppExtractor)
    runtime.endpoint = "http://127.0.0.1:12349"
    runtime.server_config = llama_cpp.LlamaCppServerConfig(
        Path("/tmp/llama-server"), cache_prompt=True
    )
    runtime.config = SimpleNamespace(max_input_tokens=20)

    def fake_post(endpoint, path, payload, *, timeout):
        assert endpoint == runtime.endpoint
        assert path == "/completion"
        assert payload["prompt"] == [1, 2, 3]
        assert payload["grammar"] == 'root ::= ""'
        assert payload["cache_prompt"] is True
        assert payload["temperature"] == 0
        assert payload["seed"] == 0
        return response

    monkeypatch.setattr(llama_cpp, "_post_json", fake_post)
    return runtime


def test_grammar_translation_keeps_anchored_close_and_fails_closed():
    translated = llama_cpp.xgrammar_to_llama_grammar(
        'root ::= basic-string\nbasic-string ::= "x"'
    )
    assert translated.startswith('root ::= [ \\t\\r\\n]* slot-json-value')
    assert 'slot-json-value ::= basic-string' in translated

    with pytest.raises(ValueError, match="Unexpected XGrammar lookahead"):
        llama_cpp.xgrammar_to_llama_grammar('root ::= value (= "}")')
    with pytest.raises(ValueError, match="Unsupported JSON-string grammar extension"):
        llama_cpp.xgrammar_to_llama_grammar('root ::= Regex("^.+$", json_string=true)')


def test_llama_request_passes_direct_token_ids_and_preserves_no_confidence(monkeypatch):
    runtime = _requester(
        monkeypatch,
        {
            "content": '"INV-2048"}',
            "tokens": [44, 45],
            "stop_type": "grammar",
            "timings": {
                "prompt_n": 2,
                "prompt_ms": 1.5,
                "predicted_n": 2,
                "predicted_ms": 3.5,
            },
        },
    )

    row, counters = runtime._request_lane(_lane())

    assert row["raw"] == '"INV-2048"'
    assert row["finish"] == "object_close"
    assert row["confidence"] is None
    assert counters["submitted"] == 3
    assert counters["processed"] == 2
    assert counters["cached"] == 1
    assert counters["generated"] == 2


def test_invalid_or_failed_server_responses_stay_field_local(monkeypatch):
    runtime = _requester(
        monkeypatch,
        {
            "content": "not JSON",
            "tokens": [44],
            "timings": {
                "prompt_n": 3,
                "prompt_ms": 1.0,
                "predicted_n": 1,
                "predicted_ms": 1.0,
            },
        },
    )
    row, _ = runtime._request_lane(_lane())
    assert row["finish"] == "cap"
    assert row["raw"] == "not JSON"

    def failing_post(*_args, **_kwargs):
        raise OSError("connection reset")

    monkeypatch.setattr(llama_cpp, "_post_json", failing_post)
    failed, counters = runtime._request_lane(_lane())
    assert failed["finish"] == "server_error"
    assert "connection reset" in failed["error"]
    assert counters["generated"] == 0


def test_server_config_rejects_nonlocal_endpoints_and_builds_slot_settings(tmp_path):
    with pytest.raises(ValueError, match="local loopback"):
        llama_cpp.LlamaCppServerConfig(
            Path("/tmp/llama-server"), endpoint="https://example.com:1234"
        )

    config = llama_cpp.LlamaCppServerConfig(Path("/tmp/llama-server"), parallel_slots=12)
    command = config.command(tmp_path / "model.gguf")
    assert command[command.index("--parallel") + 1] == "12"
    assert command[command.index("--ctx-size") + 1] == "49152"
    assert command[command.index("--reasoning") + 1] == "off"
    assert "--offline" in command


def test_profile_rejects_unqualified_precision_and_implicit_checkpoint(tmp_path):
    args = {
        "name": "fixture",
        "model_id": "Qwen/test",
        "revision": "abc123",
        "checkpoint_type": "trained",
        "gguf_path": tmp_path / "model.gguf",
        "tokenizer_path": tmp_path,
        "quantization": "Q4_K_M",
        "parallel_slots": 4,
    }
    with pytest.raises(ValueError, match="BF16 and Q8_0"):
        llama_cpp.LlamaCppProfile(**args)

    args["quantization"] = "Q8_0"
    args["checkpoint_type"] = "unknown"
    with pytest.raises(ValueError, match="checkpoint_type"):
        llama_cpp.LlamaCppProfile(**args)


def test_repository_profiles_pin_export_identity_and_runtime_defaults(tmp_path):
    profile = llama_cpp.load_llama_cpp_profile(
        "compact",
        gguf_directory=tmp_path / "gguf",
        tokenizer_directory=tmp_path / "tokenizer",
    )
    server = llama_cpp.server_config_for_profile(
        profile, executable=tmp_path / "llama-server"
    )
    assert profile.gguf_sha256 == "fb4e2ccf5588afdd56628936266e324954cfd2ec4b227f740489fef06e7507d3"
    assert profile.gguf_path == tmp_path / "gguf/C-BF16.gguf"
    assert profile.parallel_slots == server.parallel_slots == 12
    assert server.context_checkpoints == 0
    assert server.context_size_resolved == 49152
    assert profile.checkpoint_type == "trained"


def test_server_environment_includes_cuda13_libraries_and_preserves_existing_paths(tmp_path):
    executable_dir = tmp_path / "backend"
    executable_dir.mkdir()
    old_dir = tmp_path / "existing"
    old_dir.mkdir()
    env = llama_cpp._server_environment(
        executable_dir / "llama-server", {"LD_LIBRARY_PATH": str(old_dir), "KEEP": "yes"}
    )
    paths = env["LD_LIBRARY_PATH"].split(":")
    assert paths[0] == str(executable_dir)
    assert str(Path("/usr/local/lib/ollama/cuda_v13")) in paths
    assert paths[-1] == str(old_dir)
    assert env["KEEP"] == "yes"


def test_managed_server_starts_and_is_torn_down_on_close(tmp_path, monkeypatch):
    server_script = tmp_path / "fake-server"
    server_script.write_text(
        "#!/usr/bin/env python3\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "import sys\n"
        "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
        "class Handler(BaseHTTPRequestHandler):\n"
        " def do_GET(self):\n"
        "  self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{\\\"status\\\":\\\"ok\\\"}')\n"
        " def log_message(self, *_): pass\n"
        "HTTPServer(('127.0.0.1', port), Handler).serve_forever()\n",
        encoding="utf-8",
    )
    server_script.chmod(0o755)
    gguf = tmp_path / "fixture.gguf"
    gguf.write_bytes(b"fixture model")

    monkeypatch.setattr(
        llama_cpp,
        "LlamaCppTokenizerBackbone",
        lambda _profile: object(),
    )
    monkeypatch.setattr(llama_cpp.FlashExtractor, "__init__", lambda self, **_kwargs: None)

    profile = llama_cpp.LlamaCppProfile(
        name="fixture",
        model_id="Qwen/test",
        revision="abc123",
        checkpoint_type="trained",
        gguf_path=gguf,
        tokenizer_path=tmp_path,
        quantization="Q8_0",
        parallel_slots=1,
    )
    endpoint = "http://127.0.0.1:18349"
    extractor = llama_cpp.LlamaCppExtractor(
        profile,
        llama_cpp.LlamaCppServerConfig(
            server_script,
            endpoint=endpoint,
            parallel_slots=1,
            startup_timeout_seconds=5,
            log_path=tmp_path / "server.log",
        ),
    )
    try:
        with urlopen(endpoint + "/health", timeout=1) as response:
            assert json.load(response) == {"status": "ok"}
    finally:
        extractor.close()

    with pytest.raises(OSError):
        urlopen(endpoint + "/health", timeout=0.2)
