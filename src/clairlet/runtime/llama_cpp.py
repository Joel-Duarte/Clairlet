"""Schema-first llama.cpp slots with Flash validation and assembly.

This backend integrates the measured Phase 34 local llama-server path. It keeps
tokenization, independent field-slot prompts, typed validation, evidence, and
deterministic assembly in Clairlet; llama.cpp supplies constrained decoding and
continuous request batching. It does not expose token confidence because the
server path does not provide calibrated Flash token probabilities.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import subprocess
import threading
import time
import tomllib
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from clairlet.runtime.backbones.base import BackboneProfile, MemorySnapshot
from clairlet.runtime.flash import FlashConfig, FlashExtractor, FlashLane, parse_strict_json


def _get_json(url: str, *, timeout: float = 5.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        value = json.load(response)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object from {url}")
    return value


def _server_environment(executable: Path, environ: dict[str, str] | None = None) -> dict[str, str]:
    """Return a child environment that can load LM Studio CUDA 13 backends."""
    child_env = dict(os.environ if environ is None else environ)
    search_dirs = [executable.parent, Path("/usr/local/lib/ollama/cuda_v13")]
    existing = [Path(item) for item in child_env.get("LD_LIBRARY_PATH", "").split(":") if item]
    merged: list[str] = []
    for path in [*search_dirs, *existing]:
        value = str(path)
        if path.is_dir() and value not in merged:
            merged.append(value)
    if merged:
        child_env["LD_LIBRARY_PATH"] = ":".join(merged)
    return child_env


def _post_json(
    endpoint: str, path: str, payload: dict[str, Any], *, timeout: float
) -> dict[str, Any]:
    request = urllib.request.Request(
        endpoint.rstrip("/") + path,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        value = json.load(response)
    if not isinstance(value, dict):
        raise ValueError("llama.cpp returned a non-object response")
    return value


def xgrammar_to_llama_grammar(grammar: str) -> str:
    """Translate the XGrammar subset used by Flash schemas to llama.cpp GBNF.

    This translation was qualified in Phase 34 against scalar, numeric, date,
    list, and nested-object fixtures. Unknown extensions fail closed.
    """
    lines: list[str] = []
    for line in grammar.splitlines():
        if line.startswith("basic_string_sub ::="):
            line = line.partition(" (=")[0]
        if " ::= Regex(" in line:
            name, _, rule = line.partition(" ::= ")
            expected = r'Regex("^\\d{4}-\\d{2}-\\d{2}$", json_string=true)'
            if rule != expected:
                raise ValueError(f"Unsupported JSON-string grammar extension: {rule}")
            line = f'{name} ::= [0-9]{{4}} "-" [0-9]{{2}} "-" [0-9]{{2}}'
        if " (=" in line:
            raise ValueError("Unexpected XGrammar lookahead in schema")
        lines.append(line)
    source = "\n".join(lines) + "\n"
    pattern = r'"(?:\\.|[^"\\])*"|\[(?:\\.|[^\]\\])*\]|\{(\d+),\s*-1\}|[A-Za-z0-9_-]+'

    def translate(match: re.Match[str]) -> str:
        fragment = match[0]
        if fragment.startswith(('"', "[")):
            return re.sub(r"(?<!\\)\\0", r"\\x00", fragment)
        if match[1] is not None:
            return "{" + match[1] + ",}"
        if fragment == "root":
            return "slot-json-value"
        return fragment.replace("_", "-")

    source = re.sub(pattern, translate, source)
    return 'root ::= [ \\t\\r\\n]* slot-json-value [ \\t\\r\\n]* "}"\n' + source


@dataclass(frozen=True)
class LlamaCppProfile:
    """Immutable model/export identity used by the local serving runtime."""

    name: str
    model_id: str
    revision: str
    checkpoint_type: str
    gguf_path: Path
    tokenizer_path: Path
    quantization: str
    parallel_slots: int
    total_parameters: int | None = None
    trained_tokens: int | None = None
    adapter_sha256: str | None = None
    gguf_sha256: str | None = None
    context_length: int | None = None
    license_id: str | None = None
    context_checkpoints: int = 0
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    context_size_per_slot: int = 4096
    batch_size: int = 512
    max_input_tokens: int = 3072

    def __post_init__(self) -> None:
        if not self.name or not self.model_id or not self.revision:
            raise ValueError("Profile name, model id, and immutable revision are required")
        if self.checkpoint_type not in {"base", "instruction_tuned", "trained"}:
            raise ValueError("checkpoint_type must explicitly identify the checkpoint")
        if self.parallel_slots < 1:
            raise ValueError("parallel_slots must be positive")
        if self.quantization not in {"BF16", "Q8_0"}:
            raise ValueError("This integration supports the qualified BF16 and Q8_0 exports")
        if self.context_checkpoints < 0 or self.context_size_per_slot < 1:
            raise ValueError("Context checkpoint and slot-context settings are invalid")
        if self.batch_size < 1 or self.max_input_tokens < 1:
            raise ValueError("Batch size and input-token cap must be positive")


def load_llama_cpp_profile(
    name: str,
    *,
    gguf_directory: Path,
    tokenizer_directory: Path,
    profiles_path: Path | None = None,
) -> LlamaCppProfile:
    """Load a pinned repo profile while keeping model files outside the repo."""
    path = profiles_path or Path(__file__).resolve().parents[3] / "configs/llama_cpp_profiles.toml"
    document = tomllib.loads(path.read_text(encoding="utf-8"))
    try:
        data = dict(document["profiles"][name])
    except KeyError as exc:
        raise ValueError(f"Unknown llama.cpp profile: {name!r}") from exc
    allowed = set(LlamaCppProfile.__dataclass_fields__) - {"gguf_path", "tokenizer_path"}
    values = {key: value for key, value in data.items() if key in allowed}
    values["name"] = name
    values["gguf_path"] = gguf_directory / data["gguf_filename"]
    values["tokenizer_path"] = tokenizer_directory
    return LlamaCppProfile(**values)


def server_config_for_profile(
    profile: LlamaCppProfile,
    *,
    executable: Path,
    endpoint: str = "http://127.0.0.1:12349",
    **overrides: Any,
) -> LlamaCppServerConfig:
    """Build serving defaults from the measured profile, allowing explicit overrides."""
    values: dict[str, Any] = {
        "executable": executable,
        "endpoint": endpoint,
        "parallel_slots": profile.parallel_slots,
        "context_size_per_slot": profile.context_size_per_slot,
        "cache_type_k": profile.cache_type_k,
        "cache_type_v": profile.cache_type_v,
        "context_checkpoints": profile.context_checkpoints,
        "batch_size": profile.batch_size,
    }
    values.update(overrides)
    return LlamaCppServerConfig(**values)


@dataclass(frozen=True)
class LlamaCppServerConfig:
    """Standalone local llama-server settings and deterministic launch policy."""

    executable: Path
    endpoint: str = "http://127.0.0.1:12349"
    parallel_slots: int = 4
    context_size: int | None = None
    context_size_per_slot: int = 4096
    n_gpu_layers: int = 99
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    context_checkpoints: int = 8
    batch_size: int = 512
    startup_timeout_seconds: float = 90.0
    request_timeout_seconds: float = 120.0
    cache_prompt: bool = False
    log_path: Path | None = None
    extra_args: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        endpoint = urlparse(self.endpoint)
        if (
            endpoint.scheme != "http"
            or endpoint.hostname not in {"127.0.0.1", "localhost", "::1"}
            or endpoint.port is None
        ):
            raise ValueError("llama.cpp endpoint must be local loopback with an explicit port")
        if self.parallel_slots < 1 or self.context_size_per_slot < 1:
            raise ValueError("Parallel slots and context size must be positive")
        if self.n_gpu_layers < 0 or self.context_checkpoints < 0:
            raise ValueError("GPU layers and context checkpoints cannot be negative")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.startup_timeout_seconds <= 0 or self.request_timeout_seconds <= 0:
            raise ValueError("Server timeouts must be positive")

    @property
    def context_size_resolved(self) -> int:
        return self.context_size or self.context_size_per_slot * self.parallel_slots

    def command(self, gguf_path: Path) -> list[str]:
        endpoint = urlparse(self.endpoint)
        command = [
            str(self.executable),
            "--model",
            str(gguf_path),
            "--host",
            endpoint.hostname or "127.0.0.1",
            "--port",
            str(endpoint.port),
            "--ctx-size",
            str(self.context_size_resolved),
            "--parallel",
            str(self.parallel_slots),
            "--n-gpu-layers",
            str(self.n_gpu_layers),
            "--flash-attn",
            "on",
            "--cache-type-k",
            self.cache_type_k,
            "--cache-type-v",
            self.cache_type_v,
            "--reasoning",
            "off",
            "--no-webui",
            "--metrics",
            "--ctx-checkpoints",
            str(self.context_checkpoints),
            "--cache-ram",
            "0",
            "--batch-size",
            str(self.batch_size),
            "--ubatch-size",
            str(self.batch_size),
            "--offline",
            *self.extra_args,
        ]
        return command


class LlamaCppTokenizerBackbone:
    """Tokenizer-only family adapter; model weights remain in llama-server."""

    def __init__(self, profile: LlamaCppProfile) -> None:
        try:
            from transformers import AutoConfig, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional dependency guard
            raise RuntimeError("Install Clairlet's 'ml' extra for Qwen tokenization") from exc

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(profile.tokenizer_path), local_files_only=True
        )
        config = AutoConfig.from_pretrained(str(profile.tokenizer_path), local_files_only=True)
        text_config = getattr(config, "text_config", config)
        self.vocab_size = int(text_config.vocab_size)
        self.eos_token_id = self.tokenizer.eos_token_id
        self.pad_token_id = self.tokenizer.pad_token_id
        self.device = "cpu"
        self.dtype = None
        self.hidden_size = int(getattr(text_config, "hidden_size", 0))
        self.model = None
        self.profile = BackboneProfile(
            model_id=profile.model_id,
            revision=profile.revision,
            architecture="llama.cpp GGUF server",
            checkpoint_type=profile.checkpoint_type,
            total_parameters=profile.total_parameters,
            active_parameters=profile.total_parameters,
            context_length=profile.context_length or getattr(text_config, "max_position_embeddings", None),
            tokenizer_id=str(profile.tokenizer_path),
            license_id=profile.license_id,
            modalities=("text",),
            supports_hidden_states=False,
            supports_cache=True,
            supports_cache_reorder=False,
            supports_cache_clone=False,
            supports_left_padding=True,
            supports_lora=False,
            quantization_formats=(profile.quantization,),
            trust_remote_code=False,
        )

    def memory_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot()

    def parameter_count(self) -> int:
        return int(self.profile.total_parameters or 0)

    def tokenize(self, text: str, *, return_offsets_mapping: bool = False) -> dict[str, Any]:
        return self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=return_offsets_mapping,
        )

    def render_prompt(
        self,
        system_text: str,
        user_text: str,
        *,
        mode: str = "instruct",
        enable_thinking: bool = False,
    ) -> str:
        if mode == "completion":
            return system_text + user_text
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system_text}, {"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            preserve_thinking=False,
        )


class _LlamaCppSlots:
    """Flash slot backend using llama.cpp grammar-constrained token generation."""

    def __init__(
        self,
        *args: Any,
        server_config: LlamaCppServerConfig,
        **kwargs: Any,
    ) -> None:
        self.server_config = server_config
        self.endpoint = server_config.endpoint.rstrip("/")
        self._request_local = threading.local()
        self._slot_executor = ThreadPoolExecutor(max_workers=server_config.parallel_slots)
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            self._slot_executor.shutdown(wait=False, cancel_futures=True)
            raise

    def batches(self, lanes: list[FlashLane]) -> list[list[FlashLane]]:
        # All field requests are submitted together; llama-server continuously
        # schedules up to its configured slot count as requests complete.
        return [lanes] if lanes else []

    def grammar(
        self,
        contract: dict[str, Any],
        *,
        object_close: bool = False,
        date_route: str | None = None,
        work: Any = None,
    ) -> str:
        if not object_close:
            raise ValueError("llama.cpp only supports independent anchored field slots")
        key = (json.dumps(contract, ensure_ascii=False, sort_keys=True),)
        cached = self.grammars.get(key)
        if cached is not None:
            if work is not None:
                work.grammar_cache_hits += 1
            return cached
        if work is not None:
            work.grammar_cache_misses += 1
        xgrammar = self._xgr.Grammar.from_json_schema(contract, any_whitespace=True)
        return self.grammars.put(key, xgrammar_to_llama_grammar(str(xgrammar)))

    def _extract_impl(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._request_local.slot_timings = []
        result = super()._extract_impl(*args, **kwargs)
        slots = self._request_local.slot_timings
        result["llama_cpp_slots"] = slots
        result["prompt_tokens_submitted"] = sum(item["submitted"] for item in slots)
        result["prompt_tokens_cached"] = sum(item["cached"] for item in slots)
        result["server_request_count"] = len(slots)
        result["confidence_available"] = False
        return result

    def decode_calls(self) -> int | None:
        try:
            with urllib.request.urlopen(self.endpoint + "/metrics", timeout=3) as response:
                metrics = response.read().decode("utf-8")
        except (OSError, TimeoutError):
            return None
        match = re.search(r"^llamacpp:n_decode_total\s+(\S+)", metrics, re.MULTILINE)
        return int(float(match[1])) if match else None

    def _request_lane(self, lane: FlashLane) -> tuple[dict[str, Any], dict[str, Any]]:
        if len(lane.ids) > self.config.max_input_tokens:
            message = "prompt exceeds configured Flash input cap"
            return (
                {"raw": "", "finish": "server_error", "ids": [], "confidence": None,
                 "error": message},
                {"field": lane.name, "submitted": len(lane.ids), "processed": 0,
                 "cached": 0, "generated": 0, "prompt_ms": 0.0, "decode_ms": 0.0,
                 "http_ms": 0.0, "closed": False, "error": message},
            )
        payload = {
            "prompt": lane.ids,
            "grammar": lane.grammar,
            "n_predict": lane.cap,
            "temperature": 0.0,
            "seed": 0,
            "cache_prompt": self.server_config.cache_prompt,
            "return_tokens": True,
            "stream": False,
        }
        started = time.perf_counter()
        try:
            response = _post_json(
                self.endpoint,
                "/completion",
                payload,
                timeout=self.server_config.request_timeout_seconds,
            )
            timing = response["timings"]
            content = str(response["content"]).rstrip()
            processed = int(timing["prompt_n"])
            submitted = len(lane.ids)
            cached = submitted - processed
            if cached < 0:
                raise ValueError("llama-server reported more processed tokens than submitted")
            closed = content.endswith("}")
            if closed:
                try:
                    parse_strict_json(content[:-1])
                except (TypeError, ValueError):
                    closed = False
            row = {
                "raw": content[:-1] if closed else content,
                "finish": "object_close" if closed else "cap",
                "ids": response.get("tokens", []),
                "confidence": None,
                "min_token_prob": None,
            }
            counters = {
                "field": lane.name,
                "submitted": submitted,
                "processed": processed,
                "cached": cached,
                "generated": int(timing["predicted_n"]),
                "prompt_ms": float(timing["prompt_ms"]),
                "decode_ms": float(timing["predicted_ms"]),
                "http_ms": (time.perf_counter() - started) * 1000.0,
                "server_stop": response.get("stop_type"),
                "closed": closed,
            }
            return row, counters
        except (
            OSError,
            TimeoutError,
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            urllib.error.URLError,
        ) as exc:
            message = f"{type(exc).__name__}: {exc}"
            return (
                {"raw": "", "finish": "server_error", "ids": [], "confidence": None,
                 "error": message},
                {"field": lane.name, "submitted": len(lane.ids), "processed": 0,
                 "cached": 0, "generated": 0, "prompt_ms": 0.0, "decode_ms": 0.0,
                 "http_ms": (time.perf_counter() - started) * 1000.0,
                 "closed": False, "error": message},
            )

    def generate(
        self,
        lanes: list[FlashLane],
        work: Any,
        *,
        cache: Any = None,
        prefix: int = 0,
        request_started: float | None = None,
    ) -> dict[str, dict[str, Any]]:
        if cache is not None or prefix:
            raise ValueError("PyTorch cache branching is not supported by the llama.cpp backend")
        started = request_started or time.perf_counter()
        futures = {self._slot_executor.submit(self._request_lane, lane): lane for lane in lanes}
        output: dict[str, dict[str, Any]] = {}
        for future in as_completed(futures):
            lane = futures[future]
            row, counters = future.result()
            self._request_local.slot_timings.append(counters)
            work.prefill_tokens += counters["processed"]
            work.generated_tokens += counters["generated"]
            work.prefill_ms += counters["prompt_ms"]
            work.decode_ms += counters["decode_ms"]
            if row["finish"] == "object_close" and work.time_to_first_field_ms is None:
                work.time_to_first_field_ms = (time.perf_counter() - started) * 1000.0
                work.first_completed_lane_ms = work.time_to_first_field_ms
            output[lane.name] = row
        return output


class LlamaCppExtractor(_LlamaCppSlots, FlashExtractor):
    """Context-managed optimized extraction using standalone llama-server.

    Pass ``start_server=False`` to connect to an already-running local server.
    The PyTorch :class:`FlashExtractor` remains available for reference scoring.
    """

    def __init__(
        self,
        profile: LlamaCppProfile,
        server_config: LlamaCppServerConfig,
        *,
        flash_config: FlashConfig | None = None,
        start_server: bool = True,
        local_files_only: bool = True,
    ) -> None:
        self.profile = profile
        self.server_config = server_config
        self._server_process: subprocess.Popen[bytes] | None = None
        self._server_log_handle: Any = None
        if server_config.parallel_slots != profile.parallel_slots:
            raise ValueError("Server parallel slots must match the immutable model profile")
        if not profile.gguf_path.is_file():
            raise FileNotFoundError(profile.gguf_path)
        if not profile.tokenizer_path.is_dir():
            raise FileNotFoundError(profile.tokenizer_path)
        if server_config.executable.is_file() is False or not os.access(
            server_config.executable, os.X_OK
        ):
            raise FileNotFoundError(f"llama-server executable is missing or not executable: {server_config.executable}")
        self._check_sha256(profile.gguf_path, profile.gguf_sha256, "GGUF")
        if start_server:
            self._start_server(server_config)
        else:
            self._wait_ready(server_config.startup_timeout_seconds)

        cfg = flash_config or FlashConfig(
            model_id=profile.model_id,
            revision=profile.revision,
            checkpoint_type=profile.checkpoint_type,
            license_id=profile.license_id,
            dtype="bfloat16",
            text_only=True,
            default_arm="s2-boundary",
            max_input_tokens=profile.max_input_tokens,
            max_batch_lanes=profile.parallel_slots,
            max_batch_tokens=0,
            boolean_prompt_mode="rich",
            enable_deterministic_temporal=False,
            enable_deterministic_lists=False,
            date_route="slot_iso",
            duration_route="slot_surface_norm",
            list_cap_policy="schema_bounded",
        )
        try:
            super().__init__(
                device="cpu",
                config=cfg,
                backbone=LlamaCppTokenizerBackbone(profile),
                local_files_only=local_files_only,
                server_config=server_config,
            )
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _check_sha256(path: Path, expected: str | None, label: str) -> None:
        if expected is None:
            return
        import hashlib

        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        actual = digest.hexdigest()
        if actual != expected:
            raise ValueError(f"{label} SHA-256 mismatch: expected {expected}, got {actual}")

    def _start_server(self, config: LlamaCppServerConfig) -> None:
        log_path = config.log_path or self.profile.gguf_path.with_suffix(".server.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._server_log_handle = log_path.open("w", encoding="utf-8")
        command = config.command(self.profile.gguf_path)
        try:
            self._server_process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=self._server_log_handle,
                stderr=subprocess.STDOUT,
                env=_server_environment(config.executable),
                start_new_session=True,
            )
            self._wait_ready(config.startup_timeout_seconds)
        except BaseException:
            self.close()
            raise

    def _wait_ready(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._server_process is not None and self._server_process.poll() is not None:
                log = getattr(self._server_log_handle, "name", None)
                raise RuntimeError(
                    f"llama-server exited with code {self._server_process.returncode}; log={log}"
                )
            try:
                if _get_json(self.server_config.endpoint.rstrip("/") + "/health").get("status") == "ok":
                    return
            except (OSError, TimeoutError, ValueError):
                pass
            time.sleep(0.2)
        log = getattr(self._server_log_handle, "name", None)
        raise TimeoutError(
            f"llama-server did not become ready at {self.server_config.endpoint}; log={log}"
        )

    def close(self) -> None:
        executor = getattr(self, "_slot_executor", None)
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
            self._slot_executor = None
        process = self._server_process
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                with contextlib.suppress(OSError):
                    os.killpg(process.pid, signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=5)
        self._server_process = None
        if self._server_log_handle is not None:
            self._server_log_handle.close()
            self._server_log_handle = None

    def __enter__(self) -> LlamaCppExtractor:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
