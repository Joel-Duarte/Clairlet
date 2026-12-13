"""Centralized project naming, paths, model identifiers, and attribution."""

from __future__ import annotations

from pathlib import Path

PROJECT_NAME = "Clairlet"
TAGLINE = "Small models. Structured intelligence."
PACKAGE_NAME = "clairlet"
CLI_NAME = "clairlet"
ENV_PREFIX = "CLAIRLET_"
LOGGER_NAMESPACE = "clairlet"

DATASET_NAME = "Clairlet-Dataset"
FORGE_NAME = "Clairlet Forge"
RUNTIME_NAME = "Clairlet Runtime"

SCHEMA_VERSION = "1.0.0"

DEFAULT_CACHE_DIR = Path("~/.cache/clairlet").expanduser()
DEFAULT_CONFIG_DIR = Path("~/.config/clairlet").expanduser()

ATTRIBUTION_TEXT = (
    "Clairlet is an independent open-source research project inspired by "
    "Cloudflare's Clairic extraction architecture. It is not affiliated with, "
    "endorsed by, or sponsored by Cloudflare."
)

STUDENT_MODELS: dict[str, dict[str, str | int]] = {
    "clairlet-0.8b": {
        "display_name": "Clairlet-0.8B",
        "backbone": "Qwen/Qwen3.5-0.8B",
        "revision": "2fc06364715b",
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "vocab_size": 248320,
    },
    "clairlet-2b": {
        "display_name": "Clairlet-2B",
        "backbone": "Qwen/Qwen3.5-2B",
        "revision": "15852e8c1636",
        "hidden_size": 2048,
        "num_hidden_layers": 24,
        "vocab_size": 248320,
    },
    "clairlet-vision": {
        "display_name": "Clairlet-Vision",
        "backbone": "Qwen/Qwen3.5-0.8B",
        "revision": "2fc06364715b",
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "vocab_size": 248320,
    },
}

# Upstream Cloudflare teacher identifiers are preserved verbatim.
TEACHER_MODELS: dict[str, dict[str, str | int]] = {
    "cloudflare-27b": {
        "model_id": "Cloudflare/clairic",
        "serving_alias": "@cf/cloudflare/clairic",
        "revision": "2c161be5cc71bacd6605b99a8c07547e58cfa434",
        "hidden_size": 5120,
        "license": "apache-2.0",
    },
    "cloudflare-flash-9b": {
        "model_id": "Cloudflare/clairic-flash",
        "serving_alias": "@cf/cloudflare/clairic-flash",
        "revision": "36ad68b999560f56b57ef16a22180f8cb83c6d77",
        "hidden_size": 4096,
        "license": "apache-2.0",
    },
    "local-flash": {
        "model_id": "Cloudflare/clairic-flash",
        "quantized_candidate": "stuchapin/Clairic-Flash-W4A16-AutoRound",
        "quantized_revision": "de2efcb23434",
        "revision": "36ad68b999560f56b57ef16a22180f8cb83c6d77",
        "hidden_size": 4096,
        "license": "apache-2.0",
    },
    "mock": {
        "model_id": "clairlet/mock-teacher-v1",
        "revision": "local",
        "hidden_size": 0,
        "license": "apache-2.0",
    },
}
