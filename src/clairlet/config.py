"""Configuration models and environment/YAML loader for Clairlet."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from clairlet.constants import DEFAULT_CACHE_DIR, DEFAULT_CONFIG_DIR, ENV_PREFIX


class PathsConfig(BaseModel):
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    cache_dir: Path = DEFAULT_CACHE_DIR
    config_dir: Path = DEFAULT_CONFIG_DIR


class SpendPolicyConfig(BaseModel):
    allow_paid_api: bool = False
    free_tier_only: bool = True
    daily_neuron_budget: int = 8000
    bulk_hosted_authorized: bool = False
    pilot_max_requests: int = 20
    max_daily_spend_usd: float = 0.0
    max_total_spend_usd: float = 0.0
    dry_run_default: bool = True


class TeacherDefaultsConfig(BaseModel):
    cloudflare_endpoint: str = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    concurrency: int = 2
    max_retries: int = 4
    backoff_base_seconds: float = 1.0
    request_timeout_seconds: float = 45.0
    spend_policy: SpendPolicyConfig = Field(default_factory=SpendPolicyConfig)


class TokenizerConfig(BaseModel):
    primary_student_model: str = "Qwen/Qwen3.5-0.8B"
    secondary_student_model: str = "Qwen/Qwen3.5-2B"
    local_tokenizer_fallback: str | None = None


class PilotConfig(BaseModel):
    ingest_limit: int = 500
    generate_count: int = 200
    generate_seed: int = 42
    annotate_limit: int = 100
    audit_sample_size: int = 100


class ClairletSettings(BaseModel):
    log_level: str = "INFO"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    teachers: TeacherDefaultsConfig = Field(default_factory=TeacherDefaultsConfig)
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    pilot: PilotConfig = Field(default_factory=PilotConfig)

    def ensure_dirs(self) -> None:
        self.paths.data_dir.mkdir(parents=True, exist_ok=True)
        self.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.paths.cache_dir.mkdir(parents=True, exist_ok=True)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _load_dotenv_safe(dotenv_path: Path = Path(".env")) -> None:
    """Load key=value pairs from .env into os.environ via setdefault without logging values."""
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


def load_settings(config_path: Path | None = None) -> ClairletSettings:
    """Load Clairlet settings from .env, YAML config files, and CLAIRLET_* env vars."""
    _load_dotenv_safe()
    merged: dict[str, Any] = {}
    default_yaml = Path("configs/default.yaml")
    if default_yaml.exists():
        merged = _deep_merge(merged, yaml.safe_load(default_yaml.read_text()) or {})
    if config_path and config_path.exists():
        merged = _deep_merge(merged, yaml.safe_load(config_path.read_text()) or {})

    env_map = {
        f"{ENV_PREFIX}LOG_LEVEL": ("log_level", str),
        f"{ENV_PREFIX}DATA_DIR": ("paths.data_dir", Path),
        f"{ENV_PREFIX}ARTIFACTS_DIR": ("paths.artifacts_dir", Path),
        f"{ENV_PREFIX}CACHE_DIR": ("paths.cache_dir", lambda s: Path(s).expanduser()),
        f"{ENV_PREFIX}CONFIG_DIR": ("paths.config_dir", lambda s: Path(s).expanduser()),
        f"{ENV_PREFIX}ALLOW_PAID_API": ("teachers.spend_policy.allow_paid_api", _parse_bool),
        f"{ENV_PREFIX}FREE_TIER_ONLY": ("teachers.spend_policy.free_tier_only", _parse_bool),
        f"{ENV_PREFIX}DAILY_NEURON_BUDGET": ("teachers.spend_policy.daily_neuron_budget", int),
        f"{ENV_PREFIX}BULK_HOSTED_AUTHORIZED": ("teachers.spend_policy.bulk_hosted_authorized", _parse_bool),
        f"{ENV_PREFIX}MAX_DAILY_SPEND_USD": ("teachers.spend_policy.max_daily_spend_usd", float),
        f"{ENV_PREFIX}MAX_TOTAL_SPEND_USD": ("teachers.spend_policy.max_total_spend_usd", float),
    }
    for env_key, (dotted, caster) in env_map.items():
        raw = os.environ.get(env_key)
        if raw is None or raw == "":
            continue
        parts = dotted.split(".")
        cursor = merged
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = caster(raw)

    settings = ClairletSettings.model_validate(merged)
    settings.paths.cache_dir = settings.paths.cache_dir.expanduser()
    settings.paths.config_dir = settings.paths.config_dir.expanduser()
    return settings
