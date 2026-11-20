from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _normalise_base_url(value: str) -> str:
    base_url = value.strip().rstrip("/")
    suffix = "/chat/completions"
    if base_url.casefold().endswith(suffix):
        return base_url[: -len(suffix)].rstrip("/")
    return base_url


def _value(env: dict[str, str], *names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name)
        if value is not None and value != "":
            return value
        value = env.get(name)
        if value:
            return value
    return default


@dataclass(frozen=True)
class AIConfig:
    enabled: bool
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    model: str
    timeout_seconds: float
    max_tokens: int
    enable_thinking: bool = False

    @property
    def ready(self) -> bool:
        return self.enabled and bool(self.api_key and self.base_url and self.model)


def load_ai_config(path: str | Path | None = None) -> AIConfig:
    env = _read_env_file(Path(path) if path else ROOT / ".env")
    enabled = _value(env, "AI_ENABLED", default="false").lower() in {"1", "true", "yes", "on"}
    try:
        timeout = max(1.0, float(_value(env, "AI_TIMEOUT_SECONDS", default="30")))
    except ValueError:
        timeout = 30.0
    try:
        max_tokens = max(1, int(_value(env, "AI_MAX_TOKENS", default="800")))
    except ValueError:
        max_tokens = 800
    enable_thinking = _value(env, "AI_ENABLE_THINKING", default="false").lower() in {"1", "true", "yes", "on"}
    return AIConfig(
        enabled=enabled,
        provider=_value(env, "AI_PROVIDER", default="openai_compatible"),
        api_key=_value(env, "AI_API_KEY", "OPENAI_API_KEY"),
        base_url=_normalise_base_url(_value(env, "AI_BASE_URL", "OPENAI_BASE_URL", default="https://api.openai.com/v1")),
        model=_value(env, "AI_MODEL", "OPENAI_MODEL"),
        timeout_seconds=timeout,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
    )
