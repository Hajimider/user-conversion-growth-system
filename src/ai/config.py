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


def _value(env: dict[str, str], *names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name)
        if value not in (None, ""):
            return value
        value = env.get(name)
        if value not in (None, ""):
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
    source: str = "本地摘要"

    @property
    def ready(self) -> bool:
        return self.enabled and bool(self.api_key and self.base_url and self.model)


def load_ai_config(path: str | Path | None = None) -> AIConfig:
    env = _read_env_file(Path(path) if path else ROOT / ".env")
    openai_fallback = bool(_value(env, "OPENAI_API_KEY"))
    enabled_value = _value(env, "AI_ENABLED")
    enabled = (enabled_value.lower() in {"1", "true", "yes", "on"}
               if enabled_value else openai_fallback)
    source = "AI_*" if any(_value(env, key) for key in (
        "AI_API_KEY", "AI_BASE_URL", "AI_MODEL", "AI_ENABLED")) else "OPENAI_*"
    try:
        timeout = max(1.0, float(_value(env, "AI_TIMEOUT_SECONDS", default="30")))
    except ValueError:
        timeout = 30.0
    try:
        max_tokens = max(1, int(_value(env, "AI_MAX_TOKENS", default="1600")))
    except ValueError:
        max_tokens = 1600
    base_url = _value(env, "AI_BASE_URL", "OPENAI_BASE_URL", default="https://api.openai.com/v1").rstrip("/")
    if base_url.casefold().endswith("/chat/completions"):
        base_url = base_url[:-len("/chat/completions")].rstrip("/")
    return AIConfig(
        enabled=enabled,
        provider=_value(env, "AI_PROVIDER", default="openai_compatible"),
        api_key=_value(env, "AI_API_KEY", "OPENAI_API_KEY"),
        base_url=base_url,
        model=_value(env, "AI_MODEL", "OPENAI_MODEL", default="gpt-4o-mini" if openai_fallback else ""),
        timeout_seconds=timeout,
        max_tokens=max_tokens,
        enable_thinking=_value(env, "AI_ENABLE_THINKING", default="false").lower() in {"1", "true", "yes", "on"},
        source=source,
    )
