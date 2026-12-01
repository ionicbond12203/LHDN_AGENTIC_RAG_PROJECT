"""Read local settings without mutating the process environment."""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_INPUT = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|\b\d{6}-\d{2}-\d{4}\b")


class ServiceError(RuntimeError):
    """An actionable, safe-to-display application or service error."""


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "groq"
    groq_api_key: str = field(default="", repr=False)
    groq_model: str = "openai/gpt-oss-20b"
    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = "gemini-3.5-flash-lite"
    tavily_api_key: str = field(default="", repr=False)
    lm_studio_base_url: str = "http://127.0.0.1:1234/v1"
    lm_studio_api_key: str = field(default="lm-studio", repr=False)
    embedding_model: str = ""
    corpus_dir: Path = ROOT / "data/lhdn_corpus"
    chroma_path: Path = ROOT / "data/chroma_db"
    chunk_size: int = 1100
    chunk_overlap: int = 180
    top_k: int = 4
    embed_batch_size: int = 8
    embed_timeout: int = 90
    groq_timeout: int = 40
    gemini_timeout: int = 40
    tavily_timeout: int = 20
    max_tool_rounds: int = 4

    def __post_init__(self) -> None:
        if self.llm_provider not in {"groq", "gemini"}:
            raise ServiceError("LLM_PROVIDER must be groq or gemini.")
        try:
            url = urlsplit(self.lm_studio_base_url)
            port = url.port
        except ValueError:
            raise ServiceError("LM_STUDIO_BASE_URL is invalid.") from None
        if (
            url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1"}
            or url.path.rstrip("/") != "/v1" or url.username is not None
            or url.query or url.fragment or port == 0
        ):
            raise ServiceError("LM_STUDIO_BASE_URL must use a loopback IP and the /v1 endpoint.")

        limits = {
            "chunk_size": (200, 4000), "chunk_overlap": (0, self.chunk_size - 1),
            "top_k": (1, 12), "embed_batch_size": (1, 64),
            "embed_timeout": (1, 600), "groq_timeout": (1, 120),
            "gemini_timeout": (1, 120),
            "tavily_timeout": (1, 120), "max_tool_rounds": (1, 6),
        }
        for name, (minimum, maximum) in limits.items():
            if not minimum <= getattr(self, name) <= maximum:
                raise ServiceError(f"{name.upper()} must be between {minimum} and {maximum}.")

    @property
    def chat_provider(self) -> str:
        return "Gemini" if self.llm_provider == "gemini" else "Groq"

    @property
    def chat_model(self) -> str:
        return self.gemini_model if self.llm_provider == "gemini" else self.groq_model

    @property
    def chat_api_key(self) -> str:
        return self.gemini_api_key if self.llm_provider == "gemini" else self.groq_api_key

    @property
    def chat_key_name(self) -> str:
        return f"{self.llm_provider.upper()}_API_KEY"


def load_settings() -> Settings:
    """Prefer process overrides and resolve workspace paths from the project root."""
    values = {**dotenv_values(ROOT / ".env", interpolate=False, encoding="utf-8-sig"), **os.environ}
    defaults = Settings()
    settings = {}
    for name in Settings.__dataclass_fields__:
        default = getattr(defaults, name)
        value = values.get(name.upper())
        if value is None:
            continue
        value = value.strip()
        if isinstance(default, Path):
            settings[name] = (ROOT / Path(value).expanduser()).resolve() if value else default
        elif isinstance(default, int):
            try:
                settings[name] = int(value)
            except ValueError:
                raise ServiceError(f"{name.upper()} must be an integer.") from None
        else:
            settings[name] = value
    return Settings(**settings)
