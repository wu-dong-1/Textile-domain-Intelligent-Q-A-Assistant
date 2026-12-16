from dataclasses import dataclass
import os
from pathlib import Path


def _read_dotenv(path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE entries without overriding process environment."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name, value = name.strip(), value.strip()
        if value[:1] in {"'", '"'} and value[-1:] == value[:1]:
            value = value[1:-1]
        if name:
            values[name] = value
    return values


@dataclass(frozen=True)
class Settings:
    database_path: str = "data/knowledge.sqlite3"
    api_base_url: str = ""
    api_key: str = ""
    chat_model: str = ""
    embedding_model: str = ""
    top_k: int = 5
    conversation_retention_days: int = 0

    @classmethod
    def from_environment(cls, env_file: Path | None = None) -> "Settings":
        defaults = _read_dotenv(env_file or Path(__file__).resolve().parent.parent / ".env")

        def get(name: str, fallback: str = "") -> str:
            return os.getenv(name, defaults.get(name, fallback))

        return cls(
            database_path=get("TEXTILE_QA_DATABASE", "data/knowledge.sqlite3"),
            api_base_url=get("OPENAI_BASE_URL").rstrip("/"),
            api_key=get("OPENAI_API_KEY"),
            chat_model=get("CHAT_MODEL"),
            embedding_model=get("EMBEDDING_MODEL"),
            top_k=max(1, int(get("TEXTILE_QA_TOP_K", "5"))),
            conversation_retention_days=max(0, int(get("TEXTILE_QA_CONVERSATION_RETENTION_DAYS", "0"))),
        )

    @property
    def can_embed(self) -> bool:
        return bool(self.api_base_url and self.api_key and self.embedding_model)

    @property
    def can_generate(self) -> bool:
        return bool(self.api_base_url and self.api_key and self.chat_model)
