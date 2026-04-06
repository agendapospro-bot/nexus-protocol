"""
antigravity/config.py
Configuración centralizada con validación Pydantic.
Todas las variables se leen de .env o variables de entorno.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ═══ LLM Provider ═══
    openrouter_api_key: str = ""
    router_model: str = "meta-llama/llama-3.1-8b-instruct"
    coder_model: str = "meta-llama/llama-3.3-70b-instruct"
    summarizer_model: str = "meta-llama/llama-3.1-8b-instruct"

    # ═══ Server ═══
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = True

    # ═══ Circuit Breaker ═══
    max_total_tokens: int = 2_000_000
    max_elapsed_seconds: int = 7200
    max_docker_executions: int = 50
    max_total_cycles: int = 12

    # ═══ Protocol Tree ═══
    max_dev_qa_rounds: int = 3
    max_architect_escalations: int = 2
    context_token_threshold: int = 4000

    # ═══ Paths ═══
    workspace_dir: Path = Path("./workspace")
    faiss_persist_dir: Path = Path("./data/faiss_index")
    sqlite_checkpoint_path: Path = Path("./data/checkpoints.sqlite")

    def ensure_directories(self) -> None:
        """Crea los directorios necesarios si no existen."""
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.faiss_persist_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
