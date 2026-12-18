from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_host: str = "127.0.0.1"
    app_port: int = 8000
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_json: bool = True

    llm_base_url: str
    llm_model: str
    llm_api_key: SecretStr = Field(min_length=1)
    llm_max_steps: int = Field(default=6, ge=1)

    api_url: str
    loki_url: str
    prometheus_url: str
    tempo_url: str
    rabbitmq_url: SecretStr
    tasks_queue: str = "tasks"
    classify_timeout_seconds: float = Field(default=30, gt=0)
