from pydantic_settings import BaseSettings
from typing import List, Optional


class Settings(BaseSettings):
    app_name: str = "Anomaly & Drift API"
    model_dir: str = "models"
    log_level: str = "INFO"
    cors_origins: List[str] = ["*"]


# Этап 5: простой API-ключ (если пусто — аутентификация отключена)
api_key: Optional[str] = None


class Config:
    env_prefix = "APP_"
    env_file = ".env"


settings = Settings()