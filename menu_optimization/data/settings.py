"""Configuração de ambiente (conexão com o banco), lida de variáveis/.env."""
from typing import Optional

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    DB_USER: Optional[str] = None
    DB_PASSWORD: Optional[str] = None
    DB_HOST: Optional[str] = None
    DB_PORT: Optional[int] = 5432
    DB_NAME: Optional[str] = None
    # SSL: provedores como o Neon exigem conexão criptografada ("require").
    DB_SSLMODE: Optional[str] = None

    model_config = {
        "extra": "ignore",
        "env_file": ".env",
        "env_file_encoding": "utf-8",
    }

    @property
    def DATABASE_URL(self) -> Optional[str]:
        if not all([self.DB_USER, self.DB_PASSWORD, self.DB_HOST, self.DB_NAME]):
            return None
        url = (
            f"postgresql://{self.DB_USER}:{self.DB_PASSWORD}"
            f"@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
        )
        if self.DB_SSLMODE:
            url += f"?sslmode={self.DB_SSLMODE}"
        return url


settings = Settings()
