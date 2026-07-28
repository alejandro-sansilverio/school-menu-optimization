"""Engine e sessão SQLAlchemy."""
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from menu_optimization.data.settings import settings

DATABASE_URL = settings.DATABASE_URL

if DATABASE_URL:
    # pool_pre_ping: reconecta de forma transparente após hibernação do provedor.
    # pool_recycle: descarta conexões velhas que o servidor pode ter encerrado.
    engine = create_engine(
        DATABASE_URL,
        future=True,
        pool_pre_ping=True,
        pool_recycle=300,
    )
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
else:
    engine = None
    SessionLocal = None


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """Fornece uma sessão de banco e garante o fechamento ao final."""
    if not SessionLocal:
        raise RuntimeError(
            "Banco não configurado. Defina DB_USER, DB_PASSWORD, DB_HOST e "
            "DB_NAME (arquivo .env ou variáveis de ambiente)."
        )
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
