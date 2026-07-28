"""
Acesso aos itens nutricionais.

Fonte única: a view `educacao_neo.vw_itens_nutricionais_otimizados_final`, que
expõe, por item (alimento ou ficha de preparo) e organização, as colunas
nutricionais por 100 g/mL usadas pelos modelos:
    alimento_id, ficha_preparo_id, nome_item, preco_100g_ou_ml,
    energia, carboidratos, proteina, lipideos, fibra_alimentar, sodio,
    calcio, ferro, vitamina_a, vitamina_c
"""
from typing import Iterable, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

VIEW = "educacao_neo.view_informacoes_nutricionais"


class ItensRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def get_by_org_faixa(
        self,
        organizacao_id: int,
        faixa_etaria_id: int,
        alimento_ids: Optional[Iterable[int]] = None,
        ficha_ids: Optional[Iterable[int]] = None,
    ) -> list[dict]:
        """Itens da organização elegíveis para a faixa etária, filtrando pelos
        pools de alimentos/fichas informados. Retorna lista de dicts."""
        sql = f"""
            SELECT *
            FROM {VIEW}
            WHERE organizacao_id = :organizacao_id
              AND (faixa_etaria_id IS NULL OR faixa_etaria_id = :faixa_etaria_id)
        """
        params: dict = {
            "organizacao_id": organizacao_id,
            "faixa_etaria_id": faixa_etaria_id,
        }

        filtros = []
        alimento_ids = list(alimento_ids or [])
        ficha_ids = list(ficha_ids or [])
        if alimento_ids:
            filtros.append("alimento_id IN :alimento_ids")
            params["alimento_ids"] = tuple(alimento_ids)
        if ficha_ids:
            filtros.append("ficha_preparo_id IN :ficha_ids")
            params["ficha_ids"] = tuple(ficha_ids)
        if filtros:
            sql += " AND (" + " OR ".join(filtros) + ")"

        rows = self.db.execute(text(sql), params).mappings().all()
        return [dict(r) for r in rows]
