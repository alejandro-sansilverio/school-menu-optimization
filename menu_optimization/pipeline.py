"""
Orquestração: consulta o banco e executa os modelos LP e GA.

Ponto de entrada de alto nível. Cada função busca os itens candidatos na view
`vw_itens_nutricionais_otimizados_final` e delega para o modelo escolhido,
retornando uma fronteira de Pareto (core.results.ParetoFront).
"""
from __future__ import annotations

from typing import Optional

from sqlalchemy.orm import Session

from menu_optimization.config import model_config as MC
from menu_optimization.config import pnae_rules as R
from menu_optimization.core.common import (
    energia_kcal_por_100g,
    normalize_item,
    percapita_upper_bound,
)
from menu_optimization.core.results import ParetoFront
from menu_optimization.data.repository import ItensRepository

# Uma refeição cujo pool inteiro tem energia 0 (item sem energia cadastrada) recebe
# fator_vet 0 — ou seja, NENHUM piso de energia. Antes usava-se um epsilon positivo
# para driblar o `fator or 1` dos modelos, mas isso gerava um piso de ~1e-10 kcal
# impossível de cumprir por uma refeição que só produz 0 kcal: o LP absorvia na
# tolerância do solver e o NSGA-II declarava a instância inviável (fronteira vazia).
# Os modelos agora distinguem 0 de ausente, então 0 é seguro e significa "sem piso".
_FATOR_VET_EPS = 0.0


def capacidade_energetica_refeicao(refeicao: dict, itens_norm: list[dict]) -> float:
    """Energia máxima (kcal) que a refeição comporta: Σ, sobre os itens do pool,
    de teto_percapita · energia(kcal/100g) / 100. Mesma associação item→refeição
    dos modelos normalizados (casa por alimento_id/ficha_preparo_id do pool)."""
    allowed_a = set(refeicao.get("alimento_ids") or [])
    allowed_f = set(refeicao.get("ficha_preparo_ids") or [])
    cap = 0.0
    vistos: set = set()
    for item in itens_norm:
        aid, fid = item.get("alimento_id"), item.get("ficha_preparo_id")
        in_a = bool(allowed_a) and aid in allowed_a
        in_f = bool(allowed_f) and fid in allowed_f
        if not (in_a or in_f):
            continue
        chave = (aid, fid)
        if chave in vistos:
            continue
        vistos.add(chave)
        cap += percapita_upper_bound(item) * energia_kcal_por_100g(item) / 100.0
    return cap


def preencher_fator_vet_default(
    dias_itens: list[dict],
    pesos_por_tipo: Optional[dict[int, float]] = None,
) -> None:
    """Preenche o `fator_vet` AUSENTE (None) de cada refeição. Muta in-place; nunca
    sobrescreve um fator_vet já informado na refeição específica.

    Peso de cada refeição (o modelo normaliza por Σfator, então só a proporção conta):
      * `pesos_por_tipo[tipo_refeicao_id]` quando o mapa traz aquele tipo — a
        distribuição é informada UMA vez e vale para todos os dias da semana
        (média do mapa para um tipo fora de um mapa parcial);
      * a própria capacidade energética da refeição, quando não há mapa — é a
        distribuição por capacidade, o comportamento padrão do serviço.
    """
    mapa = pesos_por_tipo or {}
    media_mapa = (sum(mapa.values()) / len(mapa)) if mapa else None
    for dia in dias_itens:
        itens_norm = [normalize_item(i) for i in dia.get("itens_info", [])]
        pendentes = [r for r in dia["refeicoes"] if r.get("fator_vet") is None]
        if not pendentes:
            continue
        if mapa:
            pesos = [float(mapa.get(r["tipo_refeicao_id"], media_mapa)) for r in pendentes]
        else:
            pesos = [capacidade_energetica_refeicao(r, itens_norm) for r in pendentes]
        for r, w in zip(pendentes, pesos):
            r["fator_vet"] = max(w, _FATOR_VET_EPS)
from menu_optimization.models import (
    ga_model_normalizado,
    lp_model_normalizado,
)


def _itens_das_refeicoes(repo: ItensRepository, organizacao_id: int,
                         faixa_etaria_id: int, refeicoes: list[dict]) -> list[dict]:
    """Busca no banco todos os itens elegíveis para os pools das refeições."""
    alimento_ids: set = set()
    ficha_ids: set = set()
    for ref in refeicoes:
        alimento_ids.update(ref.get("alimento_ids") or [])
        ficha_ids.update(ref.get("ficha_preparo_ids") or [])
    return repo.get_by_org_faixa(organizacao_id, faixa_etaria_id,
                                 alimento_ids=alimento_ids, ficha_ids=ficha_ids)


def _dias_itens_dia(repo, organizacao_id, faixa_etaria_id, refeicoes) -> list[dict]:
    itens = _itens_das_refeicoes(repo, organizacao_id, faixa_etaria_id, refeicoes)
    return [{"dia_semana": "unico", "refeicoes": refeicoes, "itens_info": itens}]


def _dias_itens_semana(repo, organizacao_id, faixa_etaria_id, dias) -> list[dict]:
    dias_itens = []
    for dia in dias:
        refeicoes = dia["refeicoes"]
        itens = _itens_das_refeicoes(repo, organizacao_id, faixa_etaria_id, refeicoes)
        dias_itens.append({
            "dia_semana": dia["dia_semana"],
            "refeicoes": refeicoes,
            "itens_info": itens,
        })
    return dias_itens


# =============================================================================
# Modelos NORMALIZADOS (erro nutricional adimensional) — usados pela API
# =============================================================================
# Mesmas etapas (consulta ao banco → modelo), mas delegando para
# lp_model_normalizado / ga_model_normalizado. Ver modelo_normalizado.md.

def _modelo_normalizado(modelo: str):
    if modelo.upper() == "GA":
        return ga_model_normalizado
    if modelo.upper() == "LP":
        return lp_model_normalizado
    raise ValueError(f"modelo inválido: {modelo!r} (use 'LP' ou 'GA')")


def fronteira_dia_normalizada(
    db: Session,
    organizacao_id: int,
    faixa_etaria_id: int,
    periodo_id: int,
    refeicoes: list[dict],
    modelo: str = "LP",
    considerar_micros: bool = True,
    usar_todos_itens: bool = False,
    fator_vet_por_tipo_refeicao: Optional[dict[int, float]] = None,
) -> ParetoFront:
    """Fronteira diária (custo × erro normalizado) para o modelo 'LP' ou 'GA'."""
    repo = ItensRepository(db)
    dias_itens = _dias_itens_dia(repo, organizacao_id, faixa_etaria_id, refeicoes)
    preencher_fator_vet_default(dias_itens, pesos_por_tipo=fator_vet_por_tipo_refeicao)
    return _modelo_normalizado(modelo).gerar_fronteira_dia(
        dias_itens, faixa_etaria_id, periodo_id,
        considerar_micros=considerar_micros,
        usar_todos_itens=usar_todos_itens,
    )


def fronteira_semana_normalizada(
    db: Session,
    organizacao_id: int,
    faixa_etaria_id: int,
    periodo_id: int,
    dias: list[dict],
    modelo: str = "LP",
    max_rep: int = R.MAX_REP_POR_TIPO_REFEICAO,
    considerar_micros: bool = True,
    usar_todos_itens: bool = False,
    fator_vet_por_tipo_refeicao: Optional[dict[int, float]] = None,
) -> ParetoFront:
    """Fronteira semanal (2-7 dias, custo × erro normalizado) para 'LP' ou 'GA'."""
    repo = ItensRepository(db)
    dias_itens = _dias_itens_semana(repo, organizacao_id, faixa_etaria_id, dias)
    preencher_fator_vet_default(dias_itens, pesos_por_tipo=fator_vet_por_tipo_refeicao)
    return _modelo_normalizado(modelo).gerar_fronteira_semana(
        dias_itens, faixa_etaria_id, periodo_id,
        max_rep=max_rep,
        considerar_micros=considerar_micros,
        usar_todos_itens=usar_todos_itens,
    )
