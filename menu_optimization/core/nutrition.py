"""
Motor de regras nutricionais do PNAE.

Traduz os identificadores do request (faixa_etaria_id, periodo_id, nº de
refeições) nos ALVOS que os modelos precisam:
    - VET diário (kcal)
    - bandas de macronutrientes (kcal, ancoradas no VET)
    - pisos de micronutrientes (valor exato, só berçário/creche)

Todas as constantes vêm de config/pnae_rules.py; aqui só há a lógica de seleção.
"""
from menu_optimization.config import pnae_rules as R


# =============================================================================
# VET — Valor Energético Total do dia
# =============================================================================

def _referencia_faixa(faixa_etaria_id: int) -> dict:
    try:
        return R.REFERENCIA_NUTRICIONAL_FAIXA[int(faixa_etaria_id)]
    except (KeyError, TypeError, ValueError):
        raise ValueError(
            f"faixa_etaria_id {faixa_etaria_id} sem referência nutricional PNAE "
            f"(faixas válidas: {sorted(R.REFERENCIA_NUTRICIONAL_FAIXA)})"
        )


def regime_periodo(periodo_id: int) -> str:
    """Regime a partir do periodo_id: 'integral' (periodo_id 1) ou 'parcial'
    (demais). Único ponto de tradução periodo_id → regime."""
    return "integral" if int(periodo_id) in R.PERIODOS_INTEGRAL else "parcial"


def _match_refeicoes(regra_ref, quantidade_refeicoes: int) -> bool:
    if regra_ref == quantidade_refeicoes:
        return True
    if regra_ref == ">=1" and quantidade_refeicoes >= 1:
        return True
    if regra_ref == ">=2" and quantidade_refeicoes >= 2:
        return True
    if regra_ref == ">2" and quantidade_refeicoes > 2:
        return True
    return False


def percentual_atendimento(faixa_etaria_id: int, periodo_id: int,
                           quantidade_refeicoes: int) -> float:
    """Percentual das necessidades diárias que o cardápio atende (PNAE Art. 17)."""
    faixa = int(faixa_etaria_id)
    reg = regime_periodo(periodo_id)
    for regra in R.REGRAS_VET_ATENDIMENTO:
        if faixa not in regra["faixas"]:
            continue
        if regra["regime"] != reg:
            continue
        if _match_refeicoes(regra["refeicoes"], quantidade_refeicoes):
            return regra["percentual"]
    raise ValueError(
        f"Regra de atendimento PNAE não encontrada para faixa={faixa_etaria_id}, "
        f"periodo={periodo_id} (regime={reg}), refeicoes={quantidade_refeicoes}"
    )


def calcular_vet_dia(faixa_etaria_id: int, periodo_id: int,
                     quantidade_refeicoes: int) -> float:
    """VET (kcal) que o cardápio do dia deve atingir = energia diária × %atendimento."""
    ref = _referencia_faixa(faixa_etaria_id)
    return ref["energia"] * percentual_atendimento(
        faixa_etaria_id, periodo_id, quantidade_refeicoes
    )


# =============================================================================
# Macronutrientes — bandas em kcal ancoradas no VET
# =============================================================================

def bandas_macro_fracao(faixa_etaria_id: int) -> dict:
    """Bandas de macro como FRAÇÃO do VET, resolvidas para a faixa.

    Carboidrato e proteína são iguais para todas as faixas. Lipídeos usam a banda
    mais alta (25%–35%) para berçário II (3) e creche (4); as demais faixas usam
    15%–30%.
    """
    bandas = {macro: dict(banda) for macro, banda in R.MACRO_BANDAS_VET.items()}
    if int(faixa_etaria_id) in R.FAIXAS_LIPIDEO_ALTO:
        bandas["lipideos"] = dict(R.LIPIDEO_BANDA_CRECHE)
    return bandas


def metas_macro_dia(vet_dia: float, faixa_etaria_id: int) -> dict:
    """Bandas de macronutrientes em kcal (min/max) e o alvo (ponto médio),
    já resolvidas para a faixa. Ex. (demais faixas):
    {"carboidratos": {"min": 0.55·VET, ...}, "lipideos": {"min": 0.15·VET, ...}}
    """
    bandas = bandas_macro_fracao(faixa_etaria_id)
    return {
        macro: {
            "min": banda["min"] * vet_dia,
            "max": banda["max"] * vet_dia,
            "alvo": banda["alvo"] * vet_dia,
        }
        for macro, banda in bandas.items()
    }


def energia_dia_min(vet_dia: float) -> float:
    """Piso de energia DIÁRIO (kcal) — VET − tolerância (default −10%)."""
    return R.ENERGIA_DIA_MIN_FATOR * vet_dia


def energia_dia_max(vet_dia: float) -> float:
    """Teto de energia DIÁRIO (kcal) — VET + tolerância (default +10%)."""
    return R.ENERGIA_DIA_MAX_FATOR * vet_dia


def energia_semana_min(vet_dia: float) -> float:
    """Piso da MÉDIA semanal (kcal) — referência (VET)."""
    return R.ENERGIA_SEM_MIN_FATOR * vet_dia


def energia_semana_max(vet_dia: float) -> float:
    """Teto da MÉDIA semanal (kcal) — VET + tolerância (default +10%)."""
    return R.ENERGIA_SEM_MAX_FATOR * vet_dia


# =============================================================================
# Micronutrientes — pisos fixos (só berçário e creche)
# =============================================================================

def metas_micro_dia(faixa_etaria_id: int, periodo_id: int) -> dict:
    """Pisos diários de micronutrientes (valor exato na unidade do nutriente).

    Retorna {} para faixas sem exigência de micronutrientes (todas exceto
    berçário II id 3 e creche id 4). Nunca são tetos — apenas pisos (>=).
    """
    por_faixa = R.MICRONUTRIENTES_FIXOS.get(int(faixa_etaria_id))
    if not por_faixa:
        return {}
    return dict(por_faixa.get(regime_periodo(periodo_id), {}))
