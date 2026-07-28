"""Utilidades compartilhadas pelos modelos LP e GA."""
from typing import Any, Callable

from menu_optimization.config import pnae_rules as R


def to_float(value: Any) -> float:
    """Conversão tolerante para float (None/str inválida -> 0.0)."""
    try:
        if value is None:
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def normalize_item(raw_item: Any) -> dict[str, Any]:
    """Converte um registro do banco (row/Mapping/dict) para dict normalizado,
    garantindo que todas as colunas nutricionais existam (default 0)."""
    if isinstance(raw_item, dict):
        item = dict(raw_item)
    elif hasattr(raw_item, "_asdict"):
        item = dict(raw_item._asdict())
    elif hasattr(raw_item, "_mapping"):
        item = dict(raw_item._mapping)
    else:
        item = dict(raw_item)

    item.setdefault("alimento_id", None)
    item.setdefault("ficha_preparo_id", None)
    for campo in ("energia", "carboidratos", "proteina", "lipideos",
                  "fibra_alimentar", "sodio"):
        item.setdefault(campo, 0)
    for m in R.MICRONUTRIENTES_PNAE:
        item.setdefault(m, 0)
    item.setdefault("preco_100g_ou_ml", None)
    return item


def preco_item(item: dict) -> float:
    """Preço por 100 g/mL, com fallback para itens sem preço cadastrado."""
    p = item.get("preco_100g_ou_ml")
    return to_float(p) if p is not None else R.PRECO_FALLBACK


def percapita_perfil(item: dict, tf: Callable[[Any], float] = to_float) -> str:
    """Classifica o item num perfil per capita (por 100 g), Nota Técnica FNDE (2015):
      proteína animal (prot >= 15)                         -> 'proteina_animal'
      cereal/grão     (carb >= 40)                          -> 'cereal_grao'
      leguminosa      (prot >= 3, fibra >= 3, 8<=carb<=20)  -> 'leguminosa'
      hortaliça/fruta/tempero (demais)                      -> 'hortalica_fruta'
    """
    proteina = tf(item.get("proteina", 0))
    carbo = tf(item.get("carboidratos", 0))
    fibra = tf(item.get("fibra_alimentar", 0))

    if proteina >= 15.0:
        return "proteina_animal"
    if carbo >= 40.0:
        return "cereal_grao"
    if proteina >= 3.0 and fibra >= 3.0 and 8.0 <= carbo <= 20.0:
        return "leguminosa"
    return "hortalica_fruta"


def percapita_upper_bound(item: dict, tf: Callable[[Any], float] = to_float) -> float:
    """Teto per capita (g) do item conforme seu perfil (ver PERCAPITA_PERFIS)."""
    return R.PERCAPITA_PERFIS[percapita_perfil(item, tf)]["limite_g"]


def percapita_lower_bound(item: dict, tf: Callable[[Any], float] = to_float) -> float:
    """Piso per capita (g) do item QUANDO servido: o mínimo do seu perfil, nunca
    abaixo do piso global PORCAO_MINIMA_G. Um item ou fica em 0 (não servido) ou
    entra com pelo menos esta porção — evita porções irrisórias de 5 g."""
    min_perfil = R.PERCAPITA_PERFIS[percapita_perfil(item, tf)].get("min_g", 0.0)
    return max(R.PORCAO_MINIMA_G, float(min_perfil))


def energia_kcal_por_100g(item: dict, tf: Callable[[Any], float] = to_float) -> float:
    """Energia (kcal/100g) a partir da coluna `energia` (kJ/100g na view)."""
    return tf(item.get("energia", 0)) / R.KJ_PARA_KCAL
