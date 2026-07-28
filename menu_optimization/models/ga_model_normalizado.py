"""
Modelo GA normalizado — NSGA-II (metaheurística multiobjetivo, pymoo).
=============================================================================

Variante do GA com a MESMA reformulação de objetivos/restrições do
`lp_model_normalizado.py` (ver `modelo_normalizado.md`), resolvida pela
estratégia NSGA-II já usada neste projeto (SBX + PM + reparo de porção mínima).

Diferenças em relação a `ga_model.py`:

1. **Erro nutricional (f2) NORMALIZADO e adimensional** — soma de desvios
   RELATIVOS (cada termo dividido pela sua referência), tornando energia (kcal),
   macros (kcal) e micronutrientes (µg / mg) comparáveis na mesma soma:

       f2 = |E − VET| / VET
          + Σ_macro |E_macro − alvo_macro| / alvo_macro
          + Σ_micro |M − ref_micro| / ref_micro      (só se micros solicitados)

   No semanal, os valores são a MÉDIA da semana (compensação entre dias).

2. **Única restrição nutricional dura = PISO de cada macro por dia**
   (carb ≥ 0,55·VET; prot ≥ 0,10·VET; lip ≥ min·VET). Energia total e micros
   NÃO são restrições — entram apenas no erro nutricional (f2).

3. **Micronutrientes no desvio** (não como piso), para as faixas que os exigem,
   quando solicitados.

Níveis (uma função pública para cada):
    gerar_fronteira_dia    — D = 1 dia
    gerar_fronteira_semana — D = 2..7 dias (erro sobre a MÉDIA da semana)

Objetivos:
    f1 = custo médio diário
    f2 = erro nutricional normalizado (adimensional) da MÉDIA dos D dias.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from menu_optimization.config import model_config as MC
from menu_optimization.config import pnae_rules as R
from menu_optimization.core import nutrition
from menu_optimization.core.common import (
    normalize_item,
    percapita_lower_bound,
    percapita_upper_bound,
    preco_item,
    to_float,
)
from menu_optimization.core.results import ParetoFront, ParetoSolution

KC = R.KCAL_POR_G


def _ensure_pymoo() -> dict:
    try:
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import Problem
        from pymoo.operators.crossover.sbx import SBX
        from pymoo.operators.mutation.pm import PM
        from pymoo.optimize import minimize
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("O modelo GA requer o pacote 'pymoo'.") from exc
    return {"NSGA2": NSGA2, "Problem": Problem,
            "SBX": SBX, "PM": PM, "minimize": minimize}


def _repair(quantities: Any, lb: Any, usar_todos_itens: bool = False) -> np.ndarray:
    """Torna o vetor de porções semicontínuo respeitando o PISO por grupo (lb):
    cada item ou fica em 0 (não servido) ou entra com ≥ lb do seu perfil."""
    q = np.asarray(quantities, dtype=float)
    lb = np.asarray(lb, dtype=float)
    if usar_todos_itens:
        # Servir TODOS os itens: nada é zerado; porção sobe ao piso do grupo.
        return np.maximum(q, lb)
    # Abaixo de metade do piso → descarta; entre metade e o piso → sobe ao piso.
    return np.where(q < lb * 0.5, 0.0, np.maximum(q, lb))


def _fator_vet(refeicao: dict) -> float:
    """Peso da refeição na distribuição de energia do dia.

    Distingue 0 (refeição sem piso de energia — pool inteiro sem energia
    cadastrada) de ausente (usa o default 1). Um `or 1` trataria 0 como 1 e
    imporia um piso impossível a uma refeição que só produz 0 kcal.
    """
    v = refeicao.get("fator_vet")
    return float(v) if v is not None else 1.0


def _build_arrays(dias_itens: list[dict], faixa_etaria_id: int, periodo_id: int,
                  considerar_micros: bool = True) -> dict:
    """Constrói os arrays numpy e metadados do problema."""
    D = len(dias_itens)
    qtd_ref_d0 = len(dias_itens[0]["refeicoes"])
    vet = nutrition.calcular_vet_dia(faixa_etaria_id, periodo_id, qtd_ref_d0)
    micros_ref = nutrition.metas_micro_dia(faixa_etaria_id, periodo_id) if considerar_micros else {}

    var_keys: list = []
    item_by_key: dict = {}
    vars_by_day_ref: dict = defaultdict(list)
    seen = set()

    for d_idx, dia in enumerate(dias_itens):
        itens = [normalize_item(i) for i in dia["itens_info"]]
        for refeicao in dia["refeicoes"]:
            ref_id = refeicao["tipo_refeicao_id"]
            allowed_a = set(refeicao.get("alimento_ids") or [])
            allowed_f = set(refeicao.get("ficha_preparo_ids") or [])
            for item in itens:
                in_a = bool(allowed_a) and item["alimento_id"] in allowed_a
                in_f = bool(allowed_f) and item["ficha_preparo_id"] in allowed_f
                if not (in_a or in_f):
                    continue
                key = (d_idx, ref_id, item["alimento_id"], item["ficha_preparo_id"])
                if key in seen:
                    continue
                seen.add(key)
                vars_by_day_ref[(d_idx, ref_id)].append(len(var_keys))
                var_keys.append(key)
                item_by_key[key] = item

    n = len(var_keys)
    arr = {c: np.zeros(n) for c in ("preco", "energia", "carbo", "proteina",
                                    "lipideos", "fibra", "sodio", "ub", "lb")}
    micros_arr = {m: np.zeros(n) for m in R.MICRONUTRIENTES_PNAE}
    for i, key in enumerate(var_keys):
        it = item_by_key[key]
        arr["preco"][i] = preco_item(it)
        arr["energia"][i] = to_float(it.get("energia")) / R.KJ_PARA_KCAL
        arr["carbo"][i] = to_float(it.get("carboidratos"))
        arr["proteina"][i] = to_float(it.get("proteina"))
        arr["lipideos"][i] = to_float(it.get("lipideos"))
        arr["fibra"][i] = to_float(it.get("fibra_alimentar"))
        arr["sodio"][i] = to_float(it.get("sodio"))
        arr["ub"][i] = percapita_upper_bound(it)
        arr["lb"][i] = percapita_lower_bound(it)
        for m in R.MICRONUTRIENTES_PNAE:
            micros_arr[m][i] = to_float(it.get(m))

    return {
        "D": D, "vet": vet, "micros_ref": micros_ref,
        "faixa_etaria_id": faixa_etaria_id,
        "var_keys": var_keys, "item_by_key": item_by_key,
        "vars_by_day_ref": vars_by_day_ref, "dias_itens": dias_itens,
        "n_var": n, "arr": arr, "micros_arr": micros_arr,
    }


def _run_nsga2(ctx: dict, cfg: dict, max_rep: int, usar_todos_itens: bool = False):
    pymoo = _ensure_pymoo()
    Problem = pymoo["Problem"]

    D = ctx["D"]
    vet = ctx["vet"]
    a = ctx["arr"]
    micros_arr = ctx["micros_arr"]
    micros_ref = ctx["micros_ref"]
    vars_by_dr = ctx["vars_by_day_ref"]
    dias_itens = ctx["dias_itens"]
    n_var = ctx["n_var"]
    inv_D = 1.0 / D

    macro = nutrition.bandas_macro_fracao(ctx["faixa_etaria_id"])
    # Alvos (denominadores da normalização) — energia/macros em kcal; micros na
    # unidade do nutriente.
    alvo_E = vet
    alvo_C = macro["carboidratos"]["alvo"] * vet
    alvo_P = macro["proteina"]["alvo"] * vet
    alvo_L = macro["lipideos"]["alvo"] * vet

    # Micros que entram no DESVIO: referência > 0 e com dado no pool (guarda por
    # ausência de dado — não penaliza o que a base não expõe).
    micros_no_desvio = [m for m, ref in micros_ref.items()
                        if ref > 0 and np.any(micros_arr[m] > 0)]

    # Índices de variáveis por dia (para os pisos de macro e micros).
    vars_by_day = [[] for _ in range(D)]
    for i, key in enumerate(ctx["var_keys"]):
        vars_by_day[key[0]].append(i)
    vars_by_day = [np.asarray(v, dtype=int) for v in vars_by_day]

    # Grupos de variedade semanal (mesmo item/tipo de refeição em >1 dia).
    # Ignorados quando usar_todos_itens=True (obrigar todos os itens é incompatível
    # com limitar repetições).
    variety_groups: list = []
    if D > 1 and not usar_todos_itens:
        grp: dict = defaultdict(list)
        for i, key in enumerate(ctx["var_keys"]):
            _, ref_id, aid, fid = key
            grp[(ref_id, aid, fid)].append(i)
        variety_groups = [np.asarray(idxs, dtype=int)
                          for idxs in grp.values() if len(idxs) > 1]

    # Pré-computa, por dia, cada refeição como (índices, peso w=fator_vet/soma).
    # idxs=None marca refeição sem itens (placeholder de restrição).
    meals_por_dia: list = []
    for d_idx, dia in enumerate(dias_itens):
        # `is not None` (e não `or 1`): fator_vet 0 é legítimo e significa refeição
        # sem piso de energia; só a AUSÊNCIA do campo cai no default 1.
        soma_fator = sum(_fator_vet(r) for r in dia["refeicoes"]) or 1.0
        lst = []
        for refeicao in dia["refeicoes"]:
            idxs = vars_by_dr.get((d_idx, refeicao["tipo_refeicao_id"]), [])
            idxs = np.asarray(idxs, dtype=int) if len(idxs) else None
            lst.append((idxs, _fator_vet(refeicao) / soma_fator))
        meals_por_dia.append(lst)

    total_meal_pairs = sum(len(d["refeicoes"]) for d in dias_itens)
    # Por refeição: 2 (PISO de energia = fator_vet·VET + ≥1 item). Sódio DESATIVADO.
    # Por DIA: 3 pisos de macro (mínimos por dia, inclusive na semana). Semanal:
    # variedade. Energia total e micros NÃO geram restrição no desvio (vão no objetivo).
    n_constr = total_meal_pairs * 2 + D * 3 + len(variety_groups)

    # Com usar_todos_itens, o piso da variável é o piso por grupo (todo item entra).
    xl = a["lb"].copy() if usar_todos_itens else np.zeros(n_var)

    # Constantes pré-multiplicadas (evita recomputar por avaliação).
    KC_C, KC_P, KC_L = KC["carboidratos"], KC["proteina"], KC["lipideos"]
    carb_min = macro["carboidratos"]["min"] * vet
    prot_min = macro["proteina"]["min"] * vet
    lip_min = macro["lipideos"]["min"] * vet
    e_arr, c_arr, p_arr, l_arr, preco_arr = (a["energia"], a["carbo"], a["proteina"],
                                             a["lipideos"], a["preco"])
    lb = a["lb"]

    # Problema VETORIZADO: avalia a população inteira de uma vez (matrizes numpy),
    # em vez de um indivíduo por vez. Mesmo cálculo, muito mais rápido.
    class Problema(Problem):
        def __init__(self):
            super().__init__(n_var=n_var, n_obj=2, n_ieq_constr=n_constr,
                             xl=xl, xu=a["ub"])

        def _evaluate(self, X, out, *args, **kwargs):
            Q = _repair(X, lb, usar_todos_itens)          # (pop, n_var)
            npop = Q.shape[0]
            inv100 = Q / 100.0

            # ── Objetivos ──
            f1 = (inv100 @ preco_arr) * inv_D             # custo médio diário
            mE = (inv100 @ e_arr) * inv_D
            mC = (inv100 @ c_arr) * KC_C * inv_D
            mP = (inv100 @ p_arr) * KC_P * inv_D
            mL = (inv100 @ l_arr) * KC_L * inv_D
            f2 = (np.abs(mE - alvo_E) / alvo_E + np.abs(mC - alvo_C) / alvo_C
                  + np.abs(mP - alvo_P) / alvo_P + np.abs(mL - alvo_L) / alvo_L)
            for m in micros_no_desvio:
                summ = (inv100 @ micros_arr[m]) * inv_D
                f2 = f2 + np.abs(summ - micros_ref[m]) / micros_ref[m]
            out["F"] = np.column_stack([f1, f2])

            # ── Restrições (mesma ordem do modelo elementwise) ──
            cols = []
            for d_idx, lst in enumerate(meals_por_dia):
                for idxs, w in lst:
                    if idxs is None:
                        cols.append(np.zeros(npop))                  # piso energia (satisfeito)
                        cols.append(np.full(npop, R.PORCAO_MINIMA_G))  # ≥1 item (viola: vazio)
                    else:
                        cols.append(w * vet - inv100[:, idxs] @ e_arr[idxs])
                        cols.append(R.PORCAO_MINIMA_G - Q[:, idxs].max(axis=1))
                didx = vars_by_day[d_idx]
                cols.append(carb_min - (inv100[:, didx] @ c_arr[didx]) * KC_C)
                cols.append(prot_min - (inv100[:, didx] @ p_arr[didx]) * KC_P)
                cols.append(lip_min - (inv100[:, didx] @ l_arr[didx]) * KC_L)
            for idxs in variety_groups:
                cols.append((Q[:, idxs] >= R.PORCAO_MINIMA_G).sum(axis=1) - max_rep)
            out["G"] = np.column_stack(cols)

    NSGA2 = pymoo["NSGA2"]; SBX = pymoo["SBX"]; PM = pymoo["PM"]; minimize = pymoo["minimize"]
    prob_mut = cfg["prob_mutation"] if cfg["prob_mutation"] is not None else 1.0 / max(n_var, 1)
    algorithm = NSGA2(
        pop_size=cfg["population_size"],
        crossover=SBX(prob=cfg["prob_crossover"], eta=cfg["eta_crossover"]),
        mutation=PM(prob=prob_mut, eta=cfg["eta_mutation"]),
        eliminate_duplicates=True,
    )
    result = minimize(Problema(), algorithm,
                      termination=("n_gen", cfg["generations"]),
                      seed=cfg["random_seed"], save_history=False, verbose=False)
    return result


def _montar_dias(q: np.ndarray, ctx: dict) -> list[dict]:
    """Detalha porcionamentos e itens selecionados por dia/refeição (q em g)."""
    a = ctx["arr"]
    micros_arr = ctx["micros_arr"]
    var_keys = ctx["var_keys"]
    dias_out = []
    for d_idx, dia in enumerate(ctx["dias_itens"]):
        ref_itens: dict = defaultdict(list)
        tot = defaultdict(float)
        for i, key in enumerate(var_keys):
            if key[0] != d_idx or q[i] <= 0.0:
                continue
            _, ref_id, aid, fid = key
            ref_itens[ref_id].append(
                {"alimento_id": aid, "ficha_preparo_id": fid, "porcionamento": round(float(q[i]), 1)}
            )
            f = q[i] / 100.0
            tot["custo"] += f * a["preco"][i]
            tot["energia"] += f * a["energia"][i]
            tot["carboidratos"] += f * a["carbo"][i]
            tot["proteina"] += f * a["proteina"][i]
            tot["lipideos"] += f * a["lipideos"][i]
            tot["fibra_alimentar"] += f * a["fibra"][i]
            for m in R.MICRONUTRIENTES_PNAE:
                tot[m] += f * micros_arr[m][i]
        dias_out.append({
            "dia_semana": dia.get("dia_semana", "unico"),
            "refeicoes": [
                {"tipo_refeicao_id": r["tipo_refeicao_id"],
                 "itens_refeicao": ref_itens.get(r["tipo_refeicao_id"], [])}
                for r in dia["refeicoes"]
            ],
            "custo": round(tot["custo"], 4),
            "energia_kcal": round(tot["energia"], 1),
            "proteina": round(tot["proteina"], 1),
            "carboidratos": round(tot["carboidratos"], 1),
            "lipideos": round(tot["lipideos"], 1),
            "fibra_alimentar": round(tot["fibra_alimentar"], 1),
            "calcio": round(tot["calcio"], 1),
            "ferro": round(tot["ferro"], 2),
            "vitamina_a": round(tot["vitamina_a"], 1),
            "vitamina_c": round(tot["vitamina_c"], 1),
        })
    return dias_out


def _extrair_fronteira(result: Any, ctx: dict, nivel: str,
                       usar_todos_itens: bool = False) -> ParetoFront:
    D = ctx["D"]
    vet = ctx["vet"]
    a = ctx["arr"]
    micros_arr = ctx["micros_arr"]
    solucoes: list[ParetoSolution] = []

    if result.X is not None:
        X = np.atleast_2d(result.X)
        F = np.atleast_2d(result.F)
        CV = np.atleast_1d(result.CV if result.CV is not None else np.zeros(len(X)))
        for x, f, cv in zip(X, F, CV):
            q = _repair(x, a["lb"], usar_todos_itens)
            solucoes.append(ParetoSolution(
                custo=round(float(np.sum((q / 100.0) * a["preco"])) / D, 4),
                desvio_nutricional=round(float(f[1]), 6),
                energia_kcal=round(float(np.sum((q / 100.0) * a["energia"])) / D, 1),
                proteina=round(float(np.sum((q / 100.0) * a["proteina"])) / D, 1),
                carboidratos=round(float(np.sum((q / 100.0) * a["carbo"])) / D, 1),
                lipideos=round(float(np.sum((q / 100.0) * a["lipideos"])) / D, 1),
                fibra_alimentar=round(float(np.sum((q / 100.0) * a["fibra"])) / D, 1),
                calcio=round(float(np.sum((q / 100.0) * micros_arr["calcio"])) / D, 1),
                ferro=round(float(np.sum((q / 100.0) * micros_arr["ferro"])) / D, 2),
                vitamina_a=round(float(np.sum((q / 100.0) * micros_arr["vitamina_a"])) / D, 1),
                vitamina_c=round(float(np.sum((q / 100.0) * micros_arr["vitamina_c"])) / D, 1),
                viavel=bool(float(np.max(np.atleast_1d(cv))) <= 1e-6),
                dias=_montar_dias(q, ctx),
            ))

    solucoes.sort(key=lambda s: s.custo)
    n_ok = sum(1 for s in solucoes if s.viavel)
    return ParetoFront("GA-NORM", nivel, round(vet, 1), solucoes, n_ok)


def _gerar_fronteira(dias_itens, faixa_etaria_id, periodo_id, nivel, cfg,
                     max_rep, considerar_micros, usar_todos_itens=False) -> ParetoFront:
    ctx = _build_arrays(dias_itens, faixa_etaria_id, periodo_id,
                        considerar_micros=considerar_micros)
    if ctx["n_var"] == 0:
        return ParetoFront("GA-NORM", nivel, round(ctx["vet"], 1), [], 0)
    result = _run_nsga2(ctx, cfg, max_rep, usar_todos_itens=usar_todos_itens)
    return _extrair_fronteira(result, ctx, nivel, usar_todos_itens=usar_todos_itens)


# =============================================================================
# Funções públicas — uma para o DIÁRIO e uma para o SEMANAL
# =============================================================================

def gerar_fronteira_dia(
    dias_itens: list[dict],
    faixa_etaria_id: int,
    periodo_id: int,
    max_rep: int = R.MAX_REP_POR_TIPO_REFEICAO,
    considerar_micros: bool = True,
    usar_todos_itens: bool = False,
) -> ParetoFront:
    """Fronteira DIÁRIA (D=1) via NSGA-II: custo × erro nutricional normalizado.

    Restrição nutricional dura: energia de cada macro ≥ mínimo PNAE.
    Erro nutricional (f2): desvios relativos de energia + macros (+ micros se
    solicitado), todos normalizados pela referência — adimensional.
    Com ``usar_todos_itens=True`` todos os itens do pool são obrigatoriamente
    servidos (o GA só otimiza o porcionamento).
    """
    return _gerar_fronteira(dias_itens, faixa_etaria_id, periodo_id, "dia",
                            MC.GA_CONFIG_DIA, max_rep, considerar_micros,
                            usar_todos_itens=usar_todos_itens)


def gerar_fronteira_semana(
    dias_itens: list[dict],
    faixa_etaria_id: int,
    periodo_id: int,
    max_rep: int = R.MAX_REP_POR_TIPO_REFEICAO,
    considerar_micros: bool = True,
    usar_todos_itens: bool = False,
) -> ParetoFront:
    """Fronteira SEMANAL (D=2..7) via NSGA-II: custo × erro nutricional normalizado.

    Restrição nutricional dura: em CADA dia, energia de cada macro ≥ mínimo PNAE
    (garante a quantidade mínima de nutrientes por dia, sem compensação entre dias).
    Erro nutricional (f2): desvios relativos avaliados sobre a MÉDIA da semana
    (energia + macros + micros se solicitado), normalizados — adimensional.
    Variedade semanal: mesmo item ≤ max_rep por tipo de refeição (ignorada quando
    ``usar_todos_itens=True``, pois obrigar todos os itens fixa a seleção).
    """
    return _gerar_fronteira(dias_itens, faixa_etaria_id, periodo_id, "semana",
                            MC.GA_CONFIG_SEMANA, max_rep, considerar_micros,
                            usar_todos_itens=usar_todos_itens)
