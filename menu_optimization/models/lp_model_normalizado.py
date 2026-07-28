"""
Modelo LP normalizado — Programação Linear Inteira Mista (método ε-restrição).
=============================================================================

Variante do LP com uma REFORMULAÇÃO dos objetivos e restrições (ver
`modelo_normalizado.md`). Diferenças em relação a `lp_model.py`:

1. **Erro nutricional NORMALIZADO e adimensional.** Antes o desvio (f2) era uma
   soma em kcal (energia + macros). Agora ele soma DESVIOS RELATIVOS (cada termo
   dividido pela sua própria referência), de modo que energia (kcal), macros
   (kcal) e micronutrientes (µg / mg) — que têm unidades diferentes — passam a
   ser comparáveis na mesma soma:

       f2 = |E − VET| / VET
          + Σ_macro |E_macro − alvo_macro| / alvo_macro
          + Σ_micro |M − ref_micro| / ref_micro      (só se micros solicitados)

   onde alvo_macro = ponto médio da banda PNAE × VET (energia recomendada do
   nutriente) e ref_micro é a referência do micronutriente para a faixa/período.

2. **Restrição nutricional dura = apenas o PISO de cada macro.** A energia
   provinda de cada macro deve ter no mínimo o recomendado pelo PNAE
   (carb ≥ 0,55·VET; prot ≥ 0,10·VET; lip ≥ min·VET). A energia total e os
   micronutrientes NÃO são restrições — entram apenas no erro nutricional (f2).

3. **Micronutrientes no desvio.** Para as faixas que exigem micros (berçário II
   e creche), se solicitado, o micro entra SOMENTE no desvio (não como piso),
   como |quantidade_montada − referência| / referência.

Níveis (uma função pública para cada, ambas sobre o mesmo núcleo `_build_and_solve`):
    gerar_fronteira_dia    — D = 1 dia
    gerar_fronteira_semana — D = 2..7 dias (erro sobre a MÉDIA da semana)

Objetivos:
    f1 = custo médio diário
    f2 = erro nutricional normalizado (adimensional), avaliado sobre a MÉDIA dos
         D dias (no diário, D=1, a média é o próprio dia).

A fronteira de Pareto é gerada por ε-restrição: minimiza f1 sujeito a f2 ≤ ε,
varrendo ε — obtendo um único objetivo por resolução.
"""
from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Optional

import numpy as np
from pulp import LpBinary, LpMinimize, LpProblem, LpVariable, lpSum

from menu_optimization.config import model_config as MC
from menu_optimization.config import pnae_rules as R
from menu_optimization.core import nutrition
from menu_optimization.core.common import (
    energia_kcal_por_100g,
    normalize_item,
    percapita_lower_bound,
    percapita_upper_bound,
    preco_item,
    to_float,
)
from menu_optimization.core.results import ParetoFront, ParetoSolution

KC = R.KCAL_POR_G


def _solver():
    """Instancia o solver do PuLP conforme model_config (None => CBC padrão)."""
    from pulp import PULP_CBC_CMD

    kwargs = {"msg": MC.LP_CONFIG["msg"]}
    if MC.LP_CONFIG["time_limit_s"]:
        kwargs["timeLimit"] = MC.LP_CONFIG["time_limit_s"]
    return PULP_CBC_CMD(**kwargs)


def _fator_vet(refeicao: dict) -> float:
    """Peso da refeição na distribuição de energia do dia.

    Distingue 0 (refeição sem piso de energia — pool inteiro sem energia
    cadastrada) de ausente (usa o default 1). Um `or 1` trataria 0 como 1 e
    imporia um piso impossível a uma refeição que só produz 0 kcal.
    """
    v = refeicao.get("fator_vet")
    return float(v) if v is not None else 1.0


def _alvos_normalizacao(vet: float, frac: dict, micros_ref: dict) -> dict:
    """Referências de normalização (denominadores) de cada termo do desvio.

    Cada termo do erro nutricional é `|valor − alvo| / alvo`; aqui montamos o
    `alvo` de energia, macros e micros. Energia e macros em kcal; micros na
    unidade do nutriente.
    """
    return {
        "energia": vet,
        "carboidratos": frac["carboidratos"]["alvo"] * vet,
        "proteina": frac["proteina"]["alvo"] * vet,
        "lipideos": frac["lipideos"]["alvo"] * vet,
        "micros": dict(micros_ref),
    }


def _build_and_solve(
    dias_itens: list[dict],
    faixa_etaria_id: int,
    periodo_id: int,
    objective: str = "cost",              # "cost" | "deviation"
    epsilon_dev: Optional[float] = None,
    max_rep: int = R.MAX_REP_POR_TIPO_REFEICAO,
    considerar_micros: bool = True,
    usar_todos_itens: bool = False,
) -> Optional[dict]:
    """Resolve um LP e devolve os totais por dia (ou None se inviável).

    Com ``usar_todos_itens=True`` cada item candidato é OBRIGATORIAMENTE servido
    (porção ≥ porção mínima): o modelo só decide o porcionamento, não a seleção.
    """
    D = len(dias_itens)
    if D == 0:
        return None

    qtd_ref_d0 = len(dias_itens[0]["refeicoes"])
    vet = nutrition.calcular_vet_dia(faixa_etaria_id, periodo_id, qtd_ref_d0)
    frac = nutrition.bandas_macro_fracao(faixa_etaria_id)
    # Referência dos micros (só berçário/creche); usada APENAS no desvio.
    micros_ref = nutrition.metas_micro_dia(faixa_etaria_id, periodo_id) if considerar_micros else {}
    alvos = _alvos_normalizacao(vet, frac, micros_ref)

    prob = LpProblem("PNAE_LP_NORM", LpMinimize)

    # ── Variáveis e cache de itens ─────────────────────────────────────────────
    qtd: dict = {}
    x: dict = {}
    item_cache: dict = {}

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
                if key in qtd:
                    continue
                ub = percapita_upper_bound(item)
                nome = f"q_{d_idx}_{ref_id}_{item['alimento_id']}_{item['ficha_preparo_id']}"
                qtd[key] = LpVariable(nome, lowBound=0, upBound=ub)
                x[key] = LpVariable(f"x_{nome}", cat=LpBinary)
                item_cache[key] = item

    if not qtd:
        return None

    # ── Expressões de custo e de macros/energia por dia ────────────────────────
    custo_total = lpSum((qtd[k] / 100.0) * preco_item(item_cache[k]) for k in qtd)

    E, CE, PE, LE = {}, {}, {}, {}
    MIC = {m: {} for m in micros_ref}
    for d_idx in range(D):
        keys_d = [k for k in qtd if k[0] == d_idx]
        E[d_idx] = lpSum((qtd[k] / 100.0) * energia_kcal_por_100g(item_cache[k]) for k in keys_d)
        CE[d_idx] = lpSum((qtd[k] / 100.0) * to_float(item_cache[k]["carboidratos"]) * KC["carboidratos"] for k in keys_d)
        PE[d_idx] = lpSum((qtd[k] / 100.0) * to_float(item_cache[k]["proteina"]) * KC["proteina"] for k in keys_d)
        LE[d_idx] = lpSum((qtd[k] / 100.0) * to_float(item_cache[k]["lipideos"]) * KC["lipideos"] for k in keys_d)
        for m in micros_ref:
            MIC[m][d_idx] = lpSum((qtd[k] / 100.0) * to_float(item_cache[k].get(m, 0)) for k in keys_d)

    # ── MÉDIAS da semana (compensação entre dias). No diário (D=1) = o próprio dia.
    inv_D = 1.0 / D
    E_avg = lpSum(E.values()) * inv_D
    CE_avg = lpSum(CE.values()) * inv_D
    PE_avg = lpSum(PE.values()) * inv_D
    LE_avg = lpSum(LE.values()) * inv_D
    MIC_avg = {m: lpSum(MIC[m].values()) * inv_D for m in micros_ref}

    # ── Erro nutricional NORMALIZADO (desvios relativos, adimensional) ─────────
    # Cada termo |valor − alvo| é linearizado por (pos + neg) e dividido pelo alvo.
    # Micros só entram quando há dado no pool (guarda por ausência de dado).
    max_dev = vet * 4.0   # folga ampla p/ as variáveis de desvio (em kcal p/ energia/macros)
    dev_vars: dict = {}

    def _termo(nome: str, expr, alvo: float):
        """Cria pos/neg, adiciona a restrição (expr − alvo == pos − neg) e devolve
        o termo relativo (pos + neg) / alvo."""
        pos = LpVariable(f"d_{nome}_pos", 0, max_dev)
        neg = LpVariable(f"d_{nome}_neg", 0, max_dev)
        dev_vars[nome] = (pos, neg, alvo)
        prob.addConstraint(expr - alvo == pos - neg, name=f"dev_{nome}")
        return (pos + neg) * (1.0 / alvo)

    termos = [
        _termo("energia", E_avg, alvos["energia"]),
        _termo("carbo", CE_avg, alvos["carboidratos"]),
        _termo("proteina", PE_avg, alvos["proteina"]),
        _termo("lipideos", LE_avg, alvos["lipideos"]),
    ]
    micros_no_desvio = []
    for m, ref in micros_ref.items():
        if ref <= 0:
            continue
        # Guarda por ausência de dado: só penaliza se algum item tem o micro.
        if not any(to_float(item_cache[k].get(m, 0)) > 0 for k in qtd):
            continue
        termos.append(_termo(f"mic_{m}", MIC_avg[m], float(ref)))
        micros_no_desvio.append(m)

    f1 = custo_total * inv_D          # custo médio diário
    f2 = lpSum(termos)                # erro nutricional normalizado

    # ── Objetivo (registrado antes das restrições no PuLP) ─────────────────────
    prob += f1 if objective == "cost" else f2

    # ── Restrições por refeição (operacionais) ─────────────────────────────────
    for d_idx, dia in enumerate(dias_itens):
        # Pesos fator_vet do dia: cada refeição deve cumprir (fator/soma) do VET.
        # `is not None` (e não `or 1`): fator_vet 0 é legítimo e significa refeição
        # sem piso de energia; só a AUSÊNCIA do campo cai no default 1.
        soma_fator = sum(_fator_vet(r) for r in dia["refeicoes"]) or 1.0
        for refeicao in dia["refeicoes"]:
            ref_id = refeicao["tipo_refeicao_id"]
            vars_ref = [k for k in qtd if k[0] == d_idx and k[1] == ref_id]
            if not vars_ref:
                continue
            for k in vars_ref:
                ub = percapita_upper_bound(item_cache[k])
                lb = percapita_lower_bound(item_cache[k])
                prob += qtd[k] <= ub * x[k]
                # Semicontínuo: item servido (x=1) entra com ≥ piso do seu grupo.
                prob += qtd[k] >= lb * x[k]
                if usar_todos_itens:
                    # Servir TODOS os itens: fixa a binária em 1 (porção ≥ piso).
                    prob += x[k] == 1
            prob += lpSum(x[k] for k in vars_ref) >= R.ITENS_MINIMOS_POR_REFEICAO
            # [DESATIVADO] restrição de sódio por refeição (não avaliada neste estudo):
            # prob += lpSum((qtd[k] / 100.0) * to_float(item_cache[k]["sodio"]) for k in vars_ref) \
            #     <= R.SODIO_MAX_REFEICAO_MG
            # PISO de energia da refeição: energia servida ≥ (fator_vet/soma)·VET.
            # Não entra no desvio — é só uma restrição de mínimo por refeição.
            w = _fator_vet(refeicao) / soma_fator
            prob += lpSum((qtd[k] / 100.0) * energia_kcal_por_100g(item_cache[k])
                          for k in vars_ref) >= w * vet

    # ── ÚNICA restrição nutricional dura: PISO de cada macro POR DIA ───────────
    # Energia proveniente de cada macro >= mínimo recomendado pelo PNAE, em CADA
    # dia (garante a quantidade mínima de nutrientes por dia — inclusive na semana,
    # sem compensação entre dias). Energia total e micros NÃO são restrições — só
    # entram no erro nutricional.
    for d_idx in range(D):
        prob += CE[d_idx] >= frac["carboidratos"]["min"] * vet
        prob += PE[d_idx] >= frac["proteina"]["min"] * vet
        prob += LE[d_idx] >= frac["lipideos"]["min"] * vet

    # ── Variedade SEMANAL: mesmo item ≤ max_rep por tipo de refeição ───────────
    # Ignorada quando usar_todos_itens=True (obrigar todos os itens é incompatível
    # com limitar repetições — o próprio pedido já fixa a seleção).
    if D > 1 and not usar_todos_itens:
        grupos: dict = defaultdict(list)
        for k in x:
            _, ref_id, aid, fid = k
            grupos[(ref_id, aid, fid)].append(k)
        for keys in grupos.values():
            if len(keys) > 1:
                prob += lpSum(x[k] for k in keys) <= max_rep

    # ── ε-restrição sobre o erro nutricional ───────────────────────────────────
    if epsilon_dev is not None:
        prob += f2 <= epsilon_dev

    prob.solve(_solver())
    if prob.status != 1:
        return None

    res = _extrair(dias_itens, qtd, item_cache, vet, frac, alvos,
                   micros_ref, micros_no_desvio, D)
    # Erro nutricional realizado = soma dos termos relativos (o que f2 minimiza).
    res["desvio"] = sum(
        ((pos.value() or 0.0) + (neg.value() or 0.0)) / alvo
        for (pos, neg, alvo) in dev_vars.values()
    )
    return res


def _erro_normalizado(tot: dict, vet: float, frac: dict, alvos: dict,
                      micros_no_desvio: list) -> float:
    """Erro nutricional normalizado (adimensional) de um conjunto de totais (kcal
    para energia/macros; unidade do nutriente para micros)."""
    ce = tot["carboidratos"] * KC["carboidratos"]
    pe = tot["proteina"] * KC["proteina"]
    le = tot["lipideos"] * KC["lipideos"]
    err = (
        abs(tot["energia"] - alvos["energia"]) / alvos["energia"]
        + abs(ce - alvos["carboidratos"]) / alvos["carboidratos"]
        + abs(pe - alvos["proteina"]) / alvos["proteina"]
        + abs(le - alvos["lipideos"]) / alvos["lipideos"]
    )
    for m in micros_no_desvio:
        ref = alvos["micros"][m]
        err += abs(tot.get(m, 0.0) - ref) / ref
    return err


def _extrair(dias_itens, qtd, item_cache, vet, frac, alvos,
             micros_ref, micros_no_desvio, D) -> dict:
    """Monta os totais por dia e a adequação da solução."""
    eps = MC.TOLERANCIAS["viabilidade_kcal"]
    dias_results = []
    acc = defaultdict(float)   # acumulador das médias semanais

    for d_idx, dia in enumerate(dias_itens):
        tot = defaultdict(float)
        refeicoes_itens: dict = defaultdict(list)
        for k in (k for k in qtd if k[0] == d_idx):
            q = qtd[k].value() or 0.0
            if q <= 0.0:
                continue
            _, ref_id, aid, fid = k
            item = item_cache[k]
            tot["custo"] += (q / 100.0) * preco_item(item)
            tot["energia"] += (q / 100.0) * energia_kcal_por_100g(item)
            for n in ("carboidratos", "proteina", "lipideos", "fibra_alimentar",
                      *R.MICRONUTRIENTES_PNAE):
                tot[n] += (q / 100.0) * to_float(item.get(n, 0))
            refeicoes_itens[ref_id].append(
                {"alimento_id": aid, "ficha_preparo_id": fid, "porcionamento": round(q, 1)}
            )

        ce = tot["carboidratos"] * KC["carboidratos"]
        pe = tot["proteina"] * KC["proteina"]
        le = tot["lipideos"] * KC["lipideos"]
        # Viabilidade = ÚNICA restrição nutricional dura: piso dos macros por dia.
        viavel_dia = (
            ce >= frac["carboidratos"]["min"] * vet - eps
            and pe >= frac["proteina"]["min"] * vet - eps
            and le >= frac["lipideos"]["min"] * vet - eps
        )
        # Desvio por dia (informativo) — normalizado com os alvos fixos.
        l1 = _erro_normalizado(tot, vet, frac, alvos, micros_no_desvio)

        for n in ("energia", "carboidratos", "proteina", "lipideos", *R.MICRONUTRIENTES_PNAE):
            acc[n] += tot[n]

        dias_results.append({
            "dia_semana": dia.get("dia_semana", "unico"),
            "refeicoes": [
                {"tipo_refeicao_id": r["tipo_refeicao_id"],
                 "itens_refeicao": refeicoes_itens.get(r["tipo_refeicao_id"], [])}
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
            "desvio_l1_norm": round(l1, 6),
            "viavel_dia": viavel_dia,
        })

    # Erro nutricional da MÉDIA da semana (o que f2 minimiza).
    media = {n: acc[n] / D for n in acc}
    desvio_media = _erro_normalizado(media, vet, frac, alvos, micros_no_desvio)
    # Viável = TODOS os dias cumprem o piso de macro (mínimos por dia).
    viavel = all(d["viavel_dia"] for d in dias_results)
    return {"dias": dias_results, "vet_alvo": vet, "D": D,
            "viavel": viavel, "desvio_media": round(desvio_media, 6)}


def _sol_media(res: dict) -> ParetoSolution:
    dias = res["dias"]
    return ParetoSolution(
        custo=round(mean(d["custo"] for d in dias), 4),
        # desvio = erro nutricional normalizado da MÉDIA semanal (o que f2 minimiza).
        desvio_nutricional=round(res.get("desvio", res.get("desvio_media", 0.0)), 6),
        energia_kcal=round(mean(d["energia_kcal"] for d in dias), 1),
        proteina=round(mean(d["proteina"] for d in dias), 1),
        carboidratos=round(mean(d["carboidratos"] for d in dias), 1),
        lipideos=round(mean(d["lipideos"] for d in dias), 1),
        fibra_alimentar=round(mean(d["fibra_alimentar"] for d in dias), 1),
        calcio=round(mean(d["calcio"] for d in dias), 1),
        ferro=round(mean(d["ferro"] for d in dias), 2),
        vitamina_a=round(mean(d["vitamina_a"] for d in dias), 1),
        vitamina_c=round(mean(d["vitamina_c"] for d in dias), 1),
        viavel=res.get("viavel", False),
        dias=dias,
    )


def _gerar_fronteira(
    dias_itens: list[dict],
    faixa_etaria_id: int,
    periodo_id: int,
    nivel: str,
    n_epsilons: int,
    max_rep: int,
    considerar_micros: bool,
    usar_todos_itens: bool = False,
) -> ParetoFront:
    """Núcleo da ε-restrição (custo × erro nutricional normalizado)."""
    D = len(dias_itens)
    qtd_ref_d0 = len(dias_itens[0]["refeicoes"]) if D else 0
    vet = nutrition.calcular_vet_dia(faixa_etaria_id, periodo_id, qtd_ref_d0) if D else 0.0

    def _front(sols):
        n_ok = sum(1 for s in sols if s.viavel)
        return ParetoFront("LP-NORM", nivel, round(vet, 1), sols, n_ok)

    # Fase 1 — custo mínimo → define ε_max (maior desvio aceitável).
    sol_cost = _build_and_solve(dias_itens, faixa_etaria_id, periodo_id,
                                objective="cost", max_rep=max_rep,
                                considerar_micros=considerar_micros,
                                usar_todos_itens=usar_todos_itens)
    if sol_cost is None:
        return _front([])

    eps_max = sol_cost["desvio"]
    r_cost = MC.TOLERANCIAS["arredondamento_custo"]
    r_dev = MC.TOLERANCIAS["arredondamento_desvio"]

    solucoes = [_sol_media(sol_cost)]
    seen = {(round(solucoes[0].custo, r_cost), round(eps_max, r_dev))}

    # Fase 2 — desvio mínimo (sem limite de custo) → define ε_min.
    sol_dev = _build_and_solve(dias_itens, faixa_etaria_id, periodo_id,
                               objective="deviation", max_rep=max_rep,
                               considerar_micros=considerar_micros,
                               usar_todos_itens=usar_todos_itens)
    if sol_dev is None:
        return _front(solucoes)
    dev_min = sol_dev["desvio"]
    if dev_min >= eps_max - 1e-9:
        return _front(solucoes)  # sem trade-off detectável

    # Fase 3 — varredura de ε de ε_max até ε_min. As DUAS pontas são as âncoras
    # (custo-mín em ε_max, desvio-mín em ε_min), computadas à parte, então elas
    # contam dentro do orçamento: grade de EXATAMENTE n_epsilons nós (âncoras
    # incluídas) → n_epsilons - 2 pontos internos aqui. n_epsilons é o total.
    for eps_v in np.linspace(eps_max, dev_min, n_epsilons)[1:-1]:
        sol = _build_and_solve(dias_itens, faixa_etaria_id, periodo_id,
                               objective="cost", epsilon_dev=float(eps_v), max_rep=max_rep,
                               considerar_micros=considerar_micros,
                               usar_todos_itens=usar_todos_itens)
        if sol is None:
            continue
        s = _sol_media(sol)
        key = (round(s.custo, r_cost), round(s.desvio_nutricional, r_dev))
        if key in seen:
            continue
        seen.add(key)
        solucoes.append(s)

    # Ponta ε_min: a solução de MENOR CUSTO que ainda atinge o desvio mínimo
    # (ótimo lexicográfico min custo s.a. f2 ≤ dev_min), e não o ponto de desvio
    # mínimo puro (objective="deviation"), que é cost-blind e pode ser bem mais
    # caro à toa. Isso também endireita a corda entre os extremos usada pelo joelho.
    sol_dev_opt = _build_and_solve(
        dias_itens, faixa_etaria_id, periodo_id, objective="cost",
        epsilon_dev=dev_min * (1 + 1e-6) + 1e-9, max_rep=max_rep,
        considerar_micros=considerar_micros, usar_todos_itens=usar_todos_itens)
    s_dev = _sol_media(sol_dev_opt if sol_dev_opt is not None else sol_dev)
    if (round(s_dev.custo, r_cost), round(s_dev.desvio_nutricional, r_dev)) not in seen:
        solucoes.append(s_dev)

    # Filtrar não-dominadas (custo ↑, desvio estritamente ↓).
    pareto, min_dev = [], float("inf")
    for s in sorted(solucoes, key=lambda z: z.custo):
        if s.desvio_nutricional < min_dev:
            pareto.append(s)
            min_dev = s.desvio_nutricional

    return _front(pareto)


# =============================================================================
# Funções públicas — uma para o DIÁRIO e uma para o SEMANAL
# =============================================================================

def gerar_fronteira_dia(
    dias_itens: list[dict],
    faixa_etaria_id: int,
    periodo_id: int,
    n_epsilons: int = MC.LP_CONFIG["n_epsilons_dia"],
    max_rep: int = R.MAX_REP_POR_TIPO_REFEICAO,
    considerar_micros: bool = True,
    usar_todos_itens: bool = False,
) -> ParetoFront:
    """Fronteira DIÁRIA (D=1) via ε-restrição: custo × erro nutricional normalizado.

    Restrição nutricional dura: energia de cada macro ≥ mínimo PNAE.
    Erro nutricional (f2): desvios relativos de energia + macros (+ micros se
    solicitado), todos normalizados pela referência — adimensional.
    Com ``usar_todos_itens=True`` todos os itens do pool são obrigatoriamente
    servidos (o modelo só otimiza o porcionamento).
    """
    return _gerar_fronteira(dias_itens, faixa_etaria_id, periodo_id, "dia",
                            n_epsilons, max_rep, considerar_micros,
                            usar_todos_itens=usar_todos_itens)


def gerar_fronteira_semana(
    dias_itens: list[dict],
    faixa_etaria_id: int,
    periodo_id: int,
    n_epsilons: int = MC.LP_CONFIG["n_epsilons_semana"],
    max_rep: int = R.MAX_REP_POR_TIPO_REFEICAO,
    considerar_micros: bool = True,
    usar_todos_itens: bool = False,
) -> ParetoFront:
    """Fronteira SEMANAL (D=2..7) via ε-restrição: custo × erro nutricional normalizado.

    Restrição nutricional dura: em CADA dia, energia de cada macro ≥ mínimo PNAE
    (garante a quantidade mínima de nutrientes por dia, sem compensação entre dias).
    Erro nutricional (f2): desvios relativos avaliados sobre a MÉDIA da semana
    (energia + macros + micros se solicitado), normalizados — adimensional.
    Variedade semanal: mesmo item ≤ max_rep por tipo de refeição (ignorada quando
    ``usar_todos_itens=True``, pois obrigar todos os itens fixa a seleção).
    """
    return _gerar_fronteira(dias_itens, faixa_etaria_id, periodo_id, "semana",
                            n_epsilons, max_rep, considerar_micros,
                            usar_todos_itens=usar_todos_itens)
