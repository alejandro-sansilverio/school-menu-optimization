"""
Harness de experimentos — modelos NORMALIZADOS (LP-NORM e GA-NORM).
====================================================================

Executa a fase experimental pedida em experimentos.md sobre os modelos
normalizados (custo x erro nutricional normalizado):

1. Carrega os casos de teste (testes/*.json), busca os itens no banco e
   valida a qualidade do dado (preço, coerência energia x macros, nutrientes).
2. Roda LP-NORM e GA-NORM nos níveis diário e semanal para os casos limpos.
3. Coleta as fronteiras de Pareto, métricas (hypervolume, GD/IGD do GA frente
   à fronteira exata, nº de soluções, viabilidade, tempo) e detalha o cardápio
   da solução de melhor compromisso (joelho) com porcionamentos, refeições,
   macro e micronutrientes e custo.
4. Salva tudo em resultados/experimentos.json e enriquece com nomes de itens.

Uso:
    python -m menu_optimization.experimentos.harness            # todos os casos
    python -m menu_optimization.experimentos.harness --smoke    # 1 caso rápido
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sqlalchemy import text

from menu_optimization.config import pnae_rules as R
from menu_optimization.core import nutrition
from menu_optimization.core.common import (
    energia_kcal_por_100g,
    normalize_item,
    percapita_upper_bound,
    preco_item,
    to_float,
)
from menu_optimization.data.database import get_session
from menu_optimization.data.repository import ItensRepository
from menu_optimization.models import ga_model_normalizado as gan
from menu_optimization.models import lp_model_normalizado as lpn

RAIZ = Path(__file__).resolve().parents[2]
TESTES = RAIZ / "testes"
OUT = RAIZ / "resultados"
OUT.mkdir(exist_ok=True)

# Nivel semanal: pontos da fronteira exata e limite de tempo por resolucao MILP
# (a ancora de custo semanal e combinatorialmente dura; a densidade alta e
# impraticavel offline). No diario mantem-se a densidade padrao.
N_EPSILONS_SEMANA = 12
TIME_LIMIT_SEMANA_S = 90

FAIXA_NOME = {
    3: "Bercario II (6-12 m)", 4: "Creche (1-3 a)", 20: "Pre-escola (4-5 a)",
    6: "Fundamental I (6-10 a)", 7: "Fundamental II (11-15 a)",
    19: "Ensino Medio (16-18 a)", 5: "EJA (>19 a)",
}
REFEICAO_NOME = {1: "Refeicao 1", 2: "Refeicao 2", 3: "Refeicao 3", 4: "Refeicao 4"}


# --------------------------------------------------------------------------- #
# Nomes de itens (para detalhar os cardapios)
# --------------------------------------------------------------------------- #
def carregar_nomes(db) -> dict:
    nomes = {"alimento": {}, "ficha": {}}
    for aid, nome in db.execute(text("SELECT id, nome FROM educacao_neo.alimento")).all():
        nomes["alimento"][int(aid)] = nome
    for fid, nome in db.execute(text("SELECT id, nome FROM educacao_neo.ficha_preparo")).all():
        nomes["ficha"][int(fid)] = nome
    return nomes


def nome_item(nomes, aid, fid):
    if fid and int(fid) in nomes["ficha"]:
        return nomes["ficha"][int(fid)]
    if aid and int(aid) in nomes["alimento"]:
        return nomes["alimento"][int(aid)]
    return f"item({aid},{fid})"


# --------------------------------------------------------------------------- #
# Qualidade do dado
# --------------------------------------------------------------------------- #
def validar_itens(itens: list[dict]) -> dict:
    """Confere coerência dos itens de um pool. Retorna diagnóstico."""
    problemas = []
    n_sem_preco = 0
    n_incoerente = 0
    for raw in itens:
        it = normalize_item(raw)
        aid, fid = it.get("alimento_id"), it.get("ficha_preparo_id")
        preco = it.get("preco_100g_ou_ml")
        if preco is None or to_float(preco) <= 0:
            n_sem_preco += 1
        e = energia_kcal_por_100g(it)
        carb, prot, lip = (to_float(it.get(k)) for k in ("carboidratos", "proteina", "lipideos"))
        e_macro = 4 * carb + 4 * prot + 9 * lip
        # coerencia: energia declarada x energia dos macros (tolera 30% ou 25 kcal)
        if e > 0 and abs(e - e_macro) > max(0.30 * e, 25):
            n_incoerente += 1
            problemas.append({"alimento_id": aid, "ficha_preparo_id": fid,
                              "energia_kcal": round(e, 1), "energia_macros": round(e_macro, 1)})
        if any(to_float(it.get(k)) < 0 for k in ("carboidratos", "proteina", "lipideos", "sodio")):
            problemas.append({"alimento_id": aid, "ficha_preparo_id": fid, "negativo": True})
    return {
        "n_itens": len(itens),
        "n_sem_preco": n_sem_preco,
        "n_energia_incoerente": n_incoerente,
        "amostras_incoerentes": problemas[:8],
        "limpo": (n_incoerente == 0),
    }


# --------------------------------------------------------------------------- #
# Metricas multiobjetivo
# --------------------------------------------------------------------------- #
def _pts(front):
    return np.array([[s.custo, s.desvio_nutricional] for s in front.solucoes if s.viavel], float)


def _norm_ref(*fronts):
    """Ponto ideal e nadir a partir da união das fronteiras viáveis (para HV/IGD)."""
    todos = [p for f in fronts for p in _pts(f)]
    if not todos:
        return None
    P = np.array(todos)
    return P.min(0), P.max(0)


def hypervolume(front, ideal, nadir, ref_point=1.05):
    """Hypervolume 2D (minimizacao) dos pontos viaveis, normalizados por
    [ideal, nadir] da uniao das fronteiras. Ponto de referencia = (1.05, 1.05)."""
    P = _pts(front)
    if len(P) == 0 or ideal is None:
        return 0.0
    span = np.where(nadir - ideal > 1e-12, nadir - ideal, 1.0)
    Pn = (P - ideal) / span
    ref = np.array([ref_point, ref_point])
    # mantem apenas nao-dominados; ordena por custo crescente
    Pn = Pn[np.lexsort((Pn[:, 1], Pn[:, 0]))]
    frente, min_y = [], np.inf
    for x, y in Pn:
        if y < min_y - 1e-12:
            frente.append((x, y)); min_y = y
    # soma das faixas retangulares dominadas ate o ponto de referencia
    area, x_prev = 0.0, ref[0]
    for x, y in reversed(frente):
        if x >= ref[0] or y >= ref[1]:
            continue
        area += (x_prev - x) * (ref[1] - y)
        x_prev = x
    return float(area)


def gd_igd(aprox, ref):
    """Generational Distance e Inverted GD do conjunto 'aprox' frente ao 'ref'."""
    A, Rf = _pts(aprox), _pts(ref)
    if len(A) == 0 or len(Rf) == 0:
        return None, None
    span = np.where(Rf.max(0) - Rf.min(0) > 1e-12, Rf.max(0) - Rf.min(0), 1.0)
    An, Rn = A / span, Rf / span

    def _mean_min(X, Y):
        return float(np.mean([np.min(np.linalg.norm(Y - x, axis=1)) for x in X]))
    gd = _mean_min(An, Rn)      # cada ponto aprox -> ref mais proximo
    igd = _mean_min(Rn, An)     # cada ponto ref -> aprox mais proximo
    return gd, igd


# --------------------------------------------------------------------------- #
# Detalhamento de cardapio (solucao de compromisso)
# --------------------------------------------------------------------------- #
def joelho(front):
    """Solucao de melhor compromisso (menor distancia ao ideal, normalizada)."""
    sols = [s for s in front.solucoes if s.viavel] or list(front.solucoes)
    if not sols:
        return None
    P = np.array([[s.custo, s.desvio_nutricional] for s in sols], float)
    ideal, nadir = P.min(0), P.max(0)
    span = np.where(nadir - ideal > 1e-12, nadir - ideal, 1.0)
    d = np.linalg.norm((P - ideal) / span, axis=1)
    return sols[int(np.argmin(d))]


def detalhar(sol, nomes) -> dict:
    dias = []
    for d in sol.dias:
        refs = []
        for r in d["refeicoes"]:
            itens = [{"nome": nome_item(nomes, it["alimento_id"], it["ficha_preparo_id"]),
                      "porcionamento_g": it["porcionamento"]}
                     for it in r["itens_refeicao"]]
            refs.append({"refeicao": REFEICAO_NOME.get(r["tipo_refeicao_id"], str(r["tipo_refeicao_id"])),
                         "itens": itens})
        dias.append({
            "dia": d.get("dia_semana", "unico"), "refeicoes": refs,
            "energia_kcal": d["energia_kcal"], "carboidratos_g": d["carboidratos"],
            "proteina_g": d["proteina"], "lipideos_g": d["lipideos"],
            "calcio_mg": d.get("calcio", 0), "ferro_mg": d.get("ferro", 0),
            "vitamina_a_ug": d.get("vitamina_a", 0), "vitamina_c_mg": d.get("vitamina_c", 0),
            "custo_rs": d["custo"],
        })
    return {"custo": sol.custo, "desvio": sol.desvio_nutricional,
            "energia_kcal": sol.energia_kcal, "carboidratos_g": sol.carboidratos,
            "proteina_g": sol.proteina, "lipideos_g": sol.lipideos,
            "calcio_mg": sol.calcio, "ferro_mg": sol.ferro,
            "vitamina_a_ug": sol.vitamina_a, "vitamina_c_mg": sol.vitamina_c,
            "viavel": sol.viavel, "dias": dias}


# --------------------------------------------------------------------------- #
# Execucao de um caso
# --------------------------------------------------------------------------- #
def _dias_itens_dia(repo, org, faixa, refeicoes):
    a, f = set(), set()
    for r in refeicoes:
        a.update(r.get("alimento_ids") or []); f.update(r.get("ficha_preparo_ids") or [])
    itens = repo.get_by_org_faixa(org, faixa, alimento_ids=a, ficha_ids=f)
    return [{"dia_semana": "unico", "refeicoes": refeicoes, "itens_info": itens}], itens


def _dias_itens_semana(repo, org, faixa, dias):
    di, todos = [], []
    for dia in dias:
        a, f = set(), set()
        for r in dia["refeicoes"]:
            a.update(r.get("alimento_ids") or []); f.update(r.get("ficha_preparo_ids") or [])
        itens = repo.get_by_org_faixa(org, faixa, alimento_ids=a, ficha_ids=f)
        todos += itens
        di.append({"dia_semana": dia["dia_semana"], "refeicoes": dia["refeicoes"], "itens_info": itens})
    return di, todos


def _fronteira_dict(front):
    return {
        "modelo": front.modelo, "nivel": front.nivel, "vet_alvo": front.vet_alvo,
        "n_solucoes": len(front.solucoes), "n_viaveis": front.n_solucoes_viaveis,
        "pontos": [{"custo": s.custo, "desvio": s.desvio_nutricional, "viavel": s.viavel,
                    "energia_kcal": s.energia_kcal}
                   for s in front.solucoes],
    }


def rodar_caso(caso, nomes, repo, nivel):
    p = caso["payload"]
    org, faixa, periodo = p["organizacao_id"], p["faixa_etaria_id"], p["periodo_id"]
    if int(faixa) not in R.REFERENCIA_NUTRICIONAL_FAIXA:
        return {"id": caso["id"], "descricao": caso.get("descricao", ""),
                "erro": f"faixa_etaria_id {faixa} sem referencia PNAE — caso descartado"}

    if nivel == "dia":
        dias_itens, itens_flat = _dias_itens_dia(repo, org, faixa, p["refeicoes"])
        n_ref = len(p["refeicoes"])
    else:
        dias_itens, itens_flat = _dias_itens_semana(repo, org, faixa, p["dias"])
        n_ref = len(p["dias"][0]["refeicoes"])

    diag = validar_itens(itens_flat)
    vet = nutrition.calcular_vet_dia(faixa, periodo, n_ref)

    res = {"id": caso["id"], "descricao": caso.get("descricao", ""),
           "nivel": nivel, "faixa_etaria_id": faixa, "faixa_nome": FAIXA_NOME.get(faixa, str(faixa)),
           "periodo_id": periodo, "regime": nutrition.regime_periodo(periodo),
           "n_dias": len(dias_itens), "n_refeicoes_dia": n_ref,
           "vet_alvo": round(vet, 1), "qualidade": diag, "modelos": {}}

    if nivel == "dia":
        kw_lp, kw_ga = {}, {}
        fn_lp, fn_ga = lpn.gerar_fronteira_dia, gan.gerar_fronteira_dia
    else:
        max_rep = p.get("max_rep_por_tipo_refeicao", 3)
        # No semanal a fronteira exata densa e impraticavel (a ancora de custo e
        # combinatorialmente dura). Usa-se menos pontos e limite de tempo por
        # resolucao, aceitando incumbentes quase otimos nos pontos que o atingem.
        kw_lp = {"max_rep": max_rep, "n_epsilons": N_EPSILONS_SEMANA}
        kw_ga = {"max_rep": max_rep}
        fn_lp, fn_ga = lpn.gerar_fronteira_semana, gan.gerar_fronteira_semana

    t0 = time.perf_counter()
    front_lp = fn_lp(dias_itens, faixa, periodo, **kw_lp)
    t_lp = time.perf_counter() - t0

    t0 = time.perf_counter()
    front_ga = fn_ga(dias_itens, faixa, periodo, **kw_ga)
    t_ga = time.perf_counter() - t0

    ref = _norm_ref(front_lp, front_ga)
    ideal, nadir = ref if ref is not None else (None, None)
    hv_lp = hypervolume(front_lp, ideal, nadir)
    hv_ga = hypervolume(front_ga, ideal, nadir)
    gd, igd = gd_igd(front_ga, front_lp)

    res["modelos"]["LP"] = {"tempo_s": round(t_lp, 3), "hypervolume": round(hv_lp, 4),
                            "fronteira": _fronteira_dict(front_lp),
                            "compromisso": detalhar(joelho(front_lp), nomes) if front_lp.solucoes else None}
    res["modelos"]["GA"] = {"tempo_s": round(t_ga, 3), "hypervolume": round(hv_ga, 4),
                            "gd": round(gd, 4) if gd is not None else None,
                            "igd": round(igd, 4) if igd is not None else None,
                            "hv_ratio": round(hv_ga / hv_lp, 4) if hv_lp > 0 else None,
                            "fronteira": _fronteira_dict(front_ga),
                            "compromisso": detalhar(joelho(front_ga), nomes) if front_ga.solucoes else None}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="roda so 1 caso diario rapido")
    ap.add_argument("--nivel", choices=["dia", "semana", "ambos"], default="ambos")
    args = ap.parse_args()

    casos_dia = json.loads((TESTES / "test_cases.json").read_text(encoding="utf-8"))
    casos_sem = json.loads((TESTES / "test_cases_week.json").read_text(encoding="utf-8"))
    # semana: so os casos que esperam viabilidade (ignora os 422 propositais)
    casos_sem = [c for c in casos_sem if c.get("expects", {}).get("status") == 200
                 and c["id"] in ("semana_2",)]

    saida = {"gerado_em": time.strftime("%Y-%m-%d %H:%M"), "dia": [], "semana": []}
    with get_session() as db:
        nomes = carregar_nomes(db)
        repo = ItensRepository(db)

        if args.smoke:
            r = rodar_caso(casos_dia[0], nomes, repo, "dia")
            print(json.dumps({k: r[k] for k in ("id", "vet_alvo", "qualidade")}, ensure_ascii=False, indent=2))
            for m in ("LP", "GA"):
                fr = r["modelos"][m]["fronteira"]
                print(m, "n=", fr["n_solucoes"], "viaveis=", fr["n_viaveis"],
                      "hv=", r["modelos"][m]["hypervolume"], "t=", r["modelos"][m]["tempo_s"])
            return

        if args.nivel in ("dia", "ambos"):
            for c in casos_dia:
                print(f"[dia] {c['id']} ...", flush=True)
                saida["dia"].append(rodar_caso(c, nomes, repo, "dia"))
        if args.nivel in ("semana", "ambos"):
            from menu_optimization.config import model_config as MC
            MC.LP_CONFIG["time_limit_s"] = TIME_LIMIT_SEMANA_S
            for c in casos_sem:
                print(f"[semana] {c['id']} ...", flush=True)
                saida["semana"].append(rodar_caso(c, nomes, repo, "semana"))

    dest = OUT / "experimentos.json"
    dest.write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSalvo em {dest}")


if __name__ == "__main__":
    main()
