"""
Experimento do cardápio 7269 — avaliação DIÁRIA e SEMANAL de ambos os modelos.

Compara o cardápio COMO PLANEJADO pela nutricionista (porcionamentos gravados em
`item_cardapio_{alimento,ficha}_periodo`) contra a solução de MENOR DESVIO
devolvida pelos modelos normalizados (LP ε-restrição e NSGA-II).

Configuração fixada:
  * modelos normalizados, `usar_todos_itens=True` (mantém o cardápio da
    nutricionista e corrige só o porcionamento);
  * `fator_vet` automático (distribuição por capacidade energética da refeição);
  * `considerar_micros=True`;
  * parâmetros do NSGA-II vindos do irace (`config/model_config.py`);
  * nº de ε do LP = população do GA no nível correspondente (560 dia / 520 semana).

Saída: `experimento/resultados_7269_v2/` com um JSON por execução, o baseline e
um `metricas.json` consolidado (inclui hypervolume por nível/modelo).

Uso:
    DB_HOST=localhost python experimento/experimento_7269_v2.py
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

os.environ.setdefault("DB_HOST", "localhost")

import numpy as np
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from menu_optimization.core import nutrition
from menu_optimization.config import pnae_rules as R
from menu_optimization.config import model_config as MC
from menu_optimization.data.settings import settings
from menu_optimization.experimentos.harness import _norm_ref, hypervolume, gd_igd
from menu_optimization.pipeline import (
    fronteira_dia_normalizada,
    fronteira_semana_normalizada,
)

ORG, FAIXA, PERIODO = 5860, 4, 1
CARDAPIO = 7269
CPF_ID = 27313          # cardapio_periodo_faixa: cardápio 7269, faixa 4, período 1
VIEW = "educacao_neo.view_informacoes_nutricionais"

AQUI = Path(__file__).resolve().parent
SAIDA = AQUI / "resultados_7269_v2"

# Recorte do experimento: apenas as duas últimas semanas do cardápio — a semana 4
# (5 dias úteis, 17 a 21/08) e a semana 5 (2 dias, 24 e 25/08). O nível diário roda
# sobre esses 7 dias; o semanal, sobre os dois grupos. Vazio = cardápio inteiro.
SEMANAS_ALVO = {(2026, 34), (2026, 35)}
DIAS_PT = {2: "segunda", 3: "terca", 4: "quarta", 5: "quinta", 6: "sexta",
           7: "sabado", 1: "domingo"}

KC = R.KCAL_POR_G


# --------------------------------------------------------------------------- #
# 1. Cardápio planejado (composição + porcionamento) direto do banco
# --------------------------------------------------------------------------- #
def carregar_cardapio(db) -> list[dict]:
    """Um dict por dia: data, dia_semana, e refeições com itens e porcionamento."""
    sql = text("""
        SELECT ic.id AS item_cardapio_id, ic.data_utilizacao::date AS d,
               ic.dia_semana_id, icf.tipo_refeicao_id,
               NULL::bigint AS alimento_id, hf.ficha_preparo_id,
               icfp.porcionamento
          FROM educacao_neo.item_cardapio ic
          JOIN educacao_neo.item_cardapio_ficha icf ON icf.item_cardapio_id = ic.id
          JOIN educacao_neo.historico_ficha_preparo hf ON hf.id = icf.historico_ficha_preparo_id
          JOIN educacao_neo.item_cardapio_ficha_periodo icfp
               ON icfp.item_cardapio_ficha_id = icf.id AND icfp.cardapio_periodo_faixa_id = :cpf
         WHERE ic.cardapio_id = :card AND icf.desativado_em IS NULL
        UNION ALL
        SELECT ic.id, ic.data_utilizacao::date, ic.dia_semana_id, ica.tipo_refeicao_id,
               ha.alimento_id, NULL::bigint, icap.porcionamento
          FROM educacao_neo.item_cardapio ic
          JOIN educacao_neo.item_cardapio_alimento ica ON ica.item_cardapio_id = ic.id
          JOIN educacao_neo.historico_alimento ha ON ha.id = ica.historico_alimento_id
          JOIN educacao_neo.item_cardapio_alimento_periodo icap
               ON icap.item_cardapio_alimento_id = ica.id AND icap.cardapio_periodo_faixa_id = :cpf
         WHERE ic.cardapio_id = :card AND ica.desativado_em IS NULL
    """)
    rows = db.execute(sql, {"cpf": CPF_ID, "card": CARDAPIO}).mappings().all()

    dias: dict = defaultdict(lambda: {"refeicoes": defaultdict(list)})
    for r in rows:
        d = dias[r["d"]]
        d["data"] = r["d"]
        d["dia_semana"] = DIAS_PT.get(r["dia_semana_id"], "segunda")
        d["refeicoes"][r["tipo_refeicao_id"]].append({
            "alimento_id": r["alimento_id"],
            "ficha_preparo_id": r["ficha_preparo_id"],
            "porcionamento": float(r["porcionamento"] or 0.0),
        })

    saida = []
    for dt in sorted(dias):
        d = dias[dt]
        refs = []
        for tr in sorted(d["refeicoes"]):
            refs.append({"tipo_refeicao_id": tr, "itens": d["refeicoes"][tr]})
        saida.append({"data": dt.isoformat(), "dia_semana": d["dia_semana"], "refeicoes": refs})
    return saida


def carregar_nutrientes(db, alimentos, fichas) -> dict:
    """(tipo, id) -> dict nutricional por 100 g/mL, direto da view."""
    sql = text(f"""
        SELECT * FROM {VIEW}
         WHERE organizacao_id = :org
           AND (faixa_etaria_id IS NULL OR faixa_etaria_id = :faixa)
           AND (alimento_id = ANY(:alis) OR ficha_preparo_id = ANY(:fics))
    """)
    rows = db.execute(sql, {"org": ORG, "faixa": FAIXA,
                            "alis": list(alimentos) or [0],
                            "fics": list(fichas) or [0]}).mappings().all()
    tab = {}
    for r in rows:
        chave = ("a", r["alimento_id"]) if r["alimento_id"] else ("f", r["ficha_preparo_id"])
        tab[chave] = {k: (float(r[k]) if r[k] is not None else None) for k in (
            "preco_100g_ou_ml", "energia", "proteina", "carboidratos", "lipideos",
            "fibra_alimentar", "sodio", "calcio", "ferro", "vitamina_a", "vitamina_c")}
    return tab


# --------------------------------------------------------------------------- #
# 2. Avaliação do cardápio PLANEJADO (antes da otimização)
# --------------------------------------------------------------------------- #
NUTRIS = ("energia", "proteina", "carboidratos", "lipideos", "fibra_alimentar",
          "sodio", "calcio", "ferro", "vitamina_a", "vitamina_c")


def avaliar_dia(dia: dict, tab: dict, vet: float, frac: dict, micros_ref: dict) -> dict:
    """Totais nutricionais, custo e desvio normalizado do dia COMO PLANEJADO."""
    tot = {k: 0.0 for k in NUTRIS}
    custo = 0.0
    por_refeicao = []
    for ref in dia["refeicoes"]:
        rtot = {k: 0.0 for k in NUTRIS}
        rcusto = 0.0
        itens = []
        for it in ref["itens"]:
            chave = ("a", it["alimento_id"]) if it["alimento_id"] else ("f", it["ficha_preparo_id"])
            info = tab.get(chave)
            if info is None:
                continue
            q = it["porcionamento"] / 100.0          # porção em unidades de 100 g
            preco = info["preco_100g_ou_ml"]
            # mesma regra do core.common.preco_item: fallback só quando NULL
            p = preco if preco is not None else R.PRECO_FALLBACK
            rcusto += q * p
            for k in NUTRIS:
                v = info.get(k) or 0.0
                rtot[k] += q * v
            itens.append({**chave_dict(chave), "porcionamento": it["porcionamento"]})
        # energia da view vem em kJ -> kcal (mesma conversão de core.common)
        rtot["energia"] = rtot["energia"] / R.KJ_PARA_KCAL
        for k in NUTRIS:
            tot[k] += rtot[k]
        custo += rcusto
        por_refeicao.append({"tipo_refeicao_id": ref["tipo_refeicao_id"],
                             "itens": itens, "custo": round(rcusto, 4),
                             **{k: round(rtot[k], 2) for k in NUTRIS}})

    desvio = erro_normalizado(tot, vet, frac, micros_ref)
    return {
        "data": dia["data"], "dia_semana": dia["dia_semana"],
        "custo": round(custo, 4), "desvio_nutricional": round(desvio, 6),
        **{k: round(tot[k], 2) for k in NUTRIS},
        "viavel_macros": viavel_macros(tot, vet, frac),
        "refeicoes": por_refeicao,
    }


def chave_dict(chave):
    return ({"alimento_id": chave[1], "ficha_preparo_id": None} if chave[0] == "a"
            else {"alimento_id": None, "ficha_preparo_id": chave[1]})


def erro_normalizado(tot: dict, vet: float, frac: dict, micros_ref: dict) -> float:
    """Réplica exata de lp_model_normalizado._erro_normalizado."""
    ce = tot["carboidratos"] * KC["carboidratos"]
    pe = tot["proteina"] * KC["proteina"]
    le = tot["lipideos"] * KC["lipideos"]
    err = (abs(tot["energia"] - vet) / vet
           + abs(ce - frac["carboidratos"]["alvo"] * vet) / (frac["carboidratos"]["alvo"] * vet)
           + abs(pe - frac["proteina"]["alvo"] * vet) / (frac["proteina"]["alvo"] * vet)
           + abs(le - frac["lipideos"]["alvo"] * vet) / (frac["lipideos"]["alvo"] * vet))
    for m, ref in (micros_ref or {}).items():
        if ref:
            err += abs(tot.get(m, 0.0) - ref) / ref
    return err


def viavel_macros(tot: dict, vet: float, frac: dict) -> bool:
    """Piso PNAE de cada macro (restrição dura dos modelos)."""
    return (tot["carboidratos"] * KC["carboidratos"] >= frac["carboidratos"]["min"] * vet - 1e-6
            and tot["proteina"] * KC["proteina"] >= frac["proteina"]["min"] * vet - 1e-6
            and tot["lipideos"] * KC["lipideos"] >= frac["lipideos"]["min"] * vet - 1e-6)


# --------------------------------------------------------------------------- #
# 3. Execução dos modelos
# --------------------------------------------------------------------------- #
def refeicoes_payload(dia: dict) -> list[dict]:
    """Pools (ids) de cada refeição, no formato que o pipeline espera."""
    out = []
    for ref in dia["refeicoes"]:
        alis = [i["alimento_id"] for i in ref["itens"] if i["alimento_id"]]
        fics = [i["ficha_preparo_id"] for i in ref["itens"] if i["ficha_preparo_id"]]
        if not alis and not fics:
            continue
        out.append({"tipo_refeicao_id": ref["tipo_refeicao_id"],
                    "alimento_ids": sorted(set(alis)),
                    "ficha_preparo_ids": sorted(set(fics)),
                    "fator_vet": None})
    return out


def menor_desvio(front):
    """Ponto de menor desvio entre as soluções VIÁVEIS (regra de api/selecao.py)."""
    viaveis = [s for s in front.solucoes if s.viavel]
    if not viaveis:
        return None
    return min(viaveis, key=lambda s: s.desvio_nutricional)


def serializa_front(front):
    return {"modelo": front.modelo, "nivel": front.nivel, "vet_alvo": front.vet_alvo,
            "n_solucoes": len(front.solucoes),
            "n_viaveis": front.n_solucoes_viaveis,
            "pontos": [[s.custo, s.desvio_nutricional, s.viavel] for s in front.solucoes]}


def main() -> None:
    SAIDA.mkdir(parents=True, exist_ok=True)
    eng = create_engine(settings.DATABASE_URL)
    db = sessionmaker(bind=eng)()

    cardapio = carregar_cardapio(db)
    if SEMANAS_ALVO:
        cardapio = [d for d in cardapio
                    if date.fromisoformat(d["data"]).isocalendar()[:2] in SEMANAS_ALVO]
        print(f"recorte: semanas {sorted(SEMANAS_ALVO)} -> {len(cardapio)} dias "
              f"({cardapio[0]['data']} a {cardapio[-1]['data']})", flush=True)
    alimentos = {i["alimento_id"] for d in cardapio for r in d["refeicoes"]
                 for i in r["itens"] if i["alimento_id"]}
    fichas = {i["ficha_preparo_id"] for d in cardapio for r in d["refeicoes"]
              for i in r["itens"] if i["ficha_preparo_id"]}
    tab = carregar_nutrientes(db, alimentos, fichas)

    n_ref = len(cardapio[0]["refeicoes"])
    vet = nutrition.calcular_vet_dia(FAIXA, PERIODO, n_ref)
    frac = nutrition.bandas_macro_fracao(FAIXA)
    micros_ref = nutrition.metas_micro_dia(FAIXA, PERIODO)
    print(f"cardápio {CARDAPIO}: {len(cardapio)} dias | VET={vet:.1f} kcal | "
          f"micros={micros_ref}", flush=True)

    # ---- baseline -----------------------------------------------------------
    baseline = [avaliar_dia(d, tab, vet, frac, micros_ref) for d in cardapio]
    (SAIDA / "baseline.json").write_text(
        json.dumps({"vet_alvo": vet, "micros_ref": micros_ref, "dias": baseline},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    n_viav = sum(1 for b in baseline if b["viavel_macros"])
    print(f"baseline: desvio médio={np.mean([b['desvio_nutricional'] for b in baseline]):.4f} "
          f"custo médio={np.mean([b['custo'] for b in baseline]):.4f} "
          f"dias viáveis={n_viav}/{len(baseline)}", flush=True)

    resultados = {"nivel_dia": [], "nivel_semana": [], "baseline_resumo": {
        "desvio_medio": float(np.mean([b["desvio_nutricional"] for b in baseline])),
        "custo_medio": float(np.mean([b["custo"] for b in baseline])),
        "dias_viaveis": n_viav, "n_dias": len(baseline)}}

    # ---- nível DIÁRIO -------------------------------------------------------
    for i, dia in enumerate(cardapio, 1):
        refs = refeicoes_payload(dia)
        fronts = {}
        reg = {"data": dia["data"], "dia_semana": dia["dia_semana"], "modelos": {}}
        for modelo in ("LP", "GA"):
            t0 = time.perf_counter()
            f = fronteira_dia_normalizada(
                db, organizacao_id=ORG, faixa_etaria_id=FAIXA, periodo_id=PERIODO,
                refeicoes=refs, modelo=modelo, considerar_micros=True,
                usar_todos_itens=True)
            dt = time.perf_counter() - t0
            fronts[modelo] = f
            s = menor_desvio(f)
            reg["modelos"][modelo] = {
                "tempo_s": round(dt, 2), "n_solucoes": len(f.solucoes),
                "n_viaveis": f.n_solucoes_viaveis, "vet_alvo": f.vet_alvo,
                "solucao": (s.to_dict() if s else None),
                "front": serializa_front(f),
            }
            print(f"  dia {i:2d}/{len(cardapio)} {dia['data']} {modelo}: "
                  f"{len(f.solucoes)} sol ({f.n_solucoes_viaveis} viáveis) "
                  f"desvio={s.desvio_nutricional if s else float('nan'):.5f} "
                  f"custo={s.custo if s else float('nan'):.4f} {dt:.1f}s", flush=True)
        ideal, nadir = (_norm_ref(fronts["LP"], fronts["GA"]) or (None, None))
        for modelo in ("LP", "GA"):
            reg["modelos"][modelo]["hypervolume"] = round(
                hypervolume(fronts[modelo], ideal, nadir), 6)
        gd, igd = gd_igd(fronts["GA"], fronts["LP"])
        reg["gd"], reg["igd"] = gd, igd
        resultados["nivel_dia"].append(reg)
        (SAIDA / "nivel_dia.json").write_text(
            json.dumps(resultados["nivel_dia"], ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- nível SEMANAL ------------------------------------------------------
    semanas: dict = defaultdict(list)
    for d in cardapio:
        ano, sem, _ = date.fromisoformat(d["data"]).isocalendar()
        semanas[(ano, sem)].append(d)

    for i, chave in enumerate(sorted(semanas), 1):
        grupo = semanas[chave]
        dias_payload = [{"dia_semana": d["dia_semana"], "refeicoes": refeicoes_payload(d)}
                        for d in grupo]
        fronts = {}
        reg = {"semana": i, "datas": [d["data"] for d in grupo], "n_dias": len(grupo),
               "modelos": {}}
        for modelo in ("LP", "GA"):
            t0 = time.perf_counter()
            f = fronteira_semana_normalizada(
                db, organizacao_id=ORG, faixa_etaria_id=FAIXA, periodo_id=PERIODO,
                dias=dias_payload, modelo=modelo, considerar_micros=True,
                usar_todos_itens=True)
            dt = time.perf_counter() - t0
            fronts[modelo] = f
            s = menor_desvio(f)
            reg["modelos"][modelo] = {
                "tempo_s": round(dt, 2), "n_solucoes": len(f.solucoes),
                "n_viaveis": f.n_solucoes_viaveis, "vet_alvo": f.vet_alvo,
                "solucao": (s.to_dict() if s else None),
                "front": serializa_front(f),
            }
            print(f"  semana {i} ({len(grupo)}d) {modelo}: {len(f.solucoes)} sol "
                  f"({f.n_solucoes_viaveis} viáveis) "
                  f"desvio={s.desvio_nutricional if s else float('nan'):.5f} "
                  f"custo={s.custo if s else float('nan'):.4f} {dt:.1f}s", flush=True)
        ideal, nadir = (_norm_ref(fronts["LP"], fronts["GA"]) or (None, None))
        for modelo in ("LP", "GA"):
            reg["modelos"][modelo]["hypervolume"] = round(
                hypervolume(fronts[modelo], ideal, nadir), 6)
        gd, igd = gd_igd(fronts["GA"], fronts["LP"])
        reg["gd"], reg["igd"] = gd, igd
        resultados["nivel_semana"].append(reg)
        (SAIDA / "nivel_semana.json").write_text(
            json.dumps(resultados["nivel_semana"], ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- consolidação -------------------------------------------------------
    def resumo(nivel_key):
        regs = resultados[nivel_key]
        out = {}
        for modelo in ("LP", "GA"):
            hvs = [r["modelos"][modelo]["hypervolume"] for r in regs]
            desv = [r["modelos"][modelo]["solucao"]["desvio_nutricional"]
                    for r in regs if r["modelos"][modelo]["solucao"]]
            cus = [r["modelos"][modelo]["solucao"]["custo"]
                   for r in regs if r["modelos"][modelo]["solucao"]]
            tempos = [r["modelos"][modelo]["tempo_s"] for r in regs]
            out[modelo] = {
                "hv_medio": float(np.mean(hvs)) if hvs else 0.0,
                "desvio_medio": float(np.mean(desv)) if desv else None,
                "custo_medio": float(np.mean(cus)) if cus else None,
                "tempo_medio_s": float(np.mean(tempos)) if tempos else None,
                "n_com_solucao": len(desv), "n_execucoes": len(regs),
            }
        if out["LP"]["hv_medio"] > 0:
            out["razao_hv_ga_lp"] = out["GA"]["hv_medio"] / out["LP"]["hv_medio"]
        return out

    resultados["resumo"] = {"dia": resumo("nivel_dia"), "semana": resumo("nivel_semana")}
    resultados["config"] = {
        "n_epsilons_dia": MC.LP_CONFIG["n_epsilons_dia"],
        "n_epsilons_semana": MC.LP_CONFIG["n_epsilons_semana"],
        "ga_dia": MC.GA_CONFIG_DIA, "ga_semana": MC.GA_CONFIG_SEMANA,
    }
    (SAIDA / "metricas.json").write_text(
        json.dumps({k: v for k, v in resultados.items() if k != "nivel_dia" and k != "nivel_semana"},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n== RESUMO ==")
    print(json.dumps(resultados["resumo"], indent=2, ensure_ascii=False))
    print(f"\nArquivos em {SAIDA}")


if __name__ == "__main__":
    main()
