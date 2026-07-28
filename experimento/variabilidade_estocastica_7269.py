"""
Variabilidade estocástica do NSGA-II — cardápio 7269 (do artigo).
====================================================================

Mede a DISPERSÃO do NSGA-II calibrado pelo irace frente à fronteira EXATA
(MILP + ε-restrição), SEM recalibrar nada. A configuração dos hiperparâmetros
é exatamente a final do irace (`config/model_config.GA_CONFIG_DIA/SEMANA`);
a ÚNICA coisa que muda entre execuções é a `random_seed` (seeds 1..30).

Duas instâncias (org 5860, faixa 4 = Creche 1-3 a, período 1 integral;
`usar_todos_itens=True`, `fator_vet` automático por capacidade — a mesma
configuração do experimento do artigo `experimento_7269_v2.py`):

  1. Nível DIÁRIO  — dia 18/08/2026 (terça, ISO week 34).
  2. Nível SEMANAL — Semana 4 = 17 a 21/08/2026 (5 dias úteis, ISO week 34).

Metodologia (estilo protocolo da monografia):
  * O MILP roda UMA vez por instância → fronteira exata de referência (fixa;
    NÃO é recalculada a cada execução).
  * O NSGA-II roda 30 vezes, variando só a seed → distribuição de resultados.
  * Ponto de referência do HV (ideal/nadir) é fixado a partir da UNIÃO de todas
    as fronteiras (MILP + os 30 runs do GA), para que os HVs sejam comparáveis
    entre si e a razão HV_NSGAII/HV_exato faça sentido.

Por execução salva: seed, HV, razão HV_NSGAII/HV_exato, GD, IGD, tempo (s) e
nº de soluções não dominadas. Ao final, um CSV por nível com as 30 execuções +
um bloco de resumo (média, mediana, desvio-padrão, mínimo, máximo) e a marcação
da execução REPRESENTATIVA (HV mais próximo da MEDIANA — não a melhor).

Uso:
    DB_HOST=localhost python experimento/variabilidade_estocastica_7269.py
    DB_HOST=localhost python experimento/variabilidade_estocastica_7269.py --quick
"""
from __future__ import annotations

import copy
import csv
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

os.environ.setdefault("DB_HOST", "localhost")

# Raiz do projeto no path (permite `python experimento/variabilidade_estocastica_7269.py`).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Console Windows (cp1252) não imprime ε/acentos; força UTF-8 na saída.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from menu_optimization.config import model_config as MC
from menu_optimization.config import pnae_rules as R
from menu_optimization.data.repository import ItensRepository
from menu_optimization.data.settings import settings
from menu_optimization.models import ga_model_normalizado as gan
from menu_optimization.models import lp_model_normalizado as lpn
from menu_optimization.pipeline import (
    _dias_itens_dia,
    _dias_itens_semana,
    preencher_fator_vet_default,
)
from menu_optimization.experimentos.harness import _norm_ref, _pts, hypervolume, gd_igd

# Reaproveita a leitura do cardápio 7269 (banco) do experimento do artigo.
from experimento.experimento_7269_v2 import carregar_cardapio, refeicoes_payload

ORG, FAIXA, PERIODO = 5860, 4, 1
CARDAPIO = 7269

# Instância diária: 18/08/2026. Instância semanal: ISO week 34 (17-21/08, 5 dias).
DIA_ALVO = date(2026, 8, 18)
SEMANA_ALVO = (2026, 34)

AQUI = Path(__file__).resolve().parent
SAIDA = AQUI / "variabilidade_7269"

METRICAS = ["hv", "hv_ratio", "gd", "igd", "tempo_s", "n_nao_dominadas"]


# --------------------------------------------------------------------------- #
# Métrica auxiliar: nº de soluções NÃO DOMINADAS (viáveis, sem duplicatas)
# --------------------------------------------------------------------------- #
def n_nao_dominadas(front) -> int:
    """Conta os pontos VIÁVEIS não dominados da fronteira (custo, desvio),
    deduplicando pela mesma tolerância usada na varredura (evita contar pontos
    repetidos). Minimização nos dois objetivos."""
    P = _pts(front)
    if len(P) == 0:
        return 0
    P = np.unique(np.round(P, 6), axis=0)
    nd = 0
    for p in P:
        dominado = np.any((P <= p).all(axis=1) & (P < p).any(axis=1))
        if not dominado:
            nd += 1
    return nd


# --------------------------------------------------------------------------- #
# Fronteira leve reconstruída dos pontos cacheados (só custo × desvio, viáveis).
# Basta para _pts / hypervolume / gd_igd / _norm_ref / n_nao_dominadas.
# --------------------------------------------------------------------------- #
class _Sol:
    __slots__ = ("custo", "desvio_nutricional", "viavel")

    def __init__(self, custo, desvio):
        self.custo = custo
        self.desvio_nutricional = desvio
        self.viavel = True


class _FrontPts:
    def __init__(self, pts):
        P = np.asarray(pts, dtype=float).reshape(-1, 2)
        self.solucoes = [_Sol(float(c), float(d)) for c, d in P]
        self.n_solucoes_viaveis = len(P)


def _pts_viaveis(front) -> list:
    return [[s.custo, s.desvio_nutricional] for s in front.solucoes if s.viavel]


# --------------------------------------------------------------------------- #
# Checkpoint (retoma de onde parou; um kill custa no máximo a seed em andamento)
# --------------------------------------------------------------------------- #
def _cache_path(nivel: str) -> Path:
    return SAIDA / f"_cache_{nivel}.json"


def carregar_cache(nivel: str) -> dict:
    p = _cache_path(nivel)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def salvar_cache(nivel: str, cache: dict) -> None:
    _cache_path(nivel).write_text(json.dumps(cache), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Execução de uma instância (dia ou semana) — com checkpoint por seed
# --------------------------------------------------------------------------- #
def rodar_instancia(nivel: str, dias_itens: list[dict], seeds: list[int]) -> dict:
    """Roda o MILP 1x (exato) e o NSGA-II len(seeds)x (só muda a seed), gravando
    cada resultado no checkpoint assim que fica pronto. Se o cache já tiver a LP
    ou uma seed, PULA — permite retomar uma corrida interrompida sem repetir."""
    cfg_base = MC.GA_CONFIG_DIA if nivel == "dia" else MC.GA_CONFIG_SEMANA
    fn_lp = lpn.gerar_fronteira_dia if nivel == "dia" else lpn.gerar_fronteira_semana
    fn_ga_nivel = "dia" if nivel == "dia" else "semana"
    max_rep = R.MAX_REP_POR_TIPO_REFEICAO

    cache = carregar_cache(nivel)
    cache.setdefault("ga", {})

    print(f"\n{'=' * 70}\nINSTÂNCIA {nivel.upper()} | {len(seeds)} sementes "
          f"| pop={cfg_base['population_size']} gen={cfg_base['generations']} "
          f"cx={cfg_base['prob_crossover']} mut={cfg_base['prob_mutation']}", flush=True)

    # ---- MILP ε-restrição: 1 execução (fronteira EXATA, fixa) ---------------
    if "lp" in cache:
        print(f"  MILP ε-restrito: [cache] {cache['lp']['n_sol']} soluções", flush=True)
    else:
        t0 = time.perf_counter()
        front_lp = fn_lp(dias_itens, FAIXA, PERIODO,
                         considerar_micros=True, usar_todos_itens=True)
        t_lp = time.perf_counter() - t0
        cache["lp"] = {"pts": _pts_viaveis(front_lp),
                       "n_sol": len(front_lp.solucoes), "t_lp": t_lp}
        salvar_cache(nivel, cache)
        print(f"  MILP ε-restrito: {t_lp:.1f}s, {len(front_lp.solucoes)} soluções "
              f"({front_lp.n_solucoes_viaveis} viáveis) — fronteira EXATA de referência",
              flush=True)

    # ---- NSGA-II: len(seeds) execuções, só a seed muda ----------------------
    for s in seeds:
        chave = str(s)
        if chave in cache["ga"]:
            g = cache["ga"][chave]
            print(f"    seed {s:2d}: [cache] {g['tempo_s']:.1f}s, "
                  f"{len(g['pts'])} viáveis", flush=True)
            continue
        cfg = copy.deepcopy(cfg_base)
        cfg["random_seed"] = s
        t0 = time.perf_counter()
        f = gan._gerar_fronteira(dias_itens, FAIXA, PERIODO, fn_ga_nivel, cfg,
                                 max_rep, True, usar_todos_itens=True)
        dt = time.perf_counter() - t0
        cache["ga"][chave] = {"pts": _pts_viaveis(f), "tempo_s": dt}
        salvar_cache(nivel, cache)
        print(f"    seed {s:2d}: {dt:5.1f}s, {len(f.solucoes)} sol "
              f"({f.n_solucoes_viaveis} viáveis)", flush=True)

    return cache


def calcular_metricas(cache: dict, seeds: list[int], norm: str = "uniao") -> dict:
    """Calcula HV/GD/IGD a partir dos pontos cacheados.

    `norm` escolhe a base de normalização do HV (ideal/nadir):
      * "uniao" (padrão, comportamento original): min/max da UNIÃO MILP + 30 GA —
        a escala é co-definida pelas próprias execuções avaliadas;
      * "milp": min/max APENAS da fronteira exata (MILP). A escala fica imune a
        pontos da GA (inclusive dominados) e cada seed é medida contra uma
        referência fixa e externa. Pontos de GA além do nadir do MILP são
        recortados pelo ref_point (1,05) do `hypervolume`. GD/IGD não mudam
        (já usam só o MILP como referência)."""
    front_lp = _FrontPts(cache["lp"]["pts"])
    fronts_ga = [_FrontPts(cache["ga"][str(s)]["pts"]) for s in seeds]
    tempos = [cache["ga"][str(s)]["tempo_s"] for s in seeds]

    if norm == "milp":
        ref = _norm_ref(front_lp)                 # só a fronteira exata
    else:
        ref = _norm_ref(front_lp, *fronts_ga)     # união (comportamento original)
    ideal, nadir = ref if ref is not None else (None, None)
    hv_exato = hypervolume(front_lp, ideal, nadir)

    linhas = []
    for s, f, dt in zip(seeds, fronts_ga, tempos):
        hv = hypervolume(f, ideal, nadir)
        gd, igd = gd_igd(f, front_lp)
        linhas.append({
            "seed": s,
            "hv": hv,
            "hv_ratio": (hv / hv_exato) if hv_exato > 0 else float("nan"),
            "gd": gd if gd is not None else float("nan"),
            "igd": igd if igd is not None else float("nan"),
            "tempo_s": dt,
            "n_nao_dominadas": n_nao_dominadas(f),
        })

    # Execução representativa: HV mais próximo da MEDIANA (NÃO a melhor).
    hvs = np.array([l["hv"] for l in linhas], dtype=float)
    mediana_hv = float(np.median(hvs))
    idx_repr = int(np.argmin(np.abs(hvs - mediana_hv)))
    for i, l in enumerate(linhas):
        l["representativo"] = (i == idx_repr)

    return {
        "norm": norm,
        "ideal": [float(ideal[0]), float(ideal[1])] if ideal is not None else None,
        "nadir": [float(nadir[0]), float(nadir[1])] if nadir is not None else None,
        "hv_exato": hv_exato,
        "t_lp": cache["lp"]["t_lp"],
        "n_sol_exato": cache["lp"]["n_sol"],
        "n_nao_dom_exato": n_nao_dominadas(front_lp),
        "linhas": linhas,
        "mediana_hv": mediana_hv,
        "idx_representativo": idx_repr,
        "seed_representativa": linhas[idx_repr]["seed"],
    }


def resumo_estatistico(linhas: list[dict]) -> dict:
    """Média, mediana, desvio-padrão (amostral), mínimo e máximo por métrica."""
    out = {}
    for m in METRICAS:
        v = np.array([l[m] for l in linhas], dtype=float)
        out[m] = {
            "media": float(np.mean(v)),
            "mediana": float(np.median(v)),
            "desvio_padrao": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "minimo": float(np.min(v)),
            "maximo": float(np.max(v)),
        }
    return out


# --------------------------------------------------------------------------- #
# Escrita dos resultados
# --------------------------------------------------------------------------- #
def escrever_csv(nivel: str, met: dict, resumo: dict, sufixo: str = "") -> Path:
    """Um CSV por nível: bloco das 30 execuções + bloco de resumo."""
    caminho = SAIDA / f"variabilidade_{nivel}{sufixo}.csv"
    campos = ["seed", "hv", "hv_ratio", "gd", "igd", "tempo_s",
              "n_nao_dominadas", "representativo"]
    with caminho.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        # metadados da fronteira exata (referência fixa)
        w.writerow(["# instancia", nivel])
        w.writerow(["# normalizacao_hv", met.get("norm", "uniao")])
        if met.get("ideal") and met.get("nadir"):
            w.writerow(["# ideal (custo,desvio)", f"{met['ideal'][0]:.6f}",
                        f"{met['ideal'][1]:.6f}"])
            w.writerow(["# nadir (custo,desvio)", f"{met['nadir'][0]:.6f}",
                        f"{met['nadir'][1]:.6f}"])
        w.writerow(["# hv_exato", f"{met['hv_exato']:.6f}"])
        w.writerow(["# tempo_milp_s", f"{met['t_lp']:.2f}"])
        w.writerow(["# n_solucoes_exato", met["n_sol_exato"]])
        w.writerow(["# n_nao_dominadas_exato", met["n_nao_dom_exato"]])
        w.writerow(["# seed_representativa (HV~mediana)", met["seed_representativa"]])
        w.writerow([])
        # bloco das execuções
        w.writerow(campos)
        for l in met["linhas"]:
            w.writerow([
                l["seed"], f"{l['hv']:.6f}", f"{l['hv_ratio']:.6f}",
                f"{l['gd']:.6f}", f"{l['igd']:.6f}", f"{l['tempo_s']:.2f}",
                l["n_nao_dominadas"], "SIM" if l["representativo"] else "",
            ])
        # bloco de resumo
        w.writerow([])
        w.writerow(["# RESUMO (n=%d execucoes)" % len(met["linhas"])])
        w.writerow(["estatistica", "hv", "hv_ratio", "gd", "igd",
                    "tempo_s", "n_nao_dominadas"])
        for stat in ("media", "mediana", "desvio_padrao", "minimo", "maximo"):
            w.writerow([stat] + [f"{resumo[m][stat]:.6f}" for m in METRICAS])
    return caminho


def metricas_de_cache(nivel: str, seeds: list[int]):
    """(met, res) a partir do cache SE ele estiver completo (LP + todas as seeds);
    senão None. Permite montar o JSON com o que já terminou, sem re-rodar."""
    cache = carregar_cache(nivel)
    if "lp" not in cache:
        return None
    if not all(str(s) in cache.get("ga", {}) for s in seeds):
        return None
    met = calcular_metricas(cache, seeds)
    return met, resumo_estatistico(met["linhas"])


def escrever_json(seeds: list[int]) -> Path:
    """Consolida em JSON os níveis cujo cache está completo."""
    caminho = SAIDA / "variabilidade_resumo.json"

    def bloco(met, res):
        return {
            "hv_exato": met["hv_exato"],
            "tempo_milp_s": met["t_lp"],
            "n_solucoes_exato": met["n_sol_exato"],
            "n_nao_dominadas_exato": met["n_nao_dom_exato"],
            "mediana_hv": met["mediana_hv"],
            "seed_representativa": met["seed_representativa"],
            "execucao_representativa": met["linhas"][met["idx_representativo"]],
            "resumo": res,
            "execucoes": met["linhas"],
        }

    doc = {
        "cardapio": CARDAPIO, "org": ORG, "faixa": FAIXA, "periodo": PERIODO,
        "usar_todos_itens": True, "considerar_micros": True,
        "seeds": seeds,
        "config_ga_dia": MC.GA_CONFIG_DIA, "config_ga_semana": MC.GA_CONFIG_SEMANA,
        "n_epsilons_dia": MC.LP_CONFIG["n_epsilons_dia"],
        "n_epsilons_semana": MC.LP_CONFIG["n_epsilons_semana"],
        "instancia_dia": DIA_ALVO.isoformat(),
        "instancia_semana": {"iso_week": list(SEMANA_ALVO)},
    }
    for nivel in ("dia", "semana"):
        mr = metricas_de_cache(nivel, seeds)
        if mr is not None:
            doc[f"nivel_{nivel}"] = bloco(*mr)
    caminho.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return caminho


def imprimir_resumo(nivel: str, met: dict, resumo: dict) -> None:
    print(f"\n--- RESUMO {nivel.upper()} ({len(met['linhas'])} execuções) ---")
    print(f"  HV exato (MILP) = {met['hv_exato']:.4f}  "
          f"({met['n_nao_dom_exato']} pts não dominados, {met['t_lp']:.1f}s)")
    r = resumo
    print(f"  HV NSGA-II   : média {r['hv']['media']:.4f} ± {r['hv']['desvio_padrao']:.4f}"
          f" | mediana {r['hv']['mediana']:.4f} | [{r['hv']['minimo']:.4f}, {r['hv']['maximo']:.4f}]")
    print(f"  HV_GA/HV_exato: média {r['hv_ratio']['media']:.4f} ± {r['hv_ratio']['desvio_padrao']:.4f}"
          f" | mediana {r['hv_ratio']['mediana']:.4f} | [{r['hv_ratio']['minimo']:.4f}, {r['hv_ratio']['maximo']:.4f}]")
    print(f"  GD           : média {r['gd']['media']:.4f} ± {r['gd']['desvio_padrao']:.4f}")
    print(f"  IGD          : média {r['igd']['media']:.4f} ± {r['igd']['desvio_padrao']:.4f}")
    print(f"  tempo GA     : média {r['tempo_s']['media']:.1f}s | [{r['tempo_s']['minimo']:.1f}, {r['tempo_s']['maximo']:.1f}]")
    print(f"  nº não dom.  : média {r['n_nao_dominadas']['media']:.1f} | mediana {r['n_nao_dominadas']['mediana']:.1f}")
    rep = met["linhas"][met["idx_representativo"]]
    print(f"  >> REPRESENTATIVA (HV~mediana): seed {rep['seed']} "
          f"(HV {rep['hv']:.4f}, razão {rep['hv_ratio']:.4f}, {rep['n_nao_dominadas']} pts)")


# --------------------------------------------------------------------------- #
def main() -> None:
    quick = "--quick" in sys.argv
    seeds = list(range(1, 4)) if quick else list(range(1, 31))
    alvo = "ambos"
    for a in sys.argv[1:]:
        if a in ("dia", "semana", "ambos"):
            alvo = a
    SAIDA.mkdir(parents=True, exist_ok=True)

    eng = create_engine(settings.DATABASE_URL)
    db = sessionmaker(bind=eng)()
    repo = ItensRepository(db)

    cardapio = carregar_cardapio(db)
    por_data = {d["data"]: d for d in cardapio}

    # ---- instância DIÁRIA: 18/08/2026 --------------------------------------
    dia = por_data.get(DIA_ALVO.isoformat())
    if dia is None:
        raise SystemExit(f"dia {DIA_ALVO} não encontrado no cardápio {CARDAPIO}")
    refs = refeicoes_payload(dia)
    dias_itens_dia = _dias_itens_dia(repo, ORG, FAIXA, refs)
    preencher_fator_vet_default(dias_itens_dia)

    # ---- instância SEMANAL: ISO week 34 (17-21/08, 5 dias) -----------------
    grupo = [d for d in cardapio
             if date.fromisoformat(d["data"]).isocalendar()[:2] == SEMANA_ALVO]
    grupo.sort(key=lambda d: d["data"])
    if len(grupo) != 5:
        print(f"AVISO: semana {SEMANA_ALVO} tem {len(grupo)} dias (esperado 5): "
              f"{[d['data'] for d in grupo]}", flush=True)
    dias_payload = [{"dia_semana": d["dia_semana"], "refeicoes": refeicoes_payload(d)}
                    for d in grupo]
    dias_itens_sem = _dias_itens_semana(repo, ORG, FAIXA, dias_payload)
    preencher_fator_vet_default(dias_itens_sem)

    print(f"cardápio {CARDAPIO} | DIÁRIO={DIA_ALVO} ({dia['dia_semana']}) | "
          f"SEMANAL={SEMANA_ALVO} = {[d['data'] for d in grupo]}", flush=True)

    # ---- roda as instâncias pedidas (retoma do checkpoint) -----------------
    plano = []
    if alvo in ("dia", "ambos"):
        plano.append(("dia", dias_itens_dia))
    if alvo in ("semana", "ambos"):
        plano.append(("semana", dias_itens_sem))

    saidas = []
    for nivel, dias_itens in plano:
        cache = rodar_instancia(nivel, dias_itens, seeds)
        met = calcular_metricas(cache, seeds)
        res = resumo_estatistico(met["linhas"])
        saidas.append(escrever_csv(nivel, met, res))
        imprimir_resumo(nivel, met, res)

    p_json = escrever_json(seeds)
    print("\nArquivos:")
    for p in saidas:
        print(f"  {p}")
    print(f"  {p_json}")


if __name__ == "__main__":
    main()
