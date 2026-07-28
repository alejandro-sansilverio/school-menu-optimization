# -*- coding: utf-8 -*-
"""
Núcleo de calibração do NSGA-II com irace.
=============================================================================

Funções compartilhadas entre a materialização das instâncias
(`build_instances.py`) e o alvo chamado pelo irace (`target_runner.py`).

Metodologia (ver irace/README.md):

* O irace calibra APENAS os operadores do NSGA-II — probabilidade de cruzamento
  SBX (`pc`), índice de distribuição do SBX (`eta_c`) e do PM (`eta_m`). A taxa
  de mutação fica fixa em ``1/n_var`` (padrão de real-coded GA, Deb) e o
  ORÇAMENTO de busca (população × gerações) é uma decisão de projeto separada,
  escolhida pela curva de convergência do hypervolume (Eiben & Smit, 2011).
* O custo que o irace MINIMIZA por (configuração, instância, semente) é
  ``1 − HV_ga / HV_exato``, onde ``HV_exato`` é o hypervolume da fronteira
  exata (MILP ε-restrito) da instância, calculado uma única vez e cacheado.
  Minimizar esse custo é maximizar quanto a metaheurística aproxima o exato.

Este módulo NÃO depende do banco nem do pacote de experimentos: recebe
instâncias já materializadas (JSON autocontido) e a fronteira exata cacheada.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

# Torna `menu_optimization` importável quando este arquivo é chamado como script
# solto (o irace invoca `python target_runner.py`, sem instalar o pacote).
_RAIZ_REPO = Path(__file__).resolve().parents[2]
if str(_RAIZ_REPO) not in sys.path:
    sys.path.insert(0, str(_RAIZ_REPO))

from menu_optimization.models import ga_model_normalizado as gan  # noqa: E402

RAIZ_IRACE = Path(__file__).resolve().parents[1]
DIR_INSTANCIAS = RAIZ_IRACE / "instancias"
DIR_FRONTEIRAS = DIR_INSTANCIAS / "fronteiras"


# --------------------------------------------------------------------------- #
# Orçamento de avaliações FIXO por nível (calibração de orçamento fixo)
# --------------------------------------------------------------------------- #
# B = população × gerações é FIXO por nível; o irace calibra a divisão (população)
# e os operadores, com gerações = B / população. Diário 100k; semanal 900k (~ o
# do artigo, 600×1500). Assim a comparação entre configs é justa (mesmo esforço)
# e a saída é a melhor tripla (pop, geração=B/pop, cruzamento, mutação).
# Pode ser reduzido via env (IRACE_BUDGET_DIA / IRACE_BUDGET_SEMANA) para testes.
ORCAMENTO_AVALIACOES = {"dia": 100_000, "semana": 900_000}

# Índices de distribuição SBX/PM — FIXOS nos valores do projeto (não calibrados).
ETA_CROSSOVER = 10.0
ETA_MUTATION = 10.0


def _int_env(nome: str, padrao: int) -> int:
    v = os.environ.get(nome)
    return int(v) if v not in (None, "") else padrao


def construir_cfg(nivel: str, seed, pop, pc, pm) -> dict:
    """Config do NSGA-II para uma execução do irace: população e operadores
    (cruzamento p_c, mutação p_m em fração) vêm do irace; gerações = orçamento
    fixo / população; eta_c/eta_m fixos."""
    B = _int_env(f"IRACE_BUDGET_{nivel.upper()}", ORCAMENTO_AVALIACOES[nivel])
    pop = int(pop)
    return {
        "population_size": pop,
        "generations":     max(1, round(B / pop)),
        "random_seed":     int(seed),
        "prob_crossover":  float(pc),
        "eta_crossover":   ETA_CROSSOVER,
        "prob_mutation":   float(pm),          # fração (ex.: 0.05); não mais 1/n_var
        "eta_mutation":    ETA_MUTATION,
    }


# --------------------------------------------------------------------------- #
# Instância e fronteira exata cacheada
# --------------------------------------------------------------------------- #
def _resolver(caminho) -> Path:
    """Aceita caminho absoluto ou relativo ao CWD ou à raiz do irace/."""
    p = Path(caminho)
    if p.exists():
        return p
    alt = RAIZ_IRACE / caminho
    if alt.exists():
        return alt
    return p  # deixa estourar com o caminho original


def carregar_instancia(caminho) -> dict:
    return json.loads(_resolver(caminho).read_text(encoding="utf-8"))


def caminho_cache_fronteira(caminho_instancia) -> Path:
    """Cache da fronteira exata da instância: instancias/fronteiras/<id>.json."""
    inst = json.loads(_resolver(caminho_instancia).read_text(encoding="utf-8"))
    return DIR_FRONTEIRAS / f"{inst['id']}.json"


def carregar_cache_fronteira(caminho_instancia) -> dict:
    return json.loads(caminho_cache_fronteira(caminho_instancia).read_text(encoding="utf-8"))


def rodar_ga(inst: dict, cfg: dict):
    """Roda o NSGA-II normalizado na instância (porcionamento: todos os itens)."""
    return gan._gerar_fronteira(
        inst["dias_itens"], inst["faixa_etaria_id"], inst["periodo_id"],
        inst["nivel"], cfg, inst.get("max_rep_por_tipo_refeicao", 3),
        True, inst.get("usar_todos_itens", True),
    )


# --------------------------------------------------------------------------- #
# Hypervolume 2D (minimização) — espelha menu_optimization.experimentos.harness,
# reimplementado aqui para o runner do irace ser autocontido (só depende dos
# modelos, não do pacote de experimentos).
# --------------------------------------------------------------------------- #
def pontos_viaveis(front) -> np.ndarray:
    return np.array([[s.custo, s.desvio_nutricional] for s in front.solucoes if s.viavel], float)


def hypervolume(front, ideal, nadir, ref_point: float = 1.05) -> float:
    P = pontos_viaveis(front)
    if len(P) == 0 or ideal is None:
        return 0.0
    ideal = np.asarray(ideal, float); nadir = np.asarray(nadir, float)
    span = np.where(nadir - ideal > 1e-12, nadir - ideal, 1.0)
    Pn = (P - ideal) / span
    ref = np.array([ref_point, ref_point])
    Pn = Pn[np.lexsort((Pn[:, 1], Pn[:, 0]))]
    frente, min_y = [], np.inf
    for x, y in Pn:
        if y < min_y - 1e-12:
            frente.append((x, y)); min_y = y
    area, x_prev = 0.0, ref[0]
    for x, y in reversed(frente):
        if x >= ref[0] or y >= ref[1]:
            continue
        area += (x_prev - x) * (ref[1] - y)
        x_prev = x
    return float(area)


def custo_irace(front_ga, cache: dict) -> float:
    """Custo minimizado pelo irace: 1 − HV_ga / HV_exato, em [0, 1].
    Usa o ponto ideal/nadir FIXO da fronteira exata (cacheado), para que os
    custos sejam comparáveis entre configurações da mesma instância."""
    hv_exato = float(cache.get("hv_exato", 0.0))
    if hv_exato <= 0.0:
        return 1.0
    hv_ga = hypervolume(front_ga, cache["ideal"], cache["nadir"])
    ratio = min(hv_ga / hv_exato, 1.0)
    return float(1.0 - ratio)
