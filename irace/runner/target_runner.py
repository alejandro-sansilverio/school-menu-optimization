# -*- coding: utf-8 -*-
"""
Alvo do irace (targetRunner).
=============================================================================

Chamado pelo irace uma vez por (configuração, instância, semente):

    python target_runner.py --instance <inst.json> --seed <n> \\
           --pc <prob_cross> --etac <eta_cross> --etam <eta_mut>

Roda o NSGA-II com os operadores propostos pelo irace, sobre a instância REAL,
e imprime na saída padrão UM número: o custo a MINIMIZAR,

    custo = 1 − HV_ga / HV_exato,

onde HV_exato vem do cache da fronteira exata da instância. Menor custo = a
metaheurística aproximou melhor a fronteira ótima.

Não depende do banco: a instância é autocontida (traz o snapshot nutricional).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # p/ import nucleo
import nucleo  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--pop", required=True, type=int)      # tamanho da população
    ap.add_argument("--pc", required=True, type=float)     # prob. cruzamento SBX
    ap.add_argument("--pm", required=True, type=float)     # prob. mutação PM (fração)
    args, _ = ap.parse_known_args()

    inst = nucleo.carregar_instancia(args.instance)
    cache = nucleo.carregar_cache_fronteira(args.instance)
    cfg = nucleo.construir_cfg(inst["nivel"], args.seed, args.pop, args.pc, args.pm)

    front_ga = nucleo.rodar_ga(inst, cfg)
    custo = nucleo.custo_irace(front_ga, cache)

    # irace lê o último número impresso na stdout como o custo.
    print(f"{custo:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
