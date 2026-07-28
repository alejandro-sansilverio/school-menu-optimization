# -*- coding: utf-8 -*-
"""
Formata o resultado do irace para aplicar no modelo.
=============================================================================

Depois de rodar o irace, pegue a MELHOR configuração reportada (linha
"Best configuration" / colunas prob_crossover, eta_crossover, eta_mutation) e
rode este utilitário para (a) registrar o resultado em
``irace/resultado_calibracao.json`` e (b) imprimir o bloco pronto para colar em
``menu_optimization/config/model_config.py``.

Não altera o model_config automaticamente de propósito — a aplicação é uma
decisão consciente sua (os modelos normalizados não são tocados por scripts).

Uso:
    python irace/runner/aplicar_resultado.py --nivel dia    --pc 0.92 --etac 8 --etam 12
    python irace/runner/aplicar_resultado.py --nivel semana --pc 0.88 --etac 6 --etam 10
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "resultado_calibracao.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nivel", choices=["dia", "semana"], required=True)
    ap.add_argument("--pc", type=float, required=True)
    ap.add_argument("--etac", type=int, required=True)
    ap.add_argument("--etam", type=int, required=True)
    args = ap.parse_args()

    dados = {}
    if RES.exists():
        dados = json.loads(RES.read_text(encoding="utf-8"))
    dados[args.nivel] = {"prob_crossover": args.pc, "eta_crossover": args.etac,
                         "eta_mutation": args.etam}
    RES.write_text(json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8")

    chave = "GA_CONFIG_DIA" if args.nivel == "dia" else "GA_CONFIG_SEMANA"
    print(f"\nRegistrado em {RES}")
    print(f"\nCole os operadores calibrados em {chave} (model_config.py):\n")
    print(f'    "prob_crossover": {args.pc},   # SBX — calibrado por irace')
    print(f'    "eta_crossover": {float(args.etac)},      # SBX — calibrado por irace')
    print(f'    "eta_mutation": {float(args.etam)},       # PM  — calibrado por irace')
    print('    "prob_mutation": None,      # 1/n_var (fixo)\n')


if __name__ == "__main__":
    main()
