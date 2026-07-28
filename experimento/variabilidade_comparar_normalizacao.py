"""
Comparação: normalização do HV pela UNIÃO (MILP+30GA) vs. só pelo MILP.
====================================================================

Pós-processamento PURO — lê os pontos já cacheados em `variabilidade_7269/`
(`_cache_{dia,semana}.json`) e recomputa as métricas sob duas bases de
normalização do hypervolume, SEM re-executar o NSGA-II:

  * "uniao"  — ideal/nadir da união MILP + as 30 execuções (comportamento
               original; a escala é co-definida pelas próprias execuções e pode
               ser esticada por um ponto de GA dominado);
  * "milp"   — ideal/nadir APENAS da fronteira exata (MILP). Escala fixa e
               externa; pontos de GA além do nadir do MILP são recortados pelo
               ref_point (1,05). É a variante metodologicamente rigorosa.

GD e IGD NÃO mudam entre as duas (já usam só o MILP como referência), então a
comparação é sobre HV, HV relativo e a execução representativa (HV~mediana).

Saída em `variabilidade_7269/`:
  * `variabilidade_{nivel}_milpnorm.csv` — as 30 execuções sob a normalização MILP;
  * `comparacao_normalizacao.csv` + `comparacao_normalizacao.json` — resumo lado a lado.

Uso:
    python experimento/variabilidade_comparar_normalizacao.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

from experimento.variabilidade_estocastica_7269 import (
    SAIDA, carregar_cache, calcular_metricas, resumo_estatistico, escrever_csv,
)

NIVEIS = ("dia", "semana")


def seeds_do_cache(cache: dict) -> list[int]:
    return sorted(int(k) for k in cache.get("ga", {}))


def linha_comp(nivel: str, met_u: dict, res_u: dict, met_m: dict, res_m: dict) -> dict:
    """Resumo lado a lado de uma instância."""
    def bloco(met, res, tag):
        rep = met["linhas"][met["idx_representativo"]]
        return {
            f"ideal_custo_{tag}": met["ideal"][0], f"ideal_desvio_{tag}": met["ideal"][1],
            f"nadir_custo_{tag}": met["nadir"][0], f"nadir_desvio_{tag}": met["nadir"][1],
            f"hv_exato_{tag}": met["hv_exato"],
            f"hv_ratio_media_{tag}": res["hv_ratio"]["media"],
            f"hv_ratio_mediana_{tag}": res["hv_ratio"]["mediana"],
            f"hv_ratio_desvpad_{tag}": res["hv_ratio"]["desvio_padrao"],
            f"hv_ratio_min_{tag}": res["hv_ratio"]["minimo"],
            f"hv_ratio_max_{tag}": res["hv_ratio"]["maximo"],
            f"seed_repr_{tag}": rep["seed"],
            f"hv_ratio_repr_{tag}": rep["hv_ratio"],
        }
    return {"nivel": nivel, **bloco(met_u, res_u, "uniao"), **bloco(met_m, res_m, "milp")}


def imprimir(nivel: str, met_u, res_u, met_m, res_m) -> None:
    print(f"\n{'=' * 72}\nINSTÂNCIA {nivel.upper()}")
    print(f"  span de CUSTO: união {met_u['nadir'][0] - met_u['ideal'][0]:.4f}  "
          f"vs  MILP {met_m['nadir'][0] - met_m['ideal'][0]:.4f}")
    print(f"  span de DESVIO: união {met_u['nadir'][1] - met_u['ideal'][1]:.4f}  "
          f"vs  MILP {met_m['nadir'][1] - met_m['ideal'][1]:.4f}")
    igual = (met_u["ideal"] == met_m["ideal"] and met_u["nadir"] == met_m["nadir"])
    print(f"  normalizações idênticas? {'SIM (união não estica além do MILP)' if igual else 'NÃO'}")
    print(f"  HV_exato:      união {met_u['hv_exato']:.4f}   MILP {met_m['hv_exato']:.4f}")
    for tag, met, res in (("UNIÃO", met_u, res_u), ("MILP ", met_m, res_m)):
        r = res["hv_ratio"]; rep = met["linhas"][met["idx_representativo"]]
        print(f"  [{tag}] HV_ratio: média {r['media']:.4f} ± {r['desvio_padrao']:.4f} "
              f"| mediana {r['mediana']:.4f} | [{r['minimo']:.4f}, {r['maximo']:.4f}] "
              f"| repr seed {rep['seed']} (ratio {rep['hv_ratio']:.4f})")


def main() -> None:
    comp_rows = []
    comp_json = {"descricao": "HV normalizado pela UNIÃO (MILP+30GA) vs. só MILP; "
                             "GD/IGD idênticos (referência = MILP em ambos)",
                 "niveis": {}}
    for nivel in NIVEIS:
        cache = carregar_cache(nivel)
        if "lp" not in cache or not cache.get("ga"):
            print(f"[{nivel}] cache ausente/incompleto — pulando", flush=True)
            continue
        seeds = seeds_do_cache(cache)

        met_u = calcular_metricas(cache, seeds, norm="uniao")
        res_u = resumo_estatistico(met_u["linhas"])
        met_m = calcular_metricas(cache, seeds, norm="milp")
        res_m = resumo_estatistico(met_m["linhas"])

        # CSV das 30 execuções sob a normalização MILP (a da união já está em
        # variabilidade_{nivel}.csv).
        escrever_csv(nivel, met_m, res_m, sufixo="_milpnorm")

        imprimir(nivel, met_u, res_u, met_m, res_m)
        comp_rows.append(linha_comp(nivel, met_u, res_u, met_m, res_m))
        comp_json["niveis"][nivel] = {
            "n_seeds": len(seeds),
            "uniao": {"ideal": met_u["ideal"], "nadir": met_u["nadir"],
                      "hv_exato": met_u["hv_exato"], "resumo_hv_ratio": res_u["hv_ratio"],
                      "seed_representativa": met_u["seed_representativa"]},
            "milp": {"ideal": met_m["ideal"], "nadir": met_m["nadir"],
                     "hv_exato": met_m["hv_exato"], "resumo_hv_ratio": res_m["hv_ratio"],
                     "seed_representativa": met_m["seed_representativa"]},
        }

    if comp_rows:
        campos = list(comp_rows[0].keys())
        cam_csv = SAIDA / "comparacao_normalizacao.csv"
        with cam_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=campos)
            w.writeheader()
            for r in comp_rows:
                w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v)
                            for k, v in r.items()})
        cam_json = SAIDA / "comparacao_normalizacao.json"
        cam_json.write_text(json.dumps(comp_json, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print(f"\nArquivos:\n  {cam_csv}\n  {cam_json}")
        for nivel in comp_json["niveis"]:
            print(f"  {SAIDA / ('variabilidade_' + nivel + '_milpnorm.csv')}")


if __name__ == "__main__":
    main()
