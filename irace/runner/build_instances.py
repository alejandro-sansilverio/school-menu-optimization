# -*- coding: utf-8 -*-
"""
Materialização das instâncias de TREINO do irace, a partir de cardápios REAIS
com datas passadas (imutáveis) da plataforma.
=============================================================================

Para cada instância candidata (um dia, no nível diário; cinco dias úteis reais
do mesmo cardápio, no semanal):

1. Carrega a estrutura real do cardápio (refeições, itens e o porcionamento
   cadastrado pela nutricionista — o *baseline*) da base ``educacao_neo``.
2. Deriva o peso de cada refeição (``fator_vet``) da ENERGIA REAL do baseline,
   de modo que o piso de energia por refeição acompanhe a distribuição que a
   própria nutricionista usou (refeições leves como colação/lanche ganham piso
   pequeno; almoço, piso maior). Sem isso, o piso com pesos iguais é inviável
   para cardápios reais com lanches pequenos.
3. Resolve o modelo EXATO (MILP ε-restrito) como (a) filtro de viabilidade e
   (b) fronteira de referência. Só instâncias com fronteira exata viável e não
   degenerada são mantidas — são exatamente as que os dois modelos conseguem
   resolver, e sobre as quais faz sentido medir HV_ga / HV_exato.
4. Escreve a instância AUTOCONTIDA (``instancias/<nivel>/<id>.json``, com o
   snapshot nutricional dos itens) e o cache da fronteira exata
   (``instancias/fronteiras/<id>.json``: pontos, ideal/nadir e HV_exato).

As instâncias variam entre FAIXAS ETÁRIAS (berçário II, creche, pré-escola,
fundamental I e II, médio) para dar robustez à calibração.

O passo é RESUMÍVEL: instâncias já materializadas são puladas. Ao final,
(re)escreve ``instancias/train-dia.txt`` e ``instancias/train-semana.txt``.

Requer conexão com o banco. Localmente:  DB_HOST=localhost python -m ...
Uso (a partir da raiz do repo):
    DB_HOST=localhost python irace/runner/build_instances.py \\
        --nivel ambos --alvo-dia 12 --alvo-semana 12
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

# raiz do repo no path (para rodar como script solto)
_RAIZ = Path(__file__).resolve().parents[2]
if str(_RAIZ) not in sys.path:
    sys.path.insert(0, str(_RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # p/ import nucleo

import nucleo  # noqa: E402
from sqlalchemy import text  # noqa: E402
from menu_optimization.config import model_config as MC  # noqa: E402
from menu_optimization.config import pnae_rules as R  # noqa: E402
from menu_optimization.core.common import normalize_item, to_float  # noqa: E402
from menu_optimization.data.database import get_session  # noqa: E402
from menu_optimization.experimentos.cardapio_6352 import dados as D  # noqa: E402
from menu_optimization.models import lp_model_normalizado as lpn  # noqa: E402
from menu_optimization.pipeline import preencher_fator_vet_default  # noqa: E402

KJ = R.KJ_PARA_KCAL
FAIXAS = [3, 4, 20, 6, 7, 19]          # berçário II, creche, pré-esc, fund I, fund II, médio
PERIODO = 1                            # Integral (70%) — exercita micros na creche/berçário
DIR_DIA = nucleo.DIR_INSTANCIAS / "dia"
DIR_SEM = nucleo.DIR_INSTANCIAS / "semana"
DIR_FRT = nucleo.DIR_FRONTEIRAS

# Densidade da fronteira exata cacheada (referência do HV) = n_epsilons = população
# do nível (convenção de comparabilidade): diário 300, semanal 600.
DENS_DIA = 300
DENS_SEM = 600
TL_SEM_S = 25                          # limite por resolução MILP no semanal

# Preço-outlier: item de comida acima disto (R$/100 g ou mL) é dado errado — a
# instância é descartada (ex.: leite em pó 1356 no cardápio 7269). Preço ausente
# ou <= 0 NÃO é outlier (vira PRECO_FALLBACK via aplicar_fallback_preco).
PRECO_MAX_SANO = 50.0


# --------------------------------------------------------------------------- #
# Consulta de cardápios candidatos (creche/faixas, integral, datas passadas)
# --------------------------------------------------------------------------- #
SQL_CANDIDATOS = """
SELECT c.id AS cardapio_id, c.organizacao_id, cpf.faixa_etaria_id,
       COUNT(DISTINCT ic.data_utilizacao::date) AS n_dias
FROM educacao_neo.cardapio c
JOIN educacao_neo.item_cardapio ic ON ic.cardapio_id=c.id AND ic.desativado_em IS NULL
JOIN educacao_neo.item_cardapio_ficha icf ON icf.item_cardapio_id=ic.id AND icf.desativado_em IS NULL
JOIN educacao_neo.item_cardapio_ficha_periodo p ON p.item_cardapio_ficha_id=icf.id AND p.desativado_em IS NULL
JOIN educacao_neo.cardapio_periodo_faixa cpf ON cpf.id=p.cardapio_periodo_faixa_id AND cpf.desativado_em IS NULL
WHERE cpf.periodo_id=:periodo AND cpf.faixa_etaria_id = ANY(:faixas)
  AND ic.data_utilizacao::date < CURRENT_DATE
GROUP BY c.id, c.organizacao_id, cpf.faixa_etaria_id
HAVING COUNT(DISTINCT ic.data_utilizacao::date) >= 5
ORDER BY cpf.faixa_etaria_id, n_dias DESC, c.id
"""


def _jsonable(v):
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    return v


def _snap_itens(raw: list[dict]) -> list[dict]:
    """Snapshot JSON-safe das linhas da view (congela o dado nutricional)."""
    return [{k: _jsonable(x) for k, x in it.items()} for it in raw]


def _fator_vet_por_energia(dia0: dict, byid: dict, refeicao_nome: dict) -> dict:
    """Peso de cada refeição = energia do baseline cadastrado (kcal). Refeições
    sem baseline caem num piso mínimo para não zerar a restrição."""
    pesos = {}
    for r in dia0["refeicoes"]:
        e = 0.0
        for i in r["itens"]:
            it = byid.get((i["alimento_id"], i["ficha_preparo_id"]))
            if it:
                e += (i["porcionamento"] / 100.0) * (to_float(it.get("energia")) / KJ)
        pesos[r["tipo_refeicao_id"]] = e
    total = sum(pesos.values()) or 1.0
    # normaliza para fração do total, com piso de 2% para refeições muito leves
    return {tref: max(e / total, 0.02) for tref, e in pesos.items()}


def _byid(raw: list[dict]) -> dict:
    m = {}
    for it in raw:
        n = normalize_item(it)
        m[(n["alimento_id"], n["ficha_preparo_id"])] = n
    return m


def _dias_itens(card: dict, raw: list[dict], dias_sel: list[dict]) -> list[dict]:
    """Monta dias_itens com DISTRIBUIÇÃO AUTOMÁTICA do fator_vet (por capacidade),
    igual ao serviço em produção — não usa o baseline da nutricionista."""
    di = D.montar_dias_itens(card, raw, dias_sel)
    for d in di:
        for r in d["refeicoes"]:
            r["fator_vet"] = None
    preencher_fator_vet_default(di)
    return di


def _precos_sanos(byid: dict, usados) -> bool:
    """False se algum item usado tem preço-outlier (dado errado). Preço ausente
    ou <= 0 não conta (vira PRECO_FALLBACK)."""
    for k in usados:
        it = byid.get(k)
        if it is not None and to_float(it.get("preco_100g_ou_ml")) > PRECO_MAX_SANO:
            return False
    return True


def _resolver_exato(dias_itens, faixa, periodo, nivel, dens, tl_s):
    """Roda o MILP e devolve (front, cache) ou (front, None) se inviável/degenerado."""
    MC.LP_CONFIG["time_limit_s"] = tl_s if nivel == "semana" else None
    if nivel == "dia":
        front = lpn.gerar_fronteira_dia(dias_itens, faixa, periodo, n_epsilons=dens, usar_todos_itens=True)
    else:
        front = lpn.gerar_fronteira_semana(dias_itens, faixa, periodo, n_epsilons=dens,
                                           max_rep=3, usar_todos_itens=True)
    pts = nucleo.pontos_viaveis(front)
    if len(pts) < 3:
        return front, None
    ideal = pts.min(0).tolist()
    nadir = pts.max(0).tolist()
    if nadir[0] - ideal[0] < 1e-9 and nadir[1] - ideal[1] < 1e-9:
        return front, None                    # fronteira degenerada (1 ponto útil)
    hv = nucleo.hypervolume(front, ideal, nadir)
    if hv <= 0:
        return front, None
    cache = {"pontos_exatos": [[round(float(a), 4), round(float(b), 6)] for a, b in pts.tolist()],
             "ideal": [round(ideal[0], 4), round(ideal[1], 6)],
             "nadir": [round(nadir[0], 4), round(nadir[1], 6)],
             "hv_exato": round(hv, 6)}
    return front, cache


def _grava(inst: dict, cache: dict, dir_inst: Path):
    (dir_inst / f"{inst['id']}.json").write_text(
        json.dumps(inst, ensure_ascii=False, indent=1), encoding="utf-8")
    c = dict(cache); c.update({"id": inst["id"], "nivel": inst["nivel"]})
    (DIR_FRT / f"{inst['id']}.json").write_text(
        json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Construção das instâncias
# --------------------------------------------------------------------------- #
def _iso_semana(data_iso: str):
    y, w, _ = dt.date.fromisoformat(data_iso).isocalendar()
    return (y, w)


def construir(nivel: str, alvo: int, max_por_cardapio: int, verbose=True):
    dir_inst = DIR_DIA if nivel == "dia" else DIR_SEM
    dens = DENS_DIA if nivel == "dia" else DENS_SEM
    tl = None if nivel == "dia" else TL_SEM_S
    existentes = {p.stem for p in dir_inst.glob("*.json")}
    por_faixa = Counter()
    # conta faixa das instâncias já existentes (para balancear ao retomar)
    for p in dir_inst.glob("*.json"):
        try:
            por_faixa[json.loads(p.read_text(encoding="utf-8")).get("faixa_etaria_id")] += 1
        except Exception:
            pass
    feitas = len(existentes)

    with get_session() as db:
        cands = db.execute(text(SQL_CANDIDATOS),
                           {"periodo": PERIODO, "faixas": FAIXAS}).mappings().all()
    # ordena para dar diversidade de faixa: intercala faixas por rodada
    por_f = defaultdict(list)
    for c in cands:
        por_f[c["faixa_etaria_id"]].append(c)
    fila = []
    i = 0
    while any(por_f.values()):
        for f in FAIXAS:
            if por_f[f]:
                fila.append(por_f[f].pop(0))
        i += 1
        if i > 200:
            break

    usados_cardapio = Counter()
    for cand in fila:
        if feitas >= alvo:
            break
        cid, org, faixa = cand["cardapio_id"], cand["organizacao_id"], cand["faixa_etaria_id"]
        try:
            with get_session() as db:
                card = D.carregar_cardapio(db, cid, faixa)
        except Exception as e:
            if verbose:
                print(f"  [skip] cardapio {cid} faixa {faixa}: {e}", flush=True)
            continue
        periodo = card["periodo_id"]

        # itens (pool) de todo o cardápio, uma vez
        usados_all = set()
        for d in card["dias"]:
            for r in d["refeicoes"]:
                for it in r["itens"]:
                    usados_all.add((it["alimento_id"], it["ficha_preparo_id"]))
        aids = [a for a, f in usados_all if a]
        fids = [f for a, f in usados_all if f]
        with get_session() as db:
            raw_all = D.aplicar_fallback_preco(D.carregar_itens(db, org, faixa, aids, fids))
        byid = _byid(raw_all)

        if nivel == "dia":
            feito_neste = 0
            for dia0 in card["dias"]:
                if feitas >= alvo or feito_neste >= max_por_cardapio:
                    break
                iid = f"dia_f{faixa}_org{org}_c{cid}_{dia0['data']}"
                if iid in existentes:
                    continue
                usados = D.itens_usados([dia0])
                diag = D.validar([byid[k] for k in usados if k in byid], usados)
                if not diag["aprovado"] or not _precos_sanos(byid, usados):
                    continue
                di = _dias_itens(card, raw_all, [dia0])
                # filtro barato de viabilidade antes da densa
                _, cache_barato = _resolver_exato(di, faixa, periodo, "dia", 8, tl)
                if cache_barato is None:
                    continue
                _, cache = _resolver_exato(di, faixa, periodo, "dia", dens, tl)
                if cache is None:
                    continue
                inst = {
                    "id": iid, "nivel": "dia",
                    "organizacao_id": org, "faixa_etaria_id": faixa, "periodo_id": periodo,
                    "usar_todos_itens": True, "max_rep_por_tipo_refeicao": 3,
                    "origem": {"cardapio_id": cid, "data": dia0["data"],
                               "dia_semana": dia0["dia_semana"]},
                    "dias_itens": [{"dia_semana": di[0]["dia_semana"],
                                    "refeicoes": di[0]["refeicoes"],
                                    "itens_info": _snap_itens(raw_all)}],
                }
                _grava(inst, cache, dir_inst)
                existentes.add(iid); feitas += 1; feito_neste += 1; por_faixa[faixa] += 1
                if verbose:
                    print(f"  [ok] {iid}  (HV_exato={cache['hv_exato']:.4f}, "
                          f"{len(cache['pontos_exatos'])} pts)  total={feitas}/{alvo}", flush=True)

        else:  # semana: 5 dias úteis reais viáveis do mesmo cardápio
            if usados_cardapio[cid] >= 1:
                continue
            # avalia viabilidade dia-a-dia e agrupa por semana ISO
            viaveis = []   # (data, dia0)
            for dia0 in card["dias"]:
                d = dt.date.fromisoformat(dia0["data"])
                if d.isoweekday() > 5:        # só dias úteis (seg-sex)
                    continue
                usados = D.itens_usados([dia0])
                diag = D.validar([byid[k] for k in usados if k in byid], usados)
                if not diag["aprovado"] or not _precos_sanos(byid, usados):
                    continue
                di1 = _dias_itens(card, raw_all, [dia0])
                _, cb = _resolver_exato(di1, faixa, periodo, "dia", 8, None)
                if cb is not None:
                    viaveis.append((dia0["data"], dia0))
                if len(viaveis) >= 8:
                    break
            if len(viaveis) < 5:
                continue
            # prefere 5 dias da mesma semana ISO; senão, os 5 primeiros viáveis
            grp = defaultdict(list)
            for data, dia0 in viaveis:
                grp[_iso_semana(data)].append((data, dia0))
            escolha = next((v for v in grp.values() if len(v) >= 5), None)
            escolha = (escolha[:5] if escolha else viaveis[:5])
            dias_sel = [d0 for _, d0 in escolha]
            di = _dias_itens(card, raw_all, dias_sel)   # distribuição automática
            iid = f"sem_f{faixa}_org{org}_c{cid}"
            if iid in existentes:
                continue
            _, cache = _resolver_exato(di, faixa, periodo, "semana", dens, tl)
            if cache is None:
                if verbose:
                    print(f"  [--] {iid}: semana montada inviável no exato", flush=True)
                continue
            inst = {
                "id": iid, "nivel": "semana",
                "organizacao_id": org, "faixa_etaria_id": faixa, "periodo_id": periodo,
                "usar_todos_itens": True, "max_rep_por_tipo_refeicao": 3,
                "origem": {"cardapio_id": cid, "datas": [d0["data"] for _, d0 in escolha]},
                "dias_itens": [{"dia_semana": d_out["dia_semana"],
                                "refeicoes": d_out["refeicoes"],
                                "itens_info": _snap_itens(raw_all)} for d_out in di],
            }
            _grava(inst, cache, dir_inst)
            existentes.add(iid); feitas += 1; usados_cardapio[cid] += 1; por_faixa[faixa] += 1
            if verbose:
                print(f"  [ok] {iid}  (HV_exato={cache['hv_exato']:.4f}, "
                      f"{len(cache['pontos_exatos'])} pts)  total={feitas}/{alvo}", flush=True)

    return feitas, dict(por_faixa)


def escrever_train_lists():
    for nivel, dir_inst, nome in (("dia", DIR_DIA, "train-dia.txt"),
                                  ("semana", DIR_SEM, "train-semana.txt")):
        arquivos = sorted(p.name for p in dir_inst.glob("*.json"))
        linhas = [f"instancias/{nivel}/{a}" for a in arquivos]
        (nucleo.DIR_INSTANCIAS / nome).write_text("\n".join(linhas) + ("\n" if linhas else ""),
                                                  encoding="utf-8")
        print(f"  {nome}: {len(linhas)} instâncias")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nivel", choices=["dia", "semana", "ambos"], default="ambos")
    ap.add_argument("--alvo-dia", type=int, default=12)
    ap.add_argument("--alvo-semana", type=int, default=12)
    ap.add_argument("--max-por-cardapio", type=int, default=2)
    args = ap.parse_args()

    DIR_DIA.mkdir(parents=True, exist_ok=True)
    DIR_SEM.mkdir(parents=True, exist_ok=True)
    DIR_FRT.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if args.nivel in ("dia", "ambos"):
        print(f"== DIÁRIO (alvo {args.alvo_dia}) ==", flush=True)
        n, pf = construir("dia", args.alvo_dia, args.max_por_cardapio)
        print(f"  diário: {n} instâncias | por faixa: {pf}", flush=True)
    if args.nivel in ("semana", "ambos"):
        print(f"== SEMANAL (alvo {args.alvo_semana}) ==", flush=True)
        n, pf = construir("semana", args.alvo_semana, 1)
        print(f"  semanal: {n} instâncias | por faixa: {pf}", flush=True)
    escrever_train_lists()
    print(f"concluído em {time.perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
