# Biobjective Optimization of School Menu Portion Sizes (PNAE)

The study formulates school menu planning as a biobjective optimization problem —
minimizing menu cost (`f1`) and the normalized nutritional error (`f2`) — and
compares an exact **MILP ε-constraint** method against **NSGA-II** calibrated with
**irace**, on real instances from the Brazilian National School Feeding Programme
(PNAE).

---

## Important: what can and cannot be shared

The instances come from the operational database of a school feeding management
platform. **That data is confidential and cannot be published**, so this
repository does **not** contain the database or a dump of it.

To keep the results verifiable anyway, the repository ships the **raw outputs of
every experiment reported in the paper**: the complete Pareto fronts of both
methods, the 30 NSGA-II runs per planning level, and the resulting portion sizes.
Because of that:

> **Every number reported in the paper can be recomputed offline, with no
> database access**, from the stored fronts. The irace calibration can also be
> re-run offline, because its instances were exported to self-contained JSON
> files that embed their own nutritional snapshot.

Only re-deriving the results *from the original database* requires credentials
that are not distributed here.

---

## Requirements

- Python 3.14 (the reported environment; 3.11+ should work)
- R 4.6+ and the `irace` 4.4.3 package — **only** to re-run the calibration

```bash
python -m venv .venv
# Linux/macOS:  source .venv/bin/activate
# Windows:      .venv\Scripts\activate
pip install -r requirements.txt
```

The MILP solver is CBC 2.10.3, bundled with PuLP — nothing else to install.

---

## Quick start — offline, no database

Run from the repository root. Both steps together take well under a minute.

### Variability metrics over the 30 runs

```bash
python experimento/variabilidade_comparar_normalizacao.py
```

Recomputes HV, GD and IGD from the cached fronts under both hypervolume
normalizations (union vs. reference-front-only) and writes the comparison CSVs
into `experimento/variabilidade_7269/`.

### A single irace evaluation (~10 s, no database)

```bash
python irace/runner/target_runner.py \
    --instance irace/instancias/dia/dia_f4_org142_c1818_2024-08-05.json \
    --seed 1 --pop 100 --pc 0.9 --pm 0.2
```

Prints the cost minimized by irace, `1 − HV_nsga2 / HV_exact`. Expected: `0.024373`.

---

## Re-running the full calibration (offline)

The 32 calibration instances and their exact reference fronts are stored as JSON
under `irace/instancias/`, so irace runs without the database:

```bash
cd irace
Rscript run_dia.R        # daily level
Rscript run_semana.R     # weekly level
```

Calibration searches population size, crossover probability and mutation
probability under a **fixed evaluation budget** (`population × generations` =
100,000 daily / 900,000 weekly), so every candidate competes at equal effort.
See `irace/README.md` for the full methodology.

The configurations selected by irace — the ones used in the paper — are hard-coded
in `menu_optimization/config/model_config.py`:

| Level | Population | Generations | `p_c` | `p_m` | `eta_c` / `eta_m` |
|---|---|---|---|---|---|
| Daily | 560 | 180 | 0.7756 | 0.0261 | 10 / 10 |
| Weekly | 520 | 1730 | 0.5860 | 0.1400 | 10 / 10 |

---

## Re-running the experiments against the database

Requires access to the confidential platform database.

```bash
cp .env.example .env      # then fill in the credentials
```

```bash
python experimento/experimento_7269_v2.py             # daily + weekly fronts, both methods
python experimento/variabilidade_estocastica_7269.py  # 30 NSGA-II runs per level (seeds 1..30)
```

`variabilidade_estocastica_7269.py` checkpoints after every seed, so an
interrupted run resumes where it stopped. With the caches already present in this
repository it only recomputes the metrics.

---

## Repository layout

```
menu_optimization/
├── config/
│   ├── model_config.py       NSGA-II and ε-constraint parameters (irace output)
│   └── pnae_rules.py         PNAE rules: energy targets, macro bands, micronutrients
├── core/
│   ├── common.py             item normalization, price and energy helpers
│   ├── nutrition.py          energy reference (VET), macro bands, micronutrient targets
│   └── results.py            ParetoSolution / ParetoFront
├── data/                     database access (SQLAlchemy)
├── models/
│   ├── lp_model_normalizado.py   MILP + ε-constraint (exact reference front)
│   └── ga_model_normalizado.py   NSGA-II (pymoo)
├── experimentos/harness.py   hypervolume, GD, IGD, normalization reference
└── pipeline.py               orchestration: database → model → Pareto front

experimento/                  experiment scripts and their raw results (menu 7269)
├── resultados_7269_v2/       fronts and lowest-f2 solutions, daily and weekly
└── variabilidade_7269/       30 runs per level: per-seed fronts, metrics, CSVs

irace/                        calibration: parameter space, scenarios, instances,
                              reference fronts and calibration logs
```

### Where the reported numbers live

| File | Contents |
|---|---|
All paths below are relative to `experimento/`.

| File | Contents |
|---|---|
| `resultados_7269_v2/baseline.json` | Menu as planned by the dietitian: portion sizes, nutrient totals, cost and `f2` per day |
| `resultados_7269_v2/nivel_dia.json` | Daily level: full front of each method plus the lowest-`f2` solution, **including its portion sizes** |
| `resultados_7269_v2/nivel_semana.json` | Same, weekly level |
| `resultados_7269_v2/metricas.json` | Consolidated summary (hypervolume, mean cost and error per method) |
| `variabilidade_7269/_cache_dia.json`, `_cache_semana.json` | Every `(cost, error)` point of the exact front and of all 30 NSGA-II runs |
| `variabilidade_7269/variabilidade_dia.csv`, `variabilidade_semana.csv` | Per-seed HV, relative HV, GD, IGD, runtime and nondominated count, plus summary statistics |
| `variabilidade_7269/variabilidade_dia_milpnorm.csv`, `variabilidade_semana_milpnorm.csv` | The same metrics with the hypervolume normalized by the reference front only |
| `variabilidade_7269/variabilidade_resumo.json` | Consolidated variability summary for both levels |

And, at the repository root, `irace/execucao/dia/` and `irace/execucao/semana/`
hold the calibration logs and the configurations irace selected.

The `_cache_*.json` files store objective values only, not decision variables. To
recover the portion sizes behind a specific NSGA-II point, re-run that seed with
`variabilidade_estocastica_7269.py` (the configuration is deterministic given the
seed, so the front is reproduced exactly).

Both objective functions are defined on the **normalized** formulation: `f1` is
the mean daily cost and `f2` is the dimensionless nutritional error (relative
deviations of energy, macronutrients and micronutrients). At the weekly level
`f2` is evaluated on the **weekly mean** of the daily totals. See
`docs/modelo_normalizado.md`.

---

## Instances used in the paper

| Instance | Description |
|---|---|
| Daily | August 18, 2026 — organization 5860, age group 4 (nursery, 1–3 years), full-time |
| Weekly | ISO week 34 of 2026 (August 17–21) — five school days, same organization and age group |

Both use `usar_todos_itens=True`: the menu composition chosen by the dietitian is
preserved and only the portion sizes are optimized. Micronutrients are included in
`f2`. The `fator_vet` (per-meal energy share) is distributed automatically by meal
energy capacity.

Stochasticity is controlled by integer seeds 1–30; everything else is held fixed
across runs. The ε-constraint reference front is computed once per instance and
reused.
