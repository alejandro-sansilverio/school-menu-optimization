# Calibração do NSGA-II com irace

Calibração dos hiperparâmetros do NSGA-II (pymoo) dos **modelos normalizados**,
nos níveis **diário** e **semanal**, usando [irace](https://mlopez-ibanez.github.io/irace/).

## Metodologia

- **O que se calibra:** `population` (i, 100–600), `prob_crossover` (r, 0.50–1.00)
  e `prob_mutation` (r, 0.01–0.15, fração). Os índices SBX/PM `eta_c`/`eta_m` ficam
  fixos em 10. Parte-se de valores de referência de trabalhos da mesma linha
  (pop 100–600, cruzamento 0.50–0.986, mutação 0.05–0.10).
- **Orçamento fixo (avaliações):** `B = população × gerações` é FIXO por nível —
  **diário 100.000**, **semanal 900.000** (≈ 600×1500 do artigo). O irace calibra a
  divisão (população) e os operadores; `gerações = B / população`. Assim toda config
  compete com o mesmo esforço e a saída é a melhor tupla (pop, geração=B/pop,
  cruzamento, mutação). Ver `runner/nucleo.py` (`ORCAMENTO_AVALIACOES`).
  > Por que orçamento fixo: o custo é de qualidade pura (abaixo), então com pop/gen
  > livres o irace só escolheria o máximo. Fixar B torna a calibração de pop/gen
  > significativa.
- **Custo minimizado:** `1 − HV_ga / HV_exato` por (config, instância, semente),
  onde `HV_exato` é o hypervolume da fronteira **exata** (MILP ε-restrito) da
  instância, cacheada. Minimizar = aproximar melhor o ótimo.
- **Modelo/porcionamento:** `usar_todos_itens=True` e **distribuição automática do
  fator_vet (por capacidade)** — igual ao serviço em produção.
- **Fronteira exata (referência):** `n_epsilons = população do nível` (convenção de
  comparabilidade): **diário 300, semanal 600**.
- **Instâncias:** cardápios REAIS (datas passadas, imutáveis), variando faixa etária,
  período integral. Filtro de qualidade de dado: descarta itens com nutriente
  ausente/incoerente (energia×macros) e **preço-outlier** (> R$ 50/100 g — ex.: o
  leite em pó R$ 1356 do cardápio 7269). 20 instâncias diárias + 12 semanais.

## Estrutura

```
irace/
├── parameters.txt            # espaço de busca (population, prob_crossover, prob_mutation)
├── scenario-dia.txt          # cenário irace diário  (maxExperiments=800)
├── scenario-semana.txt       # cenário irace semanal (maxExperiments=200)
├── target-runner(.bat)       # alvo chamado pelo irace (Linux/mac | Windows)
├── run_dia.R / run_semana.R  # lançadores (escolhem o alvo por SO)
├── runner/
│   ├── nucleo.py             # cfg do GA (orçamento fixo), custo HV, instância/cache
│   ├── target_runner.py      # roda o GA numa config e imprime o custo
│   └── build_instances.py    # materializa instâncias reais + fronteira exata (usa banco)
├── instancias/
│   ├── dia/ , semana/        # instâncias autocontidas (JSON)
│   ├── fronteiras/           # fronteira exata cacheada por instância (HV_exato)
│   └── train-dia.txt , train-semana.txt
└── execucao/dia , execucao/semana   # logs do irace + melhores.csv/.rds
```

## Como rodar

Pré-requisitos: R com o pacote `irace`; Python com as deps do projeto.

**Gerar as instâncias** (uma vez; requer banco):
```bash
DB_HOST=localhost python irace/runner/build_instances.py \
    --nivel ambos --alvo-dia 20 --alvo-semana 12
```

**Calibrar** (a partir da pasta `irace/`):
```bash
# Windows (usa target-runner.bat):
Rscript run_dia.R
Rscript run_semana.R
# Linux/macOS/WSL: os run_*.R já escolhem "./target-runner" automaticamente.
```
Para acelerar testes, reduza o orçamento do GA por env:
`IRACE_BUDGET_DIA=20000` / `IRACE_BUDGET_SEMANA=200000`.

**Resultado:** melhor configuração em `execucao/<nivel>/melhores.csv` (e `.rds`).
Aplicar em `menu_optimization/config/model_config.py` (`GA_CONFIG_DIA` /
`GA_CONFIG_SEMANA`): `population_size`, `generations = B/pop`, `prob_crossover`,
`prob_mutation`; `eta_*` = 10.
