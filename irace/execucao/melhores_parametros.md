# Melhores parâmetros do NSGA-II (calibração irace)

Calibração de **orçamento fixo** (avaliações `B = pop × geração`): diário 100.000,
semanal 900.000. O irace calibrou `population`, `prob_crossover` e `prob_mutation`
(fração); `geração = B/pop`; `eta_c/eta_m` fixos = 10. Custo minimizado =
`1 − HV_ga/HV_exato` (média sobre as instâncias reais; ver `../README.md`).

## Configuração recomendada (elite #1 de cada nível)

O irace calibrou **população**, **cruzamento** e **mutação**. As **gerações** são
derivadas do orçamento fixo (`geração = B/pop`) e foram **arredondadas** para não
ficarem estranhas (não alteram o resultado do irace: pop e operadores são intactos).

| nível | população | gerações (≈B/pop) | cruzamento (p_c) | mutação (p_m) | eta_c | eta_m | HV_ga/HV_exato |
|-------|-----------|-------------------|------------------|---------------|-------|-------|----------------|
| **diário**  | **560** | **180** (≈100k/560) | **0,776** | **0,026** | 10 | 10 | ≈ **0,975** |
| **semanal** | **520** | **1730** (≈900k/520) | **0,586** | **0,140** | 10 | 10 | ≈ **0,663** |

## Configurações elite (irace devolve várias; alternativas equivalentes)

Diário (`execucao/dia/melhores.csv`):
| população | p_c | p_m |
|--|--|--|
| 560 | 0,7756 | 0,0261 |
| 506 | 0,8267 | 0,1024 |
| 315 | 0,7640 | 0,0820 |

Semanal (`execucao/semana/melhores.csv`):
| população | p_c | p_m |
|--|--|--|
| 520 | 0,5860 | 0,1400 |
| 493 | 0,9035 | 0,1486 |
| 463 | 0,5504 | 0,1427 |

## Comparação com as referências

| fonte | nível | pop | ger | cruz. | mut. |
|-------|-------|-----|-----|-------|------|
| Referência A | semanal | 200 | 500 | 0,50 | 0,10 |
| Referência B | semanal | 100 | 1000 | 0,80 | 0,05 |
| Artigo (nosso, anterior) | diário | 300 | 800 | 0,986 | 0,10 |
| Artigo (nosso, anterior) | semanal | 600 | 1500 | 0,90 | 0,10 |
| **irace (este)** | **diário** | **560** | **180** | **0,776** | **0,026** |
| **irace (este)** | **semanal** | **520** | **1730** | **0,586** | **0,140** |

## Observações

- **Diário** aproxima o exato muito bem (HV ≈ 0,975) — problema mais fácil; o irace
  preferiu população grande (560) com poucas gerações (179) no orçamento de 100k.
- **Semanal** é mais difícil (HV ≈ 0,66 em média sobre 12 instâncias variadas). A
  validação prévia mostrara que 100k é insuficiente no semanal; por isso 900k. O
  irace convergiu para população grande (520) + mutação alta (0,14), indicando que
  o semanal se beneficia de mais diversidade/exploração.
- HV do semanal é MÉDIA sobre 12 instâncias diversas (algumas mais difíceis); não é
  comparável 1:1 com o 0,81 medido numa única instância (semana_A) na validação.
