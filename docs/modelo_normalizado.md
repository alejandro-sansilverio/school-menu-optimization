# Modelos Normalizados — Custo × Erro Nutricional (PNAE)

Especificação dos **dois novos modelos** de otimização de cardápios do PNAE,
pedidos em `modelo_novo.md`. Ambos resolvem o mesmo problema bi-objetivo
**custo × erro nutricional**, agora com o erro **normalizado** (adimensional) e
com as restrições nutricionais reduzidas ao **piso de cada macronutriente**.

| Arquivo | Técnica | Estratégia multiobjetivo |
|---------|---------|--------------------------|
| `menu_optimization/models/lp_model_normalizado.py` | Programação Linear Inteira Mista (PuLP/CBC) | **ε-restrição** (objetivo único por resolução) |
| `menu_optimization/models/ga_model_normalizado.py` | Algoritmo Genético **NSGA-II** (pymoo) | dominância de Pareto (a já usada no projeto) |

Cada arquivo expõe **uma função para o nível diário e uma para o semanal**:

```
gerar_fronteira_dia(dias_itens, faixa_etaria_id, periodo_id, ...)
gerar_fronteira_semana(dias_itens, faixa_etaria_id, periodo_id, ...)
```

O parâmetro `considerar_micros` (default `True`) liga/desliga a inclusão dos
micronutrientes **no erro nutricional** (só têm efeito nas faixas que os exigem:
berçário II id 3 e creche id 4).

---

## 1. O que mudou em relação aos modelos originais

| Aspecto | Modelos originais (`lp_model.py` / `ga_model.py`) | Modelos normalizados (este documento) |
|---|---|---|
| **Erro nutricional (f2)** | soma **em kcal** (energia + macros) | soma de **desvios relativos** (adimensional) — energia + macros **+ micros** |
| **Unidades no erro** | homogêneas (kcal) | heterogêneas (kcal, µg, mg) → **normalizadas** dividindo pela referência |
| **Restrição de energia total** | piso/teto diário (±10%) + piso da média semanal | **nenhuma** — energia total entra só no erro |
| **Restrição de macro** | banda completa (piso **e** teto) ancorada no VET | **apenas o piso** de cada macro |
| **Micronutrientes** | **piso duro** (≥) para creche/berçário | **sem piso** — entram **apenas no erro** |
| **Alvo do macro no erro** | ponto médio × energia **montada** | ponto médio × **VET** (energia recomendada fixa) |

O motivo da normalização: antes o desvio era **só em kcal**, então bastava somar.
Ao trazer micronutrientes (µg de vitamina A, mg de cálcio/ferro/vitamina C) para
dentro do desvio, passamos a ter **unidades diferentes** — somá-las diretamente
faria o cálcio (centenas de mg) dominar a vitamina C (poucos mg) e a energia
(centenas de kcal) dominar tudo. A solução é tornar **cada termo um desvio
relativo** (fração da própria referência), adimensional e comparável.

---

## 2. Notação

Para um cardápio (um dia, ou a **média** de um cardápio semanal):

| Símbolo | Significado | Unidade |
|---|---|---|
| $q_i$ | quantidade servida do item $i$ | g / mL |
| $\text{VET}$ | Valor Energético Total alvo do dia = energia da faixa × %atendimento | kcal |
| $E = \sum_i \frac{q_i}{100}\,e_i$ | energia total montada | kcal |
| $E_C = 4\sum_i \frac{q_i}{100}\,c_i$ | energia proveniente do carboidrato | kcal |
| $E_P = 4\sum_i \frac{q_i}{100}\,p_i$ | energia proveniente da proteína | kcal |
| $E_L = 9\sum_i \frac{q_i}{100}\,l_i$ | energia proveniente do lipídeo | kcal |
| $M_m = \sum_i \frac{q_i}{100}\,m_{i}$ | quantidade do micronutriente $m$ | µg / mg |

**Frações PNAE** (ponto médio da banda, `alvo`) e pisos (`min`), por faixa:

| Macro | `min` (piso) | `alvo` (ponto médio) |
|---|---|---|
| Carboidrato | 0,55 | 0,60 |
| Proteína | 0,10 | 0,125 |
| Lipídeo (berçário II 3 / creche 4) | 0,25 | 0,30 |
| Lipídeo (demais faixas) | 0,15 | 0,225 |

**Referências de macro (alvos de energia recomendada, em kcal):**

$$
\alpha_E = \text{VET}, \quad
\alpha_C = 0{,}60\,\text{VET}, \quad
\alpha_P = 0{,}125\,\text{VET}, \quad
\alpha_L = \text{alvo}_L \cdot \text{VET}
$$

**Referências de micronutriente** $\rho_m$ (só faixas 3 e 4), na unidade do
nutriente — valores de `MICRONUTRIENTES_FIXOS` (parcial 30% / integral 70%):

| Faixa | Período | Vit. A (µg) | Vit. C (mg) | Cálcio (mg) | Ferro (mg) |
|-------|---------|-------------|-------------|-------------|------------|
| Berçário II (3) | parcial | 150 | 15 | 78  | 2 |
| Berçário II (3) | integral| 350 | 35 | 182 | 5 |
| Creche (4)      | parcial | 63  | 4  | 150 | 1 |
| Creche (4)      | integral| 147 | 9  | 350 | 2 |

---

## 3. Erro nutricional normalizado (comum aos dois modelos)

Cada termo é o **desvio relativo** entre o valor montado e a referência (o
divisor). Todos adimensionais, portanto somáveis:

$$
\text{erro} \;=\;
\underbrace{\frac{\lvert E - \alpha_E\rvert}{\alpha_E}}_{\text{energia total}}
\;+\;
\underbrace{\frac{\lvert E_C - \alpha_C\rvert}{\alpha_C}
          + \frac{\lvert E_P - \alpha_P\rvert}{\alpha_P}
          + \frac{\lvert E_L - \alpha_L\rvert}{\alpha_L}}_{\text{macronutrientes}}
\;+\;
\underbrace{\sum_{m \in \mathcal{M}} \frac{\lvert M_m - \rho_m\rvert}{\rho_m}}_{\text{micronutrientes (opcional)}}
$$

- O conjunto $\mathcal{M}$ é vazio quando `considerar_micros=False`, quando a
  faixa não exige micros, ou quando o pool **não expõe** aquele nutriente
  (guarda por ausência de dado — não penaliza o que a base não tem).
- O termo de micro segue o pedido "referência do micronutriente − quantidade do
  micronutriente", em **valor absoluto** e normalizado por $\rho_m$.
- **Diário:** os valores $E, E_C, \dots, M_m$ são os do próprio dia.
- **Semanal:** são a **média da semana** $\bar{E} = \frac1D\sum_d E_d$, etc.
  (equivale a comparar a soma da semana com $\alpha \cdot D$), permitindo
  **compensação entre dias**.

> **Linearização (LP).** Cada $\lvert v - \alpha\rvert$ vira $v^+ + v^-$ com
> $v - \alpha = v^+ - v^-$, $v^\pm \ge 0$; o termo do objetivo é
> $(v^+ + v^-)/\alpha$. Como $\alpha$ e $\rho_m$ são constantes, tudo permanece
> linear.

---

## 4. Modelo LP normalizado (`lp_model_normalizado.py`)

### 4.1. Objetivos

$$
f_1 = \frac{1}{D}\sum_{i} \frac{q_i}{100}\,\text{preço}_i
\qquad\text{(custo médio diário)}
$$

$$
f_2 = \text{erro nutricional normalizado da média da semana (Seção 3)}
$$

No diário, $D=1$ e a "média" é o próprio dia.

### 4.2. Restrições

**Nutricional (a única dura) — piso de cada macro, por dia $d$:**

$$
E_{C,d} \ge 0{,}55\,\text{VET}, \qquad
E_{P,d} \ge 0{,}10\,\text{VET}, \qquad
E_{L,d} \ge \text{min}_L\,\text{VET}
$$

("energia proveniente de cada macro deve ter no mínimo o recomendado pelo PNAE".)
A energia total e os micronutrientes **não** têm restrição — só entram em $f_2$.

**Operacionais (por refeição / porcionamento):**

$$
\sum_{i \in \text{ref}} \tfrac{q_i}{100}\,\text{sódio}_i \le 600\ \text{mg}, \qquad
\sum_{i \in \text{ref}} x_i \ge 1
$$

$$
5\,x_i \le q_i \le \overline{q}_i\,x_i \quad (\text{semicontínuo: 0 ou} \ge 5\ \text{g};\ \overline{q}_i = \text{teto per capita})
$$

**Semanal (só $D>1$) — variedade:** cada item aparece em
$\le \text{max\_rep}$ dias por tipo de refeição.

### 4.3. Fronteira de Pareto (ε-restrição)

Objetivo único por resolução: **minimizar $f_1$ sujeito a $f_2 \le \varepsilon$**.

1. **Fase 1** — minimizar $f_1$ (custo) ⇒ define $\varepsilon_{\max}$ (o erro do
   ponto de menor custo).
2. **Fase 2** — minimizar $f_2$ (erro) ⇒ define $\varepsilon_{\min}$.
3. **Fase 3** — varrer $\varepsilon$ de $\varepsilon_{\max}$ a $\varepsilon_{\min}$
   (`n_epsilons` pontos), resolvendo min $f_1$ s.a. $f_2 \le \varepsilon$;
   filtrar as soluções não-dominadas.

---

## 5. Modelo GA normalizado (`ga_model_normalizado.py`)

Estratégia **NSGA-II** já usada no projeto: variáveis = quantidades contínuas
$q_i \in [0, \overline{q}_i]$; operadores **SBX** (cruzamento) e **PM** (mutação);
**reparo** que zera $q_i < 5$ g (porção mínima semicontínua). Configurações em
`config/model_config.py` (`GA_CONFIG_DIA`, `GA_CONFIG_SEMANA`).

### 5.1. Objetivos

Idênticos ao LP: $F(x) = (f_1, f_2)$, com $f_2$ = erro nutricional normalizado
da média da semana (Seção 3). A fronteira é a população não-dominada final.

### 5.2. Restrições ($g(x) \le 0$)

| # | Restrição | Forma $g \le 0$ |
|---|---|---|
| por refeição | sódio ≤ 600 mg | $\sum \frac{q_i}{100}\text{sódio}_i - 600 \le 0$ |
| por refeição | ≥ 1 item servido | $5 - \max_i q_i \le 0$ |
| por dia | piso de carboidrato | $0{,}55\,\text{VET} - E_{C,d} \le 0$ |
| por dia | piso de proteína | $0{,}10\,\text{VET} - E_{P,d} \le 0$ |
| por dia | piso de lipídeo | $\text{min}_L\,\text{VET} - E_{L,d} \le 0$ |
| semanal ($D>1$) | variedade | $(\text{dias servindo } i) - \text{max\_rep} \le 0$ |

Energia total e micronutrientes **não** geram restrição — vão para $f_2$. A
porção mínima é garantida pelo reparo, não por restrição.

---

## 6. Resumo das diferenças diário × semanal

| | Diário ($D=1$) | Semanal ($D=2\text{–}7$) |
|---|---|---|
| **Custo** ($f_1$) | custo do dia | custo médio diário |
| **Erro** ($f_2$) | desvios do dia | desvios da **média da semana** (compensação entre dias) |
| **Piso de macro** | no dia | em **cada** dia |
| **Variedade** | — | mesmo item ≤ `max_rep`/tipo de refeição |

---

## 7. Uso

```python
from menu_optimization.models import lp_model_normalizado as lpn
from menu_optimization.models import ga_model_normalizado as gan

# Diário
front_lp = lpn.gerar_fronteira_dia(dias_itens, faixa_etaria_id, periodo_id)
front_ga = gan.gerar_fronteira_dia(dias_itens, faixa_etaria_id, periodo_id)

# Semanal (dias_itens com 2..7 dias)
front_lp = lpn.gerar_fronteira_semana(dias_itens, faixa_etaria_id, periodo_id, max_rep=3)
front_ga = gan.gerar_fronteira_semana(dias_itens, faixa_etaria_id, periodo_id, max_rep=3)

# Sem micronutrientes no erro:
front = lpn.gerar_fronteira_dia(dias_itens, 4, 1, considerar_micros=False)
```

Cada função devolve um `core.results.ParetoFront`; em cada `ParetoSolution`,
`desvio_nutricional` é agora o **erro normalizado adimensional** (não mais kcal).
O formato de `dias_itens` é o mesmo dos modelos originais (ver `pipeline.py`).
