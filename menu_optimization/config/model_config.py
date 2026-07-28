"""
Configurações dos MODELOS de otimização.
====================================================================

Separado das regras do PNAE (config/pnae_rules.py) de propósito: aqui ficam
apenas parâmetros algorítmicos (solver LP, operadores do NSGA-II, resolução da
fronteira de Pareto). Alterar qualquer coisa aqui muda COMO se resolve, não a
definição nutricional do problema.
"""

# =============================================================================
# LP — método ε-restrição (PuLP / CBC)
# =============================================================================
LP_CONFIG = {
    # Número de pontos amostrados na fronteira de Pareto (varredura de ε sobre o
    # desvio nutricional). Convenção de comparabilidade: igual ao pop_size do GA
    # calibrado pelo irace em cada nível (560 diário / 520 semanal).
    "n_epsilons_dia": 560,
    "n_epsilons_semana": 520,
    # Solver do PuLP. None => CBC embutido. Ex.: "PULP_CBC_CMD".
    "solver": None,
    # Tempo máximo do solver por LP (segundos). None => sem limite.
    "time_limit_s": None,
    # Silencia o log do CBC.
    "msg": False,
}


# =============================================================================
# GA — NSGA-II (pymoo) para o nível DIÁRIO
# =============================================================================
# Operadores SBX/PM calibrados via irace (orçamento fixo de 100k avaliações;
# ver irace/execucao/melhores_parametros.md). HV_ga/HV_exato ≈ 0,975.
GA_CONFIG_DIA = {
    "population_size": 560,
    "generations": 180,         # ≈ 100.000 / 560 (arredondado; pop e operadores = irace)
    "random_seed": 42,
    "prob_crossover": 0.7756,   # SBX (irace)
    "eta_crossover": 10.0,      # SBX
    "prob_mutation": 0.0261,    # PM (irace; fração)
    "eta_mutation": 10.0,       # PM
}


# =============================================================================
# GA — NSGA-II (pymoo) para o nível SEMANAL
# =============================================================================
# Operadores + divisão pop/geração calibrados via irace (orçamento fixo de 900k
# avaliações; ver irace/execucao/melhores_parametros.md). HV_ga/HV_exato ≈ 0,66
# (média sobre 12 instâncias variadas — o semanal é mais difícil que o diário).
GA_CONFIG_SEMANA = {
    "population_size": 520,
    "generations": 1730,        # ≈ 900.000 / 520 (arredondado; pop e operadores = irace)
    "random_seed": 42,
    "prob_crossover": 0.586,    # SBX (irace)
    "eta_crossover": 10.0,      # SBX
    "prob_mutation": 0.14,      # PM (irace; fração)
    "eta_mutation": 10.0,       # PM
}


# =============================================================================
# Tolerâncias numéricas comuns
# =============================================================================
TOLERANCIAS = {
    # Folga (kcal) ao checar se uma solução respeita as bandas de macros/energia.
    # Absorve o erro de tolerância do solver quando a solução ótima encosta
    # exatamente na borda de uma banda (ex.: carb no mínimo). Não relaxa a
    # restrição — que é dura no LP — apenas a RECLASSIFICAÇÃO a posteriori.
    "viabilidade_kcal": 1.0,
    # Duas soluções da fronteira são "iguais" se custo e desvio coincidem até
    # estas casas decimais (evita pontos duplicados na varredura de ε).
    "arredondamento_custo": 3,
    "arredondamento_desvio": 4,
}
