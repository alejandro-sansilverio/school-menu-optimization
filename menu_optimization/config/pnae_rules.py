"""
Regras nutricionais do PNAE centralizadas.
====================================================================

Este arquivo concentra TODAS as regras do Programa Nacional de Alimentação
Escolar (PNAE, Resolução CD/FNDE nº 06/2020) usadas pelos modelos de
otimização. Nenhuma regra nutricional deve ficar espalhada pelos modelos —
qualquer ajuste de percentual, banda ou valor de referência é feito aqui.

Convenções de unidade (por 100 g / 100 mL do alimento, como vem da view):
    energia      -> kJ  (convertida para kcal dividindo por KJ_PARA_KCAL)
    carboidrato  -> g   (4 kcal/g)
    proteina     -> g   (4 kcal/g)
    lipideo      -> g   (9 kcal/g)
    sodio        -> mg
    calcio       -> mg
    ferro        -> mg
    vitamina_a   -> µg ER (retinol)
    vitamina_c   -> mg

Identificadores do banco:
    faixa_etaria_id -> faixa etária (ver REFERENCIA_NUTRICIONAL_FAIXA)
    periodo_id      -> 1 = INTEGRAL ; os demais (2, 3, 4, ...) = PARCIAL
                       (ver PERIODOS_INTEGRAL — é o único ponto a mudar se o
                        código de período do banco for outro)
"""

# =============================================================================
# 1. Constantes fisiológicas (conversão de energia e fatores de Atwater)
# =============================================================================

# Energia dos alimentos vem em kJ/100g na view; converte para kcal.
KJ_PARA_KCAL = 4.184

# Fatores de Atwater (kcal por grama de macronutriente).
KCAL_POR_G = {
    "carboidratos": 4.0,
    "proteina": 4.0,
    "lipideos": 9.0,
}


# =============================================================================
# 2. Referências nutricionais diárias (100% das necessidades) por faixa etária
# =============================================================================
# Fonte: Relatório do Grupo Técnico de Referências Nutricionais do PNAE (FNDE),
# base IOM/FNB (2003), adotado pela Resolução CD/FNDE nº 06/2020. Onde o IOM
# apresenta intervalo masculino/feminino, usa-se a média.
# Chave = faixa_etaria_id (id do banco).
#   energia = kcal ; calcio/ferro/vitamina_c = mg ; vitamina_a = µg ER (retinol).
# O modelo só usa daqui a coluna "energia" (base do VET). Os micronutrientes
# efetivamente exigidos vêm de MICRONUTRIENTES_FIXOS (valores exatos do PNAE).
REFERENCIA_NUTRICIONAL_FAIXA = {
    3:  {"energia": 678,  "calcio": 270,  "ferro": 11, "vitamina_a": 500, "vitamina_c": 50},   # Berçário 2 (6-12 m)
    4:  {"energia": 1012, "calcio": 500,  "ferro": 7,  "vitamina_a": 300, "vitamina_c": 15},   # Creche (1-3 a)
    20: {"energia": 1350, "calcio": 800,  "ferro": 10, "vitamina_a": 400, "vitamina_c": 25},   # Pré-escola (4-5 a)
    6:  {"energia": 1643, "calcio": 1300, "ferro": 8,  "vitamina_a": 600, "vitamina_c": 45},   # Fundamental I (6-10 a)
    7:  {"energia": 2366, "calcio": 1300, "ferro": 13, "vitamina_a": 800, "vitamina_c": 70},   # Fundamental II (11-15 a)
    19: {"energia": 2717, "calcio": 1300, "ferro": 13, "vitamina_a": 800, "vitamina_c": 70},   # Médio (16-18 a)
    5:  {"energia": 2383, "calcio": 1000, "ferro": 13, "vitamina_a": 800, "vitamina_c": 83},   # EJA (>19 a)
    # id 2 (Berçário 1, 0-6 m): aleitamento materno exclusivo — sem cardápio otimizado.
}


# =============================================================================
# 3. Percentual das necessidades diárias que a alimentação escolar atende
# =============================================================================
# (PNAE, Res. 06/2020, Art. 17), por REGIME (integral/parcial), faixa e nº de
# refeições. Faixas pelos faixa_etaria_id do banco:
#   Creche (berçário 2 + creche 1-3a): ids 2, 3, 4
#   Demais (pré, fundamental I/II, médio, EJA): ids 20, 6, 7, 19, 5
#
# periodo_id do banco → regime:
#   1 = INTEGRAL ; 2 = parcial manhã ; 3 = parcial tarde ; 4 = noturno (parcial).
# Ou seja, só o periodo_id 1 é integral; todos os outros são parciais. Para mudar
# esse mapeamento, basta editar PERIODOS_INTEGRAL.
PERIODOS_INTEGRAL = (1,)
FAIXAS_CRECHE = (2, 3, 4)
FAIXAS_DEMAIS = (20, 6, 7, 19, 5)

REGRAS_VET_ATENDIMENTO = [
    {"regime": "parcial",  "faixas": [2, 3, 4],         "refeicoes": ">=1", "percentual": 0.30},  # creche parcial
    {"regime": "integral", "faixas": [2, 3, 4],         "refeicoes": ">=1", "percentual": 0.70},  # creche integral
    {"regime": "parcial",  "faixas": [20, 6, 7, 19, 5], "refeicoes": 1,     "percentual": 0.20},  # demais parcial, 1 ref
    {"regime": "parcial",  "faixas": [20, 6, 7, 19, 5], "refeicoes": ">=2", "percentual": 0.30},  # demais parcial, 2+ ref
    {"regime": "integral", "faixas": [20, 6, 7, 19, 5], "refeicoes": ">=1", "percentual": 0.70},  # demais integral
]


# =============================================================================
# 4. Bandas de MACRONUTRIENTES (Res. 06/2020, Art. 17)
# =============================================================================
# Diferença fundamental em relação ao AMDR genérico: aqui as bandas são
# percentuais do VET ALVO do dia (energia de referência × %atendimento), NÃO da
# energia efetivamente montada. Ou seja, a restrição é linear e ancorada no VET:
#     carb_kcal ∈ [0,55·VET ; 0,65·VET]
#     prot_kcal ∈ [0,10·VET ; 0,15·VET]
#     lip_kcal  ∈ [0,25·VET ; 0,35·VET]
# onde carb_kcal = 4·gramas_carb, prot_kcal = 4·gramas_prot, lip_kcal = 9·gramas_lip.
#
# `alvo` é o ponto médio da banda, usado como referência do desvio nutricional
# (f2) na fronteira de Pareto.
#
# A banda de LIPÍDEOS depende da faixa: berçário II (3) e creche (4) admitem mais
# gordura (crianças pequenas têm maior necessidade lipídica) — 25%–35% do VET —,
# enquanto as demais faixas usam 15%–30% do VET. Carboidrato e proteína são
# iguais para todas as faixas. Use nutrition.bandas_macro_fracao(faixa) para
# obter a banda já resolvida por faixa. O campo "alvo" é o ponto médio da banda,
# usado como referência do desvio nutricional (f2).
MACRO_BANDAS_VET = {
    "carboidratos": {"min": 0.55, "max": 0.65, "alvo": 0.60},
    "proteina":     {"min": 0.10, "max": 0.15, "alvo": 0.125},
    "lipideos":     {"min": 0.15, "max": 0.30, "alvo": 0.225},   # DEMAIS faixas (default)
}

# Override de lipídeos para berçário II (3) e creche (4).
LIPIDEO_BANDA_CRECHE = {"min": 0.25, "max": 0.35, "alvo": 0.30}
FAIXAS_LIPIDEO_ALTO = (3, 4)

# Energia — banda DIÁRIA em torno do VET (±tolerância) + piso da MÉDIA semanal.
# Cada dia pode variar ±10% (dias mais leves/pesados, como no cardápio real),
# mas a MÉDIA da semana deve ficar entre o VET (piso = referência) e o teto (+10%).
# ENERGIA_TOLERANCIA é configurável (default 10%).
ENERGIA_TOLERANCIA = 0.10                           # ±10%
ENERGIA_DIA_MIN_FATOR = 1.00 - ENERGIA_TOLERANCIA   # 0,90 · VET (piso do dia)
ENERGIA_DIA_MAX_FATOR = 1.00 + ENERGIA_TOLERANCIA   # 1,10 · VET (teto do dia)
ENERGIA_SEM_MIN_FATOR = 1.00                        # média semanal >= VET (referência)
ENERGIA_SEM_MAX_FATOR = 1.00 + ENERGIA_TOLERANCIA   # média semanal <= 1,10 · VET

# --- Semântica das restrições nutricionais ---
# Macronutrientes e micronutrientes são restrições DURAS POR DIA (cada dia
# adequado). A energia usa banda diária ±10% MAIS piso da média semanal (>= VET),
# permitindo dias mais leves/pesados desde que a semana feche no alvo. A
# variedade é semanal. No nível diário (D=1) a média é o próprio dia, então o
# piso semanal (>= VET) prevalece sobre o -10% (o dia único deve atingir o VET).


# =============================================================================
# 5. MICRONUTRIENTES prioritários — valores FIXOS e EXATOS (não em energia)
# =============================================================================
# Ao contrário dos macros (percentuais de energia), os micronutrientes são
# PISOS (>=) em valor absoluto na unidade do próprio nutriente. Aplicam-se
# APENAS a berçário e creche (faixa_etaria_id 3 e 4), pois só nessas faixas o
# PNAE fixa referências de micronutrientes.
#
# Estrutura: MICRONUTRIENTES_FIXOS[faixa_etaria_id][regime] = {nutriente: valor}
#   regime "parcial" (30%) ; "integral" (70%). O regime vem do periodo_id
#   (periodo_id 1 = integral; demais = parcial — ver PERIODOS_INTEGRAL).
#
# Unidades: calcio/ferro/vitamina_c em mg ; vitamina_a em µg ER.
MICRONUTRIENTES_PNAE = ("calcio", "ferro", "vitamina_a", "vitamina_c")

MICRONUTRIENTES_FIXOS = {
    3: {  # Berçário II (6-12 m)
        "parcial":  {"vitamina_a": 150, "vitamina_c": 15, "calcio": 78,  "ferro": 2},  # 30%
        "integral": {"vitamina_a": 350, "vitamina_c": 35, "calcio": 182, "ferro": 5},  # 70%
    },
    4: {  # Creche (1-3 a)
        "parcial":  {"vitamina_a": 63,  "vitamina_c": 4, "calcio": 150, "ferro": 1},   # 30%
        "integral": {"vitamina_a": 147, "vitamina_c": 9, "calcio": 350, "ferro": 2},   # 70%
    },
}

# Faixas que possuem exigência de micronutrientes (berçário e creche).
FAIXAS_COM_MICRONUTRIENTES = tuple(MICRONUTRIENTES_FIXOS.keys())


# =============================================================================
# 6. Restrições operacionais por refeição / porcionamento
# =============================================================================

# Sódio máximo por refeição (mg) — PNAE Art. 17.
SODIO_MAX_REFEICAO_MG = 600.0

# Porcionamento mínimo por item servido (g ou mL). Um item é semicontínuo:
# ou não é servido (0) ou entra com quantidade >= PORCAO_MINIMA_G.
PORCAO_MINIMA_G = 5.0

# Cada refeição deve conter pelo menos este número de itens servidos.
ITENS_MINIMOS_POR_REFEICAO = 1

# Preço-fallback (R$/100g) para itens sem preço cadastrado, evitando que o
# solver os trate como "gratuitos" e distorça a otimização.
PRECO_FALLBACK = 0.40

# Máximo de repetições do mesmo item no mesmo tipo de refeição ao longo da
# semana (variedade alimentar PNAE — Gomes, 2014; Milagres, 2023).
MAX_REP_POR_TIPO_REFEICAO = 3


# =============================================================================
# 7. Limites per capita por perfil nutricional do alimento
# =============================================================================
# Referência: Nota Técnica FNDE (2015) e Manual de Boas Práticas de Cardápios do
# PNAE. Define, por perfil de alimento (classificado por 100 g), o TETO por
# refeição (limite_g) e o PISO quando o item é servido (min_g):
#   Proteína animal  (prot >= 15 g)                          -> 20–150 g
#   Cereal/grão      (carb >= 40 g)                          -> 30–250 g
#   Leguminosa       (prot >= 3, fibra >= 3, 8 <= carb <= 20)-> 20–200 g
#   Hortaliça/fruta/tempero (demais)                         -> 15–100 g
# O min_g substitui o piso global PORCAO_MINIMA_G (5 g), pequeno demais para um
# cardápio real: quando um item entra, ele entra numa porção mínima realista do
# seu grupo. Valores no extremo inferior das faixas sugeridas; ajuste aqui se o
# nutricionista quiser outro piso por grupo.
PERCAPITA_PERFIS = {
    "proteina_animal": {"limite_g": 150.0, "min_g": 20.0},
    "cereal_grao":     {"limite_g": 250.0, "min_g": 30.0},
    "leguminosa":      {"limite_g": 200.0, "min_g": 20.0},
    "hortalica_fruta": {"limite_g": 100.0, "min_g": 15.0},
}


#pensar na refra do nutri escolher o fator_vet pra cada refeicao(pra distribuir a energia diaria)