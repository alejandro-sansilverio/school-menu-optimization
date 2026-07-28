"""Estruturas de resultado compartilhadas por LP e GA."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class ParetoSolution:
    """Um ponto da fronteira de Pareto (médias diárias quando semanal)."""
    custo: float                 # f1 — custo médio diário (R$)
    desvio_nutricional: float    # f2 — desvio L1 médio (kcal)
    energia_kcal: float
    proteina: float              # g
    carboidratos: float          # g
    lipideos: float              # g
    fibra_alimentar: float       # g
    calcio: float = 0.0          # mg
    ferro: float = 0.0           # mg
    vitamina_a: float = 0.0      # µg ER
    vitamina_c: float = 0.0      # mg
    viavel: bool = True
    # Porcionamentos por dia (opcional; preenchido nos extremos da fronteira).
    dias: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ParetoFront:
    """Fronteira de Pareto de um modelo (LP ou GA)."""
    modelo: str                  # "LP" | "GA"
    nivel: str                   # "dia" | "semana"
    vet_alvo: float              # kcal/dia
    solucoes: list[ParetoSolution]
    n_solucoes_viaveis: int

    def to_dict(self) -> dict:
        return {
            "modelo": self.modelo,
            "nivel": self.nivel,
            "vet_alvo": self.vet_alvo,
            "n_solucoes": len(self.solucoes),
            "n_solucoes_viaveis": self.n_solucoes_viaveis,
            "solucoes": [s.to_dict() for s in self.solucoes],
        }
