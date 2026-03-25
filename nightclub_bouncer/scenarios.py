"""
Three nightclub scenarios of increasing difficulty.

Each scenario specifies:
  - Attributes people can have (binary)
  - Marginal arrival probabilities P(attr = 1)
  - Pairwise correlations between attributes
  - Constraints: minimum fraction of venue that must have each attribute

Difficulty is driven by how tight the constraints are relative to arrival rates,
and how much correlation complicates joint feasibility.
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from person import Constraint, PersonDistribution


@dataclass
class Scenario:
    name: str
    description: str
    attributes: List[str]
    marginal_probs: Dict[str, float]
    pairwise_corr: Dict[Tuple[str, str], float]
    constraints: List[Constraint]

    def make_distribution(self) -> PersonDistribution:
        return PersonDistribution(
            attributes=self.attributes,
            marginal_probs=self.marginal_probs,
            pairwise_corr=self.pairwise_corr,
        )

    def summary(self) -> str:
        lines = [
            f"=== {self.name} ===",
            self.description,
            "",
            "Arrival rates:",
        ]
        for a, p in self.marginal_probs.items():
            lines.append(f"  P({a}) = {p:.0%}")
        if self.pairwise_corr:
            lines.append("Correlations:")
            for (a, b), r in self.pairwise_corr.items():
                lines.append(f"  Corr({a}, {b}) = {r:+.2f}")
        lines.append("Constraints:")
        for c in self.constraints:
            lines.append(f"  {c}")
        # Compute slack for each constraint
        lines.append("Slack (arrival rate vs min fraction):")
        for c in self.constraints:
            p = self.marginal_probs[c.attribute]
            slack = p - c.min_fraction
            lines.append(f"  {c.attribute}: arrival {p:.0%}  min {c.min_fraction:.0%}"
                         f"  slack {slack:+.0%}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Scenario 1 – Easy
# ---------------------------------------------------------------------------
# Two attributes with generous slack. Constraints are comfortably below arrival
# rates. A bouncer who accepts everyone will naturally satisfy both constraints
# with very high probability → near-zero rejections needed.
# ---------------------------------------------------------------------------
SCENARIO_1 = Scenario(
    name="Scenario 1 – The Relaxed Door",
    description=(
        "Two attributes: berlin_local and all_black_outfit.\n"
        "Arrival rates exceed constraints by a comfortable margin.\n"
        "Low correlation. Near-zero rejections possible."
    ),
    attributes=["berlin_local", "all_black"],
    marginal_probs={
        "berlin_local": 0.47,   # 47% of arrivals are Berlin locals
        "all_black":    0.85,   # 85% arrive in all-black
    },
    pairwise_corr={
        ("berlin_local", "all_black"): 0.10,  # mild positive correlation
    },
    constraints=[
        Constraint("berlin_local", 0.40),   # need ≥ 40% locals  (need 400)
        Constraint("all_black",    0.80),   # need ≥ 80% all-black (need 800)
    ],
)


# ---------------------------------------------------------------------------
# Scenario 2 – Medium
# ---------------------------------------------------------------------------
# Three attributes with moderate slack but a meaningful negative correlation
# between two required groups (VIPs skew male; we also want ≥ 50% female).
# Bouncer must be selective when filling up to preserve female/VIP quotas.
# ---------------------------------------------------------------------------
SCENARIO_2 = Scenario(
    name="Scenario 2 – The Mixed Crowd",
    description=(
        "Three attributes: female, vip, all_black.\n"
        "Female and VIP have a negative correlation: VIPs skew male.\n"
        "Moderate constraints; bouncer needs light selection towards the end."
    ),
    attributes=["female", "vip", "all_black"],
    marginal_probs={
        "female":    0.52,   # 52% female arrivals
        "vip":       0.22,   # 22% VIP arrivals
        "all_black": 0.83,   # 83% arrive in all-black
    },
    pairwise_corr={
        ("female", "vip"):       -0.20,  # VIPs skew male
        ("female", "all_black"):  0.05,
        ("vip",    "all_black"):  0.15,
    },
    constraints=[
        Constraint("female",    0.50),  # need ≥ 50% female  (need 500)
        Constraint("vip",       0.18),  # need ≥ 18% VIP     (need 180)
        Constraint("all_black", 0.78),  # need ≥ 78% all-black (need 780)
    ],
)


# ---------------------------------------------------------------------------
# Scenario 3 – Hard
# ---------------------------------------------------------------------------
# Four attributes with tight constraints AND tricky correlations:
#   • young locals cluster together (positive corr)
#   • all_black and dressed_up are moderately negatively correlated
#     (people who dress "all black" rarely wear the flashy club attire coded
#     as "dressed_up" – they are different style groups)
# All four constraints are close to their respective arrival rates,
# leaving little room for "neutral" acceptances near the end.
# ---------------------------------------------------------------------------
SCENARIO_3 = Scenario(
    name="Scenario 3 – The Nightclub Bouncer's Nightmare",
    description=(
        "Four attributes: berlin_local, young (≤30), female, dressed_up.\n"
        "Multiple tight constraints; two groups are negatively correlated.\n"
        "Bouncer must juggle four quotas simultaneously."
    ),
    attributes=["berlin_local", "young", "female", "dressed_up"],
    marginal_probs={
        "berlin_local": 0.48,  # 48% locals
        "young":        0.44,  # 44% ≤30
        "female":       0.51,  # 51% female
        "dressed_up":   0.72,  # 72% dressed up
    },
    pairwise_corr={
        ("berlin_local", "young"):     0.25,   # young people cluster locally
        ("berlin_local", "female"):    0.00,
        ("berlin_local", "dressed_up"): 0.10,
        ("young",        "female"):    0.05,
        ("young",        "dressed_up"): -0.10,
        ("female",       "dressed_up"):  0.20,
    },
    constraints=[
        Constraint("berlin_local", 0.42),  # need ≥ 42%  (need 420)
        Constraint("young",        0.38),  # need ≥ 38%  (need 380)
        Constraint("female",       0.48),  # need ≥ 48%  (need 480)
        Constraint("dressed_up",   0.65),  # need ≥ 65%  (need 650)
    ],
)

ALL_SCENARIOS: List[Scenario] = [SCENARIO_1, SCENARIO_2, SCENARIO_3]
