"""
Bouncer decision algorithm.

Core insight:
  Accept everyone UNLESS doing so would put us statistically at risk of
  failing a constraint before the venue fills.

Decision rule for each arriving person:
  For every constraint i that the person does NOT satisfy:
    After accepting this person:
      - slots_left drops by 1
      - need_i stays the same (person didn't help)
    Check: if we accepted this person and then tried to meet constraint i
    by selectively accepting all future type-i arrivals, what is the
    probability we would succeed?

    P(success for i) = P(Binomial(new_slots, p_i) >= need_i)

    If this probability < confidence_threshold, REJECT.

  If all constraints pass the check, ACCEPT.

Setting confidence_threshold = 0.9999 (≈ 3.7 sigma) gives a very safe
strategy that nearly eliminates constraint failures while keeping rejections
reasonably low.
"""

import math
from typing import Dict, List
from person import Constraint, PersonDistribution


def _binom_survival(n: int, p: float, k: int) -> float:
    """
    P(Binomial(n, p) >= k) using Normal approximation.
    Returns 1.0 if k <= 0, handles edge cases.
    """
    if k <= 0:
        return 1.0
    if n <= 0:
        return 0.0
    mu = n * p
    sigma2 = n * p * (1.0 - p)
    if sigma2 < 1e-12:
        # Degenerate: p≈0 or p≈1
        return 1.0 if mu >= k else 0.0
    # Continuity correction: P(X >= k) ≈ P(Z >= (k - 0.5 - mu)/sigma)
    z = (k - 0.5 - mu) / math.sqrt(sigma2)
    return _norm_sf(z)


def _norm_sf(z: float) -> float:
    """Survival function of the standard normal: P(Z >= z)."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


class Bouncer:
    def __init__(
        self,
        venue_size: int,
        constraints: List[Constraint],
        distribution: PersonDistribution,
        confidence: float = 0.01,
    ):
        """
        Args:
            venue_size:   Target number of people to admit (N).
            constraints:  List of minimum-fraction constraints.
            distribution: Arrival distribution (used for marginal probs).
            confidence:   Minimum acceptable probability of meeting each
                          constraint given the remaining slots, assuming
                          ALL future arrivals are accepted (passive estimate).
                          0.01 = reactive: only reject when we're measurably
                          behind (P < 1% of meeting constraint passively).
                          This is near-optimal because the algorithm is adaptive:
                          it catches up deficits by rejecting aggressively when needed.
                          Higher values → earlier/more rejections but lower risk.
        """
        self.N = venue_size
        self.constraints = constraints
        self.dist = distribution
        self.confidence = confidence

        self.accepted: int = 0
        self.rejected: int = 0
        self.counts: Dict[str, int] = {c.attribute: 0 for c in constraints}

    # ------------------------------------------------------------------ helpers

    @property
    def slots_left(self) -> int:
        return self.N - self.accepted

    def _need(self, c: Constraint) -> int:
        return max(0, c.min_count(self.N) - self.counts[c.attribute])

    # ------------------------------------------------------------------ decision

    def decide(self, person: Dict[str, bool]) -> bool:
        """
        Immediately decide whether to admit this person.
        Returns True (admit) or False (turn away).
        """
        if self.slots_left == 0:
            return False

        new_slots = self.slots_left - 1  # slots remaining IF we accept this person

        for c in self.constraints:
            has_attr = person.get(c.attribute, False)
            need = self._need(c)

            if need == 0:
                continue  # constraint already satisfied

            if has_attr:
                # Person directly helps this constraint; no risk added for it.
                # (need will decrease by 1 after accept, new_slots decreases by 1 too)
                continue

            # Person does NOT help constraint c.
            # After accepting: need stays, slots drop by 1.
            # Hard impossibility check
            if need > new_slots:
                self.rejected += 1
                return False

            # Statistical risk check
            p = self.dist.marginal_probs[c.attribute]
            if p <= 0:
                self.rejected += 1
                return False

            prob = _binom_survival(new_slots, p, need)
            if prob < self.confidence:
                # Accepting this person puts constraint i at unacceptable risk
                self.rejected += 1
                return False

        # All checks passed – admit
        self.accepted += 1
        for attr in self.counts:
            if person.get(attr, False):
                self.counts[attr] += 1
        return True

    # ------------------------------------------------------------------ state

    def is_full(self) -> bool:
        return self.accepted >= self.N

    def is_over_rejection_limit(self) -> bool:
        return self.rejected >= 20_000

    def constraints_met(self) -> bool:
        return all(
            self.counts[c.attribute] >= c.min_count(self.N)
            for c in self.constraints
        )

    def status_line(self) -> str:
        parts = [f"admitted={self.accepted}/{self.N}  rejected={self.rejected}"]
        for c in self.constraints:
            need = c.min_count(self.N)
            have = self.counts[c.attribute]
            parts.append(f"{c.attribute}:{have}/{need}")
        return "  ".join(parts)
