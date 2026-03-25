"""
Game loop: runs a single episode of the nightclub bouncer problem.
"""

from typing import Optional
from person import PersonDistribution, Constraint
from bouncer import Bouncer
from scenarios import Scenario


MAX_REJECTIONS = 20_000
VENUE_SIZE = 1_000


def run_episode(
    scenario: Scenario,
    confidence: float = 0.9999,
    verbose: bool = False,
    print_every: int = 200,
) -> dict:
    """
    Run one episode of the bouncer game for the given scenario.

    Returns a dict with:
      - rejected:           total rejections (the score; lower is better)
      - success:            True if venue was filled meeting all constraints
      - accepted:           number of people admitted (should be 1000)
      - constraint_counts:  dict of {attribute: count} at end
      - failure_reason:     None or a string explaining why the game failed
    """
    dist = scenario.make_distribution()
    bouncer = Bouncer(
        venue_size=VENUE_SIZE,
        constraints=scenario.constraints,
        distribution=dist,
        confidence=confidence,
    )

    arrivals = 0
    log_checkpoints = set(range(0, VENUE_SIZE + 1, print_every))

    while not bouncer.is_full() and not bouncer.is_over_rejection_limit():
        person = dist.sample_one()
        arrivals += 1
        bouncer.decide(person)

        if verbose and bouncer.accepted in log_checkpoints:
            log_checkpoints.discard(bouncer.accepted)
            print(f"  [{arrivals:>6} arrivals]  {bouncer.status_line()}")

    # Determine outcome
    if bouncer.is_full() and bouncer.constraints_met():
        success = True
        failure_reason = None
    elif bouncer.is_over_rejection_limit():
        success = False
        failure_reason = "Hit 20,000 rejection limit before filling venue"
    else:
        success = False
        # Diagnose which constraints failed
        unmet = [
            f"{c.attribute}: have {bouncer.counts[c.attribute]}, need {c.min_count(VENUE_SIZE)}"
            for c in scenario.constraints
            if bouncer.counts[c.attribute] < c.min_count(VENUE_SIZE)
        ]
        failure_reason = "Venue full but constraints unmet: " + "; ".join(unmet)

    return {
        "rejected": bouncer.rejected,
        "accepted": bouncer.accepted,
        "success": success,
        "failure_reason": failure_reason,
        "constraint_counts": dict(bouncer.counts),
        "arrivals": arrivals,
    }


def run_scenario(
    scenario: Scenario,
    n_trials: int = 200,
    confidence: float = 0.9999,
    verbose_first: bool = True,
) -> dict:
    """
    Run multiple trials and aggregate statistics.
    """
    print(scenario.summary())
    print()

    results = []
    for t in range(n_trials):
        v = verbose_first and (t == 0)
        r = run_episode(scenario, confidence=confidence, verbose=v)
        results.append(r)
        if v:
            tag = "SUCCESS" if r["success"] else f"FAILED: {r['failure_reason']}"
            print(f"  → {tag}  |  rejected={r['rejected']}\n")

    rejections = [r["rejected"] for r in results]
    successes  = [r["success"]  for r in results]

    import statistics
    agg = {
        "n_trials": n_trials,
        "success_rate": sum(successes) / n_trials,
        "rejections_mean": statistics.mean(rejections),
        "rejections_median": statistics.median(rejections),
        "rejections_min": min(rejections),
        "rejections_max": max(rejections),
        "rejections_stdev": statistics.stdev(rejections) if n_trials > 1 else 0,
    }
    return agg


def print_aggregate(name: str, agg: dict) -> None:
    print(f"{'─'*55}")
    print(f"  {name}")
    print(f"  Trials:        {agg['n_trials']}")
    print(f"  Success rate:  {agg['success_rate']*100:.1f}%")
    print(f"  Rejections:    mean={agg['rejections_mean']:.1f}"
          f"  median={agg['rejections_median']:.0f}"
          f"  min={agg['rejections_min']}"
          f"  max={agg['rejections_max']}"
          f"  σ={agg['rejections_stdev']:.1f}")
    print(f"{'─'*55}")
