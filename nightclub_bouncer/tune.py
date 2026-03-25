"""
Tune the safety parameter for each scenario.

Sweeps safety over a grid and picks the value that minimises mean rejections
while keeping success rate == 100%.
"""

import sys
from scenarios import ALL_SCENARIOS
from game import run_scenario, print_aggregate


def tune_safety(scenario, candidates, n_trials=300):
    print(f"\n{'='*60}")
    print(f"Tuning safety for: {scenario.name}")
    print(f"{'='*60}")
    best = None
    for s in candidates:
        agg = run_scenario(scenario, n_trials=n_trials, safety=s, verbose_first=False)
        tag = f"safety={s:.2f}"
        sr  = agg['success_rate']
        rej = agg['rejections_mean']
        print(f"  {tag}  success={sr*100:.1f}%  mean_rejections={rej:.1f}")
        if sr == 1.0 and (best is None or rej < best[1]):
            best = (s, rej)
    if best:
        print(f"\n  ★ Best: safety={best[0]:.2f}  mean_rejections={best[1]:.1f}")
    else:
        print("\n  ★ No fully reliable safety value found; increase grid or sample size.")
    return best[0] if best else candidates[-1]


if __name__ == "__main__":
    CANDIDATES = [1.0, 1.05, 1.10, 1.15, 1.20, 1.30, 1.50, 2.0]
    best_safeties = []
    for sc in ALL_SCENARIOS:
        best = tune_safety(sc, CANDIDATES, n_trials=300)
        best_safeties.append(best)
    print("\n\nSummary of best safety values per scenario:")
    for sc, s in zip(ALL_SCENARIOS, best_safeties):
        print(f"  {sc.name[:40]:40s}  safety={s:.2f}")
