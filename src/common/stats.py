"""The confidence-interval convention, in one place.

Every comparison the paper publishes is a paired 95% interval over
config.SEEDS whose variance also allows for the sampling of the evaluation
block types (interval_both below), so every site that forms one needs the same
two-sided t_.975 at df = n - 1. aggregate_seeds.py held the table while four
other sites hardcoded its df = 4 entry, which is correct only while the seed
count is 5: adding or dropping a seed would have moved the aggregate and left
the generator and the assertion suite publishing intervals of the wrong width,
with nothing to catch it. The table lives here so a change to SEEDS reaches
every site that reports an interval.

Pure and config-free on purpose. The assertion suite forms its intervals
independently of gen_params.py (see that file's header), and sharing this
lookup does not weaken that: a t-table is not one of the quantities under test.
"""

# Two-sided t_.975 by degrees of freedom.
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
          6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def t_crit(n):
    """Two-sided t_.975 for n paired observations (df = n - 1)."""
    assert n - 1 in T_CRIT, (
        f"no tabulated t_.975 for n={n} (df={n - 1}); T_CRIT covers df "
        f"1-{max(T_CRIT)}, i.e. {min(T_CRIT) + 1}-{max(T_CRIT) + 1} seeds")
    return T_CRIT[n - 1]


def interval_both(acc_a, acc_b, weights):
    """Paired 95% interval for acc(a) - acc(b) that allows for both the training
    seed and the sampling of the evaluation block types.

    acc_a, acc_b: (seeds, types) arrays of per-type accuracy, rows paired by
    seed and columns by block type. weights: (types,) summing to one, 1/C for a
    type-averaged measure and n_c/N for a crop-weighted one, so that each seed's
    mean difference is the measure's own difference for that seed.

    The variance of the mean difference is the variance across seeds of the
    per-seed differences, divided by the seed count, plus the variance across
    block types of the seed-averaged per-type differences, weighted as the
    measure weights them. The seed-by-type interaction enters both terms, so
    the sum errs wide, and t keeps the seed-count degrees of freedom, so the
    interval always contains the seed-only interval. Returns (diff, se, lo, hi).
    """
    import numpy as np
    a = np.asarray(acc_a, dtype=float)
    b = np.asarray(acc_b, dtype=float)
    w = np.asarray(weights, dtype=float)
    assert a.shape == b.shape and a.shape[1] == len(w), (
        f"per-type arrays {a.shape} and {b.shape} do not pair with "
        f"{len(w)} weights")
    assert abs(w.sum() - 1) < 1e-9, f"weights sum to {w.sum()}, not one"
    d = a - b
    per_seed = d @ w
    n_seeds, n_types = d.shape
    diff = float(per_seed.mean())
    v_seed = float(per_seed.var(ddof=1)) / n_seeds
    dbar = d.mean(0)
    v_type = n_types / (n_types - 1) * float((w ** 2 * (dbar - diff) ** 2).sum())
    se = (v_seed + v_type) ** 0.5
    t = t_crit(n_seeds)
    return diff, se, diff - t * se, diff + t * se
