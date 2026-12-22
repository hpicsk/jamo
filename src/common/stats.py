"""The confidence-interval convention, in one place.

Every comparison the paper publishes is a paired 95% interval over
config.SEEDS whose variance also allows for the sampling of the evaluation
block types and for the titles of the evaluation crops (paired_interval below),
so every site that forms one needs the same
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


def title_jackknife(estimate, titles):
    """Delete-one-title jackknife variance of a statistic over the titles of an
    evaluation set. estimate(keep) returns the statistic computed on the
    evaluation cells for which the boolean mask keep is true; titles labels
    each cell with its title. A set that holds one title contributes no term."""
    import numpy as np
    titles = np.asarray(titles)
    names = np.unique(titles)
    if len(names) < 2:
        return 0.0
    th = np.array([estimate(titles != j) for j in names], dtype=float)
    return (len(names) - 1) / len(names) * float(((th - th.mean()) ** 2).sum())


def paired_interval(correct_a, correct_b, n, types, titles, weighting):
    """Paired 95% interval for the difference between recognizers a and b in
    one accuracy measure, allowing for the training seed, the sampling of the
    evaluation block types and the titles from which the evaluation crops come.

    The evaluation set is cut into cells, one for each block type and title.
    correct_a, correct_b: (seeds, cells) counts of exactly read crops, rows
    paired by seed. n: (cells,) crops per cell. types, titles: (cells,) labels.
    weighting: "type" weights every block type equally (1/C), "crop" weights a
    type by its share of the crops, so that each seed's mean difference is the
    measure's own difference for that seed.

    The variance of the mean difference is the sum of three terms: the variance
    across seeds of the per-seed differences over the seed count; the variance
    across block types of the seed-averaged per-type differences, weighted as
    the measure weights them; and the delete-one-title jackknife variance of the
    mean difference, which allows for the crops of one title being read alike.
    The terms overlap, so the sum errs wide, and t keeps the seed-count degrees
    of freedom, so the interval always contains the seed-only interval.
    Returns (diff, se, lo, hi).
    """
    import numpy as np
    ca = np.asarray(correct_a, dtype=float)
    cb = np.asarray(correct_b, dtype=float)
    n = np.asarray(n, dtype=float)
    types = np.asarray(types)
    assert ca.shape == cb.shape and ca.shape[1] == len(n) == len(types) == len(titles), (
        f"count arrays {ca.shape} and {cb.shape} do not pair with {len(n)} cells")
    assert weighting in ("type", "crop"), weighting

    def per_type(keep):
        """(seeds, types) differences of per-type accuracy on the kept cells,
        and the measure's weights over those types."""
        u, inv = np.unique(types[keep], return_inverse=True)
        nt = np.bincount(inv, weights=n[keep])
        d = np.stack([np.bincount(inv, weights=r, minlength=len(u))
                      for r in (ca - cb)[:, keep]]) / nt
        w = nt / nt.sum() if weighting == "crop" else np.full(len(u), 1 / len(u))
        return d, w

    d, w = per_type(np.ones(len(n), dtype=bool))
    per_seed = d @ w
    n_seeds, n_types = d.shape
    diff = float(per_seed.mean())
    v_seed = float(per_seed.var(ddof=1)) / n_seeds
    v_type = n_types / (n_types - 1) * float((w ** 2 * (d.mean(0) - diff) ** 2).sum())

    def estimate(keep):
        dk, wk = per_type(keep)
        return float((dk @ wk).mean())

    v_title = title_jackknife(estimate, titles)
    se = (v_seed + v_type + v_title) ** 0.5
    t = t_crit(n_seeds)
    return diff, se, diff - t * se, diff + t * se


def group_term(ca, cb, n, types, groups, weighting):
    """Delete-one-group jackknife variance of the mean difference of two
    recognizers, the fourth term of app:intervals. Arguments as
    paired_interval, with groups in place of titles: (cells,) labels of each
    cell's group (jamo_norm.obsolete_group)."""
    import numpy as np
    def estimate(keep):
        u, inv = np.unique(types[keep], return_inverse=True)
        nt = np.bincount(inv, weights=n[keep])
        d = np.stack([np.bincount(inv, weights=r, minlength=len(u))
                      for r in (ca - cb)[:, keep]]) / nt
        w = nt / nt.sum() if weighting == "crop" else np.full(len(u), 1 / len(u))
        return float((d @ w).mean())
    return title_jackknife(estimate, groups)
