"""Balanced donor assignment. All operations use a frozen random forest."""
import numpy as np
from donors import pools, partition


def probe_groups(forest, X, rng, width=8):
    """Group similar trees by a greedy approximation to equal-size clustering."""
    n, d = X.shape
    # 256 pseudoqueries, each with four random training donors. No labels.
    q = X[rng.integers(n, size=256)]
    donor = X[rng.integers(n, size=(256, 4))]
    mask = rng.random(q.shape) < .5
    h = np.where(mask[:, None], donor, q[:, None]).reshape(-1, d)
    p = np.stack([t.predict_proba(h) for t in forest.estimators_])
    p = p.reshape(len(p), 256, 4, -1)
    z = (p - p.mean(axis=2, keepdims=True)).reshape(len(p), -1)
    cov = z @ z.T
    np.fill_diagonal(cov, -np.inf)
    available = np.ones(len(p), bool)
    result = []
    while available.any():
        i, j = np.unravel_index(np.argmax(cov), cov.shape)
        block = [int(i), int(j)]
        available[block] = False
        while len(block) < width:
            score = cov[block].sum(axis=0)
            score[~available] = -np.inf
            block.append(int(score.argmax()))
            available[block[-1]] = False
        result.append(block)
        cov[block, :] = cov[:, block] = -np.inf
    return np.array(result)


def allocation(trees, k, m, rng, groups=None):
    """One batch schedule. Each row is a tree, each entry a donor rank."""
    if not (0 < m <= k and k % m == 0 and trees % (k//m) == 0):
        raise ValueError('m must divide k and k/m must divide the tree count')
    if groups is None:
        groups = rng.permutation(trees).reshape(-1, k//m)
    if groups.shape != (trees*m//k, k//m) or not np.array_equal(
            np.sort(groups.ravel()), np.arange(trees)):
        raise ValueError('groups must partition all trees at width k/m')
    out = np.empty((trees, m), int)
    for group in groups:
        out[group] = rng.permutation(k).reshape(-1, m)
    return out


def predict_schedule(forest, X, Q, missing, ids, schedule):
    """Evaluate only the assigned tree-donor pairs. Reuse rank sets across rows."""
    n, d = Q.shape
    out = np.zeros((n, len(forest.classes_)))
    for tree, ranks in zip(forest.estimators_, schedule, strict=True):
        donor = X[ids[:, ranks]]
        h = np.where(missing[:, None], donor, Q[:, None]).reshape(-1, d)
        out += tree.predict_proba(h).reshape(n, len(ranks), -1).mean(axis=1)
    return out / len(schedule)


def predict(forest, X, Q, missing, rng, k=32, m=4, groups=None):
    """X and Q must share train-only scaling. Q may have NaNs where missing."""
    if len(X) < k:
        raise ValueError('too few donors')
    ids = pools(X, Q, missing, k)
    schedule = allocation(len(forest.estimators_), k, m, rng, groups)
    return predict_schedule(forest, X, Q, missing, ids, schedule)


def exact_errors(g, groups, strata, m=4):
    """Exact conditional trace variances for g indexed by tree, row, donor, class."""
    t, n, k, c = g.shape
    factor = (k - m) / (m * (k - 1))
    mean_tree = g.mean(axis=0)
    shared = factor * mean_tree.var(axis=1).sum(axis=-1)
    independent = factor * g.var(axis=2).sum(axis=-1).mean(axis=0) / t
    balanced = (t * independent - shared) / (t - 1)
    width = k // m
    grouped_mean = g[groups].mean(axis=1)
    within = factor * grouped_mean.var(axis=2).sum(axis=-1).mean(axis=0)
    learned = (width * independent - within * width / t) / (width - 1)
    ordered = mean_tree[np.arange(n)[:, None, None], strata]
    stratified = ordered.var(axis=2).sum(axis=-1).mean(axis=1) / m
    return dict(shared=shared, stratified=stratified, independent=independent,
                balanced=balanced, grouped=learned)


def stratified_predict(forest, X, Q, missing, cached, rng, k=32, m=4, balanced=True):
    """Exploratory extension. cached = forest.predict_proba(X), computed offline."""
    t = len(forest.estimators_)
    if len(X) < k:
        raise ValueError('too few donors')
    ids = pools(X, Q, missing, k)
    blocks = partition(cached[ids], m)
    ordered = np.take_along_axis(ids, blocks.reshape(len(Q), k), axis=1)
    width = k//m
    if balanced:
        # Independent random tree grouping and donor shuffle inside each stratum.
        ranks = np.column_stack([allocation(t, width, 1, rng)[:, 0] + j*width
                                 for j in range(m)])
    else:
        ranks = rng.integers(width, size=(t, m)) + width*np.arange(m)
    return predict_schedule(forest, X, Q, missing, ordered, ranks)
