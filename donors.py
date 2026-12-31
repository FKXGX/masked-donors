"""Balanced donor sampling for a frozen scikit-learn random forest."""
import numpy as np


def path_cache(forest, X):
    """Mean parent-to-child probability changes by split feature, donor and class."""
    n, d = X.shape
    c = len(forest.classes_)
    out = np.zeros((n, d, c))
    base = np.zeros(c)
    for estimator in forest.estimators_:
        tree = estimator.tree_
        prob = tree.value[:, 0, :]
        prob = prob / prob.sum(axis=1, keepdims=True)
        base += prob[0]
        parent = np.zeros(tree.node_count, dtype=int)
        branch = np.flatnonzero(tree.feature >= 0)
        for child in (tree.children_left, tree.children_right):
            parent[child[branch]] = branch
        row, child = estimator.decision_path(X).nonzero()
        row, child = row[child != 0], child[child != 0]
        par = parent[child]
        np.add.at(out, (row, tree.feature[par]), prob[child] - prob[par])
    return base / len(forest), out / len(forest)


def pools(X, Q, missing, k=32):
    """Euclidean nearest donors on standardized observed coordinates only."""
    a = (~missing).astype(float)
    q = np.where(missing, 0., Q)
    dist = a @ (X * X).T - 2 * q @ X.T
    return np.argsort(dist, axis=1, kind='stable')[:, :k]


def partition(proxy, m=4):
    """Recursively halve on the highest-variance coordinate, ties by pool order."""
    n, k, _ = proxy.shape
    if m < 1 or m & (m-1) or k % m:
        raise ValueError('m must be a power of two dividing k')
    ix = np.broadcast_to(np.arange(k), (n, 1, k))
    rows = np.arange(n)[:, None, None]
    while ix.shape[1] < m:
        values = proxy[rows, ix]
        axis = values.var(axis=2).argmax(axis=-1)
        score = np.take_along_axis(values, axis[:, :, None, None], axis=3)[..., 0]
        order = np.argsort(score, axis=-1, kind='stable')
        ix = np.take_along_axis(ix, order, axis=2).reshape(n, -1, ix.shape[2]//2)
    return ix


def masked_proxy(cache, ids, missing):
    return np.einsum('nkdc,nd->nkc', cache[ids], missing, optimize=False)


def predict(forest, X, cache, Q, missing, rng, k=32, m=4):
    """Return one randomized prediction per query. Supply standardized inputs."""
    if len(X) < k:
        raise ValueError("the donor set must contain at least k rows")
    ids = pools(X, Q, missing, k)
    blocks = partition(masked_proxy(cache, ids, missing), m)
    pos = rng.integers(k//m, size=(*blocks.shape[:2], 1))
    pick = np.take_along_axis(blocks, pos, axis=2)[..., 0]
    donor = X[np.take_along_axis(ids, pick, axis=1)]
    hybrids = np.where(missing[:, None], donor, Q[:, None])
    p = forest.predict_proba(hybrids.reshape(-1, X.shape[1]))
    return p.reshape(len(Q), m, -1).mean(axis=1)
