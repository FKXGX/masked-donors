"""Run from the repository root. See README for the full protocol."""
import argparse
import csv
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from datasets_uci import TASKS, load
from donors import pools, partition
from balance import probe_groups, exact_errors

SEEDS = [11, 23, 47, 83, 131]


def prepare(task, data, seed):
    x, y = load(task, data)
    tr, te = train_test_split(np.arange(len(y)), test_size=.3, stratify=y, random_state=seed)
    tr, te = tr[:3000], te[:500]
    scale = StandardScaler().fit(x[tr])
    X, Q = scale.transform(x[tr]), scale.transform(x[te])
    forest = RandomForestClassifier(n_estimators=96, random_state=seed).fit(X, y[tr])
    assert np.array_equal(forest.classes_, np.unique(y))
    return forest, X, Q, np.eye(len(forest.classes_))[y[te]]


def masks(forest, Q, seed):
    u = np.random.default_rng(seed+100).random(Q.shape)
    for rate in [25, 50, 75]:
        yield str(rate), u < rate/100
    miss = np.zeros_like(Q, bool)
    miss[:, np.argsort(-forest.feature_importances_)[:int(np.ceil(Q.shape[1]/4))]] = True
    yield 'top', miss


def brier(p, y):
    return ((p-y)**2).sum(axis=1)


def experiment(task, data, seed):
    forest, X, Q, y = prepare(task, data, seed)
    groups = probe_groups(forest, X, np.random.default_rng(seed+200))
    train_p = forest.predict_proba(X)
    med = np.median(X, axis=0)
    clean = brier(forest.predict_proba(Q), y).mean()
    for condition, mask in masks(forest, Q, seed):
        ids = pools(X, Q, mask)
        scores = dict(clean=clean,
                      median=brier(forest.predict_proba(np.where(mask, med, Q)), y).mean(),
                      knn_mean=brier(forest.predict_proba(np.where(mask, X[ids].mean(1), Q)), y).mean(),
                      cached=brier(train_p[ids].mean(1), y).mean())
        totals = []
        for start in range(0, len(Q), 100):
            sl = slice(start, start+100)
            h = np.where(mask[sl, None], X[ids[sl]], Q[sl, None])
            n, k, d = h.shape
            flat = h.reshape(-1, d)
            g = np.stack([t.predict_proba(flat).reshape(n, k, -1) for t in forest.estimators_])
            strata = partition(train_p[ids[sl]])
            errs = exact_errors(g, groups, strata)
            assert all(a.min() > -1e-12 for a in errs.values())
            totals.append(dict(full=brier(g.mean(axis=(0, 2)), y[sl]), **errs))
        scores.update({key: np.concatenate([r[key] for r in totals]).mean() for key in totals[0]})
        yield dict(dataset=TASKS[task][0], uci=task, seed=seed, condition=condition,
                   train=len(X), test=len(Q), features=X.shape[1], classes=y.shape[1], **scores)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data')
    p.add_argument('--out', default='results.csv')
    p.add_argument('--quick', action='store_true')
    args = p.parse_args()
    start = time.monotonic()
    with open(args.out, 'w', newline='') as stream:
        writer = None
        for task in ([236] if args.quick else TASKS):
            for seed in (SEEDS[:1] if args.quick else SEEDS):
                for row in experiment(task, args.data, seed):
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                stream.flush()
                print(task, seed, round(time.monotonic()-start, 1), flush=True)
