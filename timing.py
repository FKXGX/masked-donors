"""Exploratory batch timings, including search and assignment, excluding model fit."""
import sys
import csv
from time import perf_counter as now
import numpy as np
from balance import predict, predict_schedule, probe_groups
from donors import pools
from experiment import prepare, masks, TASKS


def measure(task, directory):
    f, X, Q, y = prepare(task, directory, 11)
    rng = np.random.default_rng(970)
    M = dict(masks(f, Q, 11))['50']
    start = now()
    groups = probe_groups(f, X, rng)
    prep = now()-start

    def run(method):
        if method in ('balanced', 'grouped'):
            return predict(f, X, Q, M, rng, groups=groups if method == 'grouped' else None)
        ids = pools(X, Q, M)
        if method == 'independent':
            ranks = rng.permuted(np.broadcast_to(np.arange(32), (96,32)), axis=1)[:,:4]
            return predict_schedule(f, X, Q, M, ids, ranks)
        if method == 'shared':
            ids = ids[:,rng.permutation(32)[:4]]
        h = np.where(M[:,None], X[ids], Q[:,None])
        return f.predict_proba(h.reshape(-1, X.shape[1])).reshape(len(Q), ids.shape[1], -1).mean(1)

    methods = ['full','shared','independent','balanced','grouped']
    results = {m:[] for m in methods}
    for rep in range(8):
        for method in rng.permutation(methods):
            start = now()
            p = run(method)
            elapsed = now()-start
            if rep:
                results[method].append(elapsed)
            np.testing.assert_allclose(p.sum(1), 1)
    return dict(dataset=TASKS[task][0], rows=len(Q), probe_ms=1000*prep,
                **{m:1000*np.median(t) for m,t in results.items()})


if __name__ == '__main__':
    with open('timing.csv', 'w', newline='') as csvfile:
        for i, task in enumerate(TASKS):
            row = measure(task, sys.argv[1] if len(sys.argv)>1 else 'data')
            if i == 0:
                writer = csv.DictWriter(csvfile, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            print(row, flush=True)
