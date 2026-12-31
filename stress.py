"""Post-plan comparisons at 50% masking. See paper for derivation."""
import csv
import sys
import numpy as np
from donors import pools, partition
from experiment import prepare, masks, TASKS, SEEDS


def stress(task, seed, directory):
    f, X, Q, y = prepare(task, directory, seed)
    miss = dict(masks(f, Q, seed))['50']
    ids = pools(X, Q, miss)
    strata = partition(f.predict_proba(X)[ids])
    rows = []
    for i in range(0, len(Q), 80):
        part = slice(i,i+80)
        h = np.where(miss[part,None], X[ids[part]], Q[part,None])
        n, k, d = h.shape
        g = np.stack([t.predict_proba(h.reshape(-1,d)).reshape(n,k,-1) for t in f.estimators_])
        a = g[:, np.arange(n)[:,None,None], strata[part]]
        t = len(g)
        # One draw from each of four strata, independently across strata.
        ind_s = a.var(axis=3).sum(axis=-1).mean(axis=(0,2))/(4*t)
        shared_s = a.mean(axis=0).var(axis=2).sum(axis=-1).mean(axis=1)/4
        bal_s = (t*ind_s-shared_s)/(t-1)
        ind = 28/124*g.var(axis=2).sum(-1).mean(axis=0)/t
        shared = 28/124*g.mean(axis=0).var(axis=1).sum(-1)
        bal = (t*ind-shared)/(t-1)
        rows.append(np.column_stack([ind_s,bal_s,ind,bal]))
    scores = np.vstack(rows)
    ok = ~miss.all(axis=1)
    return dict(dataset=TASKS[task][0], seed=seed, all_missing=int((~ok).sum()),
                strat_ind=scores[:,0].mean(), strat_bal=scores[:,1].mean(),
                independent=scores[:,2].mean(), balanced=scores[:,3].mean(),
                observed_ind=scores[ok,2].mean(), observed_bal=scores[ok,3].mean())


if __name__ == '__main__':
    with open('stress.csv','w',newline='') as out:
        writer=None
        for task in TASKS:
            for seed in SEEDS:
                row=stress(task,seed,sys.argv[1] if len(sys.argv)>1 else 'data')
                if writer is None:
                    writer=csv.DictWriter(out, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            out.flush()
            print(task, flush=True)
