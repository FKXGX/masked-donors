"""Reconcile the stress test, primary run and timing summary."""
import csv
import numpy as np
from summarize import summary


def read(name):
    with open(name) as f:
        return list(csv.DictReader(f))


def compare():
    data = summary()['50']
    checks = read('stress.csv')
    assert len(checks) == 50
    for a,b in [('observed_bal','observed_ind'),('balanced','strat_ind'),
                ('strat_bal','strat_ind'),('strat_bal','balanced')]:
        values = []
        for name in sorted(set(r['dataset'] for r in checks)):
            rows = [r for r in checks if r['dataset']==name]
            assert len(rows)==5
            v = {k:np.mean([float(r[k]) for r in rows]) for k in rows[0] if k!='dataset'}
            for key in ('independent', 'balanced'):
                np.testing.assert_allclose(v[key],data[name][key],atol=1e-12)
            values.append(100*(1-v[a]/v[b]))
        print(a,b,'reductions',np.round(values,2),'mean',np.mean(values),'wins',sum(x>0 for x in values))
    print('all missing',sum(int(r['all_missing']) for r in checks))
    for k in ('strat_ind','strat_bal'):
        print(k,np.mean([float(r[k]) for r in checks]))
    for k in ('full','independent','shared'):
        ratios=[float(r[k])/float(r['balanced']) for r in read('timing.csv')]
        print(k,'median ratio',np.median(ratios),'balanced faster',sum(x>1 for x in ratios))


if __name__ == '__main__':
    compare()
