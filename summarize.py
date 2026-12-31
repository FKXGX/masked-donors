"""Aggregate with equal task weight, preserving paired treatment comparisons."""
import csv
import numpy as np
from scipy.stats import binomtest


def summary(path='results.csv'):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len(set((r['dataset'], r['seed'], r['condition']) for r in rows))==200
    output = {}
    for cond in ('25','50','75','top'):
        cells = {}
        for task in sorted(set(r['dataset'] for r in rows)):
            part = [r for r in rows if r['condition']==cond and r['dataset']==task]
            assert len(part)==5
            v = {k:np.mean([float(r[k]) for r in part]) for k in part[0]
                 if k not in ('dataset','condition','seed')}
            for a,b in [('balanced','independent'),('grouped','balanced'),
                        ('balanced','shared'),('balanced','stratified')]:
                v[a+'_vs_'+b] = 100*(1-v[a]/v[b])
            for m in ('shared','independent','stratified','balanced','grouped'):
                v[m+'_brier'] = v['full']+v[m]
            cells[task] = v
        cells['Mean'] = {k:np.mean([v[k] for v in cells.values()]) for k in v}
        output[cond] = cells
    return output


if __name__=='__main__':
    data=summary()
    with open('summary.csv','w', newline='') as out:
        writer=csv.DictWriter(out,fieldnames=['condition','dataset',*data['50']['Mean']])
        writer.writeheader()
        for c, cells in data.items():
            for task,v in cells.items():
                writer.writerow(dict(condition=c,dataset=task,**v))
            print(c,' '.join(f'{k}={v:.7g}' for k,v in cells['Mean'].items() if k not in ('uci','train','test','classes','features')))
            for key in ('balanced_vs_independent','grouped_vs_balanced'):
                a=np.array([v[key] for t,v in cells.items() if t!='Mean'])
                print(key, np.round(a,2), binomtest((a>0).sum(), (a!=0).sum()).pvalue)
