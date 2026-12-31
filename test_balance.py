"""Small-design enumeration plus an integration check with actual trees."""
import unittest
from itertools import combinations, product
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from balance import allocation, exact_errors, predict, probe_groups, stratified_predict
from donors import pools, partition


class Tests(unittest.TestCase):
    def test_exact(self):
        r = np.random.default_rng(515)
        g = r.dirichlet([.5, 1, 2], size=(4, 3, 4))
        target = g.mean(axis=(0, 2))
        pairs = list(combinations(range(4), 2))
        def evaluate(schedules):
            answers = []
            for schedule in schedules:
                answers.append(np.mean([g[t][:, list(ids)].mean(axis=1)
                                        for t, ids in enumerate(schedule)], axis=0))
            np.testing.assert_allclose(np.mean(answers, axis=0), target)
            return ((np.array(answers)-target)**2).sum(axis=-1).mean(axis=0)
        block = np.array([[0,1],[2,3]])
        exact = exact_errors(g, block, np.tile(block, (3,1,1)), 2)
        np.testing.assert_allclose(exact['shared'], evaluate([[p]*4 for p in pairs]))
        np.testing.assert_allclose(exact['independent'], evaluate(product(pairs, repeat=4)))
        np.testing.assert_allclose(exact['stratified'], evaluate([[p]*4 for p in product(*block)]))
        vals = []
        for mate in (1, 2, 3):
            order = [0, mate] + sorted({1, 2, 3}-{mate})
            def assign():
                for p, q in product(pairs, repeat=2):
                    a = [p, sorted(set(range(4))-set(p)), q, sorted(set(range(4))-set(q))]
                    yield [a[order.index(i)] for i in range(4)]
            vals.append(evaluate(assign()))
        np.testing.assert_allclose(exact['balanced'], np.mean(vals, axis=0))
        np.testing.assert_allclose(exact['grouped'], vals[0])

    def test_counterexample(self):
        g = np.array([[0,1],[1,0]], float)[:,None,:,None]
        g = np.concatenate((g, 1-g), axis=-1)
        v = exact_errors(g, np.array([[0,1]]), np.array([[[0,1]]]), m=1)
        self.assertGreater(v['balanced'][0], v['independent'][0])

    def test_predict(self):
        rng = np.random.default_rng(890)
        X = rng.normal(size=(90, 5))
        Q = rng.normal(size=(10, 5))
        mask = rng.random(Q.shape) < .5
        f = RandomForestClassifier(n_estimators=16, random_state=5).fit(X, X[:,0]>0)
        groups = probe_groups(f, X, rng)
        s = allocation(16, 32, 4, rng, groups)
        for b in groups:
            np.testing.assert_array_equal(np.sort(s[b].ravel()), np.arange(32))
        a = predict(f, X, np.where(mask, np.nan, Q), mask, np.random.default_rng(2))
        b = predict(f, X, Q, mask, np.random.default_rng(2))
        np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(a.sum(1), 1)
        np.testing.assert_allclose(predict(f, X, Q, mask*False, rng), f.predict_proba(Q))
        for balanced in (True, False):
            z = stratified_predict(f, X, Q, mask, f.predict_proba(X), rng, balanced=balanced)
            np.testing.assert_allclose(z.sum(1), 1)
            np.testing.assert_allclose(stratified_predict(f, X, Q, mask, f.predict_proba(X), rng,
                                                        m=32, balanced=balanced),
                                       predict(f, X, Q, mask, rng, m=32))
        ids = pools(X, Q, mask)
        h = np.where(mask[:,None], X[ids], Q[:,None])
        full = f.predict_proba(h.reshape(-1,5)).reshape(len(Q),32,-1).mean(1)
        np.testing.assert_allclose(predict(f, X, Q, mask, rng, m=32), full)
        self.assertEqual(partition(f.predict_proba(X)[ids]).shape, (10,4,8))


if __name__ == '__main__':
    unittest.main()
