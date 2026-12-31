# Balanced donor assignment for forests with missing inputs

[Read the paper](paper.pdf) · [Download the interactive demo](demo.html) · [Plan](PROTOCOL.md) · [Results](summary.csv)

When sensors fail, a random forest can borrow missing values from similar training examples. Trying every replacement in every tree is expensive. **What if the trees split the work?**

Group 96 trees into sets of eight. Each group shuffles the same 32 plausible replacements and deals four to each tree, without repeats. This covers all 32 replacements exactly twelve times across the forest. The method uses 384 tree evaluations per query. Evaluating all replacements uses 3,072.

## Result

At 50% independent feature masking, balancing reduced **expected squared sampling error by 32.4% on average** relative to giving each tree an independent sample of four distinct replacements. All ten tasks improved. The target is the forest's own average over 32 nearest-neighbor completions. A closer approximation need not solve the underlying prediction problem.

![Percent reduction in sampling error at 50 percent masking for all ten tasks](results.png)

| Method | Tree evaluations | Mean sampling error | Expected label Brier |
|---|---:|---:|---:|
| Same four donors across trees | 384 | 0.019682 | 0.332322 |
| Same four, stratified by cached scores | 384 | 0.005886 | 0.318526 |
| Independent samples per tree | 384 | 0.000655 | 0.313296 |
| Balanced assignment | 384 | 0.000455 | 0.313095 |
| Full average | 3,072 | 0 | 0.312641 |

The headline averages percentage changes within tasks. The table averages absolute errors. Lower is better in both columns. The **label benefit over independent sampling is small**. The target itself lost to mean filling on Sonar. In local Python timings the median full-to-balanced runtime ratio was only 1.11, with the full average faster on three tasks.

The [paper](paper.pdf) derives the exact variance difference. If trees respond in opposing ways, balancing can increase error. Open the downloaded [demo](demo.html) locally and choose **Opposite pairs** to see why. The toy votes are synthetic.

**Exploratory extension.** After the primary run we partitioned donors into four groups by cached forest predictions, then gave each tree one donor per group. Plain balancing beat independent stratified draws on only five tasks. Balancing *within* each stratum beat independent stratified draws on all ten, by 16.4% on average. This comparison needs independent replication.

## Reproduce

Tested with Python 3.12.14 on Linux. From the repository directory, run the following in a fresh virtual environment. The full run downloads public UCI archives into the local data directory. Existing CSV outputs are replaced when rerunning their scripts.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v
python experiment.py --quick --out smoke.csv
python experiment.py
python summarize.py
python stress.py
python timing.py
python checks.py
```

- [balance.py](balance.py) contains the actual limited-budget predictor, the optional grouping heuristic, the stratified extension and the analytical variance calculations. [donors.py](donors.py) includes neighbor search and exploratory path contributions.
- [results.csv](results.csv) contains 200 task × split × mask rows. The columns `clean`, `median`, `knn_mean`, `cached` and `full` are label Brier scores. The last five columns are exact expected sampling errors. Add each to `full` for its expected Brier. Evaluation enumerates all donor predictions offline. The deployed predictor visits only assigned pairs.
- [summary.csv](summary.csv) aggregates splits within each dataset. The Mean rows are unweighted across datasets. Ignore the averaged identifier and dimension columns in those rows. [stress.csv](stress.csv) and [timing.csv](timing.csv) contain follow-up results and median batch milliseconds. Timings depend on hardware and system load.
- [test_balance.py](test_balance.py) enumerates tiny assignments, checks a counterexample and tests the prediction code. [pilot.py](pilot.py) and [pilot2.py](pilot2.py) preserve development experiments on separate datasets.
- To rebuild the PDF and PNG from the recorded results, install `reportlab==4.4.9` and `pypdfium2==5.13.0`, set `NOTO_DIR` to a directory with Noto Sans Regular and Bold, Noto Serif Regular and Noto Sans Mono Regular TTFs, then run `python paper.py`. The prose describes the archived run and is static.

## Use the estimator

```python
import numpy as np
from balance import predict
from experiment import prepare, masks

forest, X, Q, _ = prepare(236, "data", 11)
missing = dict(masks(forest, Q, 11))["50"]
observed = np.where(missing, np.nan, Q)
probabilities = predict(forest, X, observed, missing,
                        np.random.default_rng(42), k=32, m=4)
print(probabilities[:3])
```

Use a fitted single-output scikit-learn random forest and a complete donor matrix in the same standardized feature space. The per-tree budget must divide the pool size, and the resulting group size must divide the number of trees. If all features are missing, ties select the first 32 donors. Each batch reuses one randomized schedule, which can correlate errors across queries. The optional probe grouping is implemented for groups of at least two trees of equal size.

## Data and scope

[UCI Machine Learning Repository](https://archive.ics.uci.edu/) tasks are linked below. No dataset rows, trained models or user data are bundled.

[Contraceptive Method Choice](https://archive.ics.uci.edu/dataset/30/contraceptive+method+choice) · [Ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere) · [Spambase](https://archive.ics.uci.edu/dataset/94/spambase) · [Landsat Satellite](https://archive.ics.uci.edu/dataset/146/statlog+landsat+satellite) · [Vehicle](https://archive.ics.uci.edu/dataset/149/statlog+vehicle+silhouettes) · [Sonar](https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks) · [MAGIC Gamma Telescope](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope) · [Wine Quality, red subset](https://archive.ics.uci.edu/dataset/186/wine+quality) · [Seeds](https://archive.ics.uci.edu/dataset/236/seeds) · [Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication)

This is an AI-generated research note produced by Codex with multiple agents. It has not been peer reviewed. The evaluation plan was recorded locally, with no external preregistration. The study uses simulated loss and one forest configuration. It does not establish historical priority, a general accuracy improvement, or suitability for consequential deployment. Related work and references are in the paper.
