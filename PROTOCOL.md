# Evaluation plan written before running the ten benchmark tasks

Exploration used scikit-learn Digits, Breast Cancer and Wine (scripts pilot.py
and pilot2.py). The development runs suggested varying which donors each tree
uses is more effective than stratifying a shared draw. Wine Quality below is
a different task from Wine. This is a local plan, not a public preregistration.

Main hypothesis: for a fixed 32-neighbor joint-imputation target, randomly
partitioning 96 frozen trees into groups of 8 and giving the 8 trees disjoint
sets of 4 donors reduces expected squared deviation from the target versus
independent per-tree draws of 4 distinct donors. Primary comparison uses
50% independent entry masking. Count wins and report the mean of within-task
relative reductions, averaging errors across rows and then seeds before
taking ratios. Two-sided exact sign test on task directions, descriptive
given non-random task selection. Also report label Brier score.

Secondary hypothesis: grouping trees by estimated agreement of donor effects
on training probes beats random grouping. Report shared uniform draws, cached
forest-score stratification, independent sampling and exact full average.
Additional conditions: independent loss at 25/75%, highest-importance
quarter of columns absent. Include point imputation and a clean reference
for context. No test tuning.

UCI IDs 30, 52, 94, 146, 149, 151, 159, 186 (red), 236 and 267. Deduplicate
feature vectors before splits. Random stratified 70/30 splits, seeds 11, 23,
47, 83, 131. Cap train at 3000 and test at 500 by seeded subsampling.
Use numeric columns as stored, standardize on train, retrieve by observed
Euclidean distance. Default scikit-learn random forest with 96 trees.
No claim of a representative meta-population or an optimal imputation target.
