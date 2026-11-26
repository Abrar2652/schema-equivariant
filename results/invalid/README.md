# Quarantined results — do not use

Files here were produced before `score_view` gained its finiteness guard. On large
reified graphs the chunked sparse op was given an element-count-blind chunk size
(2e6 edges x 512 columns = a 4 GB intermediate), which corrupted the CUDA index
kernels and returned non-finite scores. `compute_ranking` counts `pos_pred <= pred`
and `NaN <= NaN` is False, so every positive ranked first: MRR ~0.99 with EVC
exactly 0.000. Kept only as evidence of the failure mode.

- DBpedia100k_canon_kfold5_2motif_seed0_edgesetmatch.json: Experiment 7 run in which relation ids after canonicalization were recovered by exact edge-set matching; 86% of queries were wrongly dropped under the blind normaliser. Superseded by the kept-relation-map re-run.
