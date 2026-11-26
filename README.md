# Same Knowledge, Different Graph: Knowledge-Graph Foundation Models Are Not Schema-Invariant

Code, result files and analysis scripts for the paper of the same title (under double-blind review).
The paper asks one question: when the same facts are written in a different but equivalent graph
encoding, do knowledge-graph foundation models (KGFMs) still give the same answers?

The repository contains

* **SchemaShift**, a library of answer-preserving schema rewrites with a symbolic validator,
* an evaluation protocol that changes only the encoding of the background evidence and keeps
  queries, candidates and filters fixed,
* a **structural normalizer** that tries to undo mediator-style encodings without knowing how the
  graph was rewritten, with an edge-level audit of when it recovers the source graph exactly,
* adapters for four frozen backbones (ULTRA, MOTIF, TRIX, FLOCK),
* every result file behind the reported tables and figures, and the scripts that regenerate them.

## Method

1. A link-prediction query is asked on a graph in its original encoding.
2. The background facts are rewritten into an equivalent encoding. Under reification, for example,
   each fact becomes a new mediator node with a subject edge and an object edge, so the same
   evidence is now two hops away.
3. A frozen KGFM scores the query on both graphs.
4. Accuracy on the rewritten graph is compared with three references: the original graph, the same
   facts deleted, and the same facts replaced by structure-matched noise.
5. A structural normalizer collapses mediator patterns that pass a support test and a relation-purity
   test, and the model is scored again on the normalized graph.

The encodings covered by the study are renamed relations
(a control that must leave the answers unchanged), inverted relations, reified facts, and the
mediator ("CVT") layout that Freebase used before FB15k-237 collapsed it.

### Rewrites (`schema_shift/rewrites/`)

| View | Module | What changes |
|---|---|---|
| renamed (T0) | `permutation.py` | relation identifiers permuted; a hard control |
| inverted (T1) | `inverse.py` | every fact stored in the opposite direction, applied globally, with the query direction translated |
| reified (T2) | `reification.py` | each fact becomes a mediator node with two role edges; also a shared-role variant and depth 2 and 3 |
| path expansion (T3) | `path_expansion.py` | each fact becomes a two-edge path through a new node |
| mixed | `mixed.py` | different facts of one graph use different encodings |
| Freebase mediator | `freebase_cvt.py` | 144 of the 237 FB15k-237 relations expanded back to their Freebase mediator form |
| deleted, noise | `ablation.py` | the reference views: facts removed, or replaced by structure-matched random facts |

`schema_shift/validate/symbolic.py` checks that every rewrite preserves the answers of the evaluated
queries. `schema_shift/compose.py` composes rewrites.

### Normalizer (`baselines/`)

`baselines/canonicalization.py` is the baseline normalizer (Algorithm 1 of the paper). A candidate mediator pattern (a "key")
is collapsed when it occurs at least `s` times (support) and the relations involved are used for
that pattern in at least a fraction `tau` of their edges (purity). Defaults are `s = 2`,
`tau = 0.9`. It reads only the graph: it never sees which nodes a rewrite introduced.

`baselines/canonicalization_variants.py` restates the same algorithm with three purity rules:

| Variant | Purity numerator |
|---|---|
| A | edges whose mediator-side endpoint is a candidate of a support-qualified key; identical to the baseline normalizer, decision for decision; the two positions of a path key are pooled |
| B | edges whose mediator-side endpoint is any candidate |
| C | position-indexed purity: as A, with the two positions of a path key counted separately |

## Repository layout

```
schema_shift/     rewrites, graph container, validator, backbone adapters
baselines/        structural normalizer and its purity-rule variants
metrics/          cross-view consistency metrics
models/           training losses for the adaptation experiments
experiments/      one script per experiment (exp01 ... exp28), each with a docstring stating its design
scripts/          run scripts, aggregation, table and figure generation
tests/            unit tests for rewrites, normalizer and purity rules
results/          result files, generated tables and figures (see "Result files")
third_party/      patches for the backbone repositories (fetched by a script)
```

## Setup

All reported runs used one node with four 48 GB GPUs, Python 3.12, PyTorch 2.4.0 (CUDA 12.1), PyTorch
Geometric 2.6.1, torch-scatter 2.1.2 and torch-sparse 0.6.18, in fp32.

```bash
pip install -r requirements.txt          # install torch-scatter from the wheel index matching your torch build
bash scripts/setup_third_party.sh        # clones ULTRA, MOTIF, TRIX, FLOCK at pinned commits and applies two patches
(cd third_party/flock && bash install_walker.sh)   # only needed for the FLOCK experiments
source env.sh
python -m pytest -q tests                # 29 tests, CPU only, no data needed
```

The backbone repositories ship their own pretrained checkpoints; no model is trained to reproduce
the main results. The two patches (`third_party/patches/`) add an exact chunked implementation of
the fused sparse operation used by ULTRA and TRIX. `env.sh` selects it by default
(`SE_RSPMM_MODE=chunked`) because the compiled kernel failed on our GPU architecture; it matches the
kernel bit-for-bit on CoDExSmall.

## Datasets

All benchmark graphs are downloaded automatically by ULTRA's dataset loaders into
`third_party/ultra/kg-datasets/` the first time an experiment asks for them.

| Graph | Entities | Relations | Training edges | Test triples per fold | In pretraining mixture |
|---|---|---|---|---|---|
| CoDExSmall | 2,034 | 42 | 32,888 | full split | no |
| WN18RR | 40,943 | 11 | 86,835 | 600 | yes, all backbones |
| ConceptNet100k | 78,334 | 34 | 100,000 | full split | no |
| AristoV4 | 44,949 | 1,605 | 242,567 | 600 | no |
| FB15k-237 | 14,541 | 237 | 272,115 | 600 | yes, all backbones |
| DBpedia100k | 99,604 | 470 | 597,572 | 1,000 | no |
| YAGO3-10 | 123,182 | 37 | 1,079,040 | untouched-graph safety check only | no |
| Hetionet | 45,158 | 24 | 2,025,177 | 500 | no |

The caps are those of the main ULTRA diagnosis; other experiments state their cap in the result file
name. Results on WN18RR and FB15k-237 are transductive, not zero-shot. FB15k-237 also provides the
Freebase-style expansion (144 of its 237 relation names are collapsed mediator paths) and, through the
BetaE logical-query splits, the complex-query experiment with UltraQuery. WD50K statements supply an
externally defined encoding: Wikidata's statement nodes with qualifiers.

WD50K is not downloaded automatically. Take `train.txt`, `valid.txt` and `test.txt` from
`data/clean/wd50k/statements` of the StarE release (github.com/migalkin/StarE, commit `b294b9e2`,
CC BY 4.0) and place them in `data/wd50k_native/`.

## Evaluation settings

* **Task.** Filtered entity ranking for single-hop queries, head and tail prediction, with the
  released checkpoint of each backbone and no fine-tuning (ULTRA `ultra_3g`, MOTIF `motif_3g`, TRIX
  entity-prediction checkpoint, FLOCK entity checkpoint).
* **Context-only protocol.** The relations of a graph are split into 5 folds, balanced by test
  frequency by a deterministic rule that does not depend on the seed. In fold *k* every
  relation outside the fold is rewritten and the test triples whose relation is inside the fold are
  evaluated. The query relation therefore stays a plain edge type, the query stays one hop, and the
  union over folds is the whole test set.
* **Fixed across views.** Queries, candidate set (the entities of the source graph; nodes introduced
  by a rewrite are never candidates) and filter set are identical in every view of a fold.
* **Reference views.** Each fold also scores the *deleted* view (the rewritten relations removed)
  and the *noise* view (removed, then replaced by the same number of fact nodes wired to random
  entities). A fold where deletion does not hurt carries no schema question and is reported as such.
* **Subsampling.** At most `cap` test triples per fold, chosen as `randperm(seed + fold)[:cap]`;
  the cap and seed are in every result file name.
* **Metrics.**
  * MRR and Hits@10 under filtered ranking.
  * EVC: fraction of queries whose top-1 answer is the same as on the original view. Scoring the
    same graph twice with a deterministic model gives 0.999, which is the reference level.
  * NCD: `(EVC_null − EVC_view) / EVC_null`, where `EVC_null` is the agreement of the model with
    itself on the original view. It is 1 for deterministic models and below 1 for FLOCK, which
    samples random walks.
  * Schema cost ratio: `(MRR_orig − MRR_reified) / (MRR_orig − MRR_deleted)`. A value near 1 means
    re-encoding the evidence costs as much as deleting it.
  * Exact recovery: equality of the directed labeled edge sets of the normalized graph and the source
    graph, up to a relation bijection. Only the validator reads the rewrite's record of introduced
    nodes; the normalizer does not.
* **Seeds.** Seeds 0 and 1 fix the test subsample, the identifiers of introduced nodes, the
  mixed-schema assignment and the noise wiring. On full-split graphs a second seed reproduces the run.
* **Uncertainty.** Intervals in the main experiments are 95% paired bootstrap intervals over queries
  (10,000 resamples). The audit and robustness analyses resample test triples, keeping the head and
  tail query of a triple together. For FLOCK, 10 independent sampling replicates per view
  separate the effect of a rewrite from resampling noise.
* **Normalizer settings.** Default `s = 2`, `tau = 0.9`, single pass. The sensitivity grid is
  `s ∈ {1, 2, 3, 5}` × `tau ∈ {0, 0.5, 0.7, 0.9, 1}` × three stopping rules (single pass, cap of six
  passes, stop when a pass collapses fewer than 5% of the previous one). The defaults were chosen
  after the evaluation graphs had been inspected; the grid is a retrospective sensitivity analysis,
  not a selection on held-out graphs.

## Reproducing the results

Every experiment script writes JSON (and, for the paired runs, per-query predictions as `.pt`) under
`results/`. The stored files are the ones the tables were generated from, so the last step below can
be run without a GPU.

### 1. Diagnosis: do the backbones change their answers?

```bash
scripts/run_exp05.sh CoDExSmall 0 8                 # dataset, GPU, batch size: 5-fold context-only protocol
python experiments/exp05_kfold.py --dataset WN18RR --backbone trix --gpu 0
scripts/run_exp06.sh CoDExSmall 0 8                 # FLOCK under the same protocol
scripts/run_exp10.sh --gpu 0                        # FB15k-237 against the Freebase mediator layout
```

`exp01`–`exp03` are the fixed-query-set precursor, the inversion mechanism and the depth axis;
`exp20`–`exp24` cover complex queries, per-query rank migration, representation dumps, the purity
sweep and the relation pathway. Each docstring states the design and the output file; `--help` lists the options.

### 2. Remedies: normalization and adaptation

```bash
scripts/run_exp07.sh CoDExSmall 0 8     # normalizer on rewritten graphs (dataset, GPU, batch size)
scripts/run_exp09.sh --gpu 0            # safety on graphs nobody rewrote
scripts/run_exp12.sh --gpu 0            # cost of normalizing blindly
scripts/run_exp08.sh CoDExSmall 0       # view-specific fine-tuning (dataset, GPU)
scripts/run_exp11.sh --gpu 0            # schema-consistency objective against plain augmentation
python experiments/exp13_composition_ood.py --help                   # composed rewrites, held out
python experiments/exp18_consistent_conditioning_finetune.py --help
```

### 3. Audit of the normalizer and robustness of the conclusions

```bash
scripts/run_recovery_audit.sh default              # CPU: edge-level exact recovery, variants A and B, 8 graphs
scripts/run_recovery_audit.sh position_indexed     # CPU: the same instances with variant C
scripts/run_paired_eval.sh q1                      # GPU: sensitivity grid, MOTIF/TRIX, ConceptNet100k, WD50K
scripts/run_paired_eval.sh q2                      # GPU: DBpedia100k and AristoV4 backbones and grid
scripts/run_paired_eval.sh q3                      # GPU: variant C downstream, schema cost ratio reruns, FLOCK replicates
scripts/run_paired_eval.sh q4
```

The queues name GPUs 1 and 2 in their `--gpu` flags; edit them for your machine. `--mem-gb` caps the
size of one sparse chunk and can be lowered on smaller GPUs.

### 4. Tables and figures from stored results (no GPU)

```bash
python scripts/make_tables.py                    # results/metrics            -> results/tables/table_*.tex
python scripts/make_figures.py                   # results/metrics            -> results/figures/
python scripts/aggregate_recovery_audit.py       # results/recovery_audit*    -> exact_recovery.csv, summary.csv
python scripts/aggregate_paired_eval.py          # results/paired_eval, wikidata_statements -> results/aggregate/eval_pooled.csv
python scripts/schema_cost_ratio_intervals.py    # -> results/reporting/scr_intervals.json
python scripts/analyze_conceptnet_strata.py      # -> results/conceptnet_strata/   (needs ConceptNet100k downloaded)
python scripts/analyze_flock_replicates.py       # -> results/flock_replicates/*_analysis.json
python scripts/make_tables_audit.py              # -> results/tables/table_{exact_recovery,recovery_backbones,conceptnet,wikidata,flock_replicates}.tex
python scripts/make_figures_sensitivity.py       # -> results/figures/fig_sensitivity.{pdf,png}
```

No number in a generated table is typed by hand; each `.tex` file names its source in a leading
comment.

## Result files

| Folder | Content |
|---|---|
| `results/metrics/` | one JSON per run of `exp01`–`exp24`; dataset, checkpoint, cap and seed in the file name |
| `results/paired_eval/` | per-query ranks and top-1 answers (`.pt`) with run metadata (`.json`) from `exp26`. The trailing tag names the run group: `e2` backbones, `e3grid` sensitivity grid, `e5` ConceptNet100k, `e1c` variant C, `scr` schema cost ratio |
| `results/recovery_audit/`, `results/recovery_audit_position_indexed/` | one row per graph instance, setting and pass from `exp25`, plus aggregated CSVs |
| `results/flock_replicates/` | FLOCK replicate ranks and their analysis (`exp27`) |
| `results/wikidata_statements/` | WD50K runs (`exp28`) |
| `results/conceptnet_strata/`, `results/reporting/` | derived analyses |
| `results/aggregate/eval_pooled.csv` | pooled MRR, paired differences and EVC with intervals for every paired run |
| `results/tables/`, `results/figures/` | generated LaTeX tables and figures |
| `results/invalid/` | runs withdrawn because of a numerical fault, kept with an explanation; not used anywhere |

## Paper items and where they come from

| Paper item | Experiment | Result files |
|---|---|---|
| Table 1, Fig. 4: reification on six graphs | `exp05` | `results/metrics/*_kfold5_ultra_3g_*` |
| Tables 2, 6: MOTIF and TRIX | `exp05 --backbone` | `*_kfold5_{motif,trix}_*` |
| Table 7: Freebase-style expansion | `exp10` | `FB15k237_freebase_cvt_*` |
| Table 8, Fig. 7b: complex queries | `exp20` | `FB15k237LogicalQuery_schema_*` |
| Tables 9, 10: inversion and query conditioning | `exp02`, `exp18` | `*_inversion_mechanism_*`, `*_prop2_finetune_*` |
| Table 11, Fig. 8: FLOCK against ULTRA | `exp06` | `*_flock_kfold5_*` |
| Table 12: SchemaPetals | `exp15` | `schemapetals_*` |
| Table 13: learned objectives | `exp11` | `*_schematrain_*` |
| Table 14: view-specific fine-tuning | `exp08` | `*_viewtrain_*` |
| Tables 15, 16, Figs. 7a, 9: composition | `exp13` | `*_composition_*` |
| Tables 17–19: normalizer, blind against oracle, three backbones | `exp07` | `*_canon_kfold5_*` |
| Tables 20, 21: untouched graphs | `exp12`, `exp09` | `blind_canonicalization*`, `canon_safety*` |
| Table 22: additive against collapsing normalization | `exp14` | `*_shortcut_kfold5_*` |
| Table 23: cost | `exp16` | `efficiency*` |
| Fig. 5: rank displacement; Fig. 6: representations | `exp21`; `exp22`, `exp17` | `*_rankmigration_*`; `*_representations_*`, `*probe*` |
| Fig. 10: purity threshold, structural counts | `exp23` | `purity_sweep.json` |
| Tables 3, 24: edge-level audit | `exp25` | `results/recovery_audit*/` |
| Tables 3, 25, Fig. 11: recovery across backbones, threshold grid | `exp26` | `results/paired_eval/*_{e2,e3grid,e1c}.*` |
| Table 26: ConceptNet100k strata | `exp26`, `scripts/analyze_conceptnet_strata.py` | `results/paired_eval/*_e5.*`, `results/conceptnet_strata/` |
| Table 27: Wikidata statements | `exp28` | `results/wikidata_statements/` |
| Appendix G.7: schema cost ratio intervals | `exp26`, `scripts/schema_cost_ratio_intervals.py` | `results/paired_eval/*_scr.*`, `results/reporting/` |
| Table 28: FLOCK replicates | `exp27`, `scripts/analyze_flock_replicates.py` | `results/flock_replicates/` |

## Main findings

* Renaming leaves every number unchanged. Reification lowers ULTRA's MRR by 17–55% on six of seven
  graphs and changes its top-1 answer on 60–90% of queries; MOTIF and TRIX show similar sensitivity.
* Where deleting the rewritten facts hurts, re-encoding them costs 0.8–1.3 times as much MRR as
  deletion: schema cost ratio 0.98 [0.91, 1.05] on CoDExSmall, 0.82 [0.78, 0.86] on WN18RR and 1.31
  [1.25, 1.37] on DBpedia100k. On FB15k-237 the Freebase-style expansion costs about 17% relative MRR,
  three to four times the deletion cost.
* Sensitivity to global inversion has an identified cause, an asymmetry in ULTRA's query conditioning.
  Seeding the relation encoder at the relation that is read restores agreement to 0.999–1.000.
* FLOCK, at a reduced walk budget, loses less agreement relative to its own resampling level than
  ULTRA. At its published budget on CoDExSmall, reification still shifts its top-1 distribution beyond
  resampling (excess total variation +0.106 [+0.087, +0.125]; renaming +0.008 [−0.003, +0.019]). The
  published budgets for the larger graphs were not run.
* A consistency objective does not consistently improve on plain augmentation at the settings tested.
* Normalization often restores near-original predictions: at `s = 1` agreement is 0.998–1.000 for all
  three message-passing models, and at `s = 2` it is lower where single-occurrence mediators remain
  (0.91–0.97 for MOTIF on CoDExSmall, 0.94–0.96 for ULTRA on AristoV4).
* Near-original predictions do not mean an identical graph. The edge-level audit finds exact recovery
  on 44 of 148 rewritten instances at the default setting; all eight untouched graphs are unchanged.
  On path-shaped views the baseline normalizer treats some original entities as mediators, which
  position-indexed purity avoids. Composed path expansion is recovered by no rule.
* Agreement is flat for `tau` between 0.5 and 0.9 on three graphs. `tau = 0` fails on WN18RR and
  DBpedia100k and `tau = 1` fails on shared-role and mixed views.
* On WD50K in Wikidata's statement-node layout the normalizer recovers only part of the loss (MRR
  0.290 direct, 0.190 with statement nodes, 0.255 normalized); statements with qualifiers match
  neither motif.
* On ConceptNet100k reification raises MRR, but matched noise raises it almost as much and the gain is
  confined to high-degree answers. Our original-view value (0.061) is below the published 0.082 for a
  reason we have not found.

## Third-party code

ULTRA, MOTIF, TRIX and FLOCK are fetched from their public repositories at fixed commits by
`scripts/setup_third_party.sh` and remain under their own licenses. This repository contains only
our patches to two files of ULTRA and TRIX.
