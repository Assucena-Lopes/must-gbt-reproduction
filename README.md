# Shared gradient boosted trees for multi-label classification on data streams

This repository contains the implementation of MuSt-GBT, the integrations of the eight compared methods and of BR-SGBT, the data scripts, the original run records and the analysis code used for the experiments of the article.

## Contents

| Path | Content |
|---|---|
| `mlstream/mo_tree.py` | MuSt-GBT (`StreamingGBDTMO`) and its one-booster-per-label variant (`BRStreamingGBDT`) |
| `mlstream/br_vec.py` | The one-booster-per-label variant computed with the trees of each boosting step in common arrays (`BRVecGBDT`), with the same scores |
| `mlstream/models.py` | Construction of every model from its name; BR wrappers of River learners; MLHAT wrapper |
| `mlstream/moa_bridge.py`, `java/bridge/` | Runs of MLSAMPkNN, ARkNN, BR-SGBT and the MOA versions of BR-ARF, BR-SRP and BR-LevBag in MOA |
| `mlstream/batch_xgb.py` | Batch reference: multi-output XGBoost retrained on a sliding window |
| `mlstream/decision.py` | Online decision rules applied to the saved scores |
| `mlstream/mlbels.py` | Runs of ML-BELS with the code of its authors |
| `mlstream/evaluate.py` | Prequential evaluation, resource limits, measures, trivial predictors |
| `mlstream/data.py`, `moa_streams.py`, `pubmed.py`, `arxiv.py`, `streams.py` | Datasets and streams |
| `experiments/config.py` | Streams, seeds, grids, selected configurations, ablation variants, limits |
| `experiments/run.py` | Runs of (stream, model, seed) triples |
| `experiments/launch.py` | All runs of one experiment |
| `analysis/` | Tables, figures and numbers of the article from run records |
| `records/` | Original run records |
| `data/` | Checksums of the real datasets; the two text streams |
| `patches/` | Changes applied to two external repositories |
| `setup.sh` | Download of MOA and of the external code; build of the Java classes |
| `LICENSE` | License of the code |

## Requirements

- macOS or Linux with bash, curl, unzip and git 2.27 or later.
- Python 3.11 and the packages in `requirements.txt` (XGBoost is used only by the batch reference).
- A Java Development Kit (`javac` and `java`).
- About 6.7 GB of disk for a clone of the repository (3.3 GB of files and 3.1 GB of git history; `git clone --depth 1` skips the history), the external code and the real datasets, 0.5 GB for the Python environment and 0.9 GB for the synthetic streams, which are generated only when runs are made.

The records were produced with Python 3.11.9, OpenJDK 24.0.2 (Temurin) and MOA 2024.07.0.

## Installation

```
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./setup.sh
```

`setup.sh` downloads MOA 2024.07.0 and checks its SHA-256, clones the following repositories at fixed commits into `external/`, applies the two patches and compiles the Java classes into `build/classes/`.

| Method | Repository | Commit | Patch |
|---|---|---|---|
| MLHAT | github.com/aestebant/mlhat | `8578941fcae1f9d55e95d6bc41b771a171a9c48d` | `mlhat_import.patch`: imports a node class from the repository instead of from River |
| ML-BELS | github.com/sepehrbakhshi/ML-BELS | `ac64ce7ca91b265c946ebf88b17baa42c4480aa5` | `mlbels_numpy2.patch`: `np.mat` replaced by `np.asmatrix`, removed in NumPy 2 |
| MLSAMPkNN | github.com/canoalberto/MLSAMPkNN | `a238e408b5c7a1fb34050fa47137255699f3a265` | none |
| ARkNN | github.com/canoalberto/ARkNN | `5c630af02464853ea9da11567a267e4042559c71` | none |

BR-ARF, BR-SRP, BR-LevBag and BR-LR use River 0.26.1, and BR-SGBT uses `meta.StreamingGradientBoostedTrees` of MOA 2024.07.0 inside `multitarget.BasicMultiLabelLearner`.

All commands below run from the repository root with the environment active.

## Data

| Streams | Source | How they are obtained |
|---|---|---|
| 5 RBF and 9 Part streams; 4 synthetic tuning streams; the scaling streams; 2 streams with four concepts (`moa_*`) | MOA 2024.07.0 generators, specified in `mlstream/moa_streams.py` | Generated on first use and cached in `data/moa/` |
| 15 real datasets of the evaluation and 9 real tuning datasets | OpenML (`emotions`, `enron`, `scene`, `yeast`, `birds`, `genbase`, `image`, `langlog`, `slashdot`; data ids in `mlstream/data.py`) and the multi-label repository of the KDIS group of the University of Córdoba (MEKA files of the other 15) | Downloaded on first use into `data/raw/` and converted into `data/processed/` |
| PubMed and arXiv-CS text streams | PubMed records retrieved through NCBI E-utilities with MeSH 2026; arXiv metadata snapshot `librarian-bots/arxiv-metadata-snapshot` on Hugging Face, revision `5071ce89fe1da64b9d51284b44b924412cd044b7` | Processed files in `data/text/` |

The real datasets are not redistributed. The following command downloads all 24 and compares their arrays with the SHA-256 digests in `data/checksums.csv`:

```
python -m mlstream.data
```

Each line reports the dataset size and `ok` or `MISMATCH`. The availability and terms of each file are those of OpenML and of the KDIS repository.

Five real datasets keep their file order, which is temporal (`medical_ord`, `slashdot_ord`, `ohsumed_ord`, `20ng_ord`, `tmc2007_ord`); the other ten are permuted with the seed of the run (`mlstream/streams.py`).

The text streams contain hashed TF-IDF features (1,024 dimensions), labels, identifiers and dates, and no text. The PubMed labels are disease branches of MeSH plus the COVID-19 descriptor; the arXiv-CS labels are the `cs.*` categories. They can be rebuilt with:

```
python -m mlstream.arxiv
python -m mlstream.pubmed
```

The first downloads the 11 parquet files of the arXiv snapshot. The second downloads the MeSH 2026 descriptors and fetches from NCBI the records listed in `data/text/pubmed_ids.json.gz`, the identifiers returned by the search of `mlstream/pubmed.py` on 8 October 2026; PubMed records may be revised after that date. The rebuilt files are written to `data/raw/arxiv/` and `data/raw/pubmed/`, and the runs read only `data/text/`. PubMed data are subject to the terms of the National Library of Medicine, and arXiv metadata are distributed by arXiv under CC0 1.0.

## Reproducing the tables and figures from the records

```
python -m analysis
```

This reads `records/runs/`, computes every measure from the saved scores under the decision threshold of 0.5 (and, for Tables 22 to 25, under the other decision rules) and writes:

- `outputs/tables/*.tex`, with the file names of the tables of the article;
- `outputs/figures/Fig2.pdf` to `Fig5.pdf`, with the file names of the figures of the article (Fig. 1 is a diagram drawn in the manuscript);
- `outputs/numbers.txt`, with the values quoted in the text: ranks, wins, Friedman, Nemenyi and Holm-adjusted Wilcoxon results, the 23 datasets on which all methods finish, DNF counts and their causes, cost ratios, switch points of the sketch, the tuning selection, the comparisons on other units, the two versions of the sketch policy, the MOA ensembles, the decision rules, the batch reference, the ranks by prevalence band, the labels that do not drift, the streams with four concepts, the roots-only control, the vectorised booster per label and the checks of the server runs.

The table and figure numbers below are those of the manuscript of 25 December 2026. On an Apple M3 the full analysis takes about 75 minutes with four processes (4.1 hours of CPU time), most of it in `rules`, which applies the online decision rules to every saved score matrix, and in `main` and `earlier`, which read the scores of the two evaluation rounds. A subset is computed with `--only`:

| Part | Outputs | Article |
|---|---|---|
| `main` | `tab_main`, `tab_groups`, `tab_app_families`, `tab_app_groups_ex`, `tab_app_groups_ham`, `tab_app_macro`, `tab_app_micro`, `tab_app_hamming`, `Fig3` | Tables 2, 3, 11, 12, 13 and 28 to 31, Fig. 3, Sects. 5.1 and 5.2, Appendices D, E, F, K and M |
| `earlier` | `tab_app_sketch` | Table 8, Sect. 4.5, Appendix A |
| `sgbt` | `tab_app_sgbt`, `tab_app_k10` | Tables 18 and 19, Sect. 5.6, Appendix I |
| `ablation` | `tab_ablation`, `tab_app_ablnothr` | Tables 4 and 24 (Holm correction over the five variants of each regime; the dense initial predictor alone is tested separately), Sect. 5.3, Appendices G and K |
| `decomposition` | `tab_app_seqabl` | Table 25, Appendix K |
| `roots` | numbers | Appendix K |
| `sharing` | `tab_app_sharecost` | Table 16, Appendix G |
| `vectorized` | numbers | Abstract, Sects. 5.3 and 6, Appendix G (paragraph after Table 16) |
| `labels` | numbers | Appendices F and H |
| `cost` | `tab_cost`, `Fig2`, `Fig4` | Table 14, Figs. 2 and 4, Sect. 5.4, Appendix G |
| `scale` | `tab_app_scale` | Table 15, Fig. 2, Sect. 5.4, Appendix G |
| `drift` | `tab_drift`, `Fig5` | Table 17, Fig. 5, Sect. 5.5, Appendix H |
| `sensitivity` | `tab_app_sens_dense`, `tab_app_sens_sparse` | Tables 20 and 21, Appendix J |
| `tuning` | numbers | Tables 6 and 7, Sect. 4.3 |
| `datasets` | numbers | Tables 1 and 9, Appendix C |
| `validation` | `tab_valid` | Table 10, Appendix D |
| `rules` | `tab_app_rules`, `tab_app_bestt` | Tables 22 and 23, Appendix K |
| `batch` | `tab_app_batch`, `tab_app_batchk10` | Tables 26 and 27, Appendix L |

Selecting `sgbt`, `cost`, `drift`, `earlier`, `rules` or `batch` also computes `main`, on which they depend, and `batch` also computes `rules`; `--workers` sets the number of processes of `rules`, `roots`, `labels` and `decomposition`. `datasets` reads the real datasets, which are downloaded if absent, and `validation` reads the published per-dataset results of MLHAT in `external/mlhat/` and reruns ML-BELS on the validation datasets when its scores are absent.

## Running the experiments

One run of MuSt-GBT with the dense configuration on yeast, permutation 2:

```
python -m experiments.run --streams yeast --models sGBDT-MO-g10-d0.05-l1-s40-NBinit-NBplatt-K8-mf100-D10-Anone-Kmem1750 --seeds 2
```

It writes `runs/single/yeast__sGBDT-MO-g10-d0.05-l1-s40-NBinit-NBplatt-K8-mf100-D10-Anone-Kmem1750__s2.json` and the scores in `runs/single/scores/`; the original record is the file of the same name in `records/runs/frozen/`. The measures in `overall` and the scores are the same; the times differ with the machine.

`experiments/run.py` accepts several streams, models and seeds, `--workers` for parallel runs, `--max-hours` for the CPU limit and `--out` for the folder. Model names are those of `experiments/config.py`.

The runs of each experiment of the article are started with:

```
python -m experiments.launch <experiment>
```

| Experiment | Runs | Folder | CPU time of the finished runs in the records |
|---|---|---|---|
| `tuning` | 8 sampled configurations per method and the 8 configurations of BR-SGBT, 13 tuning streams, seeds 101 and 102 | `runs/tuning`, `runs/sgbt_tuning` | 186 h and 12 h |
| `evaluation` | 9 methods, 31 datasets, all seeds (1,026 runs) | `runs/evaluation` | 431 h |
| `earlier` | dense configuration of the first evaluation round, 21 dense datasets | `runs/evaluation` | 1 h |
| `sgbt` | BR-SGBT, 31 datasets, seeds 1 to 4 | `runs/sgbt_evaluation` | 9 h |
| `ablation` | 5 variants on the 21 dense datasets, 5 variants on the 10 sparse datasets, initial predictor alone on the dense datasets | `runs/ablation`, `runs/ablation_sparse` | 9 h |
| `roots_only` | 40 trees that never split (`-D0`), 31 datasets, all seeds | `runs/roots_only` | 1.4 h |
| `decomposition_tuning` | parallel trees (`-Par`) on the 9 dense tuning streams, seeds 101 and 102, and the scale of their sum selected on them | `runs/decomposition_tuning` | 0.2 h (server) |
| `decomposition` | MuSt-GBT, parallel trees and bagging on the 21 dense datasets, with the initial predictor and the sum of the trees saved for every instance, and the scores of boosting and bagging | `runs/decomposition` | 4.4 h (server) |
| `timing` | ablation variants, isolated runs on 3 datasets | `runs/timing` | 0.2 h |
| `cost` | 10 methods, 6 datasets, three repetitions, isolated runs | `runs/cost_r1` to `runs/cost_r3` | 35 h |
| `scaling` | 10 methods, 10 to 200 labels from one generator with 20 features, isolated runs | `runs/scaling` | 16 h |
| `learnability` | a random forest per label on half of each stream: 4 synthetic dense tuning streams (seeds 101 and 102) and 11 candidate scaling streams | `runs/learnability` | not recorded |
| `scale_learnable` | 10 methods and the three MOA ensembles, 10 to 100 labels with two features per label; 10 methods, 10 labels with 50 to 200 features; 10 methods and the MOA ensembles, 50 of the 100 labels; isolated runs | `runs/scale_learnable` | 39 h |
| `sensitivity` | one hyperparameter at a time around the selected configurations, tuning streams | `runs/sensitivity` | 5 h |
| `validation` | integrations on the datasets of the published comparisons | `runs/validation` | 0.2 h |
| `batch_tuning` | batch reference, 8 configurations drawn from a grid of 48, 13 tuning streams, seeds 101 and 102 | `runs/batch_tuning` | 6.1 h |
| `batch` | batch reference, selected configuration, 31 datasets; seed 1 only where the data do not depend on the seed | `runs/batch` | 22 h |
| `moa_tuning` | MOA versions of BR-ARF, BR-SRP and BR-LevBag with the configurations selected in River, 13 tuning streams | `runs/moa_tuning` | 15 h |
| `moa_cost` | the same three ensembles in MOA, 6 datasets, three repetitions, isolated runs | `runs/moa_cost_r1` to `runs/moa_cost_r3` | 6.7 h |
| `per_label_server` | one booster per label on the 9 Part streams, seeds 1 to 4, limits of 8,000 MB and 18.3 h, and on mediamill, seeds 2 to 4, limits of 64,000 MB and 18.3 h | `runs/per_label_server` | 25 h (server) |
| `per_label_cost` | MuSt-GBT and one booster per label, 11 dense datasets, three repetitions, isolated runs | `runs/per_label_cost_r1` to `runs/per_label_cost_r3` | 1.0 h |
| `per_label_cost_server` | the same two models on the same 11 datasets, all seeds | `runs/per_label_cost_server` | 4.6 h (server) |
| `per_label_counts` | the same two models, one seed per dataset, with the tree nodes and histogram cells counted per instance | `runs/per_label_counts` | not recorded |
| `batch_cost` | batch reference, 6 datasets, three repetitions (one on mediamill), isolated runs | `runs/batch_cost_r1` to `runs/batch_cost_r3` | 2.6 h |
| `multi_drift` | 9 methods, two streams with four concepts, seeds 1 to 4 | `runs/multi_drift` | 37 h (server) |
| `cap` | BR-ARF, BR-SRP and BR-LevBag in River without the memory cap per tree, 4 datasets | `runs/cap` | 6.8 h |
| `sgbt_reference` | BR-SGBT reference run on genbase, seeds 101 and 102 | `runs/sgbt_reference` | 0.15 h |
| `vectorized` | MuSt-GBT, one booster per label and its vectorised version (`BRV-sGBDT`), on the 11 datasets of `per_label_cost`, the four Part streams with 10 to 100 labels and two features per label (seed 1) and mediamill (seed 2); three repetitions, isolated runs, each in a new process, without the limits of 3,000 MB and 12 h | `runs/vectorized_r1` to `runs/vectorized_r3` | 32 h (server) |

The times exclude the runs that did not finish, each of which can take up to the CPU limit.

`--workers` sets the number of parallel runs (default 4); `timing`, `cost`, `scaling`, `scale_learnable`, `per_label_cost`, `batch_cost`, `moa_cost`, `sgbt_reference` and `vectorized` always run one at a time, `moa_tuning` at most two and `cap` at most three. `per_label_server`, `per_label_cost_server`, `multi_drift`, `decomposition_tuning`, `decomposition` and `vectorized` were run on the Linux server described below; `per_label_server` uses memory limits of 8,000 MB and 64,000 MB. A run whose record exists is skipped, so an interrupted experiment resumes where it stopped. The tables are then computed from the new runs with:

```
python -m analysis --runs runs --out outputs_new
```

### BR-SGBT on the two machines

The BR-SGBT runs of the evaluation were made on the Linux server, and the other runs on the Mac. `records/runs/sgbt_reference/` holds a reference run of BR-SGBT on genbase (seeds 101 and 102, 662 instances and 27 labels, 17,874 scores per seed) made on the Mac (`mac`) and twice on the server (`server`, `server_repeat`). The comparison is printed by:

```
python -m analysis.reference
```

With seed 101 the server gives 22 scores different from the Mac and 1 different decision at 0.5 out of 17,874; with seed 102 the scores are identical. To compare a new run with the server:

```
python -m experiments.launch sgbt_reference
python -m analysis.reference --runs runs/sgbt_reference
```

## Protocol and limits

The evaluation is prequential: each instance is predicted and then learned, and the scores of every instance are saved. All measures use the threshold of 0.5 on the scores; for ML-BELS the threshold is applied to the raw scores, without the label that the method forces on each instance. Synthetic streams, text streams and the five temporal datasets use seeds 1 to 4, and the ten permuted datasets use seeds 2 to 4 as permutations. Tuning uses seeds 101 and 102. The selection is the mean of the ranks in micro-F1, macro-F1 and Hamming loss on the tuning streams, per regime; a dataset is sparse if fewer than 25% of its feature values are non-zero.

Each run is limited to 3,000 MB of memory and 12 h of CPU time, with MB = 2^20 bytes:

- Python methods: the peak physical footprint of the process (`proc_pid_rusage`, macOS) or the peak resident set size (Linux), and the CPU time of the process (user and system, all threads), both checked every 100 instances.
- MOA methods: a JVM heap of 3,000 MB (`-Xmx3000m`) and the CPU time of the JVM process, read with `ps` every 5 s.
- ML-BELS: no check during the run; its peak resident set size in the records is at most 2,013 MB.

A run that exceeds a limit is recorded as DNF with `status` set to `memory_limit` or `time_limit`. A dataset is DNF for a method if any of its seeds is DNF, and DNF receives the worst rank. In `tuning`, `evaluation`, `earlier` and `sgbt`, once a seed of a (stream, model) pair reaches the time limit, the other seeds are recorded as time DNF without running (`inferred_from_seed`). In `scaling` and `scale_learnable`, a method that does not finish on a stream is recorded as DNF on the larger streams of the same series (`inferred`). A run that exceeds twice the CPU limit in wall-clock time stops with `status` `wall_backstop` and must be run again. A time DNF counts only if the machine wrote no page to swap during the run; otherwise its record is deleted and the run is repeated alone on the machine. The records written from 2 December 2026 hold the swap activity measured during the run (`swap*`, `valid`); the two time DNFs of the main evaluation were repeated alone in this way and finished (`records/runs/rerun`), so all DNFs in the tables are memory DNFs. The swap monitor, which read `vm_stat` on macOS, is not part of this repository.

The MOA versions of BR-ARF, BR-SRP and BR-LevBag (`MOA-BR-*` models, `java/bridge/MOABRRawRunner.java`) run `multitarget.BasicMultiLabelLearner` with `meta.AdaptiveRandomForest`, `meta.StreamingRandomPatches` and `meta.LeveragingBag`, with the configurations selected in River translated option by option (`moa_bridge.br_spec`). The score of each label is the vote of its ensemble before the normalisation of the multi-label learner. The JVM loads the `sizeofag` agent of MOA and opens `java.util` and `java.lang` to it, so that the size of the trees is measured; their records hold the peak heap in use read from the garbage collector log (`heap_used_peak_mb`). These runs are a reference for cost only.

The batch reference (`XGB-*` models, `mlstream/batch_xgb.py`) predicts the running label frequency until the first `r` instances have been seen and then retrains a multi-output XGBoost model (`multi_strategy="multi_output_tree"`, `hist`, one thread) from scratch every `r` instances on the last `w`. XGBoost is deterministic for fixed data: on `langlog_ord`, whose order does not depend on the seed, seeds 101 and 102 give identical scores for the eight configurations drawn, so the streams whose data do not depend on the seed were run with seed 1 only, and the analysis uses that run for every seed.

The CPU times compared in the article come from isolated runs (`timing`, `cost`, `scaling`, `scale_learnable`, `per_label_cost`, `batch_cost`, `vectorized`): one run at a time, with no other experiment on the machine. `cost` reports the median of three repetitions, except for a single run of BR-ARF, BR-SRP, BR-LevBag and BR-SGBT on mediamill; DNFs of the first repetition are not repeated. Peak memory is the peak physical footprint for MuSt-GBT and the peak resident set size for ML-BELS and the MOA methods.

All runs were made on an Apple M3 (4 performance and 4 efficiency cores) with 16 GB of memory and macOS 14.5, with four runs at a time outside the isolated experiments, except the BR-SGBT runs of `tuning` and `sgbt` and the experiments `per_label_server`, `per_label_cost_server`, `multi_drift`, `decomposition_tuning`, `decomposition` and `vectorized`. These ran on a Linux server with two AMD EPYC 7282 processors and 125 GB of memory, several at a time, except `vectorized`, whose runs were made one at a time with no other run of ours on the server. The BR-SGBT runs and `per_label_server` ran with the CPU limit multiplied by 1.5246, the ratio of the CPU times of the server and of the Mac measured on a reference run (18.3 h); `per_label_server` used a memory limit of 8,000 MB on the nine Part streams, on which 31 of the 36 runs exceed 3,000 MB on the Mac, and of 64,000 MB on mediamill. `vectorized` stops a run whose peak resident set size exceeds 100,000 MB. The other server runs used the limits of the Mac, and the CPU times of `per_label_cost_server` are compared only as ratios between its two models. On the server, peak memory is read with `getrusage` (`peak_footprint_mb` during the stream). The isolated runs of BR-SGBT were made on the Mac. The floating-point functions of the two machines can change rare decisions of the trees; in `multi_drift`, the three BR ensembles of River give different scores on the two machines from the start of the stream, with the same versions of River, NumPy and Python.

## Run records

`records/runs/<folder>/<stream>__<model>__s<seed>.json` holds one run: the measures over the whole stream (`overall`), the measures per window (`curve`), CPU and wall-clock time in seconds (`cpu_time_s`, `time_s`), peak memory in MB (`peak_rss_mb`, and `peak_footprint_mb` for Python methods), stream size, drift positions and, for MuSt-GBT, the instance at which the sketch was switched on (`sketch_switched_at`). A DNF record holds `status` and `detail`. Records of the round of the selected configurations also hold the swap activity of the machine (`swap*`) and `valid`.

`records/runs/<folder>/scores/` holds the scores of each finished run used by the analysis (`S`, float16 or float32; `S_raw` for ML-BELS). `records/runs/mlbels_raw/` holds the raw scores of the ML-BELS runs of the main comparison. `records/labels/` holds the labels and drift positions of the synthetic streams, so that the analysis does not need MOA.

The runs of the selected configurations were made in several rounds, kept in separate folders. The analysis takes each (stream, model, seed) from the first folder in a fixed order (`analysis/common.py`):

| Folder | Round |
|---|---|
| `rerun` | Two time DNFs with swap of the main evaluation, repeated alone |
| `frozen` | MuSt-GBT with the final configurations and the dense ablation variants with the sketch budget |
| `sketch_budget` | Configurations with the sketch budget in the dense regime and without sketch in the sparse regime |
| `evaluation` | Main evaluation of the compared methods with the tuned configurations; first round of MuSt-GBT |
| `review`, `reuse_scope`, `reuse_large` | Runs of earlier rounds with the same configuration, stream and seed, reused in the evaluation |
| `ablation`, `ablation_sparse` | Ablation variants |
| `timing_frozen`, `timing` | Isolated runs for the CPU column of the ablation |
| `cost_r1` to `cost_r3`, `scaling` | Isolated runs for the cost and scaling analyses |
| `sgbt_tuning`, `sgbt_evaluation` | BR-SGBT |
| `tuning`, `sensitivity`, `validation` | Tuning, sensitivity and validation |
| `per_label_server` | One booster per label on the Part streams and on mediamill, run on the Linux server; first in the order of the ablation |
| `roots_only` | Trees that never split |
| `decomposition_tuning`, `decomposition` | Initial predictor and sum of the trees per instance for boosting, parallel trees and bagging (`comps/`, float32); scores of boosting and bagging (`scores/`), compared with those of `ablation` |
| `per_label_cost_r1` to `per_label_cost_r3`, `per_label_cost_server`, `per_label_counts` | One booster per label against the full method: isolated runs, server runs and counts per instance |
| `vectorized_r1` to `vectorized_r3` | Full method, one booster per label and its vectorised version, isolated runs on the server: CPU and wall-clock time, peak resident set size of the process in MB (`peak_memory_mb`, VmHWM; not recorded in five runs of the first repetition on two RBF streams), load average of the server at the start and end, and the SHA-256 digest of the float32 score matrix (`scores_sha256`), which is compared between the two boosters per label |
| `learnability`, `scale_learnable` | Learnability of the candidate scaling streams and the scaling series used in the article |
| `multi_drift` | Streams with four concepts |
| `batch_tuning`, `batch`, `batch_cost_r1` to `batch_cost_r3` | Batch reference |
| `moa_tuning`, `moa_cost_r1` to `moa_cost_r3` | MOA versions of the BR ensembles of trees |
| `cap` | BR ensembles in River without the memory cap per tree |
| `sgbt_reference` | BR-SGBT reference run on genbase on the two machines |

## Names of the MuSt-GBT configurations

`sGBDT-MO` is MuSt-GBT and `BR-sGBDT` its version with one booster per label; `BRV-sGBDT` computes the same booster per label in vectorised form (`mlstream/br_vec.py`). Tokens: `g` grace period; `d` split confidence δ; `l` L2 regularisation λ; `s` number of boosting steps (`s0` = initial predictor only); `NBinit` naive Bayes initial predictor; `NBplatt` Platt calibration of that predictor; `STinit` stacked initial predictor; `K8` label sketch of dimension 8, used when there are at least 16 labels; `Kmem1750` exact histograms until they use 1,750 MB, then the sketch; `mf100` each tree sees a random subset of at most 100 features; `D10` maximum depth 10 (`D0`: the trees never split); `Anone` no drift detector; `Bag` online bagging instead of boosting; `Par` trees fitted in parallel to the derivatives at the initial predictor, with unit weights (`decomposition`). The values of the parameters not in the name are the defaults of `StreamingGBDTMO` in `mlstream/mo_tree.py`.

## License

The code is distributed under the MIT License (`LICENSE`). The run records in `records/` and the files in `data/` are distributed under the Creative Commons Attribution 4.0 International License (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/); the PubMed stream remains subject to the terms of the National Library of Medicine.

## Third-party code

The external code is downloaded by `setup.sh` and is not part of this repository. MOA, MLSAMPkNN and ARkNN are distributed under the GNU GPL 3.0 and MLHAT under CC0 1.0; the ML-BELS repository has no license file. The Java runner in `java/bridge/` is compiled against MOA. The patches in `patches/` contain lines of the MLHAT and ML-BELS files that they modify, which remain under the terms of those repositories.
