# AspectStance — Reference Implementation

[← Back to Main Repository README](../README.md)

This directory contains the reference Python implementation for ***AspectStance: Improving Target-Level Stance Detection with Unsupervised Cluster Features***. It implements target-conditioned gloss generation, `voyage-4-large` embedding extraction, per-target UMAP projection, silhouette-selected Euclidean K-means clustering, the soft-voting classifier ensemble (`AspectStance-Full` and `AspectStance-Lite`), matched ablations, the random-center control, tuned logistic regression, zero-shot and retrieval-augmented few-shot prompting baselines, post-hoc cluster naming and theme coverage diagnostics, and summary report generation.

[Setup](#1-environment-setup) ·
[Source Data](#2-source-benchmark-placement) ·
[Workflow & CLI](#3-running-the-experiments) ·
[New Post Inference](#4-predicting-stance-on-new-posts) ·
[Paper-to-Code Map](#5-paper-to-code-mapping) ·
[Hyperparameters](#6-experimental-settings-and-defaults) ·
[Implementation Notes](#7-implementation-specific-details) ·
[Provenance](#8-relation-to-reported-scores)

---

## 1. Environment Setup

The experiments in the paper use **Python 3.13**. Run all commands from inside `Implementation/`:

```bash
cd Implementation
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` to supply your API credentials (and optionally override paths or filenames):

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | *(required for LLM calls)* | Used by `glosses`, `zero-shot`, `few-shot`, `name-clusters`, `assess-themes`, and full `predict` |
| `VOYAGE_API_KEY` | *(required for embeddings)* | Used by `embed`, `few-shot`, and `predict` (`voyage-4-large`) |
| `LLM_MODEL` | `gpt-6-luna` | Model for gloss generation, prompting baselines, and post-hoc cluster naming |
| `THEME_MODEL` | `gpt-6.3-astra` | Independent evaluator model for post-hoc cluster theme assessment (Appendix E) |
| `EMBEDDING_MODEL` | `voyage-4-large` | Text encoder (1,024-dimensional embeddings) |
| `MAX_WORKERS` | `8` | Concurrent threads for OpenAI API requests |
| `DATA_DIR` | `data` | Directory holding the raw P-Stance and SemEval benchmark files |
| `GLOSS_DIR` | `../Glosses` | Directory holding `Train/` and `Test/` gloss spreadsheets |
| `ASPECT_DIR` | `../Aspects` | Directory holding stored training cluster assignments |
| `CACHE_DIR` | `cache` | Local disk cache for embeddings (`.npy`) and LLM responses (`.txt`) |
| `RESULTS_DIR` | `results` | Output directory for per-seed runs, diagnostics, and summary CSV tables |
| `SEMEVAL_TRAIN_FILE` | `trainingdata-all-annotations.txt` | SemEval training filename inside `DATA_DIR/SemEval/` |
| `SEMEVAL_TEST_FILE` | `testdata-taskA-all-annotations.txt` | SemEval Subtask A test filename inside `DATA_DIR/SemEval/` |

---

## 2. Source Benchmark Placement

The released glosses (`../Glosses/`) and training clusters (`../Aspects/`) are already present in the repository. Download the original posts and stance labels from [P-Stance](https://github.com/chuchun8/PStance) and [SemEval-2016 Task 6](https://saifmohammad.com/WebPages/StanceDataset.htm) and place them under `Implementation/data/`:

```text
Implementation/data/
├── PStance/
│   ├── raw_train_biden.csv       raw_test_biden.csv
│   ├── raw_train_bernie.csv      raw_test_bernie.csv
│   └── raw_train_trump.csv       raw_test_trump.csv
└── SemEval/
    ├── trainingdata-all-annotations.txt
    └── testdata-taskA-all-annotations.txt
```

- **Accepted formats:** Tab-separated `.txt` (`cp1252`), `.csv`, or `.xlsx` containing columns `Tweet` and `Stance` (plus `ID` and `Target` for SemEval).
- **Automatic validation:** `dataset.py` automatically excludes the 100 SemEval trial posts (`ID <= 100`), assigns 0-based row `ID`s to P-Stance files, and performs a strict `one_to_one` join against `../Glosses/` and `../Aspects/`—halting immediately with a descriptive `ValueError` if any source file has been altered, reordered, or filtered beforehand.

---

## 3. Running the Experiments

```mermaid
flowchart LR
    D["data/<br>+ ../Glosses/"] --> E["main.py embed<br>(cache/*.npy)"]
    E --> R["main.py run<br>(ensembles, controls, LR)"]
    E --> F["main.py few-shot"]
    D --> Z["main.py zero-shot"]
    R --> REP["main.py report<br>(results/report/*.csv)"]
    F --> REP
    Z --> REP
    D --> DESC["main.py describe<br>(gloss & cluster stats)"]
```

### Standard Reproduction Pipeline

```bash
python main.py embed        # 1. extract and cache 1,024-D post & gloss embeddings
python main.py run          # 2. run Full, Lite, baselines, random centers, and tuned logistic regression
python main.py zero-shot    # 3. run zero-shot prompting baseline
python main.py few-shot     # 4. run retrieval-augmented few-shot prompting baseline
python main.py report       # 5. aggregate runs into paper tables and paired bootstrap CIs
```

For a quick single-target, single-seed smoke test:

```bash
python main.py embed --target Atheism
python main.py run --target Atheism --seeds 0
python main.py report
```

Valid `--target` keys are:
`Joe_Biden`, `Bernie_Sanders`, `Donald_Trump`, `Atheism`, `Climate_Change`, `Feminist_Movement`, `Hillary_Clinton`, `Legalization_of_Abortion`.

### Complete CLI Reference

| Command | Flags | API Calls | Description |
|---|---|---|---|
| `python main.py embed` | `--target ...` | Voyage AI *(cached)* | Encodes `Train` and `Test` posts and glosses into `cache/embeddings/` |
| `python main.py run` | `--target ...` `--seeds ...` | None *(uses cached `.npy`)* | Fits UMAP, K-means, the 4 ensembles, individual learners, 5×10 random-center runs, and 10-fold CV logistic regression |
| `python main.py zero-shot` | `--target ...` | OpenAI *(cached)* | Evaluates zero-shot *GPT-6 Luna* stance prompting on test splits |
| `python main.py few-shot` | `--target ...` | OpenAI + Voyage cache | Retrieves top-5 training posts per gold label by cosine similarity and prompts *GPT-6 Luna* |
| `python main.py report` | *(none)* | None | Builds all summary score, gain, bootstrap CI, confusion, and partition tables in `results/report/` |
| `python main.py describe` | *(none)* | None | Computes training gloss word-count/lexical statistics, `Indirect` cluster `NONE` rates, and parsed theme coverage |
| `python main.py glosses` | `--target ...` | OpenAI *(cached)* | Generates missing gloss `.xlsx` files in `GLOSS_DIR` (skips existing files) |
| `python main.py name-clusters` | `--target ...` | OpenAI *(cached)* | Runs post-hoc cluster naming (`Section 4.4`) on partitions in `ASPECT_DIR` |
| `python main.py assess-themes` | `--target ...` | OpenAI (`gpt-6.3-astra`) | Runs post-hoc cluster theme coverage evaluation (`Appendix E`) on `ASPECT_DIR` |
| `python main.py predict` | `<TARGET> "<POST>" ...` `--lite` | OpenAI + Voyage AI | Fits `AspectStance` on `<TARGET>` and predicts stance + cluster ID for new posts |

- **Idempotent caching & resume:** Embeddings are content-addressed by SHA-256 hash in `cache/embeddings/`, and validated LLM responses are cached by prompt hash in `cache/answers/` so no API call is billed twice. Completed seeds (`results/<benchmark>/<target>/seed_<n>/predictions.csv`) are automatically skipped on restart; delete a folder in `results/` to force a clean rerun.
- **Inspecting newly fitted partitions:** `report` exports the highest-silhouette `Full` partition of your own run to `results/Aspects/`. Set `ASPECT_DIR=results/Aspects` in `.env` if you want `name-clusters` or `assess-themes` to analyze newly generated partitions instead of the released `../Aspects/` files.

### Generated Report Tables (`results/report/`)

| Output CSV | Contents | Manuscript Reference |
|---|---|---|
| `target_scores.csv` | Per-target mean $F1_{\text{avg}}$ and across-seed standard deviation for all 14 system/learner variants | Tables 4, 12, and 13 |
| `benchmark_scores.csv` | Equally weighted target averages per benchmark | Table 5, Figure 3 |
| `gains.csv` | Matched cluster-feature gains, gloss gains, $2 \times 2$ interaction, and learned-over-random-center advantage | Sections 6.1 and 6.2 |
| `paired_differences.csv` | Stratified 10,000-replicate paired bootstrap 95% CIs and leave-one-target-out min/max ranges | Table 4, Section 6.1 |
| `confusion_matrices.csv` | Test-set confusion counts for `Full` from ten-seed averaged class probabilities | Figure 4 |
| `class_scores.csv` | Per-class F1 (`FAVOR`, `AGAINST`, `NONE`), $F1_{\text{avg}}$, three-class macro-F1, and error counts for `Full` | Section 6.1, Figure 4 |
| `stored_partitions.csv` | Winning seed, selected $K_T$, and training cosine silhouette for `Full` and `Lite` | Tables 6 and 7 |
| `gloss_statistics.csv` | Word-count quantiles, formulaic opening counts, and evaluative verb counts in glosses vs. posts | Sections 4.1 and 6.5 |
| `indirect_clusters.csv` | `NONE`-label concentration and `"indirect"` lexical rates in the 6 SemEval indirect clusters vs. remaining 24 | Section 6.3, Appendix E |
| `theme_counts.csv`, `theme_coverage.csv` | Per-cluster $D, G, U, O$ counts (verified for $D+G+U+O=N$) and equal-cluster / pooled theme coverage | Figure 6, Appendix E |

<sub>Per-seed silhouette sweeps across $K = 2,\dots,30$ (Figure 5) are written to `results/<benchmark>/<target>/seed_<n>/silhouettes.csv`.</sub>

---

## 4. Predicting Stance on New Posts

### Command Line

```bash
# AspectStance-Full (generates a gloss for the new post, embeds post + gloss, fits target model)
python main.py predict Feminist_Movement "Equal pay would help the whole economy."

# AspectStance-Lite (uses post embeddings alone; zero LLM calls)
python main.py predict Feminist_Movement "Equal pay would help the whole economy." --lite
```

*(Note: the printed cluster index refers to the partition fitted by `predict` on `seed=0`, not to the stored best-of-10 partition in `../Aspects/`.)*

### Python API

You can also use the standalone `AspectStance` estimator directly on precomputed numpy embedding arrays (`(N, D)`):

```python
from model import AspectStance

# AspectStance-Full
model = AspectStance(seed=0).fit(train_post_embs, train_stances, train_gloss_embs)
pred_stances, cluster_ids = model.predict(new_post_embs, new_gloss_embs)

# AspectStance-Lite (omit gloss arguments)
lite_model = AspectStance(seed=0).fit(train_post_embs, train_stances)
lite_stances, lite_cluster_ids = lite_model.predict(new_post_embs)
```

---

## 5. Paper-to-Code Mapping

| Manuscript Section / Artifact | Module / Path | Responsibility |
|---|---|---|
| **Section 4.1**, Eq. (4) | [`enrichment.py`](enrichment.py) | Target-conditioned gloss generation and JSON response parsing |
| **Section 4.2** | [`embeddings.py`](embeddings.py) | Batched `voyage-4-large` 1,024-D embedding extraction with SHA-256 disk caching |
| **Section 4.2**, Eqs. (5)–(6) | [`representation.py`](representation.py) | Training-post UMAP fitting (`fit_projection`) and $L_2$ unit-length scaling (`unit_length`) |
| **Section 4.3**, Eq. (7) | [`clustering.py`](clustering.py) | Euclidean K-means sweep ($K=2..30$), cosine silhouette selection, size-ordered centroids, random-center draws |
| **Section 4.4**, **Appendix E** | [`interpretation.py`](interpretation.py) | Post-hoc cluster naming (`name_clusters`) and *GPT-6.3 Astra* theme coverage evaluation (`assess_themes`) |
| **Section 4.5**, Eqs. (8)–(9) | [`classifier.py`](classifier.py) | One-hot cluster concatenation, soft-voting ensemble (`KNN`, `XGBoost`, `Random forest`), and CV logistic regression |
| **Section 4.6**, Eqs. (10)–(11) | [`clustering.py`](clustering.py), [`model.py`](model.py) | Nearest-centroid routing (`nearest_center`) and end-to-end `AspectStance` estimator |
| **Section 5.1**, Table 2 | [`dataset.py`](dataset.py) | Benchmark metadata, trial-post exclusion, 0-based P-Stance indexing, and 1-to-1 annotation validation |
| **Section 5.2**, Eq. (12), **Section 5.4** | [`evaluation.py`](evaluation.py) | Two-class $F1_{\text{avg}}$ (counting errors on `NONE`) and stratified 10,000-replicate paired bootstrap |
| **Section 5.3**, **Section 5.4** | [`experiment.py`](experiment.py), [`prompting.py`](prompting.py) | Matched $2 \times 2$ ensemble pairs, individual learner extraction, random-center control, zero-shot and few-shot prompting |
| **Sections 4.1, 6.3, 6.5**, **Appendix E** | [`descriptives.py`](descriptives.py) | Gloss length quantiles, formulaic openings, evaluative verb counts, and `Indirect` cluster diagnostics |
| **Section 6**, **Appendix C** | [`report.py`](report.py) | Aggregation of per-target and benchmark scores, interactions, bootstrap CIs, confusion matrices, and best-silhouette partitions |
| **Figure 2**, **Appendix A**, Supplement | [`prompts.py`](prompts.py), [`templates/`](templates/) | Verbatim prompt templates for glossing, naming, zero-shot, few-shot, and theme coverage |
| **Section 5.4**, **Appendix D** (Table 14) | [`config.py`](config.py), [`llm.py`](llm.py) | Fixed experimental hyperparameters and OpenAI Responses API client with validation retries |

The four matched ensemble variants in **Table 3** share identical classifier hyperparameters and differ solely in their input representation:

| Variant | Continuous Vector $v$ | Cluster Feature $\operatorname{onehot}(c)$ | Total Input Dimensions |
|---|---|---|---:|
| `Post baseline` | 20-D post UMAP ($r$) | None | $20$ |
| `AspectStance-Lite` | 20-D post UMAP ($r$) | Learned from $\hat{r} \in \mathbb{R}^{20}$ | $20 + K_T$ |
| `Enriched baseline` | 40-D post + gloss UMAP ($[r;\,\tilde{r}]$) | None | $40$ |
| `AspectStance-Full` | 40-D post + gloss UMAP ($[r;\,\tilde{r}]$) | Learned from $\widehat{[r;\,\tilde{r}]} \in \mathbb{R}^{40}$ | $40 + K_T$ |

---

## 6. Experimental Settings and Defaults

All hyperparameters fixed in **Section 5.4** and **Appendix D (Table 14)** are codified in [`config.py`](config.py); unspecified parameters retain the defaults of the pinned library versions (`scikit-learn==1.9.1`, `xgboost==3.4.1`, `umap-learn==0.6.0`):

| Component | Configuration |
|---|---|
| **Glosses, prompting & naming** | `gpt-6-luna`, `reasoning={"effort": "high"}`, API default temperature |
| **Automated theme assessment** | `gpt-6.3-astra`, `reasoning={"effort": "max"}` |
| **Text encoder** | `voyage-4-large`, `output_dimension=1024`, batch size `128` |
| **UMAP (`fit` on train posts)** | `n_components=20`, `n_neighbors=15`, `min_dist=0.1`, `learning_rate=1.0`, `metric="cosine"`, `compatibility_layout=True`, `random_state=seed`, `n_jobs=1` (library default `transform_seed=42`, Euclidean output space) |
| **Clustering input** | $L_2$-normalized copy of 40-D `[post; gloss]` (`Full`) or 20-D `post` (`Lite`); unnormalized coordinates passed to classifiers |
| **K-means & $K_T$ selection** | $K \in \{2,\dots,30\}$, `init="k-means++"`, `n_init="auto"` (1 start), `algorithm="lloyd"`, `max_iter=300`, `tol=1e-4`, `random_state=seed`; select $K_T$ maximizing training cosine silhouette (ties broken toward larger $K$); assign both splits by Euclidean distance to unrenormalized centroids |
| **KNN** | `n_neighbors=5`, `weights="uniform"`, Euclidean distance (`minkowski`, $p=2$) |
| **XGBoost** | `n_estimators=100`, `max_depth=6`, `learning_rate=0.3`, `min_child_weight=1`, `subsample=1.0`, `colsample_bytree=1.0`, `random_state=seed` (`binary:logistic` on P-Stance, `multi:softprob` on SemEval) |
| **Random forest** | `n_estimators=100`, `criterion="gini"`, `max_features="sqrt"` ($\lfloor\sqrt{d}\rfloor$), unlimited depth, `random_state=seed` |
| **Soft-voting ensemble** | Equal probability weights `(1, 1, 1)` across KNN, XGBoost, and random forest; argmax class prediction |
| **Tuned logistic regression** | Separate baseline on concatenated 2,048-D original post + gloss embeddings; `lbfgs`, $L_2$ penalty, `max_iter=100`, `tol=1e-4`; $C \in \{10^{-3},\dots,10^3\}$ selected via 10-fold stratified CV maximizing $F1_{\text{avg}}$ |
| **Repetition & controls** | 10 run seeds (`0..9`); 5 random-center draws per seed (`50` runs/target) with `default_rng([seed, draw])` |
| **Paired bootstrap** | `10,000` stratified replicates within `(target, gold_label)`, `sampling_seed=42`, resampling posts jointly across systems and all 10 seeds |

---

## 7. Implementation-Specific Details

The following engineering choices are explicitly documented by the codebase:

- **Voyage AI `input_type`:** Embedding calls pass raw texts without setting `input_type`, keeping posts and glosses under identical encoding parameters.
- **Deterministic cluster ordering:** `_largest_first` in [`clustering.py`](clustering.py) orders cluster centroids in descending order of training cluster size (with stable tie-breaking), so Cluster `1` is always the largest training cluster, matching Tables 6 and 7.
- **Few-shot prompt ordering:** Retrieved training examples in [`prompting.py`](prompting.py) are grouped in label order (`FAVOR`, `AGAINST`[, `NONE`]), ordered from highest to lowest cosine similarity within each label.
- **Validation retries:** [`llm.py`](llm.py) retries malformed JSON glosses or out-of-set stance labels up to `3` attempts before raising an error; only validated responses are written to `cache/answers/`.
- **Manual/post-hoc steps outside automation:** The interactive second naming request for seven clusters (marked `*` in Tables 6 and 7), the single-author blinded manual evaluation of 3,086 posts (Table 8), API billing balance checks, and LaTeX/TikZ figure typesetting are documented in the paper rather than automated in `main.py`.

---

## 8. Relation to Reported Scores

All empirical results in the paper were computed from the frozen experimental cache generated during the original runs (Section 5.4 and Declarations). This clean reference codebase and the test glosses in [`../Glosses/Test/`](../Glosses/Test/) were packaged afterward in a separate step under the same prompt instructions. The training gloss statistics produced by `python main.py describe` match the numbers in the paper exactly, and the full pipeline has been verified offline end-to-end; because hosted LLM endpoints are non-deterministic across calls, running fresh generation or prompting passes may produce slightly different scores.
