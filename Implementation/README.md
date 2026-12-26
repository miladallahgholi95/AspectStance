# Implementation of AspectStance

This folder contains the code for *AspectStance: Improving Target-Level Stance Detection with
Unsupervised Cluster Features*. It writes the glosses, extracts the embeddings, learns the clusters,
predicts the stance, runs the baselines and ablations, and calculates the scores and statistics of the
experiments.

[Setup](#setup) ·
[Data](#data) ·
[Experiments](#running-the-experiments) ·
[New posts](#predicting-the-stance-of-a-new-post) ·
[Code and paper](#where-to-find-each-part-of-the-paper) ·
[Settings](#settings) ·
[Open details](#details-that-the-paper-leaves-open) ·
[Reported scores](#relation-to-the-reported-scores)

## Setup

The paper used Python 3.13. Run all commands from this folder.

```bash
pip install -r requirements.txt
cp .env.example .env
```

Then open `.env` and add your keys:

| Key | Used for |
|---|---|
| `OPENAI_API_KEY` | glosses, prompting baselines, cluster names, and the assessment of cluster themes |
| `VOYAGE_API_KEY` | embeddings |

The same file sets the model names and the folders. The defaults work without changes.

## Data

The glosses and clusters are already in this repository. The posts and stance labels belong to the
authors of the two benchmarks, so please download them from
[P-Stance](https://github.com/chuchun8/PStance) and
[SemEval-2016 Task 6](https://saifmohammad.com/WebPages/StanceDataset.htm), and place them here:

```text
Implementation/data/
├── PStance/
│   ├── raw_train_biden.csv     raw_test_biden.csv
│   ├── raw_train_bernie.csv    raw_test_bernie.csv
│   └── raw_train_trump.csv     raw_test_trump.csv
└── SemEval/
    ├── trainingdata-all-annotations.txt
    └── testdata-taskA-all-annotations.txt
```

If your SemEval files have other names, change `SEMEVAL_TRAIN_FILE` and `SEMEVAL_TEST_FILE` in `.env`.
Text, CSV, and Excel files are accepted. The code needs the columns `ID`, `Target`, `Tweet`, and
`Stance`. It leaves out the 100 trial posts, and it stops with a message if the posts do not match
the glosses.

## Running the experiments

```bash
python main.py embed        # 1. extract the embeddings of all posts and glosses
python main.py run          # 2. fit and evaluate the ensembles, random centers, and logistic regression
python main.py zero-shot    # 3. prompting baseline without examples
python main.py few-shot     # 4. prompting baseline with retrieved examples
python main.py report       # 5. build the tables
```

These commands accept `--target`, except `report`, and `run` also accepts `--seeds`. A small first
run looks like this:

```bash
python main.py run --target Atheism --seeds 0
python main.py report
```

The target names are `Joe_Biden`, `Bernie_Sanders`, `Donald_Trump`, `Atheism`, `Climate_Change`,
`Feminist_Movement`, `Hillary_Clinton`, and `Legalization_of_Abortion`.

Embeddings and model answers are stored in `cache/`, so nothing is paid for twice. Finished seeds are
skipped when a run is started again. To repeat a run, delete its folder in `results/`.

### Optional steps

```bash
python main.py glosses          # write new glosses
python main.py name-clusters    # name each cluster (Section 4.4)
python main.py assess-themes    # assess the common theme of each cluster (Appendix E)
python main.py describe         # describe the training glosses and clusters
```

- `glosses` only writes files that do not exist yet. Set `GLOSS_DIR` in `.env` to an empty folder to
  generate your own set.
- `name-clusters` and `assess-themes` read the released clusters. Set `ASPECT_DIR=results/Aspects` to
  use the clusters of your own run, which `report` saves there.
- `describe` needs only the training posts and makes no API calls. It adds the theme coverage when
  `assess-themes` has been run for at least one target. The clusters of indirect mentions are those of
  Table 7, so that comparison applies to the released clusters only.

### Results

`report` and `describe` print each table and save it in `results/report/`.

| File | Content | In the paper |
|---|---|---|
| `target_scores.csv` | mean and standard deviation of each system by target | Tables 4, 12, and 13 |
| `benchmark_scores.csv` | averages with equal weight for each target | Table 5 |
| `gains.csv` | effect of the clusters and the gloss, and their interaction | Sections 6.1 and 6.2 |
| `paired_differences.csv` | bootstrap intervals and leave-one-target-out range | Table 4, Section 6.1 |
| `confusion_matrices.csv`, `class_scores.csv` | errors and F1 of each class for Full | Figure 4 |
| `stored_partitions.csv` | number of clusters and silhouette of the best run | Tables 6 and 7 |
| `gloss_statistics.csv` | length, formulaic openings, and evaluative wording of the glosses | Sections 4.1 and 6.5 |
| `indirect_clusters.csv` | clusters of indirect mentions compared with the others | Section 6.3, Appendix E |
| `theme_counts.csv`, `theme_coverage.csv` | posts that match the theme of their cluster | Figure 6 |

The silhouette of every K (Figure 5) is in `results/<benchmark>/<target>/seed_<n>/silhouettes.csv`.

## Predicting the stance of a new post

```bash
python main.py predict Feminist_Movement "Equal pay would help the whole economy."
```

The command writes a gloss, fits the model on the training posts of the target, and prints the stance
and the cluster of the post. Add `--lite` to skip the gloss. The cluster number refers to the model
fitted by this command, not to the released clusters.

The same model can be used from Python with your own embeddings:

```python
from model import AspectStance

model = AspectStance(seed=0).fit(train_posts, train_stances, train_glosses)
stances, clusters = model.predict(new_posts, new_glosses)
```

Leave out both gloss arguments to get AspectStance-Lite.

## Where to find each part of the paper

| Paper | File | Content |
|---|---|---|
| Section 4.1, Eq. 4 | `enrichment.py` | glosses |
| Section 4.2 | `embeddings.py` | embedding extraction |
| Section 4.2, Eqs. 5 and 6 | `representation.py` | UMAP projection and unit length |
| Section 4.3, Eq. 7 | `clustering.py` | K-means and the choice of K |
| Section 4.4, Appendix E | `interpretation.py` | cluster names and common themes |
| Section 4.5, Eqs. 8 and 9 | `classifier.py` | one-hot cluster feature and soft voting |
| Section 4.6, Eqs. 10 and 11 | `clustering.py`, `model.py` | cluster and stance of a new post |
| Section 5.1 | `dataset.py` | benchmarks and splits |
| Section 5.2, Eq. 12 | `evaluation.py` | F1 scores and paired bootstrap |
| Section 5.3 | `experiment.py`, `prompting.py` | ablations, controls, and baselines |
| Section 6, Appendix C | `report.py` | tables |
| Sections 4.1, 6.3, and 6.5, Appendix E | `descriptives.py` | statistics of the glosses and clusters |
| Figure 2, Appendix A | `prompts.py`, `templates/` | prompts, word for word |

`config.py` holds the settings, `llm.py` sends the requests to the language model, and `main.py` is the
command line.

The four ensembles of Table 3 differ only in their input:

| System | Text vectors | Cluster feature |
|---|---|---|
| Post baseline | post | no |
| AspectStance-Lite | post | clusters of the posts |
| Enriched baseline | post and gloss | no |
| AspectStance-Full | post and gloss | clusters of the posts and glosses |

## Settings

All settings of Section 5.4 and Table 14 are in `config.py`. Parameters that are not listed there keep
their library defaults.

| Step | Setting |
|---|---|
| Glosses, prompting baselines, and cluster names | `gpt-6-luna`, temperature 0.1 |
| Assessment of cluster themes | `gpt-6.3-astra`, maximum reasoning effort |
| Embeddings | `voyage-4-large`, 1,024 dimensions |
| UMAP | 20 dimensions, 15 neighbors, minimum distance 0.1, cosine distance |
| K-means | K from 2 to 30, highest mean cosine silhouette |
| KNN | 5 neighbors, uniform votes |
| XGBoost | 100 rounds, depth 6, learning rate 0.3 |
| Random forest | 100 trees |
| Logistic regression | C from 0.001 to 1,000, stratified ten-fold cross-validation |
| Repetition | seeds 0 to 9, five sets of random centers per seed |
| Bootstrap | 10,000 samples, seed 42 |

## Details that the paper leaves open

- **Reasoning effort.** GPT-6 Luna is called with high effort and temperature 0.1. OpenAI advises
  leaving out the temperature when reasoning is on. If the API rejects the request, delete
  `temperature` from `GENERATION` in `config.py`.
- **Embeddings.** The requests to Voyage AI do not set `input_type`, neither for posts nor for glosses.
- **UMAP.** `config.py` sets `compatibility_layout` to `True`. The paper does not list this parameter.
- **Seeds.** The run seed is used for UMAP, K-means, XGBoost, and the random forest. The random centers
  depend on the seed and the number of the draw.
- **Cluster numbers.** Cluster 1 is the largest, as in Tables 6 and 7.
- **Few-shot examples.** They are grouped by label, with the most similar post first.
- **Invalid answers.** An answer without a gloss or a valid label is requested again, up to three
  attempts in total.
- **Not in the code.** The code does not include the second name request for seven clusters, the manual
  evaluation of the clusters, or the cost estimate. It writes the numbers behind the figures but does
  not draw them.

## Relation to the reported scores

The scores in the paper come from the experiments reported there. They have not been recalculated with
this version of the code or with the test glosses in this repository. This version was checked offline
with stand-in embeddings and answers, and the gloss statistics from `describe` match the paper. New API
calls can return different glosses and labels, so a new run can give different scores.
