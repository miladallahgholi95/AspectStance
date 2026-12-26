# AspectStance

**Improving Target-Level Stance Detection with Unsupervised Cluster Features**

Milad Allahgholi and Hossein Rahmani<br>
School of Computer Engineering, Iran University of Science and Technology, Tehran, Iran

![Posts](https://img.shields.io/badge/glossed_posts-23%2C444-194965)
![Targets](https://img.shields.io/badge/targets-8-194965)
![Benchmarks](https://img.shields.io/badge/benchmarks-P--Stance_%7C_SemEval--2016-194965)
![Paper](https://img.shields.io/badge/paper-under_review-8a6d3b)

Stance detection determines whether the author of a text supports or opposes a target. Two posts can
take the same stance toward a target and still discuss different aspects of it. AspectStance groups
the training posts of each target without using stance labels, treats the resulting clusters as
latent aspects, and gives a supervised classifier the cluster of each post as a feature.

This repository contains a **gloss** for every training and test post, the **cluster** of every training
post, and the **code** of the method and the experiments.

[Contents](#contents) ·
[Quick start](#quick-start) ·
[Code](#running-the-code) ·
[Statistics](#statistics) ·
[Source data](#matching-the-files-to-the-source-data) ·
[Method](#method) ·
[Results](#results) ·
[Limitations](#limitations) ·
[Citation](#citation)

## Contents

```text
AspectStance/
├── Glosses/
│   ├── Train/
│   │   ├── PStance/     <target>_Glosses.xlsx
│   │   └── SemEval/     <target>_Glosses.xlsx
│   └── Test/
│       ├── PStance/     <target>_Test_Glosses.xlsx
│       └── SemEval/     <target>_Test_Glosses.xlsx
├── Aspects/
│   ├── PStance/         <target>_Aspects.csv
│   └── SemEval/         <target>_Aspects.xlsx
├── Implementation/      code, settings, and prompts
├── CITATION.cff
└── README.md
```

| Folder | Columns | One row is | Rows |
|---|---|---|---:|
| `Glosses/Train/` | `ID`, `Gloss` | a training post and a short explanation of how it relates to its target | 20,038 |
| `Glosses/Test/` | `ID`, `Gloss` | the same for a test post | 3,406 |
| `Aspects/` | `ID`, `Aspect` | a training post and the number of the cluster that contains it | 20,038 |

A gloss is one paragraph of 30 to 50 words. This is the row with ID 614 in the training file for
Climate Change, which belongs to cluster 2:

> Scientists link rising global temperatures and extreme weather to human greenhouse emissions, a
> central claim of the climate debate. The tweet flatly insists the warming is real and already
> happening, siding with the scientific consensus and rejecting the skeptics who doubt it.

## Quick start

The files can be read with pandas and openpyxl (`pip install pandas openpyxl`). Run this from the
main folder of the repository:

```python
from pathlib import Path

import pandas as pd


def load(dataset, target):
    """Return the training rows (ID, Gloss, Aspect) and the test rows (ID, Gloss) of one target."""
    train = pd.read_excel(Path("Glosses/Train") / dataset / f"{target}_Glosses.xlsx")
    test = pd.read_excel(Path("Glosses/Test") / dataset / f"{target}_Test_Glosses.xlsx")
    file = next((Path("Aspects") / dataset).glob(f"{target}_Aspects.*"))
    aspects = pd.read_csv(file) if file.suffix == ".csv" else pd.read_excel(file)
    return train.merge(aspects, on="ID", validate="one_to_one"), test


train, test = load("PStance", "Joe_Biden")
print(len(train), len(test))           # 5806 745
print(train["Aspect"].value_counts())  # posts per cluster
```

The folder is `PStance` or `SemEval`, and the target is one of the file prefixes in the next table.

## Running the code

The code is in [`Implementation/`](Implementation/). It needs the posts of the two benchmarks and API keys
for OpenAI and Voyage AI.

```bash
cd Implementation
pip install -r requirements.txt
cp .env.example .env        # add your API keys

python main.py embed        # extract the embeddings
python main.py run          # AspectStance, ablations, and logistic regression
python main.py zero-shot    # prompting baselines
python main.py few-shot
python main.py report       # tables of the paper
```

The [README of the code](Implementation/README.md) explains where to put the data, how to predict the
stance of a new post, and which file implements each section of the paper.

## Statistics

| Dataset | Target | File prefix | Train posts | Train IDs | Test posts | Test IDs |
|---|---|---|---:|---|---:|---|
| P-Stance | Biden | `Joe_Biden` | 5,806 | 0 to 5805 | 745 | 0 to 744 |
| P-Stance | Sanders | `Bernie_Sanders` | 5,056 | 0 to 5055 | 635 | 0 to 634 |
| P-Stance | Trump | `Donald_Trump` | 6,362 | 0 to 6361 | 777 | 0 to 776 |
| SemEval | Atheism | `Atheism` | 513 | 101 to 613 | 220 | 10001 to 10220 |
| SemEval | Climate Change | `Climate_Change` | 395 | 614 to 1008 | 169 | 10221 to 10389 |
| SemEval | Feminist Movement | `Feminist_Movement` | 664 | 1009 to 1672 | 285 | 10390 to 10674 |
| SemEval | Hillary Clinton | `Hillary_Clinton` | 639 | 1673 to 2311 | 295 | 10675 to 10969 |
| SemEval | Legalization of Abortion | `Legalization_of_Abortion` | 603 | 2312 to 2914 | 280 | 10970 to 11249 |
| **Total** | | | **20,038** | | **3,406** | |

P-Stance has 17,224 training and 2,157 test posts. SemEval-2016 Task 6, Subtask A, has 2,814 training
and 1,249 test posts.

### Clusters

The cluster numbers come from AspectStance-Full. For each target, we release the partition from the
run with the highest training silhouette. These are the partitions described in Section 6.3 of the
paper.

| Target | Clusters | Silhouette |
|---|---:|---:|
| Biden | 10 | 0.904 |
| Sanders | 10 | 0.947 |
| Trump | 12 | 0.920 |
| Atheism | 6 | 0.959 |
| Climate Change | 6 | 0.890 |
| Feminist Movement | 6 | 0.884 |
| Hillary Clinton | 6 | 0.913 |
| Legalization of Abortion | 6 | 0.929 |

Cluster numbers start at 1 and are specific to each target. Cluster 3 for Biden and cluster 3 for
Trump are unrelated. The cluster names are listed in Tables 6 and 7 of the paper.

## Matching the files to the source data

The files do not include the text of the posts or their stance labels. Please obtain these from the
dataset authors and follow their terms of use.

- **P-Stance:** [dataset and access instructions](https://github.com/chuchun8/PStance), described by
  [Li et al. (2021)](https://aclanthology.org/2021.findings-acl.208/)
- **SemEval-2016 Task 6:** [dataset and terms of use](https://saifmohammad.com/WebPages/StanceDataset.htm),
  described by [Mohammad et al. (2016)](https://aclanthology.org/S16-1003/)

**P-Stance.** The original files have no ID column. Our ID is the position of the post in the original
file, counted from zero without the header: `raw_train_biden.csv`, `raw_train_bernie.csv`, or
`raw_train_trump.csv` for training, and the matching `raw_test` file for testing. Training ID 4253 for
Trump is therefore the 4,254th post in `raw_train_trump.csv`. Assign the IDs before sorting or
filtering the file.

**SemEval.** Our ID is the original `ID` of the post. The training files cover IDs 101 to 2914 and
leave out the 100 trial posts. `Climate_Change` stands for the target "Climate Change is a Real Concern".

> [!IMPORTANT]
> P-Stance numbers start again at zero for each target and for each split. ID 12 exists six times.
> When you combine files, use the dataset, the split, the target, and the ID together.

## Method

A separate model is fitted on the training posts of each target.

```mermaid
flowchart LR
    P["Post"] --> G["Gloss"]
    P --> E1["Embedding<br>1,024 dim."]
    G --> E2["Embedding<br>1,024 dim."]
    E1 --> U1["UMAP<br>20 dim."]
    E2 --> U2["UMAP<br>20 dim."]
    U1 --> V["Vector<br>40 dim."]
    U2 --> V
    V --> K["K-means<br>without labels"]
    V --> C["k-NN, XGBoost,<br>random forest"]
    K -- cluster --> C
    C --> S["Stance"]
```

1. **Text enrichment.** GPT-6 Luna writes a gloss of 30 to 50 words that explains how the post relates
   to the target.
2. **Representation.** The post and its gloss are embedded separately with `voyage-4-large`
   (1,024 dimensions each). A UMAP mapping fitted on the training posts reduces each embedding to
   20 dimensions. The two vectors are concatenated into 40 dimensions.
3. **Clustering.** The vectors are scaled to unit length and grouped with K-means. The number of
   clusters is chosen between 2 and 30 by the highest mean cosine silhouette. Stance labels are not used.
4. **Stance prediction.** An ensemble of k-nearest neighbors, XGBoost, and a random forest receives the
   40 original coordinates and a one-hot vector for the cluster. The three predicted distributions are
   averaged with equal weights.

A new post is projected with the same UMAP mapping and assigned to the nearest cluster center. After
clustering, GPT-6 Luna also generates a name for each cluster. The names are not used for prediction.

AspectStance-Full uses all four steps. AspectStance-Lite omits the gloss and forms its own clusters from
the posts alone. The clusters of Lite are not part of this repository.

The experiments used Python 3.13, scikit-learn 1.9.1, XGBoost 3.4.1, and umap-learn 0.6.0. All settings
are listed in Section 5.4 and Appendix D of the paper.

## Results

The score is the mean of the F1 values for favor and against. It is calculated for each target and then
averaged over the targets of each benchmark, on a 100-point scale.

| System | Input | P-Stance | SemEval-2016 Task 6, Subtask A |
|---|---|---:|---:|
| **AspectStance-Full** | Post and gloss, with the cluster feature | **91.4** | **86.4** |
| **AspectStance-Lite** | Post only, with the cluster feature | **88.9** | **83.5** |
| Enriched baseline | Post and gloss, without the cluster feature | 81.9 | 71.0 |
| Post baseline | Post only, without the cluster feature | 79.3 | 68.5 |
| Random centers | As Full, with randomly selected cluster centers | 79.7 | 77.3 |
| Logistic regression | Original post and gloss embeddings | 82.2 | 72.2 |
| Few-shot prompting | GPT-6 Luna with retrieved training examples | 82.7 | 83.3 |
| Zero-shot prompting | GPT-6 Luna without examples | 74.2 | 75.4 |

The two versions of AspectStance, the enriched baseline, and the post baseline are averaged over ten
refits. Random centers are averaged over 50 runs per target. Each prompting baseline was run once. The
scores by target and the confidence intervals are given in the paper.

> [!NOTE]
> The test glosses in this repository were written in a separate step, after the training glosses. They
> follow the same instruction and format, and stance labels were not used to write them. The scores above
> are those of the paper. They have not been recalculated with these files or with the current code.

## Limitations

- The clusters improve prediction, but they are not verified issues. Some of them reflect a position or
  a way of addressing the target.
- The predicted stance is always the stance toward the target and not toward the aspect.
- The glosses are generated text. They can contain background information that is missing from the post,
  and some of it may be wrong.
- Many posts are political and some are offensive. A gloss reports what the author of a post claims. It
  does not confirm the claim.
- The results cover eight English-language targets with labeled training data.

The repository does not contain the embeddings, the clusters of the test posts, or individual predictions.
The target scores, the confusion matrices, the settings, and a script that recalculates the reported
averages are in the supplementary material of the paper (Online Resource 1).

## Citation

If you use these files, please cite the paper and the two source datasets.

> Allahgholi, M., Rahmani, H.: AspectStance: Improving Target-Level Stance Detection with Unsupervised
> Cluster Features. Manuscript under review.

```bibtex
@unpublished{allahgholi_aspectstance,
  author = {Allahgholi, Milad and Rahmani, Hossein},
  title  = {{AspectStance}: Improving Target-Level Stance Detection with Unsupervised Cluster Features},
  note   = {Manuscript under review}
}
```

Questions and corrections are welcome in the
[issues](https://github.com/miladallahgholi95/AspectStance/issues) of this repository.
