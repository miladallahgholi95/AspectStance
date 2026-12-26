<div align="center">

# AspectStance

### Improving Target-Level Stance Detection with Unsupervised Cluster Features

**Milad Allahgholi** · **Hossein Rahmani**  
School of Computer Engineering, Iran University of Science and Technology, Tehran, Iran

[![Python 3.13](https://img.shields.io/badge/Python-3.13-153450?style=flat-square&logo=python&logoColor=white)](Implementation/requirements.txt)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-P--Stance%20%C2%B7%20SemEval--2016-1B5E91?style=flat-square)](#datasets-and-stored-partitions)
[![Glosses](https://img.shields.io/badge/Glosses-23%2C444%20Posts-1C7C75?style=flat-square)](#repository-contents)
[![Clusters](https://img.shields.io/badge/Stored%20Clusters-62%20Partitions-2F6DB5?style=flat-square)](#cluster-inventories)
[![Citation](https://img.shields.io/badge/Citation-CFF%20%C2%B7%20BibTeX-475569?style=flat-square)](CITATION.cff)

[Overview](#overview) ·
[Contents](#repository-contents) ·
[Quick Start](#quick-start) ·
[Code](#running-the-code) ·
[Datasets & Clusters](#datasets-and-stored-partitions) ·
[Method](#method) ·
[Results](#results) ·
[Limitations](#scope-and-limitations) ·
[Citation](#citation)

</div>

---

## Overview

Stance detection determines whether the author of a text favors or opposes a target, such as a political figure, a policy, or a social movement. Posts sharing the same target-level stance often address distinct facets of a debate in different vocabulary, yet standard feature-based, transformer, and prompted classifiers leave this internal structure implicit, and existing topic-aware architectures rarely isolate what group membership contributes on its own.

**AspectStance** is a target-level stance classification method that induces unsupervised clusters of related posts—treated as *latent aspects* of the target—and supplies cluster membership as an explicit one-hot feature alongside the continuous text representation:

1. **Text enrichment** (`AspectStance-Full`): An LLM (*GPT-6 Luna*) writes a concise 30–50 word *gloss* explaining how each post connects to its target, without requesting or using stance labels.
2. **Representation**: The post and its gloss are encoded separately (`voyage-4-large`, 1,024 dimensions each) and projected into 20 dimensions per view via a UMAP mapping fitted solely on the training-post embeddings of that target.
3. **Target-specific clustering**: Euclidean K-means groups $L_2$-normalized training representations without stance labels, selecting $K_T \in \{2,\dots,30\}$ by maximum mean cosine silhouette.
4. **Stance prediction**: A soft-voting ensemble of k-nearest neighbors (KNN), XGBoost, and random forest predicts the target-level stance from the unnormalized text coordinates concatenated with the one-hot cluster indicator.

**AspectStance-Lite** omits text enrichment entirely, clustering and classifying posts from their 20-dimensional post vectors alone.

<p align="center">
  <img src="assets/pipeline.png" alt="Overview of the AspectStance pipeline" width="94%">
</p>

### Key Empirical Findings

| Controlled Comparison | P-Stance (3 targets) | SemEval-2016 Task 6A (5 targets) | Takeaway |
|---|---:|---:|---|
| **Cluster feature with glosses** (`Full` vs. `Enriched baseline`) | **+9.5 F1** `[7.7, 11.5]`<br>*(81.9 → 91.4)* | **+15.4 F1** `[11.8, 19.1]`<br>*(71.0 → 86.4)* | Explicit cluster membership improves accuracy on all 8 targets even when the classifier already sees the post and gloss |
| **Cluster feature without glosses** (`Lite` vs. `Post baseline`) | **+9.6 F1**<br>*(79.3 → 88.9)* | **+15.0 F1**<br>*(68.5 → 83.5)* | Most of the gain over the post baseline is achievable with **zero text generation** (~$0.005 / 1k posts) |
| **Gloss contribution with clusters** (`Full` vs. `Lite`) | **+2.5 F1** `[1.3, 4.4]`<br>*(88.9 → 91.4)* | **+2.9 F1** `[1.5, 4.8]`<br>*(83.5 → 86.4)* | Target-conditioned glosses yield a consistent secondary improvement on both benchmarks |
| **Learned vs. random centers** (`Full` vs. `Random centers`) | **+11.7 F1**<br>*(79.7 → 91.4)* | **+9.2 F1**<br>*(77.3 → 86.4)* | Learned K-means geometry substantially outperforms random training prototypes under the identical assignment rule |

<sub>Scores report equally weighted target averages of two-class $F1_{\text{avg}} = (F1_{\text{FAVOR}} + F1_{\text{AGAINST}})/2$ on a 100-point scale across 10 refits. Brackets denote 95% paired bootstrap confidence intervals (10,000 replicates).</sub>

---

## Repository Contents

This repository releases:
- a **target-conditioned gloss** for every training and test post across all eight targets (**23,444 glosses** in total),
- the **training cluster assignment** of every training post from the stored `AspectStance-Full` partitions (**20,038 assignments** across **62 clusters**), and
- the **reference implementation** of the full method, ablations, random-center control, linear and prompting baselines, post-hoc cluster diagnostics, and reporting scripts.

```text
AspectStance/
├── Glosses/
│   ├── Train/
│   │   ├── PStance/         Joe_Biden_Glosses.xlsx, Bernie_Sanders_Glosses.xlsx, Donald_Trump_Glosses.xlsx
│   │   └── SemEval/         <target>_Glosses.xlsx (5 targets)
│   └── Test/
│       ├── PStance/         <target>_Test_Glosses.xlsx (3 targets)
│       └── SemEval/         <target>_Test_Glosses.xlsx (5 targets)
├── Aspects/
│   ├── PStance/             <target>_Aspects.csv  (3 targets, stored Full partitions)
│   └── SemEval/             <target>_Aspects.xlsx (5 targets, stored Full partitions)
├── Implementation/          Reference Python codebase, CLI, and verbatim prompt templates
│   ├── templates/           gloss.txt, cluster_name.txt, zero_shot.txt, few_shot.txt, cluster_themes.txt
│   ├── main.py              Command-line entry point for experiments, diagnostics, and inference
│   └── README.md            Detailed setup, CLI guide, and paper-to-code mapping
├── assets/                  Figures from the manuscript (pipeline, results, confusion, silhouette, coverage)
├── CITATION.cff             Citation metadata
└── README.md
```

| Directory | Schema | Description | Total Rows |
|---|---|---|---:|
| `Glosses/Train/` | `ID`, `Gloss` | Training post identifier and a 30–50 word explanation relating the post to its target | 20,038 |
| `Glosses/Test/` | `ID`, `Gloss` | Test post identifier and a 30–50 word explanation generated under the identical prompt | 3,406 |
| `Aspects/` | `ID`, `Aspect` | Training post identifier and 1-based cluster index $c_i \in \{1,\dots,K_T\}$ in the stored `Full` partition | 20,038 |

### Example Glosses

Each gloss is a single paragraph of 30 to 50 whitespace-delimited words (training median: 44 words, interquartile range: 42–47).

- **Feminist Movement — Training ID `1367`, Cluster `4` of `6`** *(Gender Equality, Equal Pay & Women's Rights Advocacy; illustrated in Figure 1)*:
  > The tweet quotes Gloria Steinem's claim that equal pay is the biggest economic stimulus an economy can have. This reflects the Feminist Movement's argument that equal pay benefits the whole economy. The author endorses this view, shared at a librarians' conference, framing pay equity as a foundation for growth.

- **Climate Change — Training ID `614`, Cluster `2` of `6`** *(Climate Science, Denial/Skepticism & Public Figures)*:
  > Scientists link rising global temperatures and extreme weather to human greenhouse emissions, a central claim of the climate debate. The tweet flatly insists the warming is real and already happening, siding with the scientific consensus and rejecting the skeptics who doubt it.

---

## Quick Start

Read any target's training glosses, stored cluster assignments, and test glosses directly with `pandas` and `openpyxl` (`pip install pandas openpyxl`). Run from the root of the repository:

```python
from pathlib import Path
import pandas as pd


def load(dataset: str, target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return training rows (ID, Gloss, Aspect) and test rows (ID, Gloss) for one target."""
    train = pd.read_excel(Path("Glosses/Train") / dataset / f"{target}_Glosses.xlsx")
    test = pd.read_excel(Path("Glosses/Test") / dataset / f"{target}_Test_Glosses.xlsx")
    matches = sorted((Path("Aspects") / dataset).glob(f"{target}_Aspects.*"))
    if not matches:
        raise FileNotFoundError(f"No cluster file found for {dataset}/{target}")
    aspects = pd.read_csv(matches[0]) if matches[0].suffix == ".csv" else pd.read_excel(matches[0])
    return train.merge(aspects, on="ID", validate="one_to_one"), test


train, test = load("PStance", "Joe_Biden")
print(len(train), len(test))           # 5806 745
print(train["Aspect"].value_counts())  # training posts per cluster (1..10)
```

`dataset` is `"PStance"` or `"SemEval"`, and `target` is any `File prefix` listed in [Datasets and Stored Partitions](#datasets-and-stored-partitions).

---

## Running the Code

The full pipeline lives in [`Implementation/`](Implementation/). To reproduce runs or classify new posts, download the source benchmark texts (see [Matching Annotations to Source Benchmarks](#matching-annotations-to-source-benchmarks)) and configure your OpenAI and Voyage AI API keys:

```bash
cd Implementation
pip install -r requirements.txt
cp .env.example .env        # add OPENAI_API_KEY and VOYAGE_API_KEY

python main.py embed        # 1. extract and cache 1,024-D voyage-4-large embeddings
python main.py run          # 2. run AspectStance (Full & Lite), baselines, random centers, and logistic regression
python main.py zero-shot    # 3. run zero-shot GPT-6 Luna prompting baseline
python main.py few-shot     # 4. run retrieval-augmented few-shot prompting baseline
python main.py report       # 5. compute all summary tables, bootstrap CIs, and confusion matrices
```

Predict the target-level stance and assigned cluster of new posts directly from the command line:

```bash
python main.py predict Feminist_Movement "Equal pay would help the whole economy."
python main.py predict Feminist_Movement "Equal pay would help the whole economy." --lite
```

See **[`Implementation/README.md`](Implementation/README.md)** for full CLI documentation, data placement instructions, Python API usage, hyperparameter tables, and an equation-by-equation mapping from the paper to the source files.

---

## Datasets and Stored Partitions

| Benchmark | Target | File prefix | Train posts | Train IDs | Test posts | Test IDs |
|---|---|---|---:|---|---:|---|
| **P-Stance** | Joe Biden | `Joe_Biden` | 5,806 | `0` to `5805` | 745 | `0` to `744` |
| **P-Stance** | Bernie Sanders | `Bernie_Sanders` | 5,056 | `0` to `5055` | 635 | `0` to `634` |
| **P-Stance** | Donald Trump | `Donald_Trump` | 6,362 | `0` to `6361` | 777 | `0` to `776` |
| **SemEval-2016** | Atheism | `Atheism` | 513 | `101` to `613` | 220 | `10001` to `10220` |
| **SemEval-2016** | Climate Change | `Climate_Change` | 395 | `614` to `1008` | 169 | `10221` to `10389` |
| **SemEval-2016** | Feminist Movement | `Feminist_Movement` | 664 | `1009` to `1672` | 285 | `10390` to `10674` |
| **SemEval-2016** | Hillary Clinton | `Hillary_Clinton` | 639 | `1673` to `2311` | 295 | `10675` to `10969` |
| **SemEval-2016** | Legalization of Abortion | `Legalization_of_Abortion` | 603 | `2312` to `2914` | 280 | `10970` to `11249` |
| **Total** | **8 targets** | | **20,038** | | **3,406** | |

- **P-Stance** contains 17,224 training and 2,157 test posts across three political figures (`FAVOR`, `AGAINST`). The validation split is unused. Note that the released `raw_test_trump.csv` file contains 777 posts (whereas early published summaries list 796).
- **SemEval-2016 Task 6, Subtask A** contains 2,814 training and 1,249 test posts across five targets (`FAVOR`, `AGAINST`, `NONE`). The 100 trial posts (IDs `1` to `100`: 50 Hillary Clinton, 50 Legalization of Abortion) are excluded. `Climate_Change` abbreviates the official target `"Climate Change is a Real Concern"`.

### Matching Annotations to Source Benchmarks

To respect dataset redistribution terms, raw post texts and gold stance labels are not redistributed in this repository. Obtain the original files directly from the benchmark authors:

- **P-Stance:** [Official GitHub repository](https://github.com/chuchun8/PStance) — [Li et al. (ACL-IJCNLP Findings 2021)](https://aclanthology.org/2021.findings-acl.208/)
- **SemEval-2016 Task 6:** [Official dataset page and terms of use](https://saifmohammad.com/WebPages/StanceDataset.htm) — [Mohammad et al. (SemEval 2016)](https://aclanthology.org/S16-1003/)

**ID alignment rules:**
- **P-Stance:** The released CSVs (`raw_train_biden.csv`, `raw_train_bernie.csv`, `raw_train_trump.csv`, and the matching `raw_test_*.csv` files) do not include an `ID` column. Our `ID` is the **0-based row index** in the unmodified file (excluding the header row). For example, Trump training `ID = 4253` is the 4,254th data row in `raw_train_trump.csv`. Assign `ID`s *before* any filtering or sorting.
- **SemEval-2016:** Our `ID` matches the official `ID` column directly (`101`–`2914` for training; `10001`–`11249` for test).

> [!IMPORTANT]
> Because P-Stance `ID`s restart at `0` for every target and every split, an integer such as `ID = 12` appears six times across P-Stance files. Whenever pooling tables across files, always key records jointly by `(dataset, split, target, ID)`.

### Stored Partitions and Cluster Diagnostics

For each target, `Aspects/` releases the `AspectStance-Full` training partition from the refit with the highest training cosine silhouette (Section 6.3 of the paper; corresponding to training snapshot [`f7feb82`](https://github.com/miladallahgholi95/AspectStance/tree/f7feb824f93498dec73a0abd0619b72af87f6b57)). Clusters are numbered `1..K_T` in descending order of training size and are local to each target (`Aspect = 1` for Biden and `Aspect = 1` for Trump are unrelated). `AspectStance-Lite` clusters are refitted per seed and are not part of `Aspects/`.

| Target | Full $K_T$ | Full Silhouette | Lite $K_T$ | Lite Silhouette | Manual Relevance (%) | Direct Theme (%) | Direct + Gloss Theme (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Biden** | 10 | 0.904 | 8 | 0.793 | 83.8 | 65.8 | 89.4 |
| **Sanders** | 10 | 0.947 | 11 | 0.832 | 78.8 | 62.1 | 89.7 |
| **Trump** | 12 | 0.920 | 16 | 0.875 | 82.3 | 54.6 | 87.3 |
| *P-Stance mean* | *32 total* | | | | *81.6* | *60.4* | *88.7* |
| **Atheism** | 6 | 0.959 | 8 | 0.886 | 86.7 | 43.6 | 96.1 |
| **Climate Change** | 6 | 0.890 | 4 | 0.793 | 78.1 | 31.3 | 94.7 |
| **Feminist Movement** | 6 | 0.884 | 7 | 0.836 | 87.7 | 44.3 | 87.5 |
| **Hillary Clinton** | 6 | 0.913 | 6 | 0.889 | 80.2 | 37.2 | 91.9 |
| **Legalization of Abortion** | 6 | 0.929 | 6 | 0.873 | 84.3 | 40.1 | 94.0 |
| *SemEval-2016 mean* | *30 total* | | | | *83.4* | *39.3* | *92.8* |

<sub>**Manual Relevance (%)** (Table 8): blinded single-author check of 3,086 training posts against post-hoc generated cluster names (glosses, labels, and predictions hidden). **Direct / Direct + Gloss Theme (%)** (Figure 6, Appendix E): post-hoc *GPT-6.3 Astra* assessment of common cluster themes with equal cluster weight. Neither diagnostic plays any role in training, cluster selection, or prediction.</sub>

#### Cluster Inventories

<details>
<summary><b>View all 32 P-Stance cluster names and sizes (Table 6 of the paper)</b></summary>

<br>

<sub>An asterisk (`*`) marks a cluster whose descriptive name was generated in a second request to *GPT-6 Luna*; this post-hoc step changed neither cluster assignments nor classifier inputs.</sub>

| Target | Aspect ID | Post-hoc Generated Cluster Name (`AspectStance-Full`) | Train Posts ($n$) |
|---|---:|---|---:|
| **Biden** | 1 | Democratic Party, Primary Race & Partisan Dynamics | 915 |
| **Biden** | 2 | Political Career Record, Policy Positions & Age/Fitness | 863 |
| **Biden** | 3 | Campaign Events, Volunteering, Team Organizing & Iowa | 799 |
| **Biden** | 4 | Ukraine, Hunter Biden & Family Corruption Allegations | 601 |
| **Biden** | 5 | Black Voters, Racial Record & Electoral Appeal | 577 |
| **Biden** | 6 | Personal Conduct, Inappropriate Touching & Sexual Allegations | 536 |
| **Biden** | 7 | Trump/GOP Contrast, Presidential Leadership & Political Commentary\* | 410 |
| **Biden** | 8 | VP Running Mate Selection & Kamala Harris Ticket | 390 |
| **Biden** | 9 | COVID-19 Pandemic, Healthcare & Leadership/Fitness Debates\* | 359 |
| **Biden** | 10 | Barack Obama Administration & Vice-Presidential Legacy | 356 |
| **Sanders** | 1 | Grassroots Movement, Donations, Rallies & Volunteering | 734 |
| **Sanders** | 2 | Progressive Policy Agenda & Long-Term Political Record | 689 |
| **Sanders** | 3 | Supporter Dynamics, Rival Comparisons & General Primary Chatter\* | 671 |
| **Sanders** | 4 | DNC Establishment, Independent Identity & Party Nomination | 629 |
| **Sanders** | 5 | Primary Voting, Electability & Youth/Black Voter Turnout | 620 |
| **Sanders** | 6 | Economic Proposals, Wealth Tax, Wages & Free College | 463 |
| **Sanders** | 7 | Medicare for All & Universal Healthcare Plan | 344 |
| **Sanders** | 8 | Democratic Socialism vs. Communism/Venezuela/Cuba Framing | 339 |
| **Sanders** | 9 | Mainstream/Corporate Media Coverage & Bias | 314 |
| **Sanders** | 10 | Elizabeth Warren Comparison & Progressive Rivalry | 253 |
| **Trump** | 1 | Economic, Trade, Tax & Foreign/Domestic Policy | 914 |
| **Trump** | 2 | Democratic Party, Primary Field & Presidential Race | 694 |
| **Trump** | 3 | COVID-19 Pandemic Response & Public Health Crisis | 637 |
| **Trump** | 4 | Republican Party Leadership, Lawmakers & GOP Conduct | 587 |
| **Trump** | 5 | MAGA/Re-election Campaign, Rallies & QAnon/Online Base | 542 |
| **Trump** | 6 | Personal Persona, General Presidency Appraisal & Online Commentary\* | 528 |
| **Trump** | 7 | Impeachment Inquiry, Ukraine & House/Senate Trial | 473 |
| **Trump** | 8 | November Election, Voting & Electoral Mobilization | 464 |
| **Trump** | 9 | Russia Interference & Mueller Investigation | 438 |
| **Trump** | 10 | Mainstream Media Coverage, Fox News & Press Conflicts | 436 |
| **Trump** | 11 | Family, Business Dealings, Aides' Indictments & Legal/Financial Controversies\* | 389 |
| **Trump** | 12 | Border Wall, Immigration & Government Shutdown | 260 |

</details>

<details>
<summary><b>View all 30 SemEval-2016 cluster names and sizes (Table 7 of the paper)</b></summary>

<br>

<sub>Six SemEval clusters contain *Indirect* in their post-hoc names; 293 of their 434 training posts (67.5%) carry the gold label `NONE`, compared with 18.8% across the remaining 24 SemEval clusters.</sub>

| Target | Aspect ID | Post-hoc Generated Cluster Name (`AspectStance-Full`) | Train Posts ($n$) |
|---|---:|---|---:|
| **Atheism** | 1 | Secularism, Religious Critique, Science & Interfaith Debates | 132 |
| **Atheism** | 2 | Existence of God, Theistic Belief & Trust | 114 |
| **Atheism** | 3 | Christian Faith, Jesus Christ, Bible & Spirituality | 84 |
| **Atheism** | 4 | Indirect & Tangential Religious Mentions | 79 |
| **Atheism** | 5 | Prayer, Worship & Catholic/Devotional Appeals | 53 |
| **Atheism** | 6 | Same-Sex Marriage, SCOTUS & Religious Equality Debates | 51 |
| **Climate Change** | 1 | Environmental Damage, Fossil Fuels, Pollution & Papal Appeals | 94 |
| **Climate Change** | 2 | Climate Science, Denial/Skepticism & Public Figures (Attenborough/Obama) | 79 |
| **Climate Change** | 3 | Renewable Energy, Emissions Reduction & Household Eco-Tips | 67 |
| **Climate Change** | 4 | Extreme Weather, Summer Heat & Rising Temperatures | 61 |
| **Climate Change** | 5 | Paris COP21 Climate Summit, Policy & Global Agreements | 56 |
| **Climate Change** | 6 | Indirect & Tangential Mentions | 38 |
| **Feminist Movement** | 1 | Gender Roles, Beauty Standards, Everyday Sexism & Empowerment | 171 |
| **Feminist Movement** | 2 | Sexual Violence, Rape Culture & #YesAllWomen Harassment | 157 |
| **Feminist Movement** | 3 | Men vs. Women Critiques, Double Standards & Anti-Feminism | 97 |
| **Feminist Movement** | 4 | Gender Equality, Equal Pay & Women's Rights Advocacy | 92 |
| **Feminist Movement** | 5 | Gamergate & Online Gaming Culture Wars | 75 |
| **Feminist Movement** | 6 | Indirect & Tangential Mentions | 72 |
| **Hillary Clinton** | 1 | 2016 Campaign Mobilization, Grassroots Organizing & Electoral Contrasts\* | 143 |
| **Hillary Clinton** | 2 | Private Email Server, Benghazi & Clinton Foundation Scandals | 139 |
| **Hillary Clinton** | 3 | Presidential Competence, Campaign Style & Policy Record | 137 |
| **Hillary Clinton** | 4 | Indirect Political Mentions & Obama/Trump/Party References | 105 |
| **Hillary Clinton** | 5 | Off-Topic Asides, Miscellaneous Remarks & Indirect Mentions\* | 67 |
| **Hillary Clinton** | 6 | LGBTQ+ Rights, Same-Sex Marriage & SCOTUS Equality Ruling | 48 |
| **Legalization of Abortion** | 1 | Pro-Choice Bodily Autonomy & Reproductive Rights | 139 |
| **Legalization of Abortion** | 2 | Pro-Life Advocacy, Unborn Personhood & Sanctity of Life | 139 |
| **Legalization of Abortion** | 3 | Moral Condemnation of Abortion, Killing/Murder & Social Comparisons | 114 |
| **Legalization of Abortion** | 4 | Indirect & Tangential Policy Mentions | 73 |
| **Legalization of Abortion** | 5 | SCOTUS Rulings, Same-Sex Marriage & Conservative Legal Precedents | 72 |
| **Legalization of Abortion** | 6 | Medical Access, Reproductive Healthcare Providers & Clinic Restrictions | 66 |

</details>

<details>
<summary><b>View training cosine silhouette curves (Figure 5) and automated theme coverage (Figure 6)</b></summary>

<br>

<p align="center">
  <img src="assets/silhouette.png" alt="Training cosine silhouette curves across K = 2..30" width="92%">
</p>

<p align="center">
  <img src="assets/theme_coverage.png" alt="Automated cluster theme coverage across all eight targets" width="92%">
</p>

</details>

---

## Method

A separate pipeline is fitted on the training split $\mathcal{D}_T = \{(x_i, y_i)\}_{i=1}^{N_T}$ of each target $T$ and held fixed at test time. Only the final classifier ensemble observes gold stance labels.

1. **Text enrichment (Section 4.1, Eq. 4):**  
   For each post $x$ and target $T$, *GPT-6 Luna* (`gpt-6-luna`, high reasoning effort, default temperature) produces a 30–50 word gloss $\tilde{x} = g(x, T)$ explaining the underlying reference or connection to $T$ ([`Implementation/templates/gloss.txt`](Implementation/templates/gloss.txt)).
2. **Dual-view representation (Section 4.2, Eqs. 5–6):**  
   `voyage-4-large` encodes $x$ and $\tilde{x}$ separately into $\mathbb{R}^{1024}$. A UMAP projection $U : \mathbb{R}^{1024} \to \mathbb{R}^{20}$ is fitted **solely on the training-post embeddings** of $T$ and held fixed to project all training glosses and both views of every test post out of sample:
   $$v = [\,r;\,\tilde{r}\,] = \bigl[\,U(E(x));\, U(E(\tilde{x}))\,\bigr] \in \mathbb{R}^{40}.$$
   In `AspectStance-Lite`, no gloss is used and $v = r \in \mathbb{R}^{20}$. For clustering and cluster assignment only, a unit-length copy $\hat{v} = v / \|v\|_2$ is formed.
3. **Target-specific clustering (Section 4.3, Eq. 7):**  
   Euclidean K-means is run on the normalized training vectors $\{\hat{v}_i\}_{i=1}^{N_T}$ for every $K \in \{2,\dots,30\}$, selecting $K_T$ by maximum mean cosine silhouette (ties broken toward larger $K$). Because arithmetic cluster means $\mu_{T,k}$ are not renormalized to unit length, this is Euclidean K-means on $L_2$-normalized inputs rather than spherical K-means.
4. **Stance prediction & inference routing (Sections 4.5–4.6, Eqs. 8–11):**  
   Every training or test post is assigned to the nearest stored centroid $c = h_T(x) = \arg\min_{k} \|\hat{v} - \mu_{T,k}\|_2$. A soft-voting ensemble of KNN ($k=5$), XGBoost, and random forest receives the **unnormalized** continuous vector concatenated with the one-hot cluster indicator, $z = [v;\, \operatorname{onehot}(c)] \in \mathbb{R}^{40+K_T}$ (or $\mathbb{R}^{20+K_T}$ in `Lite`), and predicts the class maximizing the equally weighted mean probability across the three learners.
5. **Post-hoc inspection (Section 4.4, Appendix E):**  
   After fitting, *GPT-6 Luna* names each stored training cluster from all of its training posts and glosses, and *GPT-6.3 Astra* (`gpt-6.3-astra`, maximum reasoning effort) evaluates theme coverage. Neither output is used by the classifier.

The reported experiments used **Python 3.13**, **scikit-learn 1.9.1**, **XGBoost 3.4.1**, and **umap-learn 0.6.0** (full parameter record in Section 5.4 and Appendix D of the paper).

---

## Results

Performance is evaluated by target-level $F1_{\text{avg}} = (F1_{\text{FAVOR}} + F1_{\text{AGAINST}})/2$ (Eq. 12; errors involving `NONE` in SemEval count against both scored classes) and averaged with equal weight across the targets of each benchmark.

<p align="center">
  <img src="assets/results.png" alt="Test F1avg heatmap of all eight methods across all eight targets" width="94%">
</p>

### Benchmark Averages (Tables 4 & 5)

| System | Representation & Features | P-Stance | SemEval-2016 Task 6A | Protocol |
|---|---|---:|---:|---|
| **AspectStance-Full** | 40-D post + gloss UMAP + $K_T$-D learned one-hot cluster | **91.4** | **86.4** | Mean over 10 refits (seeds `0..9`) |
| **AspectStance-Lite** | 20-D post UMAP + $K_T$-D learned one-hot cluster | **88.9** | **83.5** | Mean over 10 refits (seeds `0..9`) |
| Enriched baseline | 40-D post + gloss UMAP (no cluster feature) | 81.9 | 71.0 | Mean over 10 refits (seeds `0..9`) |
| Post baseline | 20-D post UMAP (no cluster feature) | 79.3 | 68.5 | Mean over 10 refits (seeds `0..9`) |
| Random centers | 40-D post + gloss UMAP + $K_T$-D random-prototype cluster | 79.7 | 77.3 | Mean over 50 runs (5 draws × 10 seeds) |
| Logistic regression | 2,048-D original post + gloss embeddings (10-fold CV $C$) | 82.2 | 72.2 | Deterministic full-split fit |
| Few-shot prompting | *GPT-6 Luna* with 5 retrieved training examples per label | 82.7 | 83.3 | Single pass over test split |
| Zero-shot prompting | *GPT-6 Luna* without training examples | 74.2 | 75.4 | Single pass over test split |

### Individual Base Learners vs. Soft Voting (Table 13)

Every base learner improves substantially on both benchmarks when given the cluster feature, and soft voting outperforms the strongest individual learner (XGBoost) once the cluster feature is present:

| Learner | P-Stance (`Enriched` → `Full`) | Gain | SemEval-2016 (`Enriched` → `Full`) | Gain |
|---|---:|---:|---:|---:|
| KNN | 81.4 → **89.7** | +8.2 | 72.4 → **81.8** | +9.4 |
| XGBoost | 82.9 → **90.6** | +7.7 | 73.9 → **84.5** | +10.7 |
| Random forest | 82.6 → **89.3** | +6.7 | 72.9 → **83.6** | +10.7 |
| **Soft-voting ensemble** | 81.9 → **91.4** | **+9.5** | 71.0 → **86.4** | **+15.4** |

<details>
<summary><b>View test-set confusion matrices of AspectStance-Full across all eight targets (Figure 4)</b></summary>

<br>

<p align="center">
  <img src="assets/confusion.png" alt="Confusion matrices of AspectStance-Full across all eight targets" width="94%">
</p>

</details>

### API Cost Profile (Section 6.2.4)

- **Experimental total:** Generating all 23,444 glosses and naming all 62 clusters cost ~**USD 10.00** (including ~USD 2.00 for naming), plus ~**USD 0.27** at list prices for `voyage-4-large` embeddings (~**USD 10.27** total).
- **Marginal deployment cost (excluding one-time naming):** ~**USD 0.35 per 1,000 posts** for `AspectStance-Full` versus ~**USD 0.005 per 1,000 posts** for `AspectStance-Lite` (post embedding only).

> [!NOTE]
> **Provenance and Reproducibility.** All scores reported in the paper and summarized above were computed from the original experimental cache (glosses and embeddings generated once and stored during experimentation, beginning December 18, 2026). The cleaned reference code in [`Implementation/`](Implementation/) and the test glosses in [`Glosses/Test/`](Glosses/Test/) were packaged and exported afterward in a separate step using the identical prompt instruction and without stance labels. Because hosted LLM APIs are non-deterministic and the reported runs predate this packaged release, executing a fresh pass may yield slightly different numerical values. Per-target score tables, confusion counts, paired intervals, silhouette sweeps, and an offline verification script (`summarize.py`) are provided in **Online Resource 1** (the journal supplement).

---

## Scope and Limitations

- **Latent groups, not verified real-world issues:** Clusters capture geometric neighborhoods in the projected representation space. Members may share a sub-topic, rhetorical framing, target relevance (such as `NONE`-heavy indirect mentions on SemEval), or stance cues; `K_T` should not be read as the true number of issues in a debate.
- **Target-level stance only:** Predictions always estimate the author's overall stance toward target $T$, never sentiment or stance toward an individual cluster theme.
- **Generated text and model exposure:** Glosses are LLM interpretations that can introduce evaluative verbs (present in 18.7% of training glosses vs. 0.5% of posts) or retrospective background facts, and both public benchmarks predate the hosted models. Importantly, `AspectStance-Lite` achieves nearly the same cluster-feature gain (+9.6 and +15.0 F1) without any generated text.
- **Content disclaimer:** Source benchmark posts reflect political and social media discourse and may contain offensive or inaccurate claims; a gloss describes what a post argues without endorsing or verifying it.
- **Evaluated domain:** Empirical findings are scoped to eight English-language targets with labeled training splits and the tabular ensemble studied here; fine-tuned encoders, multilingual settings, unseen targets, and independent multi-rater intrusion tests on held-out posts remain future work.

---

## Citation

If you use the glosses, cluster assignments, or code from this repository, please cite **AspectStance** together with the two underlying benchmark datasets:

```bibtex
@unpublished{allahgholi2026aspectstance,
  author = {Allahgholi, Milad and Rahmani, Hossein},
  title  = {{AspectStance}: Improving Target-Level Stance Detection with Unsupervised Cluster Features},
  year   = {2026},
  note   = {Manuscript under review}
}

@inproceedings{li2021pstance,
  author    = {Li, Yingjie and Sosea, Tiberiu and Sawant, Aditya and Nair, Ajith Jayaraman and Inkpen, Diana and Caragea, Cornelia},
  title     = {{P-Stance}: A Large Dataset for Stance Detection in Political Domain},
  booktitle = {Findings of the Association for Computational Linguistics: ACL-IJCNLP 2021},
  pages     = {2355--2365},
  year      = {2021},
  doi       = {10.18653/v1/2021.findings-acl.208}
}

@inproceedings{mohammad2016semeval,
  author    = {Mohammad, Saif and Kiritchenko, Svetlana and Sobhani, Parinaz and Zhu, Xiaodan and Cherry, Colin},
  title     = {{SemEval-2016} Task 6: Detecting Stance in Tweets},
  booktitle = {Proceedings of the 10th International Workshop on Semantic Evaluation (SemEval-2016)},
  pages     = {31--41},
  year      = {2016},
  doi       = {10.18653/v1/S16-1003}
}
```

Questions, bug reports, and correspondence are welcome via [GitHub Issues](https://github.com/miladallahgholi95/AspectStance/issues) or by email to **Hossein Rahmani** (`h_rahmani@iust.ac.ir`) and **Milad Allahgholi** (`milad_allahgholi@comp.iust.ac.ir`).
