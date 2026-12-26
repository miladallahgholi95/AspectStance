"""Turn the saved runs into the tables of Section 6 and Appendix C."""

import pandas as pd

import config
from dataset import TARGETS
from evaluation import SCORED_LABELS, class_f1, f1_avg, paired_bootstrap
from experiment import ENRICHED, FULL, LITE, LOGISTIC, POST, RANDOM, results_folder
from prompting import FEW_SHOT, ZERO_SHOT

LEARNERS = [f"{name} {system}" for name in ("KNN", "XGBoost", "Random forest") for system in (ENRICHED, FULL)]
SYSTEMS = [FULL, LITE, ENRICHED, POST, RANDOM, LOGISTIC, FEW_SHOT, ZERO_SHOT, *LEARNERS]


def write_report():
    targets = [target for target in TARGETS if has_refits(target)]
    if not targets:
        raise SystemExit("No results found. Start with: python main.py run")

    scores = target_scores(targets)
    benchmarks = benchmark_scores(scores)
    tables = {
        "target_scores": scores,
        "benchmark_scores": benchmarks,
        "gains": gains(benchmarks),
        "paired_differences": paired_differences(targets, scores),
        "confusion_matrices": pd.concat([confusion_matrix(target) for target in targets]),
        "class_scores": pd.DataFrame([class_scores(target) for target in targets]),
        "stored_partitions": pd.DataFrame([store_partition(target) for target in targets]),
    }
    save_tables(tables)


def save_tables(tables):
    folder = config.RESULTS_DIR / "report"
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=name in ("benchmark_scores", "gains"))
        print(f"\n{name.replace('_', ' ').capitalize()}\n{table.round(3).to_string()}")


def target_scores(targets):
    """Mean and standard deviation over runs (Tables 4, 12, and 13)."""
    rows = []
    for target in targets:
        runs = load_runs(target, "predictions").groupby(["System", "Seed", "Draw"])
        f1 = runs[["Stance", "Prediction"]].apply(lambda run: f1_avg(run["Stance"], run["Prediction"]))
        summary = f1.groupby("System").agg(["mean", "std"])
        for system in SYSTEMS:
            if system in summary.index:
                mean, deviation = summary.loc[system]
                rows.append([target.benchmark, target.key, system, mean, deviation])
    return pd.DataFrame(rows, columns=["Benchmark", "Target", "System", "F1", "SD"])


def benchmark_scores(scores):
    """Average over targets with equal weight (Table 5)."""
    averages = scores.groupby(["System", "Benchmark"])["F1"].mean().unstack()
    return averages.reindex([system for system in SYSTEMS if system in averages.index])


def gains(benchmarks):
    """Differences that answer RQ1, RQ3, and RQ4 (Sections 6.1 and 6.2)."""
    system = benchmarks.T
    cluster_with_gloss = system[FULL] - system[ENRICHED]
    cluster_without_gloss = system[LITE] - system[POST]
    return pd.DataFrame(
        {
            "Cluster feature, with glosses": cluster_with_gloss,
            "Cluster feature, without glosses": cluster_without_gloss,
            "Interaction": cluster_with_gloss - cluster_without_gloss,
            "Gloss, with cluster feature": system[FULL] - system[LITE],
            "Gloss, without cluster feature": system[ENRICHED] - system[POST],
            "Learned over random centers": system[FULL] - system[RANDOM],
        }
    ).T


def paired_differences(targets, scores):
    """Bootstrap intervals and the range when one target is left out (Table 4, Section 6.1)."""
    by_target = scores.pivot(index="Target", columns="System", values="F1")
    rows = []
    for benchmark in scores["Benchmark"].unique():
        members = [target for target in targets if target.benchmark == benchmark]
        aligned = [align_predictions(target) for target in members]
        for comparator in (ENRICHED, LITE):
            difference, low, high = paired_bootstrap(aligned, FULL, comparator)
            row = {
                "Benchmark": benchmark,
                "Comparison": f"{FULL} minus {comparator}",
                "Difference": difference,
                "Lower 95%": low,
                "Upper 95%": high,
            }
            if len(members) > 1:
                gaps = (by_target[FULL] - by_target[comparator])[[target.key for target in members]]
                without_one = [gaps.drop(key).mean() for key in gaps.index]
                row |= {"Leave-one-out min": min(without_one), "Leave-one-out max": max(without_one)}
            rows.append(row)
    return pd.DataFrame(rows)


def align_predictions(target):
    """Return the stances and, for each compared system, a seeds-by-posts array of predictions."""
    runs = load_runs(target, "predictions")
    stances = runs.drop_duplicates("ID").set_index("ID")["Stance"]
    predictions = {
        system: runs[runs["System"] == system]
        .pivot(index="Seed", columns="ID", values="Prediction")[stances.index]
        .to_numpy()
        for system in (FULL, ENRICHED, LITE)
    }
    return stances.to_numpy(), predictions


def averaged_predictions(target):
    """Label with the highest probability of Full after averaging over the refits."""
    runs = load_runs(target, "probabilities")
    averages = runs.groupby(["ID", "Stance"])[target.labels].mean()
    return averages.idxmax(axis=1).rename("Prediction").reset_index()


def confusion_matrix(target):
    """Gold labels in rows, predicted labels in columns (Figure 4)."""
    posts = averaged_predictions(target)
    counts = pd.crosstab(posts["Stance"], posts["Prediction"])
    counts = counts.reindex(index=target.labels, columns=target.labels, fill_value=0)
    counts.insert(0, "Target", target.key)
    return counts.rename_axis(index="Stance", columns=None).reset_index()


def class_scores(target):
    posts = averaged_predictions(target)
    f1 = class_f1(posts["Stance"], posts["Prediction"], target.labels)
    return {
        "Target": target.key,
        **dict(zip(target.labels, f1)),
        "F1avg": f1[: len(SCORED_LABELS)].mean(),
        "Macro-F1": f1.mean(),
        "Errors": (posts["Stance"] != posts["Prediction"]).sum(),
    }


def store_partition(target):
    """Save the Full partition with the highest silhouette, in the format of the Aspects folder."""
    curves = load_runs(target, "silhouettes")
    best = {
        system: curve.sort_values(["Silhouette", "K", "Seed"], ascending=[False, False, True]).iloc[0]
        for system, curve in curves.groupby("System")
    }

    seed = int(best[FULL]["Seed"])
    path = config.RESULTS_DIR / "Aspects" / target.benchmark / f"{target.key}_Aspects.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    clusters = pd.read_csv(results_folder(target, f"seed_{seed}") / "clusters.csv")
    clusters.to_csv(path, index=False)

    return {
        "Target": target.key,
        "Seed": seed,
        "Full K": int(best[FULL]["K"]),
        "Full silhouette": best[FULL]["Silhouette"],
        "Lite K": int(best[LITE]["K"]),
        "Lite silhouette": best[LITE]["Silhouette"],
    }


def load_runs(target, name):
    files = sorted(results_folder(target, "").glob(f"*/{name}.csv"))
    return pd.concat(map(pd.read_csv, files), ignore_index=True)


def has_refits(target):
    return any(results_folder(target, "").glob("seed_*/predictions.csv"))
