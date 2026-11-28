import json
from pathlib import Path
import pandas as pd
import os
import matplotlib.pyplot as plt

ROOT = Path("starter_kit/ablation_studies/rrf/results/dev/Fusion_of_all_4_components")

OUT = "analysis/ablation_bars.png"

MODEL_FILES = {
    "Llama 3.1 8B": {"appender": "results/llama/results_dev_appender.json",
                     "expansion": "results/llama/results_dev_expansion.json",
                     "hyde": "baselines_official/hyde_llama_v1/summary_dev.json"},
    "GPT-6.1 Sol": {"appender": "data/rewrite_results_sol/dev/appender/results_dev.json",
                    "expansion": "data/rewrite_results_sol/dev/expansion/results_dev.json",
                    "hyde": "baselines_official/hyde_v1/summary_dev.json"},
}
LABELS = {"rrf": "Fusion (all 4)", "expansion": "Expansion", "appender": "Appender",
          "history": "History", "hyde": "HyDE"}
METRICS = {"ndcg10": "nDCG@10", "mrr10": "MRR@10",
           "recall100": "Recall@100", "recall1000": "Recall@1000"}

HIGHLIGHT = "#1f3a5f"
OTHER = "#c8ccd2"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"

def build_table():
    rows = []
    domains = sorted(os.listdir(ROOT))
    for domain in domains:
        domain_folder = os.path.join(ROOT, domain)
        if not os.path.isdir(domain_folder):
            continue
                    
        with open(os.path.join(domain_folder, "per_query_metrics.json"), encoding="utf-8") as f:
            per_query_metrics = json.load(f)
        for q, methods in per_query_metrics.items():
            turn = int(q.rsplit("_turn_", 1)[1])
            for method, scores in methods.items():

                row = {"domain": domain, "qid": q, "turn": turn, "method": method,
                       "ndcg10": scores["NDCG@10"], "mrr10": scores["MRR@10"],
                       "recall100": scores["Recall@100"], "recall1000": scores["Recall@1000"]}
                rows.append(row)
    return pd.DataFrame(rows)

def macro_average(table, metrics=METRICS):
    per_domain = table.groupby(["method", "domain"])[list(metrics)].mean()
    return per_domain.groupby("method").mean()

def plot_ablation_bars(table, out=OUT, highlight="rrf", labels=LABELS, metrics=METRICS):
    """Bar chart of macro-averaged scores per method, one panel per metric; saves it to out."""
    scores = macro_average(table, metrics)
    print(scores.round(4))

    order = scores[list(metrics)[0]].sort_values().index   # same row order in every panel
    fig, axes = plt.subplots(1, len(metrics),figsize= (4.5 * len(metrics), 3.2), sharey=True)
    for ax, (metric, title) in zip(axes, metrics.items()):
        ordered = scores[metric].loc[order]
        names = [labels.get(m, m) for m in ordered.index]
        colors = [HIGHLIGHT if m == highlight else OTHER for m in ordered.index]
        bars = ax.barh(names, ordered.values, color=colors)
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_title(title)
        ax.set_xlim(0, min(1.0, ordered.max() * 1.18))

    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"saved {out}")
    return scores

def load_model_scores(model_files=MODEL_FILES):
    """Macro nDCG@10 per method for each model, from the rewrite and HyDE result files."""
    rows = []
    for model, files in model_files.items():
        for prompt in ("appender", "expansion"):
            with open(files[prompt], encoding="utf-8") as f:
                per_domain = json.load(f)["per_domain"]
            for column, label in (("rewrite", prompt.title()),
                                  ("rewrite_hist", prompt.title() + " + history")):
                scores = [per_domain[domain][column] for domain in per_domain]
                rows.append({"model": model, "method": label, "ndcg10": sum(scores) / len(scores)})
            history = [per_domain[domain]["hist"] for domain in per_domain]
        with open(files["hyde"], encoding="utf-8") as f:
            per_domain = json.load(f)["per_domain"]
        scores = [per_domain[domain]["method_metrics"]["hyde"]["NDCG@10"] for domain in per_domain]
        rows.append({"model": model, "method": "HyDE", "ndcg10": sum(scores) / len(scores)})
    return pd.DataFrame(rows), sum(history) / len(history)

def plot_model_bars(out="analysis/llama_vs_gpt.png", model_files=MODEL_FILES):
    scores, history = load_model_scores(model_files)
    ax = scores.pivot(index="method", columns="model", values="ndcg10").plot(kind="bar", rot=0, figsize=(8, 4))
    ax.axhline(history, color="black", linestyle="--", label="History appended")
    ax.set_ylim(0, 0.55)
    ax.set_ylabel("nDCG@10")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()



def plot_distribution(table, out="analysis/distribution.png", metric="ndcg10"):
    """Box plot of per-turn scores for each method (shows how many turns score 0)."""
    groups = {LABELS.get(m, m): g[metric].values for m, g in table.groupby("method")}
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.boxplot(list(groups.values()), tick_labels=list(groups.keys()))
    ax.set_ylabel(f"{metric} per turn")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


def plot_gain_over(table, out="analysis/gain.png", method="rrf", baseline="history", metric="ndcg10"):
    """Per-domain difference between two methods and bars right of 0 = method wins."""
    scores = table.groupby(["method", "domain"])[metric].mean().unstack("method")
    gain = (scores[method] - scores[baseline]).sort_values()
    colors = ["#257de0" if g > 0 else "#e76624" for g in gain]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(gain.index, gain.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(f"{metric}: {LABELS.get(method, method)} minus {LABELS.get(baseline, baseline)}")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()

def plot_by_turn(table, out="analysis/by_turn.png", metric="ndcg10"):
    """Line per method.score at turn 1, 2, 3+ (macro over domains)."""
    table = table.assign(bucket=table["turn"].clip(upper=3))
    per_domain = table.groupby(["method", "bucket", "domain"])[metric].mean()
    scores = per_domain.groupby(["method", "bucket"]).mean().unstack("method")
    ax = scores.rename(columns=LABELS).plot(marker="o", figsize=(6, 4))
    ax.set_xticks([1, 2, 3], ["Turn 1", "Turn 2", "Turn 3+"])
    ax.set_xlabel("")
    ax.set_ylabel(metric)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()



if __name__ == "__main__":
    table = build_table()
    print(table.head())
    print(table.groupby("method")[["ndcg10", "recall100"]].mean())
    table.to_csv("per_query_table.csv", index=False)
    plot_ablation_bars(table)
    plot_by_turn(table)
    plot_gain_over(table)
    plot_distribution(table)




