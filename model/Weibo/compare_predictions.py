import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def load_glob_csvs(patterns):
    paths = []
    for pattern in patterns:
        paths.extend(glob.glob(pattern))
    paths = sorted(set(paths))
    if not paths:
        raise FileNotFoundError(f"No files matched: {patterns}")
    return paths


def load_model_predictions(paths, model_name, pred_col="pred", prob_prefix=None):
    frames = []
    for path in paths:
        df = pd.read_csv(path)
        if "eid" not in df.columns or "label" not in df.columns:
            raise ValueError(f"{path} must contain eid and label columns.")

        temp = df.copy()
        temp["eid"] = temp["eid"].astype(str)

        if pred_col not in temp.columns:
            logit_cols = [col for col in temp.columns if col.startswith("logit_")]
            if logit_cols:
                temp[pred_col] = temp[logit_cols].to_numpy().argmax(axis=1)
            else:
                raise ValueError(f"{path} must contain {pred_col} or logit_* columns.")

        keep_cols = ["eid", "label", pred_col]
        rename_map = {pred_col: f"{model_name}_pred"}

        if prob_prefix:
            prob_cols = [col for col in temp.columns if col.startswith(prob_prefix)]
            keep_cols.extend(prob_cols)
            rename_map.update({col: f"{model_name}_{col}" for col in prob_cols})

        frames.append(temp[keep_cols].rename(columns=rename_map))

    merged = pd.concat(frames, ignore_index=True)
    dup = merged.duplicated(subset=["eid"], keep=False)
    if dup.any():
        label_conflict = merged.groupby("eid")["label"].nunique()
        bad = label_conflict[label_conflict > 1]
        if not bad.empty:
            raise ValueError(f"Conflicting labels found for {model_name}: {bad.index.tolist()[:10]}")
        merged = merged.drop_duplicates(subset=["eid"], keep="first").reset_index(drop=True)

    return merged


def load_logits(paths, prefix):
    frames = []
    for path in paths:
        df = pd.read_csv(path)
        if "eid" not in df.columns or "label" not in df.columns:
            raise ValueError(f"{path} must contain eid and label columns.")
        logit_cols = [col for col in df.columns if col.startswith("logit_")]
        if not logit_cols:
            raise ValueError(f"{path} must contain logit_* columns.")
        temp = df[["eid", "label"] + logit_cols].copy()
        temp["eid"] = temp["eid"].astype(str)
        temp = temp.rename(columns={col: f"{prefix}_{col}" for col in logit_cols})
        frames.append(temp)

    merged = pd.concat(frames, ignore_index=True)
    dup = merged.duplicated(subset=["eid"], keep=False)
    if dup.any():
        label_conflict = merged.groupby("eid")["label"].nunique()
        bad = label_conflict[label_conflict > 1]
        if not bad.empty:
            raise ValueError(f"Conflicting labels found for {prefix}: {bad.index.tolist()[:10]}")
        merged = merged.drop_duplicates(subset=["eid"], keep="first").reset_index(drop=True)

    return merged


def compute_metrics(df, pred_col):
    y_true = df["label"].to_numpy()
    y_pred = df[pred_col].to_numpy()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, digits=4),
    }


def plot_metric_bars(result_df, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(result_df["model"], result_df["accuracy"], color="#4C78A8")
    axes[0].set_title("Accuracy")
    axes[0].set_ylim(0, 1)
    axes[1].bar(result_df["model"], result_df["macro_f1"], color="#F58518")
    axes[1].set_title("Macro F1")
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(metrics_map, output_path):
    model_names = list(metrics_map.keys())
    fig, axes = plt.subplots(1, len(model_names), figsize=(4 * len(model_names), 4))
    if len(model_names) == 1:
        axes = [axes]

    for ax, model_name in zip(axes, model_names):
        cm = np.array(metrics_map[model_name]["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(model_name)
        ax.set_xlabel("Pred")
        ax.set_ylabel("True")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_correctness_overlap(df, model_pred_cols, output_path):
    correctness = pd.DataFrame({"eid": df["eid"], "label": df["label"]})
    for model_name, pred_col in model_pred_cols.items():
        correctness[f"{model_name}_correct"] = (df["label"] == df[pred_col]).astype(int)

    summary = []
    for model_name in model_pred_cols:
        summary.append({
            "model": model_name,
            "correct": correctness[f"{model_name}_correct"].sum(),
            "wrong": len(correctness) - correctness[f"{model_name}_correct"].sum(),
        })
    summary_df = pd.DataFrame(summary)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(summary_df["model"], summary_df["correct"], label="Correct", color="#54A24B")
    ax.bar(summary_df["model"], summary_df["wrong"], bottom=summary_df["correct"], label="Wrong", color="#E45756")
    ax.set_title("Correct vs Wrong Counts")
    ax.legend()
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare BERT, BiGCN, router, and weighted ensemble predictions.")
    parser.add_argument("--bert_logits", nargs="+", required=True, help="Glob(s) for BERT logits csv files.")
    parser.add_argument("--bigcn_logits", nargs="+", required=True, help="Glob(s) for BiGCN logits csv files.")
    parser.add_argument("--router_predictions", nargs="*", default=None, help="Optional router prediction csv file(s).")
    parser.add_argument("--weight_bert", type=float, default=0.5, help="Weight for BERT logits in weighted ensemble.")
    parser.add_argument("--weight_bigcn", type=float, default=0.5, help="Weight for BiGCN logits in weighted ensemble.")
    parser.add_argument("--output_dir", type=str, default="./compare_out")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    bert_paths = load_glob_csvs(args.bert_logits)
    bigcn_paths = load_glob_csvs(args.bigcn_logits)
    bert_logits = load_logits(bert_paths, "bert")
    bigcn_logits = load_logits(bigcn_paths, "bigcn")

    bert_preds = load_model_predictions(bert_paths, "bert")
    bigcn_preds = load_model_predictions(bigcn_paths, "bigcn")

    merged = bert_logits.merge(bigcn_logits, on=["eid", "label"], how="inner")
    merged = merged.merge(bert_preds[["eid", "bert_pred"]], on="eid", how="inner")
    merged = merged.merge(bigcn_preds[["eid", "bigcn_pred"]], on="eid", how="inner")

    router_metrics_name = None
    if args.router_predictions:
        router_paths = load_glob_csvs(args.router_predictions)
        router_preds = load_model_predictions(router_paths, "router", pred_col="pred", prob_prefix="router_prob_")
        merged = merged.merge(router_preds, on=["eid", "label"], how="inner")
        router_metrics_name = "router"

    if merged.empty:
        raise RuntimeError("No overlapping eid values found across the provided files.")

    weighted_logits = (
        args.weight_bert * merged[["bert_logit_0", "bert_logit_1"]].to_numpy() +
        args.weight_bigcn * merged[["bigcn_logit_0", "bigcn_logit_1"]].to_numpy()
    )
    merged["weighted_pred"] = weighted_logits.argmax(axis=1)

    metrics_map = {
        "bert": compute_metrics(merged, "bert_pred"),
        "bigcn": compute_metrics(merged, "bigcn_pred"),
        "weighted": compute_metrics(merged, "weighted_pred"),
    }
    if router_metrics_name:
        metrics_map["router"] = compute_metrics(merged, "router_pred")

    result_rows = []
    for model_name, metrics in metrics_map.items():
        result_rows.append({
            "model": model_name,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
        })
    result_df = pd.DataFrame(result_rows).sort_values(by=["macro_f1", "accuracy"], ascending=False).reset_index(drop=True)

    result_df.to_csv(os.path.join(args.output_dir, "metrics_summary.csv"), index=False, encoding="utf-8-sig")
    merged.to_csv(os.path.join(args.output_dir, "aligned_predictions.csv"), index=False, encoding="utf-8-sig")

    detailed_metrics = {
        "sample_count": len(merged),
        "weights": {
            "bert": args.weight_bert,
            "bigcn": args.weight_bigcn,
        },
        "metrics": metrics_map,
    }
    with open(os.path.join(args.output_dir, "metrics_detail.json"), "w", encoding="utf-8") as f:
        json.dump(detailed_metrics, f, ensure_ascii=False, indent=2)

    plot_metric_bars(result_df, os.path.join(args.output_dir, "metric_bars.png"))
    plot_confusion_matrices(metrics_map, os.path.join(args.output_dir, "confusion_matrices.png"))
    plot_correctness_overlap(
        merged,
        {name: f"{name}_pred" for name in ["bert", "bigcn"] if f"{name}_pred" in merged.columns} |
        ({"router": "router_pred"} if "router_pred" in merged.columns else {}) |
        {"weighted": "weighted_pred"},
        os.path.join(args.output_dir, "correct_wrong_counts.png"),
    )

    print("[INFO] aligned sample count:", len(merged))
    print("[INFO] comparison summary:")
    print(result_df.to_string(index=False))
    print("[INFO] outputs saved to:", os.path.abspath(args.output_dir))


if __name__ == "__main__":
    main()
