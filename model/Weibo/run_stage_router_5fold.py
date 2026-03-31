import argparse
import json
import os
import subprocess
import sys

import matplotlib.pyplot as plt
import pandas as pd


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
SINGLE_FOLD_SCRIPT = os.path.join(SCRIPT_DIR, "train_stage_aware_router.py")


def run_fold(args, fold_index: int):
    fold_output_dir = os.path.join(args.output_dir, f"fold_{fold_index}")
    os.makedirs(fold_output_dir, exist_ok=True)

    command = [
        sys.executable,
        SINGLE_FOLD_SCRIPT,
        "--posts_dir",
        args.posts_dir,
        "--label_path",
        args.label_path,
        "--early_events",
        args.early_events,
        "--mid_events",
        args.mid_events,
        "--late_events",
        args.late_events,
        "--early_graph_dir",
        args.early_graph_dir,
        "--mid_graph_dir",
        args.mid_graph_dir,
        "--late_graph_dir",
        args.late_graph_dir,
        "--fold_index",
        str(fold_index),
        "--router_train_ratio",
        str(args.router_train_ratio),
        "--train_subset_ratio",
        str(args.train_subset_ratio),
        "--router_subset_ratio",
        str(args.router_subset_ratio),
        "--test_subset_ratio",
        str(args.test_subset_ratio),
        "--bert_epochs",
        str(args.bert_epochs),
        "--bigcn_epochs",
        str(args.bigcn_epochs),
        "--bert_train_bs",
        str(args.bert_train_bs),
        "--bert_eval_bs",
        str(args.bert_eval_bs),
        "--bigcn_batch_size",
        str(args.bigcn_batch_size),
        "--bert_lr",
        str(args.bert_lr),
        "--bigcn_lr",
        str(args.bigcn_lr),
        "--bigcn_weight_decay",
        str(args.bigcn_weight_decay),
        "--bert_max_length",
        str(args.bert_max_length),
        "--weight_grid",
        args.weight_grid,
        "--seed",
        str(args.seed + fold_index),
        "--fold_seed",
        str(args.fold_seed),
        "--output_dir",
        fold_output_dir,
    ]

    if args.train_subset_size > 0:
        command.extend(["--train_subset_size", str(args.train_subset_size)])
    if args.router_subset_size > 0:
        command.extend(["--router_subset_size", str(args.router_subset_size)])
    if args.test_subset_size > 0:
        command.extend(["--test_subset_size", str(args.test_subset_size)])
    if args.bert_model_name:
        command.extend(["--bert_model_name", args.bert_model_name])

    print(f"[INFO] running fold={fold_index} -> {fold_output_dir}")
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)
    return fold_output_dir


def collect_fold_results(fold_output_dir: str, fold_index: int):
    overall_path = os.path.join(fold_output_dir, "overall_comparison.csv")
    stage_path = os.path.join(fold_output_dir, "stage_comparison.csv")
    detail_path = os.path.join(fold_output_dir, "metrics_detail.json")

    overall_df = pd.read_csv(overall_path)
    stage_df = pd.read_csv(stage_path)
    overall_df["fold"] = fold_index
    stage_df["fold"] = fold_index

    fixed_weight = None
    if os.path.exists(detail_path):
        with open(detail_path, "r", encoding="utf-8") as f:
            detail = json.load(f)
        fixed_weight = detail.get("best_fixed_weight", {})

    return overall_df, stage_df, fixed_weight


def summarize_results(overall_df: pd.DataFrame, stage_df: pd.DataFrame, output_dir: str):
    overall_summary = (
        overall_df.groupby("method")
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            sample_count_mean=("sample_count", "mean"),
        )
        .reset_index()
        .sort_values(["macro_f1_mean", "accuracy_mean"], ascending=False)
        .reset_index(drop=True)
    )

    stage_summary = (
        stage_df.groupby(["stage", "method"])
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            sample_count_mean=("sample_count", "mean"),
        )
        .reset_index()
    )
    stage_summary["stage"] = pd.Categorical(stage_summary["stage"], categories=["early", "mid", "late"], ordered=True)
    stage_summary = stage_summary.sort_values(["stage", "macro_f1_mean", "accuracy_mean"], ascending=[True, False, False]).reset_index(drop=True)

    overall_summary.to_csv(os.path.join(output_dir, "overall_5fold_summary.csv"), index=False, encoding="utf-8-sig")
    stage_summary.to_csv(os.path.join(output_dir, "stage_5fold_summary.csv"), index=False, encoding="utf-8-sig")

    return overall_summary, stage_summary


def plot_5fold_summary(overall_summary: pd.DataFrame, stage_summary: pd.DataFrame, output_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(overall_summary["method"], overall_summary["accuracy_mean"], color="#4C78A8")
    axes[0].set_title("5-Fold Mean Accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(overall_summary["method"], overall_summary["macro_f1_mean"], color="#F58518")
    axes[1].set_title("5-Fold Mean Macro F1")
    axes[1].set_ylim(0, 1)
    axes[1].tick_params(axis="x", rotation=20)
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "overall_5fold_comparison.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    for method_name in stage_summary["method"].unique():
        method_df = stage_summary[stage_summary["method"] == method_name].copy().sort_values("stage")
        axes[0].plot(method_df["stage"], method_df["accuracy_mean"], marker="o", linewidth=2, label=method_name)
        axes[1].plot(method_df["stage"], method_df["macro_f1_mean"], marker="o", linewidth=2, label=method_name)
    axes[0].set_title("5-Fold Mean Accuracy by Stage")
    axes[1].set_title("5-Fold Mean Macro F1 by Stage")
    axes[0].set_ylim(0, 1)
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.35)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "stage_5fold_curves.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run 5-fold stage-aware router experiments and aggregate results.")
    parser.add_argument("--posts_dir", type=str, required=True)
    parser.add_argument("--label_path", type=str, default=os.path.join(PROJECT_ROOT, "data", "Weibo", "weibo_id_label.txt"))
    parser.add_argument("--early_events", type=str, required=True)
    parser.add_argument("--mid_events", type=str, required=True)
    parser.add_argument("--late_events", type=str, required=True)
    parser.add_argument("--early_graph_dir", type=str, required=True)
    parser.add_argument("--mid_graph_dir", type=str, required=True)
    parser.add_argument("--late_graph_dir", type=str, required=True)
    parser.add_argument("--folds", type=str, default="0,1,2,3,4")
    parser.add_argument("--router_train_ratio", type=float, default=0.25)
    parser.add_argument("--train_subset_ratio", type=float, default=0.1)
    parser.add_argument("--train_subset_size", type=int, default=0)
    parser.add_argument("--router_subset_ratio", type=float, default=1.0)
    parser.add_argument("--router_subset_size", type=int, default=0)
    parser.add_argument("--test_subset_ratio", type=float, default=0.1)
    parser.add_argument("--test_subset_size", type=int, default=0)
    parser.add_argument("--weight_grid", type=str, default="0.5,0.6,0.7,0.8,0.9")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold_seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=os.path.join(PROJECT_ROOT, "stage_router_5fold_out"))
    parser.add_argument("--bert_model_name", type=str, default="bert-base-chinese")
    parser.add_argument("--bert_epochs", type=int, default=2)
    parser.add_argument("--bert_train_bs", type=int, default=8)
    parser.add_argument("--bert_eval_bs", type=int, default=16)
    parser.add_argument("--bert_lr", type=float, default=2e-5)
    parser.add_argument("--bert_max_length", type=int, default=128)
    parser.add_argument("--bigcn_epochs", type=int, default=2)
    parser.add_argument("--bigcn_batch_size", type=int, default=16)
    parser.add_argument("--bigcn_lr", type=float, default=5e-4)
    parser.add_argument("--bigcn_weight_decay", type=float, default=1e-4)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    fold_indices = [int(x.strip()) for x in args.folds.split(",") if x.strip()]

    all_overall = []
    all_stage = []
    fixed_weights = []

    for fold_index in fold_indices:
        fold_output_dir = run_fold(args, fold_index)
        overall_df, stage_df, fixed_weight = collect_fold_results(fold_output_dir, fold_index)
        all_overall.append(overall_df)
        all_stage.append(stage_df)
        if fixed_weight:
            fixed_weights.append(
                {
                    "fold": fold_index,
                    "bert_weight": fixed_weight.get("bert_weight"),
                    "bigcn_weight": fixed_weight.get("bigcn_weight"),
                    "macro_f1": fixed_weight.get("macro_f1"),
                }
            )

    all_overall_df = pd.concat(all_overall, ignore_index=True)
    all_stage_df = pd.concat(all_stage, ignore_index=True)
    all_overall_df.to_csv(os.path.join(args.output_dir, "all_folds_overall.csv"), index=False, encoding="utf-8-sig")
    all_stage_df.to_csv(os.path.join(args.output_dir, "all_folds_stage.csv"), index=False, encoding="utf-8-sig")

    if fixed_weights:
        pd.DataFrame(fixed_weights).to_csv(
            os.path.join(args.output_dir, "fixed_weight_by_fold.csv"),
            index=False,
            encoding="utf-8-sig",
        )

    overall_summary, stage_summary = summarize_results(all_overall_df, all_stage_df, args.output_dir)
    plot_5fold_summary(overall_summary, stage_summary, args.output_dir)

    print("[INFO] 5-fold overall summary:")
    print(overall_summary.to_string(index=False))
    print("[INFO] outputs saved to:", os.path.abspath(args.output_dir))


if __name__ == "__main__":
    main()
