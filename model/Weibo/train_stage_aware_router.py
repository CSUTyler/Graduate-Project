import argparse
import inspect
import json
import os
import random
import sys
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset as TorchDataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(PROJECT_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from model.Weibo.BiGCN_Weibo import Net


@dataclass
class StageConfig:
    name: str
    events_path: str
    graph_mode: str
    graph_dir: str


def build_fixed_weibo_folds(label_path: str, fold_seed: int):
    false_ids = []
    true_ids = []

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            eid, label = line.split(" ")[:2]
            if int(label) == 0:
                false_ids.append(str(eid))
            else:
                true_ids.append(str(eid))

    rng = random.Random(fold_seed)
    rng.shuffle(false_ids)
    rng.shuffle(true_ids)

    false_chunk = int(len(false_ids) * 0.2)
    true_chunk = int(len(true_ids) * 0.2)
    folds = []

    for fold_idx in range(5):
        false_start = fold_idx * false_chunk
        true_start = fold_idx * true_chunk

        if fold_idx < 4:
            false_test = false_ids[false_start:false_start + false_chunk]
            true_test = true_ids[true_start:true_start + true_chunk]
        else:
            false_test = false_ids[false_start:]
            true_test = true_ids[true_start:]

        test_ids = false_test + true_test
        test_set = set(test_ids)
        train_ids = [eid for eid in false_ids + true_ids if eid not in test_set]
        rng.shuffle(test_ids)
        rng.shuffle(train_ids)
        folds.append((train_ids, test_ids))

    return folds


def parse_stage_events(events_path: str):
    rows = []
    with open(events_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            eid = parts[0].split("eid:")[-1].strip()
            label = int(parts[1].split("label:")[-1].strip())
            visible_ids = parts[-1].split()
            rows.append((eid, label, visible_ids))
    return pd.DataFrame(rows, columns=["eid", "label", "visible_ids"])


def load_event_posts(posts_dir: str, eid: str):
    path = os.path.join(posts_dir, f"{eid}.json")
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, list):
        raise ValueError(f"{path} must be a JSON list.")
    return obj


def build_stage_text_df(events_path: str, posts_dir: str):
    event_df = parse_stage_events(events_path)
    texts = []
    root_mids = []
    for _, row in event_df.iterrows():
        posts = load_event_posts(posts_dir, row["eid"])
        post_map = {str(item["id"]): item for item in posts}
        ordered_texts = []
        for pid in row["visible_ids"]:
            item = post_map.get(str(pid))
            if not item:
                continue
            text = item.get("original_text", "") or item.get("text", "") or ""
            text = str(text).strip()
            if text:
                ordered_texts.append(text)
        texts.append(" [SEP] ".join(ordered_texts))
        root_mids.append(str(posts[0]["mid"]) if posts else None)

    event_df = event_df.copy()
    event_df["text"] = texts
    event_df["root_mid"] = root_mids
    event_df = event_df[event_df["text"].str.len() > 0].reset_index(drop=True)
    return event_df


def sample_ids(ids, label_map, subset_ratio, subset_size, seed):
    ids = [str(x) for x in ids]
    if subset_ratio >= 1.0 and subset_size <= 0:
        return ids

    rng = np.random.default_rng(seed)
    by_label = {}
    for eid in ids:
        label = label_map.get(eid)
        if label is None:
            continue
        by_label.setdefault(label, []).append(eid)

    sampled = []
    total = len(ids)
    for _, group in by_label.items():
        group = list(group)
        rng.shuffle(group)
        if subset_size > 0:
            n = max(1, int(round(len(group) / total * subset_size)))
        else:
            n = max(1, int(round(len(group) * subset_ratio)))
        sampled.extend(group[: min(n, len(group))])
    rng.shuffle(sampled)
    return sampled


def safe_train_val_split(df, seed):
    label_counts = df["label"].value_counts()
    if len(df) >= 8 and len(label_counts) > 1 and label_counts.min() >= 2:
        return train_test_split(
            df,
            test_size=0.125,
            random_state=seed,
            stratify=df["label"],
        )

    val_size = min(max(1, int(round(len(df) * 0.2))), max(len(df) - 1, 1))
    if len(df) <= 1:
        return None, None
    val_df = df.sample(n=val_size, random_state=seed)
    train_df = df.drop(index=val_df.index)
    if train_df.empty:
        train_df = df.iloc[:-1].copy()
        val_df = df.iloc[-1:].copy()
    return train_df, val_df


def build_training_args(output_dir, train_bs, eval_bs, lr, epochs, seed):
    sig = inspect.signature(TrainingArguments.__init__)
    supported = set(sig.parameters.keys())
    kwargs = {
        "output_dir": output_dir,
        "per_device_train_batch_size": train_bs,
        "per_device_eval_batch_size": eval_bs,
        "learning_rate": lr,
        "num_train_epochs": epochs,
        "seed": seed,
        "disable_tqdm": False,
        "logging_steps": 10,
        "save_strategy": "no",
        "evaluation_strategy": "epoch",
        "report_to": "none",
    }
    if "evaluation_strategy" not in supported and "eval_strategy" in supported:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
    kwargs = {k: v for k, v in kwargs.items() if k in supported}
    return TrainingArguments(**kwargs)


def compute_hf_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


class StageGraphDataset(TorchDataset):
    def __init__(self, stage_df: pd.DataFrame, graph_dir: str, graph_mode: str):
        self.rows = []
        for _, row in stage_df.iterrows():
            eid = str(row["eid"])
            graph_id = str(row["root_mid"]) if graph_mode == "root_mid" else eid
            graph_path = os.path.join(graph_dir, f"{graph_id}.npz")
            if os.path.exists(graph_path):
                self.rows.append(
                    {
                        "eid": eid,
                        "label": int(row["label"]),
                        "graph_path": graph_path,
                    }
                )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        data = np.load(row["graph_path"], allow_pickle=True)
        edge_index = data["edgeindex"]
        bu_edge_index = np.array([edge_index[1], edge_index[0]], dtype=np.int64)
        return Data(
            x=torch.tensor(data["x"], dtype=torch.float32),
            edge_index=torch.tensor(edge_index, dtype=torch.long),
            BU_edge_index=torch.tensor(bu_edge_index, dtype=torch.long),
            y=torch.tensor([int(data["y"])], dtype=torch.long),
            root=torch.tensor(data["root"], dtype=torch.long),
            rootindex=torch.tensor([int(data["rootindex"])], dtype=torch.long),
        )


def predict_metrics(frame, pred_col):
    y_true = frame["label"].to_numpy()
    y_pred = frame[pred_col].to_numpy()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "sample_count": int(len(frame)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def tokenize_frame(df, tokenizer, max_length):
    ds = Dataset.from_pandas(df[["eid", "text", "label"]])
    return ds.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["eid", "text"],
    )


def train_and_predict_bert(stage_name, stage_df, expert_train_ids, predict_ids_map, args, output_dir):
    train_pool = stage_df[stage_df["eid"].isin(expert_train_ids)].copy()
    if train_pool.empty:
        return {}

    train_df, val_df = safe_train_val_split(train_pool, args.seed)
    if train_df is None or val_df is None:
        return {}

    tokenizer = AutoTokenizer.from_pretrained(args.bert_model_name)
    train_ds = tokenize_frame(train_df, tokenizer, args.bert_max_length)
    val_ds = tokenize_frame(val_df, tokenizer, args.bert_max_length)

    model = AutoModelForSequenceClassification.from_pretrained(args.bert_model_name, num_labels=2)
    trainer = Trainer(
        model=model,
        args=build_training_args(
            os.path.join(output_dir, f"bert_{stage_name}"),
            args.bert_train_bs,
            args.bert_eval_bs,
            args.bert_lr,
            args.bert_epochs,
            args.seed,
        ),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_hf_metrics,
    )
    trainer.train()

    outputs = {}
    for split_name, ids in predict_ids_map.items():
        split_df = stage_df[stage_df["eid"].isin(ids)].copy()
        if split_df.empty:
            continue
        split_ds = tokenize_frame(split_df, tokenizer, args.bert_max_length)
        pred = trainer.predict(split_ds)
        logits = pred.predictions
        preds = logits.argmax(axis=1)
        temp = split_df[["eid", "label"]].reset_index(drop=True).copy()
        temp["stage"] = stage_name
        temp["bert_pred"] = preds
        temp["bert_logit_0"] = logits[:, 0]
        temp["bert_logit_1"] = logits[:, 1]
        outputs[split_name] = temp
    return outputs


def predict_bigcn_dataset(model, dataset, device, stage_name, prefix):
    if len(dataset) == 0:
        return None

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    rows = []
    model.eval()
    with torch.no_grad():
        for idx, batch_data in enumerate(loader):
            batch_data.to(device)
            logits = model(batch_data, return_logits=True)
            pred = logits.argmax(dim=1).cpu().numpy()[0]
            logits_np = logits.cpu().numpy()[0]
            meta = dataset.rows[idx]
            rows.append(
                {
                    "eid": meta["eid"],
                    "label": meta["label"],
                    "stage": stage_name,
                    f"{prefix}_pred": int(pred),
                    f"{prefix}_logit_0": float(logits_np[0]),
                    f"{prefix}_logit_1": float(logits_np[1]),
                }
            )
    return pd.DataFrame(rows)


def train_and_predict_bigcn(stage_name, stage_df, expert_train_ids, predict_ids_map, args):
    train_df = stage_df[stage_df["eid"].isin(expert_train_ids)].copy()
    train_ds = StageGraphDataset(train_df, args.current_graph_dir, args.current_graph_mode)
    if len(train_ds) == 0:
        return {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net(5000, 64, 64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.bigcn_lr, weight_decay=args.bigcn_weight_decay)
    train_loader = DataLoader(train_ds, batch_size=args.bigcn_batch_size, shuffle=False, num_workers=0)

    for epoch in range(args.bigcn_epochs):
        model.train()
        for batch_data in tqdm(train_loader, desc=f"BiGCN {stage_name} epoch {epoch+1}", leave=False):
            batch_data.to(device)
            out = model(batch_data)
            loss = F.nll_loss(out, batch_data.y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    outputs = {}
    for split_name, ids in predict_ids_map.items():
        split_df = stage_df[stage_df["eid"].isin(ids)].copy()
        split_ds = StageGraphDataset(split_df, args.current_graph_dir, args.current_graph_mode)
        pred_df = predict_bigcn_dataset(model, split_ds, device, stage_name, "bigcn")
        if pred_df is not None and not pred_df.empty:
            outputs[split_name] = pred_df
    return outputs


def build_global_id_splits(base_train_ids, label_map, router_train_ratio, seed):
    usable_train_ids = [str(eid) for eid in base_train_ids if str(eid) in label_map]
    labels = [label_map[str(eid)] for eid in usable_train_ids]
    if len(set(labels)) < 2 or len(usable_train_ids) < 4:
        return usable_train_ids, []

    expert_train_ids, router_train_ids = train_test_split(
        usable_train_ids,
        test_size=router_train_ratio,
        random_state=seed,
        stratify=labels,
    )
    return list(expert_train_ids), list(router_train_ids)


def build_router_features(df, use_stage_feature=True, expected_cols=None):
    feature_cols = ["bert_logit_0", "bert_logit_1", "bigcn_logit_0", "bigcn_logit_1"]
    feature_df = df[feature_cols].copy()
    if use_stage_feature:
        stage_one_hot = pd.get_dummies(df["stage"], prefix="stage")
        feature_df = pd.concat([feature_df, stage_one_hot], axis=1)
    if expected_cols is not None:
        feature_df = feature_df.reindex(columns=expected_cols, fill_value=0.0)
    return feature_df


def choose_best_fixed_weight(train_df, weight_grid):
    best = None
    for weight in weight_grid:
        logits = (
            weight * train_df[["bert_logit_0", "bert_logit_1"]].to_numpy()
            + (1.0 - weight) * train_df[["bigcn_logit_0", "bigcn_logit_1"]].to_numpy()
        )
        preds = logits.argmax(axis=1)
        score = f1_score(train_df["label"], preds, average="macro")
        if best is None or score > best["macro_f1"]:
            best = {
                "bert_weight": float(weight),
                "bigcn_weight": float(1.0 - weight),
                "macro_f1": float(score),
            }
    return best


def apply_fixed_weight(df, bert_weight, bigcn_weight):
    logits = (
        bert_weight * df[["bert_logit_0", "bert_logit_1"]].to_numpy()
        + bigcn_weight * df[["bigcn_logit_0", "bigcn_logit_1"]].to_numpy()
    )
    preds = logits.argmax(axis=1)
    out = df.copy()
    out["fixed_pred"] = preds
    out["fixed_logit_0"] = logits[:, 0]
    out["fixed_logit_1"] = logits[:, 1]
    return out


def train_stage_router(train_df, seed):
    x_train = build_router_features(train_df, use_stage_feature=True)
    y_train = train_df["label"].to_numpy()
    router = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    router.fit(x_train, y_train)
    return router, list(x_train.columns)


def apply_stage_router(model, df, feature_cols):
    x = build_router_features(df, use_stage_feature=True, expected_cols=feature_cols)
    probs = model.predict_proba(x)
    preds = model.predict(x)
    out = df.copy()
    out["router_pred"] = preds
    for i in range(probs.shape[1]):
        out[f"router_prob_{i}"] = probs[:, i]
    return out


def summarize_methods(df):
    methods = {
        "bert": "bert_pred",
        "bigcn": "bigcn_pred",
        "fixed_weight": "fixed_pred",
        "stage_router": "router_pred",
    }
    overall_rows = []
    stage_rows = []

    for method_name, pred_col in methods.items():
        overall = predict_metrics(df, pred_col)
        overall_rows.append(
            {
                "method": method_name,
                "accuracy": overall["accuracy"],
                "macro_f1": overall["macro_f1"],
                "sample_count": overall["sample_count"],
            }
        )
        for stage_name, stage_frame in df.groupby("stage"):
            stage_metrics = predict_metrics(stage_frame, pred_col)
            stage_rows.append(
                {
                    "stage": stage_name,
                    "method": method_name,
                    "accuracy": stage_metrics["accuracy"],
                    "macro_f1": stage_metrics["macro_f1"],
                    "sample_count": stage_metrics["sample_count"],
                }
            )
    return pd.DataFrame(overall_rows), pd.DataFrame(stage_rows)


def plot_comparison(overall_df, stage_df, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(overall_df["method"], overall_df["accuracy"], color="#4C78A8")
    axes[0].set_title("Overall Accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(overall_df["method"], overall_df["macro_f1"], color="#F58518")
    axes[1].set_title("Overall Macro F1")
    axes[1].set_ylim(0, 1)
    axes[1].tick_params(axis="x", rotation=20)
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "overall_method_comparison.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    for method_name in stage_df["method"].unique():
        method_df = stage_df[stage_df["method"] == method_name].copy()
        method_df["stage"] = pd.Categorical(method_df["stage"], categories=["early", "mid", "late"], ordered=True)
        method_df = method_df.sort_values("stage")
        axes[0].plot(method_df["stage"], method_df["accuracy"], marker="o", linewidth=2, label=method_name)
        axes[1].plot(method_df["stage"], method_df["macro_f1"], marker="o", linewidth=2, label=method_name)
    axes[0].set_title("Accuracy by Stage")
    axes[1].set_title("Macro F1 by Stage")
    axes[0].set_ylim(0, 1)
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.35)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "stage_method_curves.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train a stage-aware router and compare against BERT, BiGCN, and fixed-weight fusion.")
    parser.add_argument("--posts_dir", type=str, required=True)
    parser.add_argument("--label_path", type=str, default=os.path.join(PROJECT_ROOT, "data", "Weibo", "weibo_id_label.txt"))
    parser.add_argument("--early_events", type=str, required=True)
    parser.add_argument("--mid_events", type=str, required=True)
    parser.add_argument("--late_events", type=str, required=True)
    parser.add_argument("--early_graph_dir", type=str, required=True)
    parser.add_argument("--mid_graph_dir", type=str, required=True)
    parser.add_argument("--late_graph_dir", type=str, required=True)
    parser.add_argument("--fold_index", type=int, default=0)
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
    parser.add_argument("--output_dir", type=str, default="./stage_router_out")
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

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    fold_pairs = build_fixed_weibo_folds(args.label_path, args.fold_seed)
    base_train_ids, base_test_ids = fold_pairs[args.fold_index]

    late_df_for_labels = build_stage_text_df(args.late_events, args.posts_dir)
    global_label_map = {str(row["eid"]): int(row["label"]) for _, row in late_df_for_labels.iterrows()}
    expert_train_pool, router_train_pool = build_global_id_splits(
        base_train_ids,
        global_label_map,
        args.router_train_ratio,
        args.seed,
    )
    base_test_ids = [str(x) for x in base_test_ids]

    stage_configs = [
        StageConfig("early", args.early_events, "eid", args.early_graph_dir),
        StageConfig("mid", args.mid_events, "eid", args.mid_graph_dir),
        StageConfig("late", args.late_events, "root_mid", args.late_graph_dir),
    ]

    router_train_parts = []
    router_test_parts = []
    stage_split_rows = []

    for idx, stage_config in enumerate(stage_configs):
        stage_df = build_stage_text_df(stage_config.events_path, args.posts_dir)
        label_map = {str(row["eid"]): int(row["label"]) for _, row in stage_df.iterrows()}
        available_ids = set(stage_df["eid"].astype(str))

        stage_expert_train_ids = sample_ids(
            [eid for eid in expert_train_pool if eid in available_ids],
            label_map,
            args.train_subset_ratio,
            args.train_subset_size,
            args.seed + idx,
        )
        stage_router_train_ids = sample_ids(
            [eid for eid in router_train_pool if eid in available_ids],
            label_map,
            args.router_subset_ratio,
            args.router_subset_size,
            args.seed + 100 + idx,
        )
        stage_test_ids = sample_ids(
            [eid for eid in base_test_ids if eid in available_ids],
            label_map,
            args.test_subset_ratio,
            args.test_subset_size,
            args.seed + 200 + idx,
        )

        stage_split_rows.append(
            {
                "stage": stage_config.name,
                "available": len(available_ids),
                "expert_train": len(stage_expert_train_ids),
                "router_train": len(stage_router_train_ids),
                "test": len(stage_test_ids),
            }
        )

        predict_ids_map = {
            "router_train": stage_router_train_ids,
            "test": stage_test_ids,
        }

        bert_outputs = train_and_predict_bert(
            stage_config.name,
            stage_df,
            stage_expert_train_ids,
            predict_ids_map,
            args,
            args.output_dir,
        )

        args.current_graph_dir = stage_config.graph_dir
        args.current_graph_mode = stage_config.graph_mode
        bigcn_outputs = train_and_predict_bigcn(
            stage_config.name,
            stage_df,
            stage_expert_train_ids,
            predict_ids_map,
            args,
        )

        for split_name in ["router_train", "test"]:
            bert_df = bert_outputs.get(split_name)
            bigcn_df = bigcn_outputs.get(split_name)
            if bert_df is None or bigcn_df is None:
                continue
            merged = pd.merge(
                bert_df,
                bigcn_df,
                on=["eid", "label", "stage"],
                how="inner",
            )
            if merged.empty:
                continue
            if split_name == "router_train":
                router_train_parts.append(merged)
            else:
                router_test_parts.append(merged)

    split_df = pd.DataFrame(stage_split_rows)
    split_df.to_csv(os.path.join(args.output_dir, "stage_split_counts.csv"), index=False, encoding="utf-8-sig")

    if not router_train_parts or not router_test_parts:
        raise RuntimeError("Failed to build router train/test expert outputs. Try increasing subset ratios.")

    router_train_df = pd.concat(router_train_parts, ignore_index=True)
    router_test_df = pd.concat(router_test_parts, ignore_index=True)
    router_train_df.to_csv(os.path.join(args.output_dir, "router_train_expert_outputs.csv"), index=False, encoding="utf-8-sig")
    router_test_df.to_csv(os.path.join(args.output_dir, "router_test_expert_outputs.csv"), index=False, encoding="utf-8-sig")

    weight_grid = [float(x.strip()) for x in args.weight_grid.split(",") if x.strip()]
    best_weight = choose_best_fixed_weight(router_train_df, weight_grid)
    router_train_fixed = apply_fixed_weight(router_train_df, best_weight["bert_weight"], best_weight["bigcn_weight"])
    router_test_fixed = apply_fixed_weight(router_test_df, best_weight["bert_weight"], best_weight["bigcn_weight"])

    router_model, router_feature_cols = train_stage_router(router_train_fixed, args.seed)
    router_train_final = apply_stage_router(router_model, router_train_fixed, router_feature_cols)
    router_test_final = apply_stage_router(router_model, router_test_fixed, router_feature_cols)
    router_test_final.to_csv(os.path.join(args.output_dir, "router_test_predictions.csv"), index=False, encoding="utf-8-sig")

    overall_df, stage_df = summarize_methods(router_test_final)
    overall_df = overall_df.sort_values(["macro_f1", "accuracy"], ascending=False).reset_index(drop=True)
    stage_df["stage"] = pd.Categorical(stage_df["stage"], categories=["early", "mid", "late"], ordered=True)
    stage_df = stage_df.sort_values(["stage", "macro_f1", "accuracy"], ascending=[True, False, False]).reset_index(drop=True)

    overall_df.to_csv(os.path.join(args.output_dir, "overall_comparison.csv"), index=False, encoding="utf-8-sig")
    stage_df.to_csv(os.path.join(args.output_dir, "stage_comparison.csv"), index=False, encoding="utf-8-sig")

    plot_comparison(overall_df, stage_df, args.output_dir)

    details = {
        "fold_index": args.fold_index,
        "seed": args.seed,
        "router_feature_cols": router_feature_cols,
        "best_fixed_weight": best_weight,
        "router_train_metrics": {
            "bert": predict_metrics(router_train_final, "bert_pred"),
            "bigcn": predict_metrics(router_train_final, "bigcn_pred"),
            "fixed_weight": predict_metrics(router_train_final, "fixed_pred"),
            "stage_router": predict_metrics(router_train_final, "router_pred"),
        },
        "router_test_metrics": {
            "bert": predict_metrics(router_test_final, "bert_pred"),
            "bigcn": predict_metrics(router_test_final, "bigcn_pred"),
            "fixed_weight": predict_metrics(router_test_final, "fixed_pred"),
            "stage_router": predict_metrics(router_test_final, "router_pred"),
        },
    }
    with open(os.path.join(args.output_dir, "metrics_detail.json"), "w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False, indent=2)

    print("[INFO] stage split counts:")
    print(split_df.to_string(index=False))
    print("[INFO] best fixed weight:", best_weight)
    print("[INFO] overall comparison:")
    print(overall_df.to_string(index=False))
    print("[INFO] outputs saved to:", os.path.abspath(args.output_dir))


if __name__ == "__main__":
    main()
