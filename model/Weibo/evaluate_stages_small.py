import argparse
import inspect
import json
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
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

from Process.rand5fold import load5foldData
from model.Weibo.BiGCN_Weibo import Net


@dataclass
class StageConfig:
    name: str
    events_path: str
    graph_mode: str
    graph_dir: str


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
    for label, group in by_label.items():
        group = list(group)
        rng.shuffle(group)
        if subset_size > 0:
            n = max(1, int(round(len(group) / total * subset_size)))
        else:
            n = max(1, int(round(len(group) * subset_ratio)))
        sampled.extend(group[: min(n, len(group))])
    rng.shuffle(sampled)
    return sampled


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


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def run_bert_stage(stage_name, stage_df, train_ids, test_ids, args, output_dir):
    train_pool = stage_df[stage_df["eid"].isin(train_ids)].copy()
    test_df = stage_df[stage_df["eid"].isin(test_ids)].copy()
    if train_pool.empty or test_df.empty:
        return None

    label_counts = train_pool["label"].value_counts()
    if len(train_pool) >= 8 and len(label_counts) > 1 and label_counts.min() >= 2:
        train_df, val_df = train_test_split(
            train_pool,
            test_size=0.125,
            random_state=args.seed,
            stratify=train_pool["label"],
        )
    else:
        val_size = min(max(1, int(round(len(train_pool) * 0.2))), max(len(train_pool) - 1, 1))
        if len(train_pool) <= 1:
            return None
        val_df = train_pool.sample(n=val_size, random_state=args.seed)
        train_df = train_pool.drop(index=val_df.index)
        if train_df.empty:
            train_df = train_pool.iloc[:-1].copy()
            val_df = train_pool.iloc[-1:].copy()

    tokenizer = AutoTokenizer.from_pretrained(args.bert_model_name)

    def tokenize_df(df):
        ds = Dataset.from_pandas(df[["eid", "text", "label"]])
        return ds.map(
            lambda batch: tokenizer(batch["text"], truncation=True, max_length=args.bert_max_length),
            batched=True,
            remove_columns=["eid", "text"],
        )

    train_ds = tokenize_df(train_df)
    val_ds = tokenize_df(val_df)
    test_ds = tokenize_df(test_df)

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
        compute_metrics=compute_metrics,
    )
    trainer.train()
    pred = trainer.predict(test_ds)
    preds = np.argmax(pred.predictions, axis=-1)
    return {
        "stage": stage_name,
        "model": "bert",
        "sample_count": len(test_df),
        "accuracy": accuracy_score(pred.label_ids, preds),
        "macro_f1": f1_score(pred.label_ids, preds, average="macro"),
    }


class StageGraphDataset(TorchDataset):
    def __init__(self, stage_df: pd.DataFrame, graph_dir: str, graph_mode: str):
        self.items = []
        for _, row in stage_df.iterrows():
            eid = str(row["eid"])
            graph_id = str(row["root_mid"]) if graph_mode == "root_mid" else eid
            graph_path = os.path.join(graph_dir, f"{graph_id}.npz")
            if os.path.exists(graph_path):
                self.items.append((eid, graph_path))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        _, graph_path = self.items[index]
        data = np.load(graph_path, allow_pickle=True)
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


def run_bigcn_stage(stage_name, stage_df, train_ids, test_ids, args, graph_dir, graph_mode, output_dir):
    train_df = stage_df[stage_df["eid"].isin(train_ids)].copy()
    test_df = stage_df[stage_df["eid"].isin(test_ids)].copy()
    train_ds = StageGraphDataset(train_df, graph_dir, graph_mode)
    test_ds = StageGraphDataset(test_df, graph_dir, graph_mode)
    if len(train_ds) == 0 or len(test_ds) == 0:
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net(5000, 64, 64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.bigcn_lr, weight_decay=args.bigcn_weight_decay)

    train_loader = DataLoader(train_ds, batch_size=args.bigcn_batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.bigcn_batch_size, shuffle=False, num_workers=0)

    for epoch in range(args.bigcn_epochs):
        model.train()
        train_losses = []
        for batch_data in tqdm(train_loader, desc=f"BiGCN {stage_name} epoch {epoch+1}", leave=False):
            batch_data.to(device)
            out = model(batch_data)
            loss = F.nll_loss(out, batch_data.y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for batch_data in test_loader:
            batch_data.to(device)
            out = model(batch_data)
            preds = out.argmax(dim=1).cpu().numpy()
            labels = batch_data.y.cpu().numpy()
            preds_all.extend(preds.tolist())
            labels_all.extend(labels.tolist())

    return {
        "stage": stage_name,
        "model": "bigcn",
        "sample_count": len(labels_all),
        "accuracy": accuracy_score(labels_all, preds_all),
        "macro_f1": f1_score(labels_all, preds_all, average="macro"),
    }


def main():
    parser = argparse.ArgumentParser(description="Quick small-scale stage evaluation for BERT and BiGCN.")
    parser.add_argument("--posts_dir", type=str, required=True)
    parser.add_argument("--label_path", type=str, required=False)
    parser.add_argument("--early_events", type=str, required=True)
    parser.add_argument("--mid_events", type=str, required=True)
    parser.add_argument("--late_events", type=str, required=True)
    parser.add_argument("--early_graph_dir", type=str, required=True)
    parser.add_argument("--mid_graph_dir", type=str, required=True)
    parser.add_argument("--late_graph_dir", type=str, required=True)
    parser.add_argument("--fold_index", type=int, default=0)
    parser.add_argument("--train_subset_ratio", type=float, default=0.1)
    parser.add_argument("--train_subset_size", type=int, default=0)
    parser.add_argument("--test_subset_ratio", type=float, default=1.0)
    parser.add_argument("--test_subset_size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./stage_eval_small")
    parser.add_argument("--bert_model_name", type=str, default="bert-base-chinese")
    parser.add_argument("--bert_epochs", type=int, default=1)
    parser.add_argument("--bert_train_bs", type=int, default=8)
    parser.add_argument("--bert_eval_bs", type=int, default=16)
    parser.add_argument("--bert_lr", type=float, default=2e-5)
    parser.add_argument("--bert_max_length", type=int, default=128)
    parser.add_argument("--bigcn_epochs", type=int, default=3)
    parser.add_argument("--bigcn_batch_size", type=int, default=16)
    parser.add_argument("--bigcn_lr", type=float, default=5e-4)
    parser.add_argument("--bigcn_weight_decay", type=float, default=1e-4)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    (
        fold0_test, fold0_train,
        fold1_test, fold1_train,
        fold2_test, fold2_train,
        fold3_test, fold3_train,
        fold4_test, fold4_train,
    ) = load5foldData("Weibo")
    fold_pairs = [
        (fold0_train, fold0_test),
        (fold1_train, fold1_test),
        (fold2_train, fold2_test),
        (fold3_train, fold3_test),
        (fold4_train, fold4_test),
    ]
    base_train_ids, base_test_ids = fold_pairs[args.fold_index]

    stage_configs = [
        StageConfig("early", args.early_events, "eid", args.early_graph_dir),
        StageConfig("mid", args.mid_events, "eid", args.mid_graph_dir),
        StageConfig("late", args.late_events, "root_mid", args.late_graph_dir),
    ]

    results = []
    for stage_config in stage_configs:
        stage_df = build_stage_text_df(stage_config.events_path, args.posts_dir)
        label_map = {str(row["eid"]): int(row["label"]) for _, row in stage_df.iterrows()}

        available_ids = set(stage_df["eid"].astype(str))
        train_ids = [eid for eid in map(str, base_train_ids) if eid in available_ids]
        test_ids = [eid for eid in map(str, base_test_ids) if eid in available_ids]
        train_ids = sample_ids(train_ids, label_map, args.train_subset_ratio, args.train_subset_size, args.seed)
        test_ids = sample_ids(test_ids, label_map, args.test_subset_ratio, args.test_subset_size, args.seed + 1)

        print(
            f"[INFO] stage={stage_config.name} "
            f"train={len(train_ids)} test={len(test_ids)} available={len(available_ids)}"
        )

        bert_result = run_bert_stage(stage_config.name, stage_df, train_ids, test_ids, args, args.output_dir)
        if bert_result:
            results.append(bert_result)

        bigcn_result = run_bigcn_stage(
            stage_config.name,
            stage_df,
            train_ids,
            test_ids,
            args,
            stage_config.graph_dir,
            stage_config.graph_mode,
            args.output_dir,
        )
        if bigcn_result:
            results.append(bigcn_result)

    result_df = pd.DataFrame(results)
    result_path = os.path.join(args.output_dir, "stage_eval_summary.csv")
    result_df.to_csv(result_path, index=False, encoding="utf-8-sig")
    print("[INFO] stage evaluation saved to:", result_path)
    print(result_df.to_string(index=False))


if __name__ == "__main__":
    main()
