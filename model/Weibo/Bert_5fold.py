# -*- coding: utf-8 -*-
import argparse
import inspect
import json
import os
import sys

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from Process.rand5fold import load5foldData


def sample_train_df(train_df, subset_ratio=1.0, subset_size=0, seed=42):
    if subset_ratio >= 1.0 and subset_size <= 0:
        return train_df

    sampled_parts = []
    total_size = len(train_df)
    for label, group in train_df.groupby("label"):
        if subset_size > 0:
            target = max(1, int(round(len(group) / total_size * subset_size)))
        else:
            target = max(1, int(round(len(group) * subset_ratio)))
        target = min(target, len(group))
        sampled_parts.append(group.sample(n=target, random_state=seed))

    sampled = pd.concat(sampled_parts, ignore_index=True)
    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return sampled


def read_event_txt(event_path: str) -> pd.DataFrame:
    rows = []
    with open(event_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            eid = None
            label = None
            for p in parts[:3]:
                if p.startswith("eid:"):
                    eid = p.split("eid:")[-1].strip()
                elif p.startswith("label:"):
                    label = p.split("label:")[-1].strip()
            if eid is None or label is None:
                continue
            try:
                label = int(label)
            except Exception:
                continue
            rows.append((eid, label))
    return pd.DataFrame(rows, columns=["eid", "label"])


def load_text_from_weibo_dir(weibo_dir: str, eid: str) -> str:
    cand_paths = [
        os.path.join(weibo_dir, eid),
        os.path.join(weibo_dir, f"{eid}.json"),
        os.path.join(weibo_dir, f"{eid}.txt"),
    ]
    path = next((p for p in cand_paths if os.path.exists(p)), None)
    if path is None:
        return ""

    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list) and len(obj) > 0 and isinstance(obj[0], dict):
            first = obj[0]
        elif isinstance(obj, dict):
            first = obj
        else:
            first = None
        if isinstance(first, dict):
            text = first.get("original_text", "") or first.get("text", "") or ""
            return text.strip() if isinstance(text, str) else str(text).strip()
    except Exception:
        pass

    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                first = json.loads(line)
                if isinstance(first, dict):
                    text = first.get("original_text", "") or first.get("text", "") or ""
                    return text.strip() if isinstance(text, str) else str(text).strip()
                break
    except Exception:
        pass

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().lstrip()
        decoder = json.JSONDecoder()
        first, _ = decoder.raw_decode(raw)
        if isinstance(first, dict):
            text = first.get("original_text", "") or first.get("text", "") or ""
            return text.strip() if isinstance(text, str) else str(text).strip()
    except Exception:
        return ""

    return ""


def build_merged_df(event_df: pd.DataFrame, weibo_dir: str, min_len: int = 5) -> pd.DataFrame:
    texts = []
    miss = 0
    for eid in event_df["eid"].tolist():
        text = load_text_from_weibo_dir(weibo_dir, eid)
        if not text:
            miss += 1
        texts.append(text)

    df = event_df.copy()
    df["eid"] = df["eid"].astype(str)
    df["text"] = texts
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df = df[df["text"].str.len() >= min_len].reset_index(drop=True)

    print(f"[INFO] events: {len(event_df)} | missing text files: {miss} | usable(after min_len): {len(df)}")
    print("[INFO] class distribution:\n", df["label"].value_counts())
    return df


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def build_training_args(args, output_dir):
    sig = inspect.signature(TrainingArguments.__init__)
    supported = set(sig.parameters.keys())
    kwargs = {
        "output_dir": output_dir,
        "per_device_train_batch_size": args.train_bs,
        "per_device_eval_batch_size": args.eval_bs,
        "learning_rate": args.lr,
        "num_train_epochs": args.epochs,
        "seed": args.seed,
        "fp16": args.fp16,
        "disable_tqdm": False,
        "logging_steps": 10,
        "save_strategy": "epoch",
        "evaluation_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "report_to": "none",
    }
    if "evaluation_strategy" not in supported and "eval_strategy" in supported:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
    kwargs = {k: v for k, v in kwargs.items() if k in supported}
    print(f"[INFO] TrainingArguments supported keys: {len(supported)} | using keys: {sorted(kwargs.keys())}")
    return TrainingArguments(**kwargs)


def tokenize_df(df, tokenizer, max_length):
    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    return Dataset.from_pandas(df).map(tokenize, batched=True, remove_columns=["eid", "text"])


def train_and_export(train_df, val_df, test_df, tokenizer, args, output_dir, logits_path):
    train_ds = tokenize_df(train_df, tokenizer, args.max_length)
    val_ds = tokenize_df(val_df, tokenizer, args.max_length)
    test_ds = tokenize_df(test_df, tokenizer, args.max_length)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    trainer = Trainer(
        model=model,
        args=build_training_args(args, output_dir),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    pred = trainer.predict(test_ds)
    logits = pred.predictions
    labels = pred.label_ids
    preds = np.argmax(logits, axis=-1)

    logits_df = test_df[["eid", "label"]].reset_index(drop=True).copy()
    for i in range(logits.shape[1]):
        logits_df[f"logit_{i}"] = logits[:, i]
    logits_df["pred"] = preds

    os.makedirs(os.path.dirname(logits_path), exist_ok=True)
    logits_df.to_csv(logits_path, index=False, encoding="utf-8-sig")
    print(f"[INFO] saved test logits to: {logits_path}")

    print(f"\n[TEST] acc={accuracy_score(labels, preds):.4f} macro_f1={f1_score(labels, preds, average='macro'):.4f}")
    print("\n[TEST] report:\n", classification_report(labels, preds, digits=4))
    print("\n[TEST] confusion matrix:\n", confusion_matrix(labels, preds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event_path", type=str, required=True, help="path to event.txt")
    ap.add_argument("--weibo_dir", type=str, required=True, help="dir containing per-eid json files")
    ap.add_argument("--model_name", type=str, default="bert-base-chinese")
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--train_bs", type=int, default=8)
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min_len", type=int, default=5)
    ap.add_argument("--out_dir", type=str, default="./bert_event_out_5fold")
    ap.add_argument("--train_subset_ratio", type=float, default=1.0,
                    help="fraction of each fold's training rows to use, e.g. 0.1")
    ap.add_argument("--train_subset_size", type=int, default=0,
                    help="approximate total number of training rows per fold to use")
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    event_df = read_event_txt(args.event_path)
    if len(event_df) == 0:
        raise RuntimeError("No (eid,label) parsed from event.txt. Please check file format.")
    df = build_merged_df(event_df, args.weibo_dir, min_len=args.min_len)

    (
        fold0_test, fold0_train,
        fold1_test, fold1_train,
        fold2_test, fold2_train,
        fold3_test, fold3_train,
        fold4_test, fold4_train,
    ) = load5foldData("Weibo")

    fold_pairs = [
        ("0", fold0_test, fold0_train),
        ("1", fold1_test, fold1_train),
        ("2", fold2_test, fold2_train),
        ("3", fold3_test, fold3_train),
        ("4", fold4_test, fold4_train),
    ]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    for fold_name, test_ids, train_ids in fold_pairs:
        train_pool = df[df["eid"].isin(set(map(str, train_ids)))].copy()
        test_df = df[df["eid"].isin(set(map(str, test_ids)))].copy()
        if train_pool.empty or test_df.empty:
            print(f"[WARN] skip fold {fold_name}: empty train/test after text filtering")
            continue

        train_df, val_df = train_test_split(
            train_pool,
            test_size=0.125,
            random_state=args.seed,
            stratify=train_pool["label"],
        )
        original_train_len = len(train_df)
        train_df = sample_train_df(
            train_df,
            subset_ratio=args.train_subset_ratio,
            subset_size=args.train_subset_size,
            seed=args.seed + int(fold_name),
        )

        print(f"[INFO] fold={fold_name} sizes: train={len(train_df)} sampled_from={original_train_len} val={len(val_df)} test={len(test_df)}")

        output_dir = os.path.join(args.out_dir, f"fold_{fold_name}")
        logits_path = os.path.join(
            PROJECT_ROOT,
            "router_outputs",
            "weibo_bert",
            f"fold_{fold_name}_test_logits.csv",
        )
        train_and_export(train_df, val_df, test_df, tokenizer, args, output_dir, logits_path)


if __name__ == "__main__":
    main()
