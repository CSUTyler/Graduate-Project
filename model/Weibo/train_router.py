import argparse
import glob
import json
import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_logits_csvs(patterns, prefix):
    csv_paths = []
    for pattern in patterns:
        csv_paths.extend(glob.glob(pattern))
    csv_paths = sorted(set(csv_paths))
    if not csv_paths:
        raise FileNotFoundError(f"No csv files matched for {prefix}: {patterns}")

    frames = []
    for path in csv_paths:
        df = pd.read_csv(path)
        required = {"eid", "label"}
        if not required.issubset(df.columns):
            raise ValueError(f"{path} must contain columns: {sorted(required)}")

        logit_cols = [col for col in df.columns if col.startswith("logit_")]
        if not logit_cols:
            raise ValueError(f"{path} must contain logit_* columns.")

        keep_cols = ["eid", "label"] + logit_cols
        temp = df[keep_cols].copy()
        rename_map = {col: f"{prefix}_{col}" for col in logit_cols}
        temp = temp.rename(columns=rename_map)
        frames.append(temp)

    merged = pd.concat(frames, ignore_index=True)
    merged["eid"] = merged["eid"].astype(str)

    duplicated = merged.duplicated(subset=["eid"], keep=False)
    if duplicated.any():
        label_check = merged.groupby("eid")["label"].nunique()
        bad_eids = label_check[label_check > 1]
        if not bad_eids.empty:
            raise ValueError(f"Conflicting labels found for duplicated eids in {prefix}: {bad_eids.index.tolist()[:10]}")
        merged = merged.drop_duplicates(subset=["eid"], keep="first").reset_index(drop=True)

    return merged, csv_paths


def build_router(model_name, seed):
    if model_name == "logreg":
        classifier = LogisticRegression(max_iter=1000, random_state=seed)
    elif model_name == "mlp":
        classifier = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=500, random_state=seed)
    else:
        raise ValueError(f"Unsupported router model: {model_name}")

    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", classifier),
    ])


def evaluate_split(name, model, x, y, frame, output_dir):
    probs = model.predict_proba(x)
    preds = model.predict(x)

    metrics = {
        "split": name,
        "accuracy": accuracy_score(y, preds),
        "macro_f1": f1_score(y, preds, average="macro"),
        "confusion_matrix": confusion_matrix(y, preds).tolist(),
        "classification_report": classification_report(y, preds, digits=4),
    }

    pred_df = frame[["eid", "label"]].copy()
    pred_df["pred"] = preds
    for i in range(probs.shape[1]):
        pred_df[f"router_prob_{i}"] = probs[:, i]
    pred_df.to_csv(os.path.join(output_dir, f"{name}_predictions.csv"), index=False, encoding="utf-8-sig")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train a router on BERT and BiGCN logits.")
    parser.add_argument("--bert_logits", nargs="+", required=True,
                        help="One or more glob patterns for BERT logits csv files.")
    parser.add_argument("--bigcn_logits", nargs="+", required=True,
                        help="One or more glob patterns for BiGCN logits csv files.")
    parser.add_argument("--output_dir", type=str, default="./router_out")
    parser.add_argument("--router_model", choices=["logreg", "mlp"], default="logreg")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--val_size", type=float, default=0.1,
                        help="Fraction of the full merged dataset used for validation.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    bert_df, bert_paths = load_logits_csvs(args.bert_logits, "bert")
    bigcn_df, bigcn_paths = load_logits_csvs(args.bigcn_logits, "bigcn")

    merged = pd.merge(bert_df, bigcn_df, on=["eid", "label"], how="inner")
    if merged.empty:
        raise RuntimeError("No overlapping eid values between BERT and BiGCN logits.")

    feature_cols = [
        col for col in merged.columns
        if col.startswith("bert_logit_") or col.startswith("bigcn_logit_")
    ]
    if not feature_cols:
        raise RuntimeError("No router features found after merging logits.")

    merged = merged.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    merged.to_csv(os.path.join(args.output_dir, "merged_logits.csv"), index=False, encoding="utf-8-sig")

    train_df, test_df = train_test_split(
        merged,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=merged["label"],
    )

    val_ratio_in_train = args.val_size / (1.0 - args.test_size)
    train_df, val_df = train_test_split(
        train_df,
        test_size=val_ratio_in_train,
        random_state=args.seed,
        stratify=train_df["label"],
    )

    x_train = train_df[feature_cols].to_numpy()
    y_train = train_df["label"].to_numpy()
    x_val = val_df[feature_cols].to_numpy()
    y_val = val_df["label"].to_numpy()
    x_test = test_df[feature_cols].to_numpy()
    y_test = test_df["label"].to_numpy()

    router = build_router(args.router_model, args.seed)
    router.fit(x_train, y_train)

    results = {
        "router_model": args.router_model,
        "seed": args.seed,
        "feature_cols": feature_cols,
        "bert_sources": bert_paths,
        "bigcn_sources": bigcn_paths,
        "counts": {
            "merged": len(merged),
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "splits": {
            "train": evaluate_split("train", router, x_train, y_train, train_df, args.output_dir),
            "val": evaluate_split("val", router, x_val, y_val, val_df, args.output_dir),
            "test": evaluate_split("test", router, x_test, y_test, test_df, args.output_dir),
        },
    }

    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("[INFO] merged samples:", len(merged))
    print("[INFO] train/val/test:", len(train_df), len(val_df), len(test_df))
    print("[VAL]  acc={:.4f} macro_f1={:.4f}".format(
        results["splits"]["val"]["accuracy"],
        results["splits"]["val"]["macro_f1"],
    ))
    print("[TEST] acc={:.4f} macro_f1={:.4f}".format(
        results["splits"]["test"]["accuracy"],
        results["splits"]["test"]["macro_f1"],
    ))
    print("[INFO] router outputs saved to:", os.path.abspath(args.output_dir))


if __name__ == "__main__":
    main()
