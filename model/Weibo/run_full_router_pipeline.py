import argparse
import os
import subprocess
import sys


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_DIR = os.path.join(PROJECT_ROOT, "model", "Weibo")


def run_step(name, command, workdir):
    print(f"\n[STEP] {name}")
    print("[CMD] ", " ".join(command))
    subprocess.run(command, cwd=workdir, check=True)


def main():
    parser = argparse.ArgumentParser(description="Run the full Weibo router pipeline end-to-end.")
    parser.add_argument("--event_path", type=str, required=True, help="Path to event.txt used by BERT text training.")
    parser.add_argument("--weibo_dir", type=str, required=True, help="Directory containing per-eid text/json files.")
    parser.add_argument("--python_exe", type=str, default=sys.executable, help="Python executable to use.")
    parser.add_argument("--bigcn_iterations", type=int, default=1, help="Iteration count passed to BiGCN_Weibo.py.")
    parser.add_argument("--router_model", choices=["logreg", "mlp"], default="logreg")
    parser.add_argument("--router_output_dir", type=str, default=os.path.join(PROJECT_ROOT, "router_out"))
    parser.add_argument("--bert_out_dir", type=str, default=os.path.join(PROJECT_ROOT, "bert_event_out_5fold"))
    parser.add_argument("--bert_model_name", type=str, default="bert-base-chinese")
    parser.add_argument("--bert_max_length", type=int, default=128)
    parser.add_argument("--bert_train_bs", type=int, default=8)
    parser.add_argument("--bert_eval_bs", type=int, default=16)
    parser.add_argument("--bert_lr", type=float, default=2e-5)
    parser.add_argument("--bert_epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_len", type=int, default=5)
    parser.add_argument("--train_subset_ratio", type=float, default=1.0,
                        help="fraction of each fold's training data to use in BERT/BiGCN")
    parser.add_argument("--train_subset_size", type=int, default=0,
                        help="approximate total number of training samples per fold to use in BERT/BiGCN")
    parser.add_argument("--eval_subset_ratio", type=float, default=1.0,
                        help="fraction of each fold's eval/test data to use in BiGCN quick runs")
    parser.add_argument("--eval_subset_size", type=int, default=0,
                        help="approximate total number of eval/test samples per fold to use in BiGCN quick runs")
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    bert_script = os.path.join(MODEL_DIR, "Bert_5fold.py")
    bigcn_script = os.path.join(MODEL_DIR, "BiGCN_Weibo.py")
    router_script = os.path.join(MODEL_DIR, "train_router.py")

    bert_cmd = [
        args.python_exe,
        bert_script,
        "--event_path", args.event_path,
        "--weibo_dir", args.weibo_dir,
        "--model_name", args.bert_model_name,
        "--max_length", str(args.bert_max_length),
        "--train_bs", str(args.bert_train_bs),
        "--eval_bs", str(args.bert_eval_bs),
        "--lr", str(args.bert_lr),
        "--epochs", str(args.bert_epochs),
        "--seed", str(args.seed),
        "--min_len", str(args.min_len),
        "--out_dir", args.bert_out_dir,
        "--train_subset_ratio", str(args.train_subset_ratio),
        "--train_subset_size", str(args.train_subset_size),
    ]
    if args.fp16:
        bert_cmd.append("--fp16")

    bigcn_cmd = [
        args.python_exe,
        bigcn_script,
        str(args.bigcn_iterations),
        "--seed", str(args.seed),
        "--train_subset_ratio", str(args.train_subset_ratio),
        "--train_subset_size", str(args.train_subset_size),
        "--eval_subset_ratio", str(args.eval_subset_ratio),
        "--eval_subset_size", str(args.eval_subset_size),
    ]

    router_cmd = [
        args.python_exe,
        router_script,
        "--bert_logits", os.path.join(PROJECT_ROOT, "router_outputs", "weibo_bert", "*.csv"),
        "--bigcn_logits", os.path.join(PROJECT_ROOT, "router_outputs", "weibo_bigcn", "*.csv"),
        "--output_dir", args.router_output_dir,
        "--router_model", args.router_model,
        "--seed", str(args.seed),
    ]

    print("[INFO] project root:", PROJECT_ROOT)
    print("[INFO] router output dir:", args.router_output_dir)

    run_step("Export BERT 5-fold logits", bert_cmd, PROJECT_ROOT)
    run_step("Export BiGCN logits", bigcn_cmd, PROJECT_ROOT)
    run_step("Train router", router_cmd, PROJECT_ROOT)

    print("\n[DONE] Full router pipeline completed.")
    print("[INFO] BERT logits:", os.path.join(PROJECT_ROOT, "router_outputs", "weibo_bert"))
    print("[INFO] BiGCN logits:", os.path.join(PROJECT_ROOT, "router_outputs", "weibo_bigcn"))
    print("[INFO] Router outputs:", os.path.abspath(args.router_output_dir))


if __name__ == "__main__":
    main()
