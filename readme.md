# Graduate Project: Stage-Aware Rumor Detection on Weibo

This repository started from the public BiGCN rumor detection codebase and has been extended into a stage-aware rumor detection project for Weibo.

The current codebase is centered on three experiment lines:

1. Original BiGCN rumor detection baselines on Weibo / Twitter
2. BERT-based text classification on Weibo with 5-fold export of test logits
3. Stage-aware multi-expert routing on Weibo, where events are split into early / mid / late propagation stages and predictions from BERT and BiGCN are fused by a router

## What This Project Does

For a Weibo rumor event, the project studies whether different propagation stages need different experts.

- `BERT` models the visible post text in an event
- `BiGCN` models the propagation graph structure
- `stage_router` learns how to combine the two experts using their logits plus stage information

The main research workflow is:

1. Build stage-specific data for `early`, `mid`, and `late`
2. Train a BERT expert and a BiGCN expert for each stage
3. Collect expert logits on router-train and test sets
4. Compare:
- `bert`
- `bigcn`
- `fixed_weight`
- `stage_router`
5. Aggregate results over 5 folds

## Repository Structure

- `Process/buildWeiboStageData.py`
  Builds stage-specific event files and graph files from full Weibo event data
- `model/Weibo/Bert_5fold.py`
  Runs 5-fold BERT training and exports test logits
- `model/Weibo/BiGCN_Weibo.py`
  Runs the original Weibo BiGCN pipeline and exports test logits
- `model/Weibo/train_router.py`
  Trains a router on exported BERT / BiGCN logits
- `model/Weibo/train_stage_aware_router.py`
  Main single-fold stage-aware router experiment
- `model/Weibo/run_stage_router_5fold.py`
  Runs 5-fold stage-aware router experiments and aggregates outputs
- `model/Weibo/evaluate_stages_small.py`
  Quick small-scale stage evaluation for BERT and BiGCN
- `model/Weibo/compare_predictions.py`
  Compares aligned predictions from different methods and exports plots / summaries

## Datasets

This project uses the public rumor detection datasets released by Ma et al. for Weibo / Twitter, and locally derived stage-specific Weibo data.

Key files in this repository include:

- `data/Weibo/weibo_id_label.txt`
- `data/Weibo/weibotree.txt`
- `data/Weibo/posts/Weibo/*.json`
- `data/WeiboStage/events/*.txt`
- `data/WeiboStage/graphs/*/*.npz`
- `data/WeiboStageRatio/events/*.txt`
- `data/WeiboStageRatio/graphs/*/*.npz`

## Current Dependencies

The original upstream README listed very old versions such as `python==3.5.2` and `torch==1.4.0`. That is no longer the environment this repository targets.

The current codebase uses these libraries:

- `numpy`
- `pandas`
- `matplotlib`
- `tqdm`
- `joblib`
- `scikit-learn`
- `datasets`
- `transformers`
- `torch`
- `torch-geometric`
- `torch_scatter`
- `torch_sparse`
- `torch_cluster`

Install the general Python dependencies with:

```bash
pip install -r requirements.txt
```

Dependency files in this repository:

- `requirements.txt`
  Exact versions from the current local `graduate_new` environment, including the local CUDA-specific PyTorch / PyG stack
- `requirements-server.txt`
  Server-friendly base dependencies without CUDA-bound torch / PyG packages

## Important Installation Note for PyTorch Geometric

`torch`, `torch-geometric`, `torch_scatter`, `torch_sparse`, and `torch_cluster` are tightly coupled to your Python version, PyTorch version, CUDA version, and operating system.

Because of that, the exact install command may differ between:

- local Windows environment
- Linux server
- CPU-only environment
- CUDA-enabled environment

If `pip install -r requirements.txt` does not work directly, install the PyTorch and PyG stack in this order:

1. Install a matching version of `torch`
2. Install `torch-geometric`
3. Install `torch_scatter`, `torch_sparse`, and `torch_cluster` versions compatible with that torch / CUDA combination

For server deployment, it is recommended to build the environment against the target server directly instead of copying a local virtual environment folder.

Recommended server setup:

```bash
pip install -r requirements-server.txt
```

Then install the matching GPU stack for that server:

1. `torch`
2. `torch-geometric`
3. `torch_scatter`
4. `torch_sparse`
5. `torch_cluster`

## Typical Workflows

### 1. Build stage-specific Weibo data

```bash
python Process/buildWeiboStageData.py ^
  --events_path data/Weibo/event.txt ^
  --label_path data/Weibo/weibo_id_label.txt ^
  --tree_path data/Weibo/weibotree.txt ^
  --posts_dir data/Weibo/posts/Weibo ^
  --output_dir data/WeiboStage
```

### 2. Export BERT 5-fold logits

```bash
python model/Weibo/Bert_5fold.py ^
  --event_path data/Weibo/event.txt ^
  --weibo_dir data/Weibo/posts/Weibo ^
  --model_name bert-base-chinese ^
  --out_dir bert_event_out_5fold
```

### 3. Export BiGCN logits

```bash
python model/Weibo/BiGCN_Weibo.py 1
```

This writes test logits to:

- `router_outputs/weibo_bert/`
- `router_outputs/weibo_bigcn/`

### 4. Train a basic router on exported logits

```bash
python model/Weibo/train_router.py ^
  --bert_logits "router_outputs/weibo_bert/*.csv" ^
  --bigcn_logits "router_outputs/weibo_bigcn/*.csv" ^
  --output_dir router_out
```

### 5. Run the stage-aware router experiment

Single fold:

```bash
python model/Weibo/train_stage_aware_router.py ^
  --posts_dir data/Weibo/posts/Weibo ^
  --early_events data/WeiboStageRatio/events/early_events.txt ^
  --mid_events data/WeiboStageRatio/events/mid_events.txt ^
  --late_events data/Weibo/event.txt ^
  --early_graph_dir data/WeiboStageRatio/graphs/early ^
  --mid_graph_dir data/WeiboStageRatio/graphs/mid ^
  --late_graph_dir data/Weibograph ^
  --fold_index 0 ^
  --output_dir stage_router_out
```

5-fold aggregation:

```bash
python model/Weibo/run_stage_router_5fold.py ^
  --posts_dir data/Weibo/posts/Weibo ^
  --early_events data/WeiboStageRatio/events/early_events.txt ^
  --mid_events data/WeiboStageRatio/events/mid_events.txt ^
  --late_events data/Weibo/event.txt ^
  --early_graph_dir data/WeiboStageRatio/graphs/early ^
  --mid_graph_dir data/WeiboStageRatio/graphs/mid ^
  --late_graph_dir data/Weibograph ^
  --output_dir stage_router_5fold_out
```

## Main Outputs

Examples of important output files:

- `router_out/metrics.json`
- `stage_router_out/overall_comparison.csv`
- `stage_router_out/stage_comparison.csv`
- `stage_router_out/router_test_predictions.csv`
- `stage_router_5fold_out/overall_5fold_summary.csv`
- `stage_router_5fold_out/stage_5fold_summary.csv`

## Notes

- This repository now contains both legacy baseline code and newer stage-aware experimental code.
- The current README reflects the actively used code paths in this project, not only the original upstream BiGCN release.
- If you want a fully reproducible server setup, prefer exporting an environment specification or using Docker instead of relying on the old upstream dependency list.
