import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm


MAX_FEAT_DIM = 5000


def parse_label_file(label_path: str) -> Dict[str, int]:
    label_map = {}
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                label_map[str(parts[0])] = int(parts[1])
    return label_map


def parse_events_file(events_path: str) -> Dict[str, List[str]]:
    event_posts = {}
    with open(events_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            eid = parts[0].split("eid:")[-1].strip()
            post_ids = parts[-1].split()
            event_posts[eid] = [str(x) for x in post_ids]
    return event_posts


def parse_weibo_tree(tree_path: str) -> Dict[str, Dict[int, Dict[str, str]]]:
    tree_dic = {}
    with open(tree_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            eid, index_p, index_c, vec = line.split("\t")
            tree_dic.setdefault(eid, {})[int(index_c)] = {
                "parent": index_p,
                "vec": vec,
            }
    return tree_dic


def load_event_posts(posts_dir: str, eid: str) -> List[dict]:
    path = os.path.join(posts_dir, f"{eid}.json")
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, list):
        raise ValueError(f"{path} is expected to be a JSON list.")
    return obj


def order_posts(posts: List[dict]) -> List[dict]:
    indexed = list(enumerate(posts))
    indexed.sort(key=lambda item: (item[1].get("t", 0), item[0]))
    return [item[1] for item in indexed]


def stage_cutoff(total_nodes: int, stage_ratio: float, min_nodes: int) -> int:
    cutoff = int(round(total_nodes * stage_ratio))
    cutoff = max(min_nodes, cutoff)
    cutoff = min(total_nodes, cutoff)
    return max(2, cutoff)


def str2matrix(raw_vec: str) -> Tuple[List[float], List[int]]:
    word_freq, word_index = [], []
    for pair in raw_vec.split(" "):
        if not pair:
            continue
        index, freq = pair.split(":")
        index = int(index)
        if index <= MAX_FEAT_DIM:
            word_index.append(index - 1)
            word_freq.append(float(freq))
    return word_freq, word_index


def build_stage_tree(full_tree: Dict[int, Dict[str, str]], visible_nodes: int) -> Dict[int, Dict[str, str]]:
    stage_tree = {}
    for index_c in range(1, visible_nodes + 1):
        if index_c not in full_tree:
            continue
        parent = full_tree[index_c]["parent"]
        if parent != "None":
            parent_index = int(parent)
            if parent_index > visible_nodes:
                continue
        stage_tree[index_c] = full_tree[index_c]
    return stage_tree


def construct_stage_graph(tree: Dict[int, Dict[str, str]]):
    sorted_indices = sorted(tree.keys())
    index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(sorted_indices, start=1)}

    x_word, x_index = [], []
    row, col = [], []
    root_index = None
    root_feat = np.zeros((1, MAX_FEAT_DIM), dtype=np.float32)

    for old_idx in sorted_indices:
        vec = tree[old_idx]["vec"]
        word_freq, word_index = str2matrix(vec)
        x_word.append(word_freq)
        x_index.append(word_index)

        parent = tree[old_idx]["parent"]
        new_idx = index_map[old_idx]
        if parent == "None":
            root_index = new_idx - 1
            if word_index:
                root_feat[0, np.array(word_index)] = np.array(word_freq, dtype=np.float32)
        else:
            parent_idx = index_map[int(parent)] - 1
            child_idx = new_idx - 1
            row.append(parent_idx)
            col.append(child_idx)

    if root_index is None:
        raise ValueError("Stage tree is missing root node.")

    x = np.zeros((len(sorted_indices), MAX_FEAT_DIM), dtype=np.float32)
    for i in range(len(x_index)):
        if x_index[i]:
            x[i, np.array(x_index[i])] = np.array(x_word[i], dtype=np.float32)

    edge_index = np.array([row, col], dtype=np.int64)
    return x, edge_index, root_feat, np.array(root_index), len(sorted_indices)


def save_stage_graph(output_path: str, x, edge_index, root_feat, root_index, label):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez(
        output_path,
        x=x,
        root=root_feat,
        edgeindex=edge_index,
        rootindex=root_index,
        y=np.array(label),
    )


def write_stage_events(output_path: str, rows: List[str]):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(row + "\n")


def main():
    parser = argparse.ArgumentParser(description="Build early/mid stage data for Weibo events.")
    parser.add_argument("--events_path", type=str, required=True)
    parser.add_argument("--label_path", type=str, required=True)
    parser.add_argument("--tree_path", type=str, required=True)
    parser.add_argument("--posts_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./data/WeiboStage")
    parser.add_argument("--early_ratio", type=float, default=0.1,
                        help="visible node ratio for early stage, e.g. 0.1 means first 10%% nodes")
    parser.add_argument("--mid_ratio", type=float, default=0.3,
                        help="visible node ratio for mid stage, e.g. 0.3 means first 30%% nodes")
    parser.add_argument("--min_early_nodes", type=int, default=5)
    parser.add_argument("--min_mid_nodes", type=int, default=20)
    args = parser.parse_args()

    label_map = parse_label_file(args.label_path)
    event_posts = parse_events_file(args.events_path)
    tree_dic = parse_weibo_tree(args.tree_path)

    stage_configs = [
        ("early", args.early_ratio, args.min_early_nodes),
        ("mid", args.mid_ratio, args.min_mid_nodes),
    ]

    stage_event_rows = {name: [] for name, _, _ in stage_configs}
    metadata_rows = []

    for eid in tqdm(sorted(event_posts.keys()), desc="Building stage data"):
        posts_path = os.path.join(args.posts_dir, f"{eid}.json")
        if not os.path.exists(posts_path):
            continue

        posts = order_posts(load_event_posts(args.posts_dir, eid))
        if not posts:
            continue

        root_mid = str(posts[0]["mid"])
        if root_mid not in tree_dic:
            continue

        full_tree = tree_dic[root_mid]
        total_posts = len(posts)
        total_tree_nodes = len(full_tree)
        usable_nodes = min(total_posts, total_tree_nodes)
        if usable_nodes < 2:
            continue

        visible_post_ids = [str(item["id"]) for item in posts[:usable_nodes]]
        label = label_map.get(eid)
        if label is None:
            continue

        for stage_name, stage_ratio, min_nodes in stage_configs:
            cutoff = stage_cutoff(usable_nodes, stage_ratio, min_nodes)
            stage_tree = build_stage_tree(full_tree, cutoff)
            if len(stage_tree) < 2:
                continue

            x, edge_index, root_feat, root_index, kept_nodes = construct_stage_graph(stage_tree)
            graph_path = os.path.join(args.output_dir, "graphs", stage_name, f"{eid}.npz")
            save_stage_graph(graph_path, x, edge_index, root_feat, root_index, label)

            stage_post_ids = visible_post_ids[:cutoff]
            stage_event_rows[stage_name].append(
                f"eid:{eid}\tlabel:{label}\t" + " ".join(stage_post_ids)
            )

            metadata_rows.append({
                "eid": eid,
                "tree_eid": root_mid,
                "stage": stage_name,
                "label": label,
                "total_posts_json": total_posts,
                "total_nodes_tree": total_tree_nodes,
                "usable_nodes": usable_nodes,
                "cutoff_ratio": stage_ratio,
                "min_nodes": min_nodes,
                "cutoff_applied": cutoff,
                "kept_nodes": kept_nodes,
                "graph_path": graph_path,
            })

    for stage_name, rows in stage_event_rows.items():
        event_path = os.path.join(args.output_dir, "events", f"{stage_name}_events.txt")
        write_stage_events(event_path, rows)

    metadata_df = pd.DataFrame(metadata_rows)
    metadata_path = os.path.join(args.output_dir, "stage_metadata.csv")
    os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
    metadata_df.to_csv(metadata_path, index=False, encoding="utf-8-sig")
    print(f"[INFO] saved stage metadata to: {metadata_path}")
    for stage_name in stage_event_rows:
        print(f"[INFO] {stage_name} event count: {len(stage_event_rows[stage_name])}")


if __name__ == "__main__":
    main()
