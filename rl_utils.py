"""Row-aligned data and rewards shared by the two GRPO entry points."""

import ast
import math
import pickle
import re
from collections import Counter

import torch
from accelerate import PartialState
from datasets import Dataset

from data import RLSeqTitle2SidDataset, RLTitle2SidDataset, SidDataset


def reward_dataset(datasets, *, seed, include_history=False):
    """Keep references beside their prompts through shuffling and repeated sampling."""
    columns = {"prompt": [], "target": []}
    if include_history:
        columns["history_ids"] = []
    for dataset in datasets:
        for row in dataset:
            target = row["completion"]
            if not isinstance(target, str) or not target.strip():
                raise ValueError("Each RL example needs a non-empty reference completion")
            columns["prompt"].append(row["prompt"])
            columns["target"].append(target)
        if include_history:
            # SASRec is trained on original item IDs. Metadata examples have no user history.
            if isinstance(dataset, RLTitle2SidDataset):
                columns["history_ids"].extend([[] for _ in range(len(dataset))])
            else:
                columns["history_ids"].extend(
                    [int(item) for item in ast.literal_eval(ids)]
                    for ids in dataset.data["history_item_id"]
                )
    return Dataset.from_dict(columns).shuffle(seed=seed)


def build_rl_datasets(train_file, eval_file, item_meta_path, sid_index_path,
                      category, sample, seed, reward_type):
    options = dict(category=category, sample=sample, legacy_lookups=False)
    sid_rows = SidDataset(train_file, **options)
    title_sample = sample if sample > 0 or len(sid_rows) <= 10000 else 10000
    train_rows = [
        sid_rows,
        RLTitle2SidDataset(item_file=item_meta_path, index_file=sid_index_path, **options),
        RLSeqTitle2SidDataset(train_file, category=category, sample=title_sample, legacy_lookups=False),
    ]
    dataset_options = dict(seed=seed, include_history=reward_type == "sasrec")
    train_dataset = reward_dataset(train_rows, **dataset_options)
    eval_dataset = reward_dataset([SidDataset(eval_file, **options)], **dataset_options)
    return train_dataset, eval_dataset


def rule_reward(prompts, completions, target):
    if len(completions) != len(target) or len(prompts) != len(target):
        raise ValueError("Expected one reference target per generated completion")
    return [float(pred.strip(' "\n') == ref.strip(' "\n'))
            for pred, ref in zip(completions, target)]


def ranking_reward(num_generations):
    discounts = [1.0 / math.log2(rank + 2) for rank in range(num_generations)]
    total = sum(discounts)
    penalties = [-discount / total for discount in discounts]

    def ndcg_rule_reward(prompts, completions, target):
        hits = rule_reward(prompts, completions, target)
        if len(hits) % num_generations:
            raise ValueError("Ranking rewards need complete generation groups on each device")
        rewards = [0.0] * len(hits)
        for start in range(0, len(hits), num_generations):
            end = start + num_generations
            if len(set(target[start:end])) != 1 or len(set(prompts[start:end])) != 1:
                raise ValueError("Each generation group must repeat a single example")
            if any(hits[start:end]):
                for rank, penalty in enumerate(penalties):
                    if not hits[start + rank]:
                        rewards[start + rank] = penalty
        return rewards

    return ndcg_rule_reward


def sasrec_reward(model, item2id, item_num, len_seq, device):
    def cf_reward(prompts, completions, target, history_ids):
        # Do not assign arbitrary products to invalid predictions or text-only prompts.
        rewards = torch.zeros(len(completions), device=device)
        rows, seqs, lengths, predictions = [], [], [], []
        for index, (completion, history) in enumerate(zip(completions, history_ids)):
            pred = item2id.get(completion.strip(' "\n'))
            if pred is None or not history:
                continue
            history = history[-len_seq:]
            rows.append(index)
            seqs.append(history + [item_num] * (len_seq - len(history)))
            lengths.append(len(history))
            predictions.append(pred)
        if rows:
            with torch.no_grad():
                scores = model.forward_eval(torch.tensor(seqs, device=device), torch.tensor(lengths, device=device))
                rewards[rows] = scores.reshape(len(rows), -1)[range(len(rows)), predictions].float()
        return rewards

    return cf_reward


def hierarchical_reward(catalog):
    def parse(sid):
        return re.findall(r'\[[^\]]+\]|<[^>]+>', sid)

    def hepo_reward(prompts, completions, target, history_ids):
        rewards = []
        for prediction, reference in zip(completions, target):
            prediction = prediction.strip(' "\n')
            reference = reference.strip(' "\n')
            parts = parse(reference)
            predicted = parse(prediction)
            reward = 0.0
            if reference in catalog and parts and parts[:1] == predicted[:1]:
                reward = 0.2
                if len(parts) >= 2 and parts[:2] == predicted[:2]:
                    reward = 0.5
                if prediction == reference:
                    reward = 1.0
            rewards.append(reward)
        return rewards

    return hepo_reward


def semantic_similarity_reward(embeddings, item2id):
    def semantic_reward(prompts, completions, target):
        rewards = torch.zeros(len(target), device=embeddings.device)
        rows, references, predictions = [], [], []
        for i, (prediction, reference) in enumerate(zip(completions, target)):
            pred = item2id.get(prediction.strip(' "\n'))
            ref = item2id.get(reference.strip(' "\n'))
            if pred is not None and ref is not None:
                rows.append(i)
                references.append(ref)
                predictions.append(pred)
        if rows:
            rewards[rows] = torch.cosine_similarity(
                embeddings[references], embeddings[predictions], dim=-1
            ).float()
        return rewards

    return semantic_reward


def build_rewards(reward_type, num_generations, info_file, ada_path, cf_path, *, gpr=False):
    if reward_type == "rule":
        return rule_reward
    if reward_type == "ranking":
        return [rule_reward, ranking_reward(num_generations)]
    if reward_type == "ranking_only":
        return ranking_reward(num_generations)
    if reward_type not in {"semantic", "sasrec"}:
        raise ValueError(f"Unknown reward type {reward_type!r}")

    # Item-specific scores require a unique catalog row. Shared SIDs receive
    # zero for this component instead of indexing an arbitrary product.
    with open(info_file, encoding="utf-8") as stream:
        names = [line.split("\t")[0].strip() for line in stream]
    counts = Counter(names)
    item2id = {sid: i for i, sid in enumerate(names) if counts[sid] == 1}
    device = PartialState().device
    if reward_type == "semantic":
        with open(ada_path, "rb") as stream:
            embeddings = torch.as_tensor(pickle.load(stream), device=device)
        if embeddings.ndim != 2 or len(embeddings) != len(names):
            raise ValueError("Expected one embedding per catalog row")
        return semantic_similarity_reward(embeddings, item2id)

    from sasrec import SASRec
    len_seq = 10
    model = SASRec(32, len(names), len_seq, 0.3, device).to(device)
    model.load_state_dict(torch.load(cf_path, map_location=device))
    model.eval()
    cf_reward = sasrec_reward(model, item2id, len(names), len_seq, device)
    return [cf_reward, hierarchical_reward(counts)] if gpr else cf_reward
