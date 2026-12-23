"""Compute SID ranking metrics and report matches with ambiguous item identity."""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


TOP_K = (1, 3, 5, 10, 20, 50)


def read_catalog(item_path):
    """Map each full SID to its distinct item IDs, including any collision suffix."""
    path = Path(item_path)
    if path.suffix != ".txt":
        path = Path(f"{path}.txt")
    catalog = defaultdict(set)
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            fields = line.rstrip("\r\n").split("\t")
            sid = fields[0].strip()
            # Legacy info files without item IDs use one row per item.
            item_id = fields[-1].strip() if len(fields) >= 3 else line_no
            if not sid or not item_id:
                raise ValueError(f"Missing SID or item ID in {path} at line {line_no}")
            catalog[sid].add(item_id)
    if not catalog:
        raise ValueError(f"Empty catalog {path}")
    return dict(catalog)


def evaluate_predictions(samples, catalog):
    """Score first matches at their original ranks, keeping all rows in both denominators."""
    if not isinstance(samples, list) or not samples:
        raise ValueError("Expected a non-empty JSON list of predictions")
    beams = samples[0]["predict"]
    if not isinstance(beams, list) or not beams:
        raise ValueError("Expected at least one prediction per row")
    topk = np.array([k for k in TOP_K if k <= len(beams)])
    hits = np.zeros(len(topk), dtype=int)
    ndcg = np.zeros(len(topk))
    ambiguous_hits = np.zeros(len(topk), dtype=int)
    ambiguous_ndcg = np.zeros(len(topk))
    ambiguous_targets = invalid = 0

    for row, sample in enumerate(samples, 1):
        target = sample["output"]
        if isinstance(target, list) and len(target) == 1:
            target = target[0]
        if not isinstance(target, str) or target.strip(' "\r\n') not in catalog:
            raise ValueError(f"Expected one catalog target SID at row {row}")
        target = target.strip(' "\r\n')
        ambiguous = len(catalog[target]) > 1
        ambiguous_targets += int(ambiguous)

        predictions = sample["predict"]
        if not isinstance(predictions, list) or len(predictions) != len(beams):
            raise ValueError(f"Inconsistent beam count at row {row}")
        predictions = [sid.strip(' "\r\n') for sid in predictions]
        invalid += sum(sid not in catalog for sid in predictions)
        if target not in predictions:
            continue
        rank = predictions.index(target) + 1
        hit = rank <= topk
        gain = hit / math.log2(rank + 1)
        hits += hit
        ndcg += gain
        if ambiguous:
            ambiguous_hits += hit
            ambiguous_ndcg += gain

    count = len(samples)
    return {
        "num_beams": len(beams),
        "topk": topk.tolist(),
        "samples": count,
        "HR": hits / count,
        "NDCG": ndcg / count,
        "ambiguous_targets": ambiguous_targets,
        "ambiguous_hits": ambiguous_hits,
        "unambiguous_HR": (hits - ambiguous_hits) / count,
        "unambiguous_NDCG": (ndcg - ambiguous_ndcg) / count,
        "CC": invalid,
    }


def gao(path, item_path, require_unique=False):
    catalog = read_catalog(item_path)
    collisions = sum(len(items) > 1 for items in catalog.values())
    if collisions and require_unique:
        raise ValueError(f"{collisions} SIDs identify multiple items. Use a collision-free catalog.")
    for filename in path if isinstance(path, (tuple, list)) else [path]:
        with open(filename, encoding="utf-8") as stream:
            result = evaluate_predictions(json.load(stream), catalog)
        print(f"Results for {filename} (SID matching)")
        print(result["num_beams"])
        print(result["topk"])
        print(f"NDCG:\t{result['NDCG']}")
        print(f"HR\t{result['HR']}")
        print(f"CC (invalid predictions across all beams)\t{result['CC']}")
        print(f"Catalog SIDs shared by multiple items\t{collisions}")
        print(f"Ambiguous targets\t{result['ambiguous_targets']}/{result['samples']}")
        print(f"Ambiguous hits@K\t{result['ambiguous_hits']}")
        print(f"Unambiguous NDCG (all rows)\t{result['unambiguous_NDCG']}")
        print(f"Unambiguous HR (all rows)\t{result['unambiguous_HR']}")


if __name__ == "__main__":
    import fire

    fire.Fire(gao)
