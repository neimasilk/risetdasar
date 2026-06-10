"""
prepare.py — IMMUTABLE. Data prep + evaluation utilities for SIGReg-post training.

Downloads WikiText-2-v1 + bert-base-uncased tokenizer (both via HF).
(WikiText-103 segfaults via HF datasets on Windows — see DATASET_CONFIG note below.)
Pre-tokenizes into sequences, saves to local cache as uint32 shards.
Provides:
- get_batch(split, batch_size, seq_len) — random training batch
- evaluate_val_loss(model_fn, batch_size) — held-out val loss
- compute_anisotropy(Z) — avg cosine sim + effective rank
- eval_sts_b(encoder_fn) — quick STS-B linear-probe-free score (Pearson)

Agent must NOT modify this file.
"""
import os
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# ---------- Fixed constants (NEVER change between runs) ----------
CACHE_DIR = Path(os.path.expanduser("~/.cache/sigreg-post"))
DATASET_ID = "wikitext"
DATASET_CONFIG = "wikitext-2-v1"     # note: 103-v1 segfaults on Windows; 2-v1 works. ~2M tokens.
BASE_MODEL = "bert-base-uncased"     # tokenizer + default model
MAX_SEQ_LEN = 256
EVAL_BATCHES = 32                    # for deterministic val loss
SEED = 42
# -----------------------------------------------------------------


def _ensure_base_model():
    """Download tokenizer and base model (cached by HF)."""
    from transformers import AutoTokenizer, AutoModel
    AutoTokenizer.from_pretrained(BASE_MODEL)
    AutoModel.from_pretrained(BASE_MODEL)


def _cache_stsb():
    """Pre-cache STS-B dev set to local JSON to avoid HF dataset load at eval time."""
    stsb_path = CACHE_DIR / "stsb_dev.json"
    if stsb_path.exists():
        return
    print("Caching STS-B dev set ...")
    from datasets import load_dataset
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("glue", "stsb", split="validation")
    data = [{"s1": ex["sentence1"], "s2": ex["sentence2"], "label": float(ex["label"])} for ex in ds]
    with open(stsb_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"Wrote {len(data)} STS-B dev pairs to {stsb_path}")


def _tokenize_and_shard():
    """
    Stream wikitext-103-v1 to avoid full-split generation (flaky on Windows).
    Cap at ~50M tokens train + ~1M val — ample for post-training.
    """
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from tqdm import tqdm

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)

    for split_name in ["train", "validation"]:
        out_path = CACHE_DIR / f"{split_name}.bin"
        if out_path.exists():
            print(f"{out_path.name} exists, skipping.")
            continue
        print(f"Loading {DATASET_CONFIG} / {split_name} ...")
        ds = load_dataset(DATASET_ID, DATASET_CONFIG, split=split_name)
        all_ids = []
        for ex in tqdm(ds, desc=split_name):
            text = ex["text"]
            if not text.strip():
                continue
            ids = tok.encode(text, add_special_tokens=False)
            all_ids.extend(ids)
            all_ids.append(tok.sep_token_id)
        arr = np.array(all_ids, dtype=np.uint32)
        arr.tofile(out_path)
        print(f"Wrote {len(arr):,} tokens to {out_path}")


def _load_split(split):
    path = CACHE_DIR / f"{'validation' if split == 'val' else split}.bin"
    if not path.exists():
        raise RuntimeError(f"Data not prepared. Run `uv run prepare.py`. Missing: {path}")
    return np.memmap(path, dtype=np.uint32, mode="r")


def get_batch(split, batch_size, seq_len=MAX_SEQ_LEN, device="cuda"):
    arr = _load_split(split)
    n = len(arr)
    idx = np.random.randint(0, n - seq_len - 1, size=(batch_size,))
    x = np.stack([arr[i : i + seq_len].astype(np.int64) for i in idx])
    return torch.from_numpy(x).to(device, non_blocking=True)


def deterministic_val_batches(batch_size, seq_len=MAX_SEQ_LEN, n_batches=EVAL_BATCHES, seed=SEED):
    arr = _load_split("val")
    n = len(arr)
    rng = np.random.RandomState(seed)
    for _ in range(n_batches):
        idx = rng.randint(0, n - seq_len - 1, size=(batch_size,))
        x = np.stack([arr[i : i + seq_len].astype(np.int64) for i in idx])
        yield torch.from_numpy(x)


@torch.no_grad()
def evaluate_val_loss(loss_fn, batch_size, seq_len=MAX_SEQ_LEN, device="cuda"):
    """loss_fn(batch_tokens) -> scalar loss. Deterministic: fixed-seed batches."""
    total = 0.0
    count = 0
    for x in deterministic_val_batches(batch_size, seq_len):
        x = x.to(device)
        loss = loss_fn(x)
        total += float(loss.item())
        count += 1
    return total / max(count, 1)


@torch.no_grad()
def compute_anisotropy(Z, max_pairs=2048, eps=1e-8):
    """
    Z: (N, D) pooled sentence embeddings.
    Returns:
    - avg_cosine_random: mean cosine between random pairs (low = isotropic).
    - eff_rank_ratio: effective rank of Z / D via spectrum entropy.
    - std_norm: std of L2 norms.
    """
    Z = Z.float()
    N, D = Z.shape
    # cosine sim between random pairs
    n_pairs = min(max_pairs, N // 2)
    idx1 = torch.randint(0, N, (n_pairs,), device=Z.device)
    idx2 = torch.randint(0, N, (n_pairs,), device=Z.device)
    Zn = F.normalize(Z, p=2, dim=-1)
    cos = (Zn[idx1] * Zn[idx2]).sum(-1).mean().item()
    # effective rank
    Zc = Z - Z.mean(0, keepdim=True)
    cov = Zc.t() @ Zc / max(N - 1, 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(eps)
    p = eigvals / eigvals.sum()
    entropy = -(p * p.log()).sum()
    eff_rank = torch.exp(entropy).item()
    # norm std
    norms = Z.norm(dim=-1)
    return {
        "avg_cosine_random": float(cos),
        "eff_rank_ratio": float(eff_rank / D),
        "mean_norm": float(norms.mean().item()),
        "std_norm": float(norms.std().item()),
    }


@torch.no_grad()
def eval_sts_b(encode_fn, device="cuda"):
    """
    STS-B evaluation:
    - Pearson: correlation between cosine sim and gold labels (semantic similarity metric).
    - Recall@1, @5: for each s1, retrieve most similar s2; check if matching pair is top-K
      (retrieval metric — measures discriminability in embedding space).
    Uses only HIGH-similarity pairs (gold >= 4) as retrieval positives.
    """
    stsb_path = CACHE_DIR / "stsb_dev.json"
    if not stsb_path.exists():
        raise RuntimeError("STS-B not cached. Run `uv run prepare.py` first.")
    with open(stsb_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    s1 = [d["s1"] for d in data]
    s2 = [d["s2"] for d in data]
    gold = np.array([d["label"] for d in data])
    e1 = F.normalize(encode_fn(s1), p=2, dim=-1).float().cpu().numpy()
    e2 = F.normalize(encode_fn(s2), p=2, dim=-1).float().cpu().numpy()
    sim_pair = (e1 * e2).sum(axis=-1)
    # Pearson
    sim_c = sim_pair - sim_pair.mean()
    gold_c = gold - gold.mean()
    r = (sim_c * gold_c).sum() / (np.sqrt((sim_c ** 2).sum() * (gold_c ** 2).sum()) + 1e-8)

    # Retrieval Recall@K: for each high-similarity s1 (gold >= 4), check if matching s2 is top-K
    # against ALL s2 in the set. Uses "positive pairs only" as queries, all s2 as candidates.
    pos_idx = np.where(gold >= 4)[0]
    if len(pos_idx) >= 10:
        # sim matrix: (N_pos, N_all) cosine between e1[pos] and all e2
        sim_mat = e1[pos_idx] @ e2.T   # (N_pos, N_all)
        # for each row, rank of the "true" s2 (which has same index)
        ranks = []
        for i, q_idx in enumerate(pos_idx):
            scores = sim_mat[i]
            sorted_idx = np.argsort(-scores)   # descending
            rank = np.where(sorted_idx == q_idx)[0][0]  # 0-indexed
            ranks.append(rank)
        ranks = np.array(ranks)
        recall_at_1 = float((ranks == 0).mean())
        recall_at_5 = float((ranks < 5).mean())
        mrr = float((1.0 / (ranks + 1)).mean())
    else:
        recall_at_1 = recall_at_5 = mrr = float('nan')

    return {
        "pearson": float(r),
        "recall_at_1": recall_at_1,
        "recall_at_5": recall_at_5,
        "mrr": mrr,
    }


if __name__ == "__main__":
    print("=" * 60)
    print("SIGReg-post prepare.py")
    print("=" * 60)
    print(f"Base model: {BASE_MODEL}")
    print(f"Dataset: {DATASET_ID}/{DATASET_CONFIG}")
    print(f"Cache: {CACHE_DIR}")
    print()
    _ensure_base_model()
    _tokenize_and_shard()
    _cache_stsb()
    # sanity check
    tr = _load_split("train")
    va = _load_split("val")
    print(f"\nReady. Train tokens: {len(tr):,}, Val tokens: {len(va):,}")
    print(f"Next: `uv run train.py`")
