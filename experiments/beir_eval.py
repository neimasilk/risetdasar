"""
beir_eval.py — BEIR SciFact nDCG@10 eval: baseline BERT vs SIGReg checkpoint.

Gold-standard retrieval eval (HANDOFF gap A). MSMARCO penuh (8.8M passages)
tidak feasible di RTX 4080 untuk iterasi cepat; SciFact (5,183 dokumen,
300 test queries) adalah task BEIR resmi yang muat di VRAM/waktu.

Pakai: uv run python -u beir_eval.py [path_checkpoint.pt]
  - tanpa argumen: eval baseline bert-base-uncased saja.
  - dengan checkpoint: eval baseline + post-trained encoder (state_dict).

Data via HF "BeIR/scifact" + "BeIR/scifact-qrels", di-cache ke JSON SEBELUM
model naik ke GPU (HF load_dataset crash kalau encoder sudah di GPU, HANDOFF §3).
Skor dokumen = cosine(mean-pooled). Doc text = title + ". " + abstract, trunc 256.
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

import prepare
import train as T

DEVICE = "cuda"
CORPUS_CACHE = prepare.CACHE_DIR / "scifact_corpus.json"
QUERY_CACHE = prepare.CACHE_DIR / "scifact_queries.json"


def _cache_scifact():
    """Download zip resmi BEIR + parse manual — HF `datasets` segfault di Windows
    saat generate split (gotcha yang sama dengan wikitext-103, HANDOFF §3)."""
    if CORPUS_CACHE.exists() and QUERY_CACHE.exists():
        return
    import io
    import zipfile
    # zip di-download terpisah via curl (urllib segfault juga di env Windows ini):
    #   curl -sL -o ~/.cache/sigreg-post/scifact.zip \
    #     https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
    zip_path = prepare.CACHE_DIR / "scifact.zip"
    if not zip_path.exists():
        raise RuntimeError(f"Download dulu scifact.zip ke {zip_path} (lihat komentar).")
    zf = zipfile.ZipFile(zip_path)
    docs = {}
    with zf.open("scifact/corpus.jsonl") as f:
        for line in io.TextIOWrapper(f, encoding="utf-8"):
            d = json.loads(line)
            docs[str(d["_id"])] = (d.get("title", "") + ". " + d.get("text", "")).strip(". ").strip()
    qtext = {}
    with zf.open("scifact/queries.jsonl") as f:
        for line in io.TextIOWrapper(f, encoding="utf-8"):
            q = json.loads(line)
            qtext[str(q["_id"])] = q["text"]
    rels = {}
    with zf.open("scifact/qrels/test.tsv") as f:
        lines = io.TextIOWrapper(f, encoding="utf-8").read().strip().split("\n")[1:]  # skip header
        for line in lines:
            qid, did, score = line.split("\t")
            rels.setdefault(qid, {})[did] = int(score)
    with open(CORPUS_CACHE, "w", encoding="utf-8") as f:
        json.dump(docs, f)
    with open(QUERY_CACHE, "w", encoding="utf-8") as f:
        json.dump({"queries": {qid: qtext[qid] for qid in rels}, "qrels": rels}, f)
    print(f"Cached {len(docs)} docs, {len(rels)} test queries")


def ndcg_at_10(scores_row, rel_map, doc_ids):
    order = np.argsort(-scores_row)[:10]
    dcg = 0.0
    for rank, j in enumerate(order):
        rel = rel_map.get(doc_ids[j], 0)
        dcg += (2 ** rel - 1) / np.log2(rank + 2)
    ideal = sorted(rel_map.values(), reverse=True)[:10]
    idcg = sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def eval_embeddings(D, Q, qrels, doc_ids, label):
    """D (N_doc, dim), Q (N_q, dim) torch float32 cpu — di-normalize di sini."""
    Dn = F.normalize(D, p=2, dim=-1).numpy()
    Qn = F.normalize(Q, p=2, dim=-1).numpy()
    sims = Qn @ Dn.T
    scores = [ndcg_at_10(sims[i], qrels[qid], doc_ids) for i, qid in enumerate(qrels)]
    nd = float(np.mean(scores))
    print(f"[{label}] SciFact nDCG@10: {nd:.4f}  (n={len(scores)} queries)")
    return nd


def main():
    from posthoc_baseline import fit_transform, pooled_wikitext_embeddings

    _cache_scifact()  # SEBELUM model ke GPU
    with open(CORPUS_CACHE, "r", encoding="utf-8") as f:
        docs = json.load(f)
    with open(QUERY_CACHE, "r", encoding="utf-8") as f:
        qq = json.load(f)
    queries, qrels = qq["queries"], qq["qrels"]
    doc_ids = list(docs.keys())
    doc_texts = [docs[i] for i in doc_ids]
    q_texts = [queries[q] for q in qrels]

    cfg = T.cfg
    tokenizer, encoder, _, _, _, _ = T.build_models(cfg)
    encoder.eval()
    enc = T.encode_sentences_factory(encoder, tokenizer, cfg)

    # --- baseline encoder: identity + whitening (transfer & in-domain) ---
    D = enc(doc_texts)
    Q = enc(q_texts)
    base_nd = eval_embeddings(D, Q, qrels, doc_ids, "baseline")
    Z_wiki = pooled_wikitext_embeddings(encoder, tokenizer, cfg, 4096)
    fw = fit_transform(Z_wiki, "whiten")
    eval_embeddings(fw(D), fw(Q), qrels, doc_ids, "whiten-wikitext (transfer)")
    fc = fit_transform(D, "whiten")  # fit di embeddings korpus scifact = in-domain post-hoc
    eval_embeddings(fc(D), fc(Q), qrels, doc_ids, "whiten-scifact-corpus (in-domain)")

    # --- SIGReg checkpoint (post-trained di wikitext = transfer regime) ---
    if len(sys.argv) > 1:
        ckpt = sys.argv[1]
        encoder.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        encoder.eval()
        D2 = enc(doc_texts)
        Q2 = enc(q_texts)
        post_nd = eval_embeddings(D2, Q2, qrels, doc_ids, f"sigreg-wikitext ckpt:{ckpt}")
        print(f"\nndcg10_baseline: {base_nd:.4f}")
        print(f"ndcg10_final:    {post_nd:.4f}")
        print(f"ndcg10_delta:    {post_nd - base_nd:+.4f}")


if __name__ == "__main__":
    main()
