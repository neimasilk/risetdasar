"""
spectral_surgery_scifact.py — Part D dari spectral surgery: uji OOD di BEIR SciFact.

Pertanyaan: apakah arah rogue (top PC) itu UNIVERSAL lintas domain sementara ekor
spektrum domain-spesifik? Prediksi kalau ya: abtt-k kecil fit-wikitext transfer
dengan aman ke SciFact (>= whitening transfer +2.2pp), sedangkan full whitening
transfer rapuh karena 1/sigma di ekor salah skala antar domain.

Referensi beir_eval.py (2026-06-10): base 0.165; whiten-wikitext 0.187;
whiten-scifact-corpus 0.304.

Output: stdout + spectral_scifact.tsv.
"""
import json

import numpy as np
import torch

import prepare
import train as T
from posthoc_baseline import pooled_wikitext_embeddings
from beir_eval import CORPUS_CACHE, QUERY_CACHE, _cache_scifact, eval_embeddings
from spectral_surgery import eig_stats, transform_zoo

DEVICE = "cuda"
OUT_TSV = "spectral_scifact.tsv"

ZOO_KEEP = ["center", "abtt-1", "abtt-2", "abtt-4", "abtt-8", "abtt-16", "abtt-32",
            "abtt-64", "softwhiten-0.25", "softwhiten-0.5", "softwhiten-0.75", "whiten",
            "whiten-head-2", "whiten-head-8", "whiten-head-32",
            "whiten-tail-2", "whiten-tail-8", "whiten-tail-32"]


def main():
    _cache_scifact()  # SEBELUM model ke GPU
    with open(CORPUS_CACHE, "r", encoding="utf-8") as f:
        docs = json.load(f)
    with open(QUERY_CACHE, "r", encoding="utf-8") as f:
        qq = json.load(f)
    queries, qrels = qq["queries"], qq["qrels"]
    doc_ids = list(docs.keys())

    cfg = T.cfg
    tokenizer, encoder, _, _, _, _ = T.build_models(cfg)
    encoder.eval()
    enc = T.encode_sentences_factory(encoder, tokenizer, cfg)

    print("Encoding scifact corpus + queries + wikitext stats ...")
    D = enc([docs[i] for i in doc_ids])
    Q = enc([queries[q] for q in qrels])
    Z_wiki = pooled_wikitext_embeddings(encoder, tokenizer, cfg, 4096)
    del encoder
    torch.cuda.empty_cache()

    rows = []
    base_nd = eval_embeddings(D, Q, qrels, doc_ids, "identity")
    rows.append(("identity", "-", base_nd))

    for stats_name, Z_stats in [("wikitext", Z_wiki), ("scifact-corpus", D)]:
        mu, ev, U = eig_stats(Z_stats)
        zoo = transform_zoo(mu, ev, U)
        for name in ZOO_KEEP:
            f = zoo[name]
            nd = eval_embeddings(f(D), f(Q), qrels, doc_ids, f"{name}/{stats_name}")
            rows.append((name, stats_name, nd))

    # --- head universality: fraksi variansi scifact yang ditangkap top-k PC wikitext ---
    print("\n--- head universality: frac variansi scifact di top-k PC (basis wikitext vs sendiri) ---")
    mu_w, ev_w, U_w = eig_stats(Z_wiki)
    mu_d, ev_d, U_d = eig_stats(D)
    Dc = D.float() - D.float().mean(0, keepdim=True)
    tot = Dc.pow(2).sum()
    print("k\tfrac_var_wikiPC\tfrac_var_ownPC\tratio")
    sub = []
    for k in [1, 2, 4, 8, 16, 32, 64]:
        fw = float((Dc @ U_w[:, :k]).pow(2).sum() / tot)
        fo = float((Dc @ U_d[:, :k]).pow(2).sum() / tot)
        sub.append((k, fw, fo))
        print(f"{k}\t{fw:.4f}\t{fo:.4f}\t{fw/max(fo,1e-9):.3f}")

    with open(OUT_TSV, "w", encoding="utf-8") as f:
        f.write("transform\tstats\tndcg10\n")
        for name, sn, nd in rows:
            f.write(f"{name}\t{sn}\t{nd:.4f}\n")
        f.write("# head_universality k,frac_wikiPC,frac_ownPC: ")
        f.write("; ".join(f"{k},{fw:.4f},{fo:.4f}" for k, fw, fo in sub) + "\n")
    print(f"\nWrote {OUT_TSV}. Referensi: base 0.165, whiten-wiki 0.187, whiten-scifact 0.304.")


if __name__ == "__main__":
    main()
