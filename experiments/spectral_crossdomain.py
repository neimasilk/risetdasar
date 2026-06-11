"""
spectral_crossdomain.py — kontrol silang domain untuk klaim "stats harus in-domain".

Konfound yang harus disingkirkan: kegagalan stats wikitext di STS-B bisa jadi
artefak PANJANG (wikitext = packed 256-token, STS-B = kalimat pendek), bukan
domain. Kontrol: SciFact queries/corpus = teks natural (kalimat klaim pendek +
abstrak), STS-B = kalimat. Uji penuh silang:
  - fit scifact-corpus -> eval STS-B   (cross, natural text)
  - fit stsb-train     -> eval SciFact (cross, natural text)
Pembanding in-domain dari run sebelumnya: whiten/stsb-train R@1 0.8182;
softwhiten-0.75/scifact 0.3408.

Output: stdout + spectral_crossdomain.tsv.
"""
import json

import numpy as np
import torch

import prepare
import train as T
from beir_eval import CORPUS_CACHE, QUERY_CACHE, _cache_scifact, eval_embeddings
from spectral_surgery import (STSB_TRAIN_PAIRS, _cache_stsb_train_pairs,
                              eig_stats, transform_zoo, eval_stsb_from_embeddings)

DEVICE = "cuda"
ZOO_KEEP = ["center", "abtt-4", "abtt-16", "abtt-64", "softwhiten-0.5",
            "softwhiten-0.75", "whiten"]


def main():
    _cache_scifact(); _cache_stsb_train_pairs()
    with open(CORPUS_CACHE, "r", encoding="utf-8") as f:
        docs = json.load(f)
    with open(QUERY_CACHE, "r", encoding="utf-8") as f:
        qq = json.load(f)
    queries, qrels = qq["queries"], qq["qrels"]
    doc_ids = list(docs.keys())
    with open(prepare.CACHE_DIR / "stsb_dev.json", "r", encoding="utf-8") as f:
        dev = json.load(f)
    with open(STSB_TRAIN_PAIRS, "r", encoding="utf-8") as f:
        trainp = json.load(f)
    gold = np.array([d["label"] for d in dev])

    cfg = T.cfg
    tokenizer, encoder, _, _, _, _ = T.build_models(cfg)
    encoder.eval()
    enc = T.encode_sentences_factory(encoder, tokenizer, cfg)
    print("Encoding ...")
    E1 = enc([d["s1"] for d in dev]); E2 = enc([d["s2"] for d in dev])
    all_train_sents = sorted({d["s1"] for d in trainp} | {d["s2"] for d in trainp})
    Z_train = enc(all_train_sents)
    D = enc([docs[i] for i in doc_ids])
    Q = enc([queries[q] for q in qrels])
    del encoder
    torch.cuda.empty_cache()

    lines = []
    # fit scifact-corpus -> eval STS-B
    mu, ev, U = eig_stats(D)
    zoo = transform_zoo(mu, ev, U)
    for name in ZOO_KEEP:
        f = zoo[name]
        m = eval_stsb_from_embeddings(f(E1), f(E2), gold)
        lines.append(f"stsb<-scifact\t{name}\t{m['recall_at_1']:.4f}\t{m['pearson']:.4f}")
        print(f"[stsb <- scifact-stats /{name:15s}] R@1={m['recall_at_1']:.4f}  pearson={m['pearson']:.4f}")

    # fit stsb-train -> eval SciFact
    mu2, ev2, U2 = eig_stats(Z_train)
    zoo2 = transform_zoo(mu2, ev2, U2)
    for name in ZOO_KEEP:
        f = zoo2[name]
        nd = eval_embeddings(f(D), f(Q), qrels, doc_ids, f"scifact <- stsb-stats /{name}")
        lines.append(f"scifact<-stsb\t{name}\t{nd:.4f}\t-")

    # head subspace overlap stsb vs scifact
    print("\n--- frac variansi stsb-train di top-k PC scifact vs sendiri ---")
    Zc = Z_train.float() - Z_train.float().mean(0, keepdim=True)
    tot = Zc.pow(2).sum()
    for k in [1, 4, 16, 64]:
        fx = float((Zc @ U[:, :k]).pow(2).sum() / tot)
        fo = float((Zc @ U2[:, :k]).pow(2).sum() / tot)
        print(f"k={k}\tscifactPC={fx:.4f}\townPC={fo:.4f}\tratio={fx/max(fo,1e-9):.3f}")
        lines.append(f"overlap\tk={k}\t{fx:.4f}\t{fo:.4f}")

    with open("spectral_crossdomain.tsv", "w", encoding="utf-8") as f:
        f.write("direction\ttransform\tmetric1\tmetric2\n")
        f.write("\n".join(lines) + "\n")
    print("\nWrote spectral_crossdomain.tsv. In-domain ref: stsb whiten 0.8182; scifact softwhiten-0.75 0.3408.")


if __name__ == "__main__":
    main()
