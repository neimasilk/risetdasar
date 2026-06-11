"""
spectral_contrastive.py — open question #9: apakah contrastive fine-tuning
(sentence-transformers) bekerja KARENA melakukan realokasi spektral yang sama
dengan yang kami temukan (deweighting sumbu dominan anti-diskriminatif)?

Prediksi kalau ya, pada model contrastive (vs BERT mean-pool):
  P1. Margin hard-negative arah head >= 0 (tidak ada lagi sumbu dominan beracun).
  P2. Dominasi head jauh lebih kecil (frac variansi top-16 << 45% milik BERT).
  P3. Post-hoc transform (abtt/whitening) memberi gain ~nol — realokasi sudah
      dilakukan training.
  P4. rho head tetap tinggi (informasi cluster tidak dibuang, hanya di-deweight)
      — membedakan "reallocation" dari "removal".

Model: all-MiniLM-L6-v2 (384d) + all-mpnet-base-v2 (768d), mean pooling
(pooling native keduanya). Eval: STS-B (protokol identik run 1-10) + SciFact.
Output: stdout + spectral_contrastive.tsv.
"""
import json

import numpy as np
import torch

import prepare
import train as T
from beir_eval import CORPUS_CACHE, QUERY_CACHE, _cache_scifact, eval_embeddings
from spectral_surgery import (STSB_TRAIN_PAIRS, _cache_stsb_train_pairs, eig_stats,
                              transform_zoo, eval_stsb_from_embeddings, rho_spectrum)
from spectral_margin import hard_negative_margin_spectrum, cluster_between_ratio

DEVICE = "cuda"
MODELS = ["sentence-transformers/all-MiniLM-L6-v2",
          "sentence-transformers/all-mpnet-base-v2"]
ZOO_KEEP = ["center", "abtt-4", "abtt-16", "abtt-64", "softwhiten-0.75", "whiten"]


def analyze(model_name, dev, trainp, gold, docs, doc_ids, queries, qrels, out):
    cfg = T.cfg
    cfg.base_model = model_name
    tokenizer, encoder, _, _, _, _ = T.build_models(cfg)
    encoder.eval()
    enc = T.encode_sentences_factory(encoder, tokenizer, cfg)
    short = model_name.split("/")[-1]
    print(f"\n===== {short} =====")
    E1 = enc([d["s1"] for d in dev]); E2 = enc([d["s2"] for d in dev])
    tr_pos = [d for d in trainp if d["label"] >= 4]
    P1 = enc([d["s1"] for d in tr_pos]); P2 = enc([d["s2"] for d in tr_pos])
    all_train_sents = sorted({d["s1"] for d in trainp} | {d["s2"] for d in trainp})
    Z_train = enc(all_train_sents)
    D = enc([docs[i] for i in doc_ids])
    Q = enc([queries[q] for q in qrels])
    del encoder
    torch.cuda.empty_cache()

    # P3: STS-B zoo
    mu, evals, U = eig_stats(Z_train)
    zoo = transform_zoo(mu, evals, U)
    zoo["identity"] = lambda X: X.float()
    for name in ["identity"] + ZOO_KEEP:
        f = zoo[name]
        m = eval_stsb_from_embeddings(f(E1), f(E2), gold)
        out.append(f"{short}\tstsb\t{name}\t{m['recall_at_1']:.4f}\t{m['pearson']:.4f}")
        print(f"[{short}/stsb/{name:15s}] R@1={m['recall_at_1']:.4f}  pearson={m['pearson']:.4f}  MRR={m['mrr']:.4f}")

    # P3: SciFact in-domain post-hoc
    mu_d, ev_d, U_d = eig_stats(D)
    zoo_d = transform_zoo(mu_d, ev_d, U_d)
    zoo_d["identity"] = lambda X: X.float()
    for name in ["identity", "abtt-16", "softwhiten-0.75", "whiten"]:
        f = zoo_d[name]
        nd = eval_embeddings(f(D), f(Q), qrels, doc_ids, f"{short}/scifact/{name}")
        out.append(f"{short}\tscifact\t{name}\t{nd:.4f}\t-")

    # P1/P2/P4: anatomi spektrum
    rho = rho_spectrum(mu, evals, U, P1, P2)
    sig, hng = hard_negative_margin_spectrum(mu, U, evals, E1, E2, gold)
    ratio, _ = cluster_between_ratio(mu, U, torch.cat([E1, E2], dim=0), k=8)
    Dtot = evals.sum()
    frac16 = float(evals[:16].sum() / Dtot); frac1 = float(evals[0] / Dtot)
    print(f"\n[{short}] anatomi: frac_var top-1={frac1:.3f} top-16={frac16:.3f} "
          f"(BERT: 0.134 / 0.451)")
    print("idx\trho\tmargin\tbetween_ratio")
    for i in list(range(8)) + [15, 31, 63]:
        print(f"{i}\t{rho[i]:.3f}\t{sig[i]-hng[i]:+.3f}\t{ratio[i]:.3f}")
    n = evals.shape[0]
    head_m = float((sig[:4] - hng[:4]).mean()); mid_m = float((sig[16:n//3] - hng[16:n//3]).mean())
    print(f"margin head(0:4)={head_m:+.3f}  mid(16:{n//3})={mid_m:+.3f}  "
          f"rho head(0:4)={float(rho[:4].mean()):.3f}  between head(0:16)={float(ratio[:16].mean()):.3f}")
    out.append(f"{short}\tanatomy\tfrac1={frac1:.4f};frac16={frac16:.4f};margin_head={head_m:+.4f};"
               f"margin_mid={mid_m:+.4f};rho_head={float(rho[:4].mean()):.4f};between_head={float(ratio[:16].mean()):.4f}\t-\t-")


def main():
    _cache_stsb_train_pairs(); _cache_scifact()
    with open(prepare.CACHE_DIR / "stsb_dev.json", "r", encoding="utf-8") as f:
        dev = json.load(f)
    with open(STSB_TRAIN_PAIRS, "r", encoding="utf-8") as f:
        trainp = json.load(f)
    gold = np.array([d["label"] for d in dev])
    with open(CORPUS_CACHE, "r", encoding="utf-8") as f:
        docs = json.load(f)
    with open(QUERY_CACHE, "r", encoding="utf-8") as f:
        qq = json.load(f)
    queries, qrels = qq["queries"], qq["qrels"]
    doc_ids = list(docs.keys())

    out = []
    for mname in MODELS:
        analyze(mname, dev, trainp, gold, docs, doc_ids, queries, qrels, out)

    with open("spectral_contrastive.tsv", "w", encoding="utf-8") as f:
        f.write("model\teval\ttransform\tmetric1\tmetric2\n")
        f.write("\n".join(out) + "\n")
    print("\nWrote spectral_contrastive.tsv")
    print("Referensi BERT: stsb identity 0.7159 / whiten 0.8182; scifact identity 0.1649 / "
          "softwhiten-0.75 0.3408; margin head PC0 -0.17; frac16 0.451.")


if __name__ == "__main__":
    main()
