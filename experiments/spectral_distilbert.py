"""
spectral_distilbert.py — uji generalisasi: apakah temuan spectral surgery
keanehan bert-base-uncased, atau properti umum encoder MLM?

Pada distilbert-base-uncased (frozen, mean-pooled), ulangi inti temuan STS-B:
  1. abtt-k kecil in-domain ~ full whitening (k berapa?)
  2. margin head NEGATIF + rho head TINGGI ("reliabel tapi anti-diskriminatif")
  3. cluster probe: head = sumbu between-cluster
Output: stdout + spectral_distilbert.tsv.
"""
import json

import numpy as np
import torch

import prepare
import train as T
from spectral_surgery import (STSB_TRAIN_PAIRS, _cache_stsb_train_pairs, eig_stats,
                              transform_zoo, eval_stsb_from_embeddings,
                              rho_spectrum)
from spectral_margin import hard_negative_margin_spectrum, cluster_between_ratio

DEVICE = "cuda"
ZOO_KEEP = ["center", "abtt-1", "abtt-2", "abtt-4", "abtt-8", "abtt-16", "abtt-32",
            "abtt-64", "softwhiten-0.5", "softwhiten-0.75", "whiten"]


def main():
    _cache_stsb_train_pairs()
    with open(prepare.CACHE_DIR / "stsb_dev.json", "r", encoding="utf-8") as f:
        dev = json.load(f)
    with open(STSB_TRAIN_PAIRS, "r", encoding="utf-8") as f:
        trainp = json.load(f)
    gold = np.array([d["label"] for d in dev])
    tr_pos = [d for d in trainp if d["label"] >= 4]

    cfg = T.cfg
    cfg.base_model = "distilbert-base-uncased"
    tokenizer, encoder, _, _, _, _ = T.build_models(cfg)
    encoder.eval()
    enc = T.encode_sentences_factory(encoder, tokenizer, cfg)
    print("Encoding (distilbert) ...")
    E1 = enc([d["s1"] for d in dev]); E2 = enc([d["s2"] for d in dev])
    P1 = enc([d["s1"] for d in tr_pos]); P2 = enc([d["s2"] for d in tr_pos])
    all_train_sents = sorted({d["s1"] for d in trainp} | {d["s2"] for d in trainp})
    Z_train = enc(all_train_sents)
    del encoder
    torch.cuda.empty_cache()

    mu, evals, U = eig_stats(Z_train)
    rho = rho_spectrum(mu, evals, U, P1, P2)
    zoo = transform_zoo(mu, evals, U)
    zoo["identity"] = lambda X: X.float()

    rows = []
    for name in ["identity"] + ZOO_KEEP:
        f = zoo[name]
        m = eval_stsb_from_embeddings(f(E1), f(E2), gold)
        rows.append((name, m))
        print(f"[distilbert/{name:16s}] pearson={m['pearson']:.4f}  R@1={m['recall_at_1']:.4f}  "
              f"R@5={m['recall_at_5']:.4f}  MRR={m['mrr']:.4f}")

    sig, hng = hard_negative_margin_spectrum(mu, U, evals, E1, E2, gold)
    ratio, assign = cluster_between_ratio(mu, U, torch.cat([E1, E2], dim=0), k=8)
    print("\nidx\trho\tsignal/var\thardneg/var\tmargin\tbetween_ratio")
    for i in list(range(8)) + [15, 31, 63, 127, 255]:
        print(f"{i}\t{rho[i]:.3f}\t{sig[i]:.3f}\t{hng[i]:.3f}\t{sig[i]-hng[i]:+.3f}\t{ratio[i]:.3f}")
    print(f"margin head mean(0:4)={float((sig[:4]-hng[:4]).mean()):+.3f}  "
          f"mid mean(16:256)={float((sig[16:256]-hng[16:256]).mean()):+.3f}")
    print(f"between-ratio head(0:16)={float(ratio[:16].mean()):.3f}  mid(16:256)={float(ratio[16:256].mean()):.3f}")
    print(f"rho head mean(0:4)={float(rho[:4].mean()):.3f}")

    with open("spectral_distilbert.tsv", "w", encoding="utf-8") as f:
        f.write("transform\tpearson\tr1\tr5\tmrr\n")
        for name, m in rows:
            f.write(f"{name}\t{m['pearson']:.4f}\t{m['recall_at_1']:.4f}\t"
                    f"{m['recall_at_5']:.4f}\t{m['mrr']:.4f}\n")
        f.write("# idx\trho\tsig\thng\tbetween_ratio\n")
        for i in range(evals.shape[0]):
            f.write(f"# {i}\t{rho[i]:.4f}\t{sig[i]:.4f}\t{hng[i]:.4f}\t{ratio[i]:.4f}\n")
    print("Wrote spectral_distilbert.tsv")


if __name__ == "__main__":
    main()
