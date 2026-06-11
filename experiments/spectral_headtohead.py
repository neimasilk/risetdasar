"""
spectral_headtohead.py — uji penentu: prediktor margin M vs metrik isotropi,
lintas DUA keluarga basis (stsb-train DAN wikitext) sekaligus.

Klaim yang diuji: metrik isotropi (cos_random, eff_rank) berkorelasi dengan
retrieval HANYA di dalam keluarga transform yang basisnya benar (in-domain);
mereka gagal lintas keluarga. Prediktor margin M — yang tahu DI ARAH MANA
reweighting terjadi — memprediksi keduanya, termasuk memprediksi bahwa
transform basis-wikitext tidak menolong.

M(w) = sum_i w_i^2 sigma_i^2 (s_i - h_i) / sum_i w_i^2 sigma_i^2,
dengan s_i, h_i = signal & hardneg per arah (dihitung di basis masing-masing,
hard negatives TETAP dari identity-cosine — first-order).

Output: stdout + spectral_headtohead.tsv.
"""
import json

import numpy as np
import torch

import prepare
import train as T
from posthoc_baseline import pooled_wikitext_embeddings
from spectral_surgery import (STSB_TRAIN_PAIRS, _cache_stsb_train_pairs, eig_stats,
                              transform_zoo, eval_stsb_from_embeddings,
                              aniso_from_embeddings)
from spectral_margin import hard_negative_margin_spectrum
from spectral_predictor import spearman, weights_for

DEVICE = "cuda"


def main():
    _cache_stsb_train_pairs()
    with open(prepare.CACHE_DIR / "stsb_dev.json", "r", encoding="utf-8") as f:
        dev = json.load(f)
    with open(STSB_TRAIN_PAIRS, "r", encoding="utf-8") as f:
        trainp = json.load(f)
    gold = np.array([d["label"] for d in dev])

    cfg = T.cfg
    tokenizer, encoder, _, _, _, _ = T.build_models(cfg)
    encoder.eval()
    enc = T.encode_sentences_factory(encoder, tokenizer, cfg)
    E1 = enc([d["s1"] for d in dev]); E2 = enc([d["s2"] for d in dev])
    all_train_sents = sorted({d["s1"] for d in trainp} | {d["s2"] for d in trainp})
    Z_train = enc(all_train_sents)
    Z_wiki = pooled_wikitext_embeddings(encoder, tokenizer, cfg, 4096)
    del encoder
    torch.cuda.empty_cache()

    recs = []
    for stats_name, Z_stats in [("stsb-train", Z_train), ("wikitext", Z_wiki)]:
        mu, evals, U = eig_stats(Z_stats)
        sig, hng = hard_negative_margin_spectrum(mu, U, evals, E1, E2, gold)
        s = sig.numpy(); h = hng.numpy()
        var = evals.numpy(); sigma = np.sqrt(var)
        zoo = transform_zoo(mu, evals, U)
        for name, f in zoo.items():
            w = weights_for(name, sigma, None)
            if w is None:
                continue
            ww = w ** 2 * var
            M = float((ww * (s - h)).sum() / ww.sum())
            m = eval_stsb_from_embeddings(f(E1), f(E2), gold)
            a = aniso_from_embeddings(f(torch.cat([E1, E2], dim=0)))
            recs.append(dict(stats=stats_name, name=name, M=M, r1=m["recall_at_1"],
                             mrr=m["mrr"], cos=a["avg_cosine_random"], eff=a["eff_rank_ratio"]))
            print(f"[{stats_name:10s}/{name:16s}] M={M:+.4f}  R@1={m['recall_at_1']:.4f}  "
                  f"cos={a['avg_cosine_random']:.4f}  eff={a['eff_rank_ratio']:.4f}")
        print(f"  ({stats_name}) margin head: s-h[0]={s[0]-h[0]:+.3f} s-h[1]={s[1]-h[1]:+.3f} "
              f"| mid mean(16:256)={np.mean(s[16:256]-h[16:256]):+.3f}")

    M = np.array([r["M"] for r in recs]); r1 = np.array([r["r1"] for r in recs])
    mrr = np.array([r["mrr"] for r in recs])
    cos = np.array([r["cos"] for r in recs]); eff = np.array([r["eff"] for r in recs])
    print(f"\n--- head-to-head lintas keluarga (n={len(recs)}) ---")
    print(f"{'metric':16s}  spearman_R@1  pearson_R@1  spearman_MRR")
    for label, x in [("margin-pred M", M), ("-cos_random", -cos), ("eff_rank", eff)]:
        sp = spearman(x, r1); pe = float(np.corrcoef(x, r1)[0, 1]); sm = spearman(x, mrr)
        print(f"{label:16s}  {sp:+.3f}        {pe:+.3f}       {sm:+.3f}")

    with open("spectral_headtohead.tsv", "w", encoding="utf-8") as f:
        f.write("stats\ttransform\tM\tr1\tmrr\tcos_rand\teff_rank\n")
        for r in recs:
            f.write(f"{r['stats']}\t{r['name']}\t{r['M']:.4f}\t{r['r1']:.4f}\t"
                    f"{r['mrr']:.4f}\t{r['cos']:.4f}\t{r['eff']:.4f}\n")
    print("Wrote spectral_headtohead.tsv")


if __name__ == "__main__":
    main()
