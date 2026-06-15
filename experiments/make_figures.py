"""
make_figures.py — generate the two figures for paper/draft-retrievability.md.

Figure 1 (anatomy + reallocation): per-direction hard-negative margin, pair
reliability rho, and between-cluster ratio across the spectrum, for a *sick*
MLM encoder (bert-base-uncased, mean-pooled) vs a *healthy* contrastive encoder
(all-MiniLM-L6-v2) — both computed in each model's own in-domain STS-B-train PCA
basis via the identical instruments used in spectral_margin.py / spectral_surgery.py.
Plus the cumulative variance fraction (head dominance: BERT ~45% in top-16, MiniLM ~29%).

Figure 2 (task-dependence): ABTT-k sweep — R@1 on STS-B paraphrase retrieval
(removing the head HELPS) vs nDCG@10 on BEIR SciFact corpus retrieval (removing
the head HURTS; partial flattening softwhiten-0.75 is best). Numbers read from
the committed TSVs (spectral_surgery.tsv, spectral_scifact.tsv).

Output: paper/fig1_anatomy.pdf + .png, paper/fig2_taskdep.pdf + .png
Run: uv run python make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import prepare
import train as T
from spectral_surgery import (STSB_TRAIN_PAIRS, _cache_stsb_train_pairs, eig_stats,
                              rho_spectrum)
from spectral_margin import hard_negative_margin_spectrum, cluster_between_ratio

PAPER = Path(__file__).resolve().parent.parent / "paper"
DEVICE = "cuda"


def model_spectrum(model_name, dev, trainp, gold):
    """Return dict with per-direction margin, rho, between, and cumulative var frac."""
    cfg = T.cfg
    cfg.base_model = model_name
    tokenizer, encoder, _, _, _, _ = T.build_models(cfg)
    encoder.eval()
    enc = T.encode_sentences_factory(encoder, tokenizer, cfg)
    short = model_name.split("/")[-1]
    print(f"[{short}] encoding ...")
    E1 = enc([d["s1"] for d in dev]); E2 = enc([d["s2"] for d in dev])
    tr_pos = [d for d in trainp if d["label"] >= 4]
    P1 = enc([d["s1"] for d in tr_pos]); P2 = enc([d["s2"] for d in tr_pos])
    all_train_sents = sorted({d["s1"] for d in trainp} | {d["s2"] for d in trainp})
    Z_train = enc(all_train_sents)
    del encoder
    torch.cuda.empty_cache()

    mu, evals, U = eig_stats(Z_train)
    rho = rho_spectrum(mu, evals, U, P1, P2)
    sig, hng = hard_negative_margin_spectrum(mu, U, evals, E1, E2, gold)
    ratio, _ = cluster_between_ratio(mu, U, torch.cat([E1, E2], dim=0), k=8)
    margin = (sig - hng).cpu().numpy()
    cumvar = torch.cumsum(evals, 0).cpu().numpy() / float(evals.sum())
    return {
        "short": short,
        "margin": margin,
        "rho": rho.cpu().numpy(),
        "between": ratio.cpu().numpy(),
        "cumvar": cumvar,
        "D": evals.shape[0],
    }


def read_tsv(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        rows.append(line.split("\t"))
    return rows


def figure1(bert, mini):
    XMAX = 128
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    x_b = np.arange(bert["D"]); x_m = np.arange(mini["D"])

    ax = axes[0]
    ax.axhline(0, color="0.6", lw=0.8, ls="--")
    ax.plot(x_b[:XMAX], bert["margin"][:XMAX], label=f"BERT (MLM)", color="C3", lw=1.6)
    ax.plot(x_m[:XMAX], mini["margin"][:XMAX], label="MiniLM (contrastive)", color="C0", lw=1.6)
    ax.set_title("(a) hard-negative margin")
    ax.set_xlabel("PC index (in-domain)"); ax.set_ylabel("signal − hardneg  (/var)")
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    ax.plot(x_b[:XMAX], bert["rho"][:XMAX], color="C3", lw=1.4)
    ax.plot(x_m[:XMAX], mini["rho"][:XMAX], color="C0", lw=1.4)
    ax.set_title("(b) pair reliability ρ")
    ax.set_xlabel("PC index"); ax.set_ylabel("ρ (gold-pair)")
    ax.set_ylim(0, 1.0)

    ax = axes[2]
    ax.plot(x_b[:XMAX], bert["between"][:XMAX], color="C3", lw=1.4)
    ax.plot(x_m[:XMAX], mini["between"][:XMAX], color="C0", lw=1.4)
    ax.set_title("(c) between-cluster ratio")
    ax.set_xlabel("PC index"); ax.set_ylabel("between-cluster var ratio")
    ax.set_ylim(0, 1.0)

    ax = axes[3]
    ax.plot(np.arange(1, bert["D"] + 1)[:XMAX], bert["cumvar"][:XMAX], color="C3", lw=1.6)
    ax.plot(np.arange(1, mini["D"] + 1)[:XMAX], mini["cumvar"][:XMAX], color="C0", lw=1.6)
    ax.axvline(16, color="0.6", lw=0.8, ls=":")
    b16 = bert["cumvar"][15]; m16 = mini["cumvar"][15]
    ax.annotate(f"BERT {b16:.0%}", (16, b16), fontsize=8, color="C3", xytext=(20, b16 - 0.08))
    ax.annotate(f"MiniLM {m16:.0%}", (16, m16), fontsize=8, color="C0", xytext=(20, m16 + 0.03))
    ax.set_title("(d) cumulative variance")
    ax.set_xlabel("top-k PCs"); ax.set_ylabel("fraction of total variance")
    ax.set_ylim(0, 1.0)

    fig.suptitle("Figure 1: dominant directions are reliable but anti-discriminative in MLM (red); "
                 "contrastive training deweights them without removing the cluster signal (blue)",
                 fontsize=9.5, y=1.02)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(PAPER / f"fig1_anatomy.{ext}", bbox_inches="tight", dpi=150)
    print(f"[fig1] BERT top-16 var {b16:.3f}  margin PC0 {bert['margin'][0]:+.3f} | "
          f"MiniLM top-16 var {m16:.3f}  margin PC0 {mini['margin'][0]:+.3f}")


def figure2():
    # STS-B R@1 vs ABTT-k (base/stsb-train) from spectral_surgery.tsv
    surg = read_tsv("spectral_surgery.tsv")
    stsb = {}
    for r in surg:
        if r[0] == "base/stsb-train":
            stsb[r[1]] = float(r[3])   # recall_at_1
    # SciFact nDCG@10 vs ABTT-k (scifact-corpus stats) from spectral_scifact.tsv
    sci_rows = read_tsv("spectral_scifact.tsv")
    sci = {}
    for r in sci_rows:
        if len(r) == 3 and (r[1] == "scifact-corpus" or r[0] == "identity"):
            sci[r[0]] = float(r[2])

    ks = [1, 2, 4, 8, 16, 32, 64]
    stsb_abtt = [stsb["identity"]] + [stsb[f"abtt-{k}"] for k in ks]
    sci_abtt = [sci["identity"]] + [sci[f"abtt-{k}"] for k in ks]
    xs = [0] + ks

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))

    ax = axes[0]
    ax.plot(xs, stsb_abtt, "o-", color="C0", label="ABTT-k")
    ax.axhline(stsb["whiten"], color="C2", ls="--", lw=1.2, label=f"full whiten {stsb['whiten']:.3f}")
    ax.axhline(stsb["softwhiten-0.75"], color="C1", ls=":", lw=1.2,
               label=f"softwhiten-0.75 {stsb['softwhiten-0.75']:.3f}")
    ax.set_xscale("symlog")
    ax.set_title("(a) STS-B paraphrase retrieval\n(remove head → HELPS)")
    ax.set_xlabel("k = # head PCs removed (ABTT)"); ax.set_ylabel("R@1")
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    ax.plot(xs, sci_abtt, "o-", color="C3", label="ABTT-k")
    ax.axhline(sci["whiten"], color="C2", ls="--", lw=1.2, label=f"full whiten {sci['whiten']:.3f}")
    ax.axhline(sci["softwhiten-0.75"], color="C1", ls=":", lw=1.2,
               label=f"softwhiten-0.75 {sci['softwhiten-0.75']:.3f}")
    ax.set_xscale("symlog")
    ax.set_title("(b) BEIR SciFact corpus retrieval\n(remove head → HURTS; flatten instead)")
    ax.set_xlabel("k = # head PCs removed (ABTT)"); ax.set_ylabel("nDCG@10")
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("Figure 2: the optimal head treatment is task-dependent", fontsize=10, y=1.02)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(PAPER / f"fig2_taskdep.{ext}", bbox_inches="tight", dpi=150)
    print(f"[fig2] STS-B abtt-16 {stsb['abtt-16']:.3f} vs whiten {stsb['whiten']:.3f} | "
          f"SciFact abtt-8 {sci['abtt-8']:.3f} (hurts) softwhiten-0.75 {sci['softwhiten-0.75']:.3f} (best)")


def main():
    _cache_stsb_train_pairs()
    with open(prepare.CACHE_DIR / "stsb_dev.json", "r", encoding="utf-8") as f:
        dev = json.load(f)
    with open(STSB_TRAIN_PAIRS, "r", encoding="utf-8") as f:
        trainp = json.load(f)
    gold = np.array([d["label"] for d in dev])

    bert = model_spectrum("bert-base-uncased", dev, trainp, gold)
    mini = model_spectrum("sentence-transformers/all-MiniLM-L6-v2", dev, trainp, gold)
    figure1(bert, mini)
    figure2()
    print("\nWrote fig1_anatomy + fig2_taskdep (pdf+png) to", PAPER)


if __name__ == "__main__":
    main()
