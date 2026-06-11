"""
spectral_reallocator.py — uji kausal open question #12: berapa porsi gap
BERT->MiniLM yang bisa ditutup PETA LINEAR di atas BERT BEKU dengan sinyal
contrastive generik?

Tangga dekomposisi (SciFact nDCG@10 / STS-B R@1):
  identity 0.165/0.716 < post-hoc transfer < [W-linear learned: INI YANG DIUKUR]
  < post-hoc in-domain 0.341/0.818 < MiniLM full-finetune 0.647/0.871

Desain:
  - W = I + dW (768x768), dilatih InfoNCE simetris in-batch (tau=0.05) pada
    embedding BEKU (encoder tidak disentuh -> forgetting mustahil by construction;
    kontras dengan v4 yang lossy).
  - Pasangan train: (a) wikitext adjacent 32-token spans (generik/topikal,
    unsupervised, di luar kedua domain eval); (b) STS-B train gold pairs
    (parafrase-grade, supervised) -> desain 2x2 kualitas-pasangan x task.
  - Kontrol: shuffled-pairs (positif acak, harus gagal); 3 seed varian utama;
    ablasi diagonal-di-basis-PCA-wikitext vs W penuh (rotasi penting atau cukup
    rescaling?).
  - Uji mekanisme: margin head + dominasi top-16 pada embedding ter-transform —
    apakah W learned mereproduksi tanda tangan spektral model contrastive?

Output: stdout + spectral_reallocator.tsv. Cache embedding pasangan di
~/.cache/sigreg-post/realloc_pairs.pt agar rerun murah.
"""
import json

import numpy as np
import torch
import torch.nn.functional as F

import prepare
import train as T
from beir_eval import CORPUS_CACHE, QUERY_CACHE, _cache_scifact, eval_embeddings
from spectral_surgery import (STSB_TRAIN_PAIRS, _cache_stsb_train_pairs, eig_stats,
                              eval_stsb_from_embeddings)
from spectral_margin import hard_negative_margin_spectrum

DEVICE = "cuda"
SPAN_LEN = 32
N_PAIRS = 32000
N_VAL_PAIRS = 2000
TAU = 0.05
PAIR_CACHE = prepare.CACHE_DIR / "realloc_pairs.pt"


def make_span_pairs(arr, tokenizer, n_pairs, seed):
    """Pasangan teks: dua window 32-token bersebelahan, decode ke string."""
    rng = np.random.RandomState(seed)
    a_texts, b_texts = [], []
    n = len(arr)
    while len(a_texts) < n_pairs:
        i = rng.randint(0, n - 2 * SPAN_LEN - 1)
        t1 = tokenizer.decode(arr[i:i + SPAN_LEN].astype(np.int64), skip_special_tokens=True).strip()
        t2 = tokenizer.decode(arr[i + SPAN_LEN:i + 2 * SPAN_LEN].astype(np.int64), skip_special_tokens=True).strip()
        if len(t1) > 20 and len(t2) > 20:
            a_texts.append(t1); b_texts.append(t2)
    return a_texts, b_texts


def info_nce(za, zb, tau=TAU):
    za = F.normalize(za, dim=-1); zb = F.normalize(zb, dim=-1)
    logits = za @ zb.t() / tau
    labels = torch.arange(za.shape[0], device=za.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def train_linear(A_tr, B_tr, A_va, B_va, seed, mode="full", basis=None,
                 steps=3000, bs=512, lr=3e-4, wd=1e-4, patience=6):
    """Latih W=I+dW (mode full) atau diag d di basis PCA (mode diag). Early stop val."""
    torch.manual_seed(seed)
    D = A_tr.shape[1]
    A_tr, B_tr = A_tr.to(DEVICE), B_tr.to(DEVICE)
    A_va, B_va = A_va.to(DEVICE), B_va.to(DEVICE)
    if mode == "full":
        dW = torch.zeros(D, D, device=DEVICE, requires_grad=True)
        mu = torch.zeros(1, D, device=DEVICE)
        f = lambda X: (X - mu) @ (torch.eye(D, device=DEVICE) + dW)
        params = [dW]
    else:  # diag di basis PCA (mu, U dari `basis`)
        mu, _, U = basis
        mu, U = mu.to(DEVICE), U.to(DEVICE)
        logd = torch.zeros(D, device=DEVICE, requires_grad=True)
        f = lambda X: (X - mu) @ U * logd.exp()
        params = [logd]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    rng = np.random.RandomState(seed)
    best_val, best_state, bad = float("inf"), [p.detach().clone() for p in params], 0
    for step in range(steps):
        idx = torch.from_numpy(rng.randint(0, A_tr.shape[0], bs)).to(DEVICE)
        loss = info_nce(f(A_tr[idx]), f(B_tr[idx]))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 99:
            with torch.no_grad():
                vl = float(info_nce(f(A_va), f(B_va)))
            if vl < best_val - 1e-4:
                best_val, bad = vl, 0
                best_state = [p.detach().clone() for p in params]
            else:
                bad += 1
            if bad >= patience:
                break
    with torch.no_grad():
        for p, b in zip(params, best_state):
            p.copy_(b)
    def final(X):
        with torch.no_grad():
            return f(X.to(DEVICE)).detach().cpu()
    cond = None
    if mode == "full":
        W = torch.eye(D, device=DEVICE) + params[0].detach()
        s = torch.linalg.svdvals(W)
        cond = float(s[0] / s[-1])
    return (lambda X: final(X.float())), best_val, step + 1, cond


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

    cfg = T.cfg
    tokenizer, encoder, _, _, _, _ = T.build_models(cfg)
    encoder.eval()
    enc = T.encode_sentences_factory(encoder, tokenizer, cfg)

    if PAIR_CACHE.exists():
        print("Loading cached pair embeddings ...")
        blob = torch.load(PAIR_CACHE)
    else:
        print(f"Building {N_PAIRS} wikitext span pairs + encoding (BERT frozen) ...")
        arr_tr = prepare._load_split("train")
        arr_va = prepare._load_split("val")
        a_tr, b_tr = make_span_pairs(arr_tr, tokenizer, N_PAIRS, seed=42)
        a_va, b_va = make_span_pairs(arr_va, tokenizer, N_VAL_PAIRS, seed=43)
        blob = {
            "A_tr": enc(a_tr), "B_tr": enc(b_tr),
            "A_va": enc(a_va), "B_va": enc(b_va),
        }
        torch.save(blob, PAIR_CACHE)
    A_tr, B_tr, A_va, B_va = blob["A_tr"], blob["B_tr"], blob["A_va"], blob["B_va"]

    print("Encoding eval sets + stats ...")
    E1 = enc([d["s1"] for d in dev]); E2 = enc([d["s2"] for d in dev])
    Dd = enc([docs[i] for i in doc_ids])
    Q = enc([queries[q] for q in qrels])
    tr_pos = [d for d in trainp if d["label"] >= 4]
    SP1 = enc([d["s1"] for d in tr_pos]); SP2 = enc([d["s2"] for d in tr_pos])
    all_train_sents = sorted({d["s1"] for d in trainp} | {d["s2"] for d in trainp})
    Z_train = enc(all_train_sents)
    del encoder
    torch.cuda.empty_cache()
    basis_wiki = eig_stats(torch.cat([A_tr, B_tr], dim=0))

    rows = []

    def evaluate(label, f):
        m = eval_stsb_from_embeddings(f(E1), f(E2), gold)
        nd = eval_embeddings(f(Dd), f(Q), qrels, doc_ids, f"{label}/scifact")
        rows.append((label, m["recall_at_1"], m["pearson"], nd))
        print(f"[{label:28s}] STS-B R@1={m['recall_at_1']:.4f} pearson={m['pearson']:.4f}  "
              f"SciFact nDCG@10={nd:.4f}")
        return f

    evaluate("identity", lambda X: X.float())

    # --- W penuh, wikitext pairs, 3 seed ---
    f_main = None
    for seed in [0, 1, 2]:
        f, vl, nstep, cond = train_linear(A_tr, B_tr, A_va, B_va, seed, mode="full")
        print(f"  (seed {seed}: val {vl:.4f} @ {nstep} steps, cond(W)={cond:.1f})")
        f = evaluate(f"W-full/wiki-pairs/seed{seed}", f)
        if seed == 0:
            f_main = f

    # --- ablasi diagonal di basis PCA wikitext ---
    f, vl, nstep, _ = train_linear(A_tr, B_tr, A_va, B_va, 0, mode="diag", basis=basis_wiki)
    evaluate("W-diagPCA/wiki-pairs/seed0", f)

    # --- kontrol shuffled positives ---
    perm = torch.randperm(B_tr.shape[0])
    f, vl, nstep, _ = train_linear(A_tr, B_tr[perm], A_va, B_va, 0, mode="full")
    evaluate("W-full/SHUFFLED/seed0", f)

    # --- W penuh, STS-B train gold pairs (parafrase-grade, kecil) ---
    n = SP1.shape[0]; n_va = max(n // 5, 50)
    f, vl, nstep, cond = train_linear(SP1[:-n_va], SP2[:-n_va], SP1[-n_va:], SP2[-n_va:],
                                      0, mode="full", lr=1e-4, wd=1e-3)
    print(f"  (stsb-pairs: val {vl:.4f} @ {nstep} steps, cond(W)={cond:.1f})")
    evaluate("W-full/stsb-gold-pairs/seed0", f)

    # --- uji mekanisme pada W utama (wiki, seed 0) ---
    print("\n--- mekanisme: tanda tangan spektral W-full/wiki-pairs/seed0 ---")
    for label, f in [("identity", lambda X: X.float()), ("W-full-wiki", f_main)]:
        Zt = f(Z_train)
        mu, evals, U = eig_stats(Zt)
        sig, hng = hard_negative_margin_spectrum(mu, U, evals, f(E1), f(E2), gold)
        frac16 = float(evals[:16].sum() / evals.sum())
        print(f"[{label:12s}] frac_var top-16={frac16:.3f}  margin PC0={float(sig[0]-hng[0]):+.3f}  "
              f"head(0:4)={float((sig[:4]-hng[:4]).mean()):+.3f}  "
              f"mid(16:256)={float((sig[16:256]-hng[16:256]).mean()):+.3f}")

    with open("spectral_reallocator.tsv", "w", encoding="utf-8") as f:
        f.write("variant\tstsb_r1\tstsb_pearson\tscifact_ndcg10\n")
        for r in rows:
            f.write(f"{r[0]}\t{r[1]:.4f}\t{r[2]:.4f}\t{r[3]:.4f}\n")
    print("\nWrote spectral_reallocator.tsv")
    print("Tangga referensi: post-hoc transfer terbaik scifact 0.2185 (abtt-64-wiki) / "
          "stsb 0.7311; in-domain 0.3408/0.8182; MiniLM 0.6469/0.8712.")


if __name__ == "__main__":
    main()
