"""
spectral_surgery.py — membedah open-question #7: apa yang membuat embedding retrievable?

Tiga fakta yang tidak konsisten dengan cerita "isotropi -> retrieval" (Gao 2019,
Ethayarajh 2019): (a) centering menurunkan cos_random ke 0.05 tapi R@1 -0.8pp;
(b) SIGReg menaikkan retrieval sambil MENURUNKAN eff_rank; (c) whitening in-domain
menaikkan retrieval besar. Hipotesis alternatif: yang penting bukan isotropi
melainkan menekan beberapa arah variansi-tinggi yang shared antar kalimat
(rogue dimensions, Timkey & van Schijndel 2021).

Instrumen:
  Part A — transform zoo (intervensi linear post-hoc pada BERT beku), semua
           dievaluasi protokol STS-B yang sama dengan run 1-10:
      identity / center / project-out-mean-direction
      abtt-k     : center + buang top-k PC (Mu & Viswanath 2018), sweep k
      softwhiten : center + skala PC_i dengan sigma_i^(-alpha), sweep alpha
      whiten-head-k : whiten hanya top-k PC, sisanya dibiarkan
      whiten-tail-k : top-k dibiarkan, sisanya di-whiten
      whiten     : full whitening (referensi)
    Stats source: stsb-train (inductive in-domain) dan wikitext (transfer).
  Part B — spektrum reliability per arah PC (instrumen baru):
      rho_i = cov_pasangan-gold(u_i, v_i) / var_i, fit di STS-B TRAIN pairs.
      Transform rho-weighted: w_i = sqrt(clip(rho_i,0)) / sigma_i  (diagonal-CCA).
      Prediksi: profil rho menjelaskan SEMUA hasil Part A; whitening hanya
      aproksimasi kasar dari reweighting menuju arah reliabel.
  Part C — bedah checkpoint SIGReg run9 (paradoks eff_rank):
      spektrum baseline vs SIGReg; fraksi variansi SIGReg di subspace rogue
      baseline; ABTT di atas SIGReg (kalau gain SIGReg = penekanan rogue dirs,
      ABTT tidak menambah apa-apa); rho-spectrum encoder SIGReg.

Frozen encoder; transform di CPU float32. Output: stdout + spectral_surgery.tsv
(zoo) + spectral_spectra.tsv (spektrum & rho per arah).
"""
import json

import numpy as np
import torch
import torch.nn.functional as F

import prepare
import train as T
from posthoc_baseline import pooled_wikitext_embeddings

DEVICE = "cuda"
SEED = 42
CKPT_RUN9 = "runs/run9_repro_seed42.pt"
STSB_TRAIN_PAIRS = prepare.CACHE_DIR / "stsb_train_pairs.json"
OUT_TSV = "spectral_surgery.tsv"
OUT_SPECTRA = "spectral_spectra.tsv"


def _cache_stsb_train_pairs():
    """Cache STS-B train PAIRS + label (untuk fit rho inductive) SEBELUM GPU."""
    if STSB_TRAIN_PAIRS.exists():
        return
    print("Caching STS-B train pairs ...")
    from datasets import load_dataset
    ds = load_dataset("glue", "stsb", split="train")
    data = [{"s1": ex["sentence1"], "s2": ex["sentence2"], "label": float(ex["label"])} for ex in ds]
    with open(STSB_TRAIN_PAIRS, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"Wrote {len(data)} STS-B train pairs to {STSB_TRAIN_PAIRS}")


# ---------- eval dari embedding ter-cache (mirror persis prepare.eval_sts_b) ----------

def eval_stsb_from_embeddings(E1, E2, gold):
    e1 = F.normalize(E1.float(), p=2, dim=-1).numpy()
    e2 = F.normalize(E2.float(), p=2, dim=-1).numpy()
    sim_pair = (e1 * e2).sum(axis=-1)
    sim_c = sim_pair - sim_pair.mean()
    gold_c = gold - gold.mean()
    r = (sim_c * gold_c).sum() / (np.sqrt((sim_c ** 2).sum() * (gold_c ** 2).sum()) + 1e-8)
    pos_idx = np.where(gold >= 4)[0]
    sim_mat = e1[pos_idx] @ e2.T
    ranks = []
    for i, q_idx in enumerate(pos_idx):
        sorted_idx = np.argsort(-sim_mat[i])
        ranks.append(np.where(sorted_idx == q_idx)[0][0])
    ranks = np.array(ranks)
    return {
        "pearson": float(r),
        "recall_at_1": float((ranks == 0).mean()),
        "recall_at_5": float((ranks < 5).mean()),
        "mrr": float((1.0 / (ranks + 1)).mean()),
    }


def aniso_from_embeddings(Z):
    torch.manual_seed(SEED)  # pasangan random deterministik
    return prepare.compute_anisotropy(Z)


# ---------- transform zoo (eigenbasis dari covariance stats) ----------

def eig_stats(Z_stats):
    Z = Z_stats.float()
    mu = Z.mean(dim=0, keepdim=True)
    Zc = Z - mu
    cov = Zc.t() @ Zc / max(Z.shape[0] - 1, 1)
    evals, U = torch.linalg.eigh(cov)          # ascending
    idx = torch.argsort(evals, descending=True)
    evals = evals[idx].clamp_min(1e-8)
    U = U[:, idx]                              # kolom = PC, descending variance
    return mu, evals, U


def make_diag_transform(mu, U, w):
    """X -> (X - mu) @ U @ diag(w) @ U^T  (reweighting di PC basis, balik ke basis asli)."""
    W = U @ torch.diag(w) @ U.t()
    return lambda X: (X.float() - mu) @ W


def transform_zoo(mu, evals, U, rho=None):
    D = evals.shape[0]
    sigma = evals.sqrt()
    zoo = {}
    zoo["center"] = make_diag_transform(mu, U, torch.ones(D))
    for k in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
        w = torch.ones(D); w[:k] = 0.0
        zoo[f"abtt-{k}"] = make_diag_transform(mu, U, w)
    for alpha in [0.25, 0.5, 0.75, 1.0]:
        w = sigma.pow(-alpha)
        name = "whiten" if alpha == 1.0 else f"softwhiten-{alpha}"
        zoo[name] = make_diag_transform(mu, U, w)
    for k in [2, 8, 32, 128]:
        w = torch.ones(D); w[:k] = 1.0 / sigma[:k]
        zoo[f"whiten-head-{k}"] = make_diag_transform(mu, U, w)
        w2 = (1.0 / sigma).clone(); w2[:k] = 1.0
        zoo[f"whiten-tail-{k}"] = make_diag_transform(mu, U, w2)
    if rho is not None:
        w = rho.clamp_min(0.0).sqrt() / sigma
        zoo["rho-cca"] = make_diag_transform(mu, U, w)
        w2 = rho.clamp_min(0.0).sqrt()             # rho-weight TANPA whitening
        zoo["rho-raw"] = make_diag_transform(mu, U, w2)
        w3 = (rho.clamp_min(0.0) > 0.05).float() / sigma   # hard-select arah reliabel
        zoo["rho-select-whiten"] = make_diag_transform(mu, U, w3)
    return zoo


def project_out_mean_direction(mu):
    """Buang span(mu) TANPA translasi — membedakan translasi vs proyeksi."""
    u = F.normalize(mu.float(), p=2, dim=-1)
    return lambda X: X.float() - (X.float() @ u.t()) * u


def rho_spectrum(mu, evals, U, P1, P2):
    """rho_i = E_pairs[u_i v_i] / var_i di PC basis; P1,P2 = embedding pasangan gold."""
    A = (P1.float() - mu) @ U
    B = (P2.float() - mu) @ U
    pair_cov = (A * B).mean(dim=0)
    return pair_cov / evals


def run_zoo(label, zoo, E1, E2, gold, rows, extra_first=None):
    order = (extra_first or []) + list(zoo.keys())
    seen = set()
    for name in order:
        if name in seen:
            continue
        seen.add(name)
        f = zoo[name]
        m = eval_stsb_from_embeddings(f(E1), f(E2), gold)
        a = aniso_from_embeddings(f(torch.cat([E1, E2], dim=0)))
        row = dict(part=label, transform=name, **m,
                   cos_rand=a["avg_cosine_random"], eff_rank=a["eff_rank_ratio"])
        rows.append(row)
        print(f"[{label:18s}/{name:18s}] pearson={m['pearson']:.4f}  R@1={m['recall_at_1']:.4f}  "
              f"R@5={m['recall_at_5']:.4f}  MRR={m['mrr']:.4f}  cos_rand={a['avg_cosine_random']:.4f}  "
              f"eff_rank={a['eff_rank_ratio']:.4f}")


def main():
    _cache_stsb_train_pairs()  # SEBELUM model ke GPU

    with open(prepare.CACHE_DIR / "stsb_dev.json", "r", encoding="utf-8") as f:
        dev = json.load(f)
    with open(STSB_TRAIN_PAIRS, "r", encoding="utf-8") as f:
        trainp = json.load(f)
    dev_s1 = [d["s1"] for d in dev]; dev_s2 = [d["s2"] for d in dev]
    gold = np.array([d["label"] for d in dev])
    tr_pos = [d for d in trainp if d["label"] >= 4]
    print(f"dev pairs: {len(dev)} (gold>=4: {(gold>=4).sum()})  |  train gold>=4 pairs: {len(tr_pos)}")

    cfg = T.cfg
    tokenizer, encoder, _, _, _, _ = T.build_models(cfg)
    encoder.eval()
    enc = T.encode_sentences_factory(encoder, tokenizer, cfg)

    print("Encoding (baseline): dev, train-pos pairs, train-all sentences, wikitext stats ...")
    E1 = enc(dev_s1); E2 = enc(dev_s2)
    P1 = enc([d["s1"] for d in tr_pos]); P2 = enc([d["s2"] for d in tr_pos])
    all_train_sents = sorted({d["s1"] for d in trainp} | {d["s2"] for d in trainp})
    Z_train = enc(all_train_sents)
    Z_wiki = pooled_wikitext_embeddings(encoder, tokenizer, cfg, 4096)

    print("Encoding (sigreg run9 checkpoint): dev + train-pos ...")
    encoder.load_state_dict(torch.load(CKPT_RUN9, map_location=DEVICE))
    encoder.eval()
    S1 = enc(dev_s1); S2 = enc(dev_s2)
    SP1 = enc([d["s1"] for d in tr_pos]); SP2 = enc([d["s2"] for d in tr_pos])
    SZ_train = enc(all_train_sents)
    del encoder
    torch.cuda.empty_cache()

    rows = []

    # ---------- Part A+B: baseline encoder ----------
    mu_t, ev_t, U_t = eig_stats(Z_train)
    rho_t = rho_spectrum(mu_t, ev_t, U_t, P1, P2)
    zoo_t = transform_zoo(mu_t, ev_t, U_t, rho=rho_t)
    zoo_t["identity"] = lambda X: X.float()
    zoo_t["proj-out-mu-dir"] = project_out_mean_direction(mu_t)
    run_zoo("base/stsb-train", zoo_t, E1, E2, gold, rows,
            extra_first=["identity", "center", "proj-out-mu-dir"])

    mu_w, ev_w, U_w = eig_stats(Z_wiki)
    zoo_w = transform_zoo(mu_w, ev_w, U_w)   # tanpa rho: wikitext tidak punya pairs
    run_zoo("base/wikitext", zoo_w, E1, E2, gold, rows)

    # ---------- Part C: SIGReg checkpoint ----------
    mu_s, ev_s, U_s = eig_stats(SZ_train)
    rho_s = rho_spectrum(mu_s, ev_s, U_s, SP1, SP2)
    zoo_s = transform_zoo(mu_s, ev_s, U_s, rho=rho_s)
    zoo_s["identity"] = lambda X: X.float()
    run_zoo("sigreg/stsb-train", zoo_s, S1, S2, gold, rows, extra_first=["identity", "center"])

    # subspace overlap: berapa fraksi variansi SIGReg yang tersisa di top-k PC baseline
    print("\n--- subspace: fraksi variansi di top-k PC baseline (stsb-train basis) ---")
    SZc = SZ_train.float() - SZ_train.float().mean(0, keepdim=True)
    Zc = Z_train.float() - mu_t
    tot_s = SZc.pow(2).sum(); tot_b = Zc.pow(2).sum()
    print("k\tfrac_var_base\tfrac_var_sigreg")
    sub_rows = []
    for k in [1, 2, 4, 8, 16, 32, 64]:
        Uk = U_t[:, :k]
        fb = (Zc @ Uk).pow(2).sum() / tot_b
        fs = (SZc @ Uk).pow(2).sum() / tot_s
        sub_rows.append((k, float(fb), float(fs)))
        print(f"{k}\t{fb:.4f}\t{fs:.4f}")
    mn_b = float(mu_t.norm()); mn_s = float(SZ_train.float().mean(0).norm())
    print(f"mean_norm: base {mn_b:.3f}  sigreg {mn_s:.3f}")

    # ---------- tulis TSV ----------
    with open(OUT_TSV, "w", encoding="utf-8") as f:
        cols = ["part", "transform", "pearson", "recall_at_1", "recall_at_5", "mrr", "cos_rand", "eff_rank"]
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")
    with open(OUT_SPECTRA, "w", encoding="utf-8") as f:
        f.write("idx\teval_base\trho_base\teval_sigreg\trho_sigreg\n")
        for i in range(ev_t.shape[0]):
            f.write(f"{i}\t{ev_t[i]:.6e}\t{rho_t[i]:.6f}\t{ev_s[i]:.6e}\t{rho_s[i]:.6f}\n")
        f.write("# subspace_overlap k,frac_var_base,frac_var_sigreg: ")
        f.write("; ".join(f"{k},{fb:.4f},{fs:.4f}" for k, fb, fs in sub_rows) + "\n")
        f.write(f"# mean_norm base {mn_b:.4f} sigreg {mn_s:.4f}\n")
    print(f"\nWrote {OUT_TSV} ({len(rows)} rows) + {OUT_SPECTRA}")
    print("Sanity ref: identity harus ~ R@1 0.7159, pearson 0.592; "
          "whiten/stsb-train ~ R@1 0.818, pearson 0.730 (sigreg_indomain.py); "
          "sigreg identity ~ R@1 0.7879.")


if __name__ == "__main__":
    main()
