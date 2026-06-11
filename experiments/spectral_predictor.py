"""
spectral_predictor.py — uji "hukum" kuantitatif: skor margin-tertimbang-variansi
memprediksi retrieval dari transform diagonal APA PUN, sedangkan metrik isotropi
(cos_random, eff_rank) tidak.

Prediktor (first-order, confusable set tetap dari identity-cosine):
  M(w) = sum_i w_i^2 sigma_i^2 (s_i - h_i) / sum_i w_i^2 sigma_i^2
dengan s_i = signal/var, h_i = hardneg/var (spectral_margin.tsv),
sigma_i^2 = eigenvalue basis stsb-train (spectral_spectra.tsv).

Dibandingkan via Spearman terhadap R@1 aktual 25 transform "base/stsb-train"
(spectral_surgery.tsv) — head-to-head vs cos_rand dan eff_rank.
CPU murni; tidak menyentuh GPU.
"""
import numpy as np


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def load():
    spec = np.genfromtxt("spectral_spectra.tsv", names=True, comments="#")
    marg = np.genfromtxt("spectral_margin.tsv", names=True, comments="#")
    rows = []
    with open("spectral_surgery.tsv", encoding="utf-8") as f:
        cols = f.readline().strip().split("\t")
        for line in f:
            v = dict(zip(cols, line.strip().split("\t")))
            if v["part"] == "base/stsb-train":
                rows.append(v)
    return spec, marg, rows


def weights_for(name, sigma, rho):
    D = sigma.shape[0]
    if name == "center":
        return np.ones(D)
    if name.startswith("abtt-"):
        k = int(name.split("-")[1]); w = np.ones(D); w[:k] = 0.0; return w
    if name == "whiten":
        return 1.0 / sigma
    if name.startswith("softwhiten-"):
        a = float(name.split("-")[1]); return sigma ** (-a)
    if name.startswith("whiten-head-"):
        k = int(name.split("-")[2]); w = np.ones(D); w[:k] = 1.0 / sigma[:k]; return w
    if name.startswith("whiten-tail-"):
        k = int(name.split("-")[2]); w = 1.0 / sigma; w[:k] = 1.0; return w
    if name == "rho-cca":
        return np.sqrt(np.clip(rho, 0, None)) / sigma
    if name == "rho-raw":
        return np.sqrt(np.clip(rho, 0, None))
    if name == "rho-select-whiten":
        return (rho > 0.05).astype(float) / sigma
    return None


def main():
    spec, marg, rows = load()
    var = spec["eval_base"]
    sigma = np.sqrt(var)
    rho = spec["rho_base"]
    s = marg["signal_over_var"]
    h = marg["hardneg_over_var"]

    names, M, r1, mrr, pear, cosr, effr = [], [], [], [], [], [], []
    for v in rows:
        w = weights_for(v["transform"], sigma, rho)
        if w is None:
            continue
        ww = w ** 2 * var
        m = float((ww * (s - h)).sum() / ww.sum())
        names.append(v["transform"]); M.append(m)
        r1.append(float(v["recall_at_1"])); mrr.append(float(v["mrr"]))
        pear.append(float(v["pearson"]))
        cosr.append(float(v["cos_rand"])); effr.append(float(v["eff_rank"]))
    M, r1, mrr, pear = map(np.array, (M, r1, mrr, pear))
    cosr, effr = np.array(cosr), np.array(effr)

    print(f"n transform = {len(names)}")
    print("transform\tM_pred\tR@1")
    for n, m, r in sorted(zip(names, M, r1), key=lambda x: -x[1]):
        print(f"{n:18s}\t{m:.4f}\t{r:.4f}")

    print("\n--- Spearman vs R@1 / MRR / Pearson-STSB ---")
    for label, x in [("margin-pred M", M), ("-cos_random", -cosr), ("eff_rank", effr)]:
        print(f"{label:14s}  R@1 {spearman(x, r1):+.3f}   MRR {spearman(x, mrr):+.3f}   "
              f"pearson {spearman(x, pear):+.3f}")
    print("\nPearson-linear M vs R@1:", f"{np.corrcoef(M, r1)[0,1]:+.3f}")


if __name__ == "__main__":
    main()
