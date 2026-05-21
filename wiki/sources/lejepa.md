---
type: source
created: 2026-04-23
updated: 2026-04-23
sources: [lecun-2022-path-ami, i-jepa, lewm]
tags: [jepa, ssl, theory, sigreg, provable, heuristic-free]
authors: [Randall Balestriero, Yann LeCun]
year: 2025
venue: arXiv (Brown + NYU + Meta-FAIR)
url: https://arxiv.org/abs/2511.08544
code: https://github.com/rbalestr-lab/lejepa
status: ingested-full (pp. 1-15, core contribution)
---

# LeJEPA — Provable and Scalable Self-Supervised Learning Without the Heuristics

## Ringkasan

**Paper turning point untuk JEPA.** Balestriero & LeCun (Nov 2025) mengusulkan **LeJEPA** = JEPA predictive loss + **SIGReg** (Sketched Isotropic Gaussian Regularization). Klaim teoretis: **isotropic Gaussian adalah distribusi embedding yang *uniquely optimal*** untuk meminimalkan worst-case downstream prediction risk (Theorem 1 — linear probe; extended ke nonlinear probe). Klaim praktis: **heuristics-free** (no stop-grad, no teacher-student, no EMA, no hyperparameter scheduler), 1 hyperparameter $\lambda$, linear complexity, ~50 baris PyTorch.

Hasil empiris: stable di **60+ arsitektur** (ResNet, ViT, ConvNeXt, MaxViT, Swin, EfficientNet, dll), 10+ dataset, scale sampai 1B ViT-g, 79% linear probe ImageNet ViT-H/14. **In-domain LeJEPA beat DINOv2/v3 transfer learning** di small dataset — menantang paradigma "pretrain-general-then-transfer".

**Training loss strongly correlated (Spearman ρ = 0.94-0.99) dengan downstream accuracy** → first practical label-free model selection metric untuk SSL.

Paper ini adalah **basis teoretis** untuk [LeWM](lewm.md) (Maret 2026, operasionalisasi di world models) dan merupakan **recipe paling matang JEPA family** per November 2025.

## Kontribusi sentral

### Contribution 1: Optimal distribution is isotropic Gaussian
**Theorem 1** (Isotropic Gaussian Optimality): Di antara semua distribusi dengan second-moment constraint, **isotropic Gaussian adalah minimizer unik** dari integrated squared bias (ISB) dari downstream estimator.

- **Linear probe** (Section 3.1): minimize $\mathbb{E}_{y}[\text{bias}^2(\hat\beta)] = r_0^4 / (K+2)^2 \cdot \tau_g^2 J(p)$ — isotropic minimize ini.
- **k-NN probing** (Section 3.2): ISB = $\frac{r_0^4}{(K+2)^2} \tau_g^2 J(p) + O(r_0^4)$, same minimizer.
- **Kernel probing** (Section 3.2): ISB $\leq (\frac{h^2 \mu_2(K)}{2})^2 (2B^2 + 8L^2 J(p)) + o(h^4)$, same.

**Key lemmas:**
- **Lemma 1 (Anisotropy amplifies bias)**: jika $\lambda_K > \lambda_1$ (kovarians anisotropic), **selalu ada downstream task** yang menghasilkan bias lebih tinggi dengan anisotropic vs isotropic.
- **Lemma 2 (Anisotropy amplifies variance)**: $\text{tr}(\text{Var}(\hat\beta_{\text{aniso}})) > \text{tr}(\text{Var}(\hat\beta_{\text{iso}}))$.

Implikasi: SIGReg bukan pilihan desain arbitrary — isotropic Gaussian **matematik optimal** untuk learning representasi yang generalize ke unknown downstream tasks.

### Contribution 2: SIGReg — distribution matching yang scalable + provable

SIGReg = **Sketched Isotropic Gaussian Regularization**. Ide: bukan match distribusi $D$-dimensi langsung (quadratic complexity, curse of dim), tapi:

1. **Project** embedding ke $M$ arah random unit $\mathbf{a} \in \mathbb{S}^{K-1}$ → $M$ distribusi 1D.
2. **Test** setiap 1D distribusi vs $\mathcal{N}(0, 1)$ via **Epps-Pulley test** (Fourier characteristic function).
3. **Average** statistic across projections.

**Cramér-Wold theorem (hyperspherical version, Lemma 3)**: $\langle \mathbf{u}, X \rangle \stackrel{d}{=} \langle \mathbf{u}, Y \rangle \ \forall \mathbf{u} \in \mathbb{S}^{d-1} \iff X \stackrel{d}{=} Y$. Matching semua 1D marginal ≡ matching full joint.

**Theorem 2 (Sufficiency of directional tests)**: level $\alpha$ test di $\{H_0^{(a)}: P_\theta^{(a)} = Q^{(a)}\}$ valid test untuk $H_0: P_\theta = Q$.

**Epps-Pulley specific choice** (Section 4.2):
$$EP = N \int_{-\infty}^{\infty} |\hat\phi_X(t) - \phi(t)|^2 w(t) dt$$
dengan $\hat\phi_X(t) = \frac{1}{n} \sum e^{it X_j}$, $\phi$ = target characteristic function, $w(t) = e^{-t^2/2}$ (Gaussian window).

**Mengapa Epps-Pulley (bukan Cramér-von Mises, Anderson-Darling, Jarque-Bera):**
- **Theorem 4 (Stability)**: $|\partial EP / \partial z_i| \leq 4\sigma^2/N$, $|\partial^2 EP / \partial z_i^2| \leq C\sqrt{\pi}\sigma^3 / (2N)$ — bounded gradient dan curvature (stable training).
- **DDP-friendly** (all_reduce compatible): ECF adalah simple average of complex exponentials.
- **Differentiable**: tidak butuh sorting (unlike CDF-based tests).
- **Linear time + memory** $O(N)$.

### Contribution 3: SIGReg beats curse of dimensionality
**Theorem 5 (Unified Error Bounds)**: untuk density $p_\theta \in H^\alpha(\mathbb{R}^K)$ (Sobolev smoothness $\alpha$):
$$\mathbb{E}_{\mathbf{a}}\left[\int |\varphi_d(t) - \varphi_{\mathcal{N}}(t)|^2 dt\right] \leq C(K, \alpha) |\mathbb{A}|^{-2\alpha/(K-1)}$$

Bound decays as $|\mathbb{A}|^{-2\alpha/(K-1)}$. Dengan $\alpha$ besar (smooth density → typical untuk DN output), $|\mathbb{A}| = O(K)$ direction sufficient.

**SGD compounding effect** (Section 4.3): cumulative directions grow linearly dengan training time. $|\mathbb{A}|$ kecil (16) di-resample tiap batch → tight distributional matching via compounding.

### Contribution 4: LeJEPA = SIGReg + simple prediction loss
Total loss:
$$\mathcal{L}_{\text{LeJEPA}} = \frac{1-\lambda}{B} \sum_n \mathcal{L}_{\text{pred}}(\{z_{n,v}\}) + \frac{\lambda}{V} \sum_v \text{SIGReg}(\{z_{n,v}\})$$

dengan prediction loss = average $\ell_2^2$ antara view embedding dan centroid (DINO-style global + local views, tapi tanpa stop-grad/centering/teacher-student):
$$\mathcal{L}_{\text{pred}} = \frac{1}{V} \sum_{v'} \|\mu_n - z_{n, v'}\|_2^2$$

**Implementasi** (Algorithm 2):
```python
def LeJEPA(global_views, all_views, lambd):
    g_emb = forward(torch.cat(global_views))
    a_emb = forward(torch.cat(all_views))
    g_emb = g_emb.view(-1, bs, K).mean(0)
    a_emb = a_emb.view(-1, bs, K)
    sim = (centers - a_emb).square().mean()
    sigreg = mean(SIGReg(emb, global_step) for emb in a_emb)
    return (1 - lambd) * sim + lambd * sigreg
```

~50 baris total (termasuk SIGReg Algorithm 1).

## Eksperimen & hasil

### Scale (Section 6.1)
- ViT-g/14 ImageNet-1K stable sampai 1.8B params (Figure 1).
- 60+ arsitektur tested across 8 families (ResNet, ViT, ConvNeXt, MaxViT, Swin, EfficientNet, Inception, LeViT).
- 50 arsitektur <20M params di INet10 frozen backbone: **91.5-95% top-1**. Konsisten across arsitektur.

### Stability across hyperparameters (Table 1, ViT-Large/14)
- $\lambda$ range $10^{-3}$ to $10^{-1}$ tetap kompetitif ($<1\%$ variance).
- Num slices $|\mathbb{A}|$: 512 vs 2048 — diff <0.5%.
- Batch size 128 vs 1024 — diff <1%.
- Recommend: $\lambda = 0.05$, $V_g = 2$, $V_l = 8$, batch 128+, num slices 1024, 17 integration points.

### Training loss = model selection metric (Section 6.2)
Spearman correlation antara LeJEPA training loss dan downstream linear probe accuracy: **0.94-0.99** across datasets × architectures × hyperparameters. **First practical label-free SSL model selection metric.** Pakai scaling law:
$$C^{(\alpha)} = \rho_s(\text{train\_loss} / \lambda^\alpha, \text{test\_accuracy})$$
$\alpha \approx 0.4$ → 99% correlation.

### In-domain beat transfer (Section 6.3)
| Method | Galaxy10 1-shot | Galaxy10 full | Food101 | Inet10 |
|---|---|---|---|---|
| LeJEPA in-domain ConvNeXtV2-Nano | **29.42** | **82.72** | - | - |
| DINOv2 ViT-S/16 transfer | 21.05 | 78.34 | - | - |
| DINOv3 ViT-S/16 transfer | 24.71 | 81.60 | - | - |

LeJEPA trained **specifically on small target dataset** beats DINOv2/v3 trained on massive natural images. Menantang wisdom "pretrain on ImageNet, transfer everywhere".

### Removal of heuristics (Section 6.1, Table 4)
- **Remove predictor**: stable, same performance.
- **Remove teacher-student / EMA**: stable, same performance.
- **Remove register tokens**: stable (no training instability).
- SWA optional, minor boost.

**Apakah bisa remove all?** Yes. Core recipe: encoder + SIGReg + prediction loss across views. Semua trick BYOL/DINO/I-JEPA tidak perlu.

## Kritik / keterbatasan

### Yang diakui paper
1. **Gaussian assumption**: Section 3 buktikan iso-Gaussian optimal **under second-moment constraint**. Kalau kita ubah constraint (misal bounded support, sparsity), optimizer berbeda.
2. **$O(1/n)$ bias dari Epps-Pulley** — minimal di practice, fixed via U-statistic atau sample splitting kalau perlu.
3. **Predictor removed** → no planning capability (complement: LeWM menambah predictor untuk world model).

### Kritik saya (bukan dari paper)
4. **Hanya vision**. Semua eksperimen image. Tidak ada text, audio, graph, tabular. Klaim "arsitektur-agnostik" terverifikasi untuk 60+ vision model, tapi **cross-domain validasi = 0**.
5. **Embedding di Euclidean space**. Text embedding modern (sentence-BERT, CLIP text) tipikal di hypersphere setelah L2-norm. Direct port pakai SIGReg (Gaussian Euclidean) tidak natural — butuh varian directional statistics (von Mises-Fisher atau spherical Gaussian mixture).
6. **Discrete data**: text tokens adalah diskrit; SIGReg assumes kontinu. Bagaimana SIGReg untuk discrete embedding spaces (VQ-VAE-style, sparse codes)?
7. **Hierarchical belum dibahas**. Seperti V-JEPA 2, masih flat.
8. **Latent variable $z$ probabilistic** (JEPA formulation klasik) tidak ada di LeJEPA. Predictor optional & simple. Multi-modality tidak di-handle.

## Relevansi untuk thesis kita

**Ini adalah recipe yang paling clean di JEPA family per 2025.** Kalau kita port LeJEPA ke text:

### Yang bisa langsung dipinjam
- **SIGReg framework**: distribution matching via random projection + Epps-Pulley.
- **50-line implementation**: reproducibility tinggi.
- **Label-free model selection**: training loss predict downstream acc — brilliant untuk experiment loop Karpathy-style (tidak perlu labeled val set).
- **In-domain beat transfer** insight: untuk 1 researcher 1 GPU, pretrain di niche dataset > fine-tune general model. Ini bagus untuk skala lokal kita.

### Yang harus di-adapt untuk text
- **Target distribution**: iso-Gaussian di Euclidean vs von Mises-Fisher di hypersphere (untuk normalized text embeddings). Hipotesis: vMF-SIGReg untuk text.
- **Random projection**: sphere vs Euclidean — directional statistic.
- **Discrete input handling**: text tokens vs continuous pixels. Bisa pakai input embedding layer standard transformer.

### Gap yang bisa diserang
1. **LeJEPA-text** (heuristic-free, pure JEPA, no NTP) — belum ada.
2. **SIGReg di hypersphere** (spherical-SIGReg) — teori-nya belum ada.
3. **LeJEPA cross-domain validation** — paper hanya vision; thesis kita bisa jadi **first non-vision LeJEPA validation**, yang by itself adalah kontribusi.
4. **LeJEPA + hierarchical** untuk text sequence (multi-level).

### Koneksi ke thesis (revisi)
Thesis lama: "Text-JEPA + Hierarchical + Distribution-matching" sebagai ruang kosong.
Thesis revisi: **"LeJEPA-Text"** — instansiasi konkret dengan recipe yang sudah matang di vision, di-adapt untuk text.

Justifikasi kuat:
- LeJEPA recipe (SIGReg + predictor + prediction loss) terbukti bekerja di 60+ arsitektur vision.
- Text adalah **satu-satunya major modality yang belum divalidasi**.
- LLM-JEPA (Sep 2025) menunjukkan JEPA jalan di LLM tapi **parasit ke NTP** — LeJEPA-Text tantang: bisakah pure JEPA (no NTP) untuk text?
- Kalau bisa, ini menjawab pertanyaan LeCun langsung: text layak di-JEPA atau harus autoregressive selamanya?

## Lihat juga

- [LeCun 2022 AMI](lecun-2022-path-ami.md)
- [LeWM](lewm.md) — instansiasi SIGReg untuk world models (Mar 2026, turunan LeJEPA).
- [LLM-JEPA](llm-jepa.md) — JEPA parasit ke LLM via NTP (Sep 2025).
- [I-JEPA](i-jepa.md) — predecessor dengan EMA + stop-grad.
- [JEPA](../concepts/jepa.md)
- [Gaussian Regularization](../concepts/gaussian-regularization.md) — SIGReg details.
- [Collapse](../concepts/collapse.md) — problem yang LeJEPA solve.
- [Randall Balestriero](../entities/randall-balestriero.md)
- [Yann LeCun](../entities/yann-lecun.md)
