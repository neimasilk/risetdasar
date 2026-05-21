---
type: source
created: 2026-04-23
updated: 2026-04-23
sources: []
tags: [jepa, world-model, end-to-end, collapse, gaussian-regularization, planning, vit, sigreg, latent-dynamics]
authors: [Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun, Randall Balestriero]
year: 2026
venue: arXiv preprint (2603.19312), 13 Mar 2026
url: https://arxiv.org/abs/2603.19312
affiliations: [Mila & Université de Montréal, New York University, Samsung SAIL, Brown University]
status: ingested-core (pages 1-20 inti paper + pages 21-25 appendix D/E/F/G; beberapa appendix minor belum)
---

# LeWM — LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels

## Ringkasan

**LeWM** adalah JEPA pertama yang berhasil dilatih **stabil, end-to-end, langsung dari raw pixel**, tanpa heuristik-heuristik yang selama ini menjadi tulang punggung JEPA-style training: **tidak ada stop-gradient, tidak ada exponential moving average (EMA), tidak ada frozen pretrained encoder, tidak ada auxiliary supervision**. Objektifnya hanya **dua term**: (1) MSE prediction loss untuk next-embedding, dan (2) **SIGReg** — sebuah regularizer yang mendorong distribusi embedding mendekati isotropic Gaussian via Cramér–Wold theorem + Epps–Pulley normality test pada projeksi random univariat.

Dengan resep ini, LeWM cukup ~15M parameter (ViT-Tiny encoder + ViT-S-style predictor), bisa dilatih beberapa jam di **single GPU (NVIDIA L40S)**, dan melakukan **planning hingga 48× lebih cepat dari DINO-WM** (foundation-model-based world model) karena ukuran token latent-nya ~200× lebih kecil. Klaim kualitas: kompetitif dengan foundation-based WM di 2D/3D control tasks (Push-T, OGBench-Cube, TwoRoom, Reacher), mengungguli PLDM (sole existing end-to-end JEPA alternative, pakai VICReg 7-term loss) di task yang lebih sulit, dan menunjukkan physical understanding lewat probing + violation-of-expectation (VoE) test.

Paper ini adalah pivot: untuk pertama kalinya JEPA punya **training recipe yang sederhana, stabil, dan provably anti-collapse** — bukan lagi kumpulan trik. Ini mengkonfirmasi narasi LeCun 2022 (bahwa JEPA bisa di-scale tanpa hack), tapi juga memunculkan pertanyaan baru: apakah asumsi **Gaussian target distribution** adalah formulasi final, atau hanya "hackiness yang lebih elegan"?

## Mengapa paper ini penting untuk riset kita

1. **Menyerang akar masalah collapse** yang kita dokumentasikan di [collapse.md](../concepts/collapse.md). LeCun 2022 menyinggung tiga taktik heuristik (stop-grad, EMA, frozen encoder) sebagai "hacky". LeWM menunjukkan mereka memang bisa dihilangkan — bukan karena arsitektural trick, melainkan karena regularizer berbasis **distribution matching** yang formal.
2. **Paling recent dari lima paper pondasi kita** (Mar 2026). Ini state of the art dari pipeline LeCun-lineage untuk JEPA world-model pre-2LLM era.
3. **Relevan dengan arena bidang user (NLP)**: paradigma "two-term loss: predict + distribution regularize" bisa diangkat ke text. Pertanyaan: apa encoder, apa target distribution di text embedding space?
4. **Reproducibility**: trainable di single GPU dengan 15M parameter → viable untuk eksperimen lokal di repo ini.
5. **Framework evaluasi lengkap**: probing physical quantities, VoE, t-SNE, temporal straightening, decoder visualization — blueprint bagaimana kita evaluasi world-model yang kita build sendiri.

## Kontribusi utama (eksplisit dari paper)

1. **Metode end-to-end JEPA** dari raw pixel, single GPU, 15M parameter, dengan **2-term stable objective** yang robust lintas arsitektur dan hyperparameter.
2. **Hyperparameter search logarithmic**: hanya satu tunable hyperparameter ($\lambda$) → bisa bisection search $O(\log n)$, vs PLDM yang butuh $O(n^6)$ grid search untuk 6 koefisien.
3. **Performance claim**: surpass PLDM di task sulit, kompetitif dengan DINO-WM pada pixel-only (tanpa proprioception), **48× faster planning** daripada DINO-WM.
4. **Physical understanding evaluation**: probing + VoE confirm latent space meng-encode struktur fisik meaningfully.

## Posisi dalam landscape (Figure 2)

Paper eksplisit menempatkan 4 keluarga latent world model approaches, tiap keluarga dengan limitasinya:

| Keluarga | Metode contoh | Limitasi |
|---|---|---|
| **End-to-end (PLDM-style)** | PLDM (VICReg 7-term) | 6 hyperparameter, under-specified anti-collapse regularization |
| **Foundation-based** | DINO-WM (DINOv2 frozen) | Frozen encoder → bounded by pretraining knowledge |
| **Task-specific (Dreamer)** | Dreamer (V1-V4) | Butuh reward signal, task-spesific, image reconstruction |
| **State-based task-specific** | TD-MPC(2) | Butuh state access + reward reconstruction |
| **LeWM** | (paper ini) | End-to-end, task-agnostic, pixel-based, reward-free, provable anti-collapse dengan 1 hyperparameter |

Tabel ini adalah "positioning pitch" paper: LeWM mengklaim posisi unik di intersection semua desideratum. Kalau klaim ini valid, ini adalah **JEPA world model minimum viable product yang "tanpa kompromi"**.

## Arsitektur (Section 3.1, Figure 1)

### Komponen

- **Encoder** $z_t = \text{enc}_\theta(o_t)$ — Vision Transformer Tiny (ViT-Tiny, ~5M params): patch size 14, 12 layers, 3 attention heads, hidden dim 192. Embedding dari `[CLS]` token layer terakhir, diikuti **projection step**: 1-layer MLP + Batch Normalization. Projection step ini penting karena LayerNorm final ViT akan mencegah anti-collapse objective bekerja efektif.
- **Predictor** $\hat{z}_{t+1} = \text{pred}_\phi(z_t, a_t)$ — transformer 6 layer, 16 attention heads, 10% dropout (~10M params). Action $a_t$ di-inject via **Adaptive Layer Normalization (AdaLN)** di tiap layer; parameter AdaLN di-init zero supaya conditioning aksi naik progresif. Predictor menerima riwayat $N$ frame representation, memprediksi next frame autoregresif dengan temporal causal masking. Output predictor juga dilewatkan projector yang sama seperti encoder.
- Semua komponen di-train **jointly dengan gradien penuh mengalir di seluruh loss**. Tidak ada stop-gradient, tidak ada EMA, tidak ada frozen backbone.

### Loss function (Section 3.1, Eq. 1-3)

**Prediction loss** (teacher forcing, MSE di latent space):

$$\mathcal{L}_{\text{pred}} \triangleq \| \hat{z}_{t+1} - z_{t+1} \|_2^2, \quad \hat{z}_{t+1} = \text{pred}_\phi(z_t, a_t)$$

Prediction loss sendiri adalah insentif untuk collapse (encoder bisa maps semuanya ke konstanta), sehingga butuh regularisasi.

**SIGReg (Sketched Isotropic Gaussian Regularizer)** (Eq. 2, Appendix A):

Misalkan $\boldsymbol{Z} \in \mathbb{R}^{N \times B \times d}$ adalah tensor embedding sepanjang history $N$, batch $B$, dimensi $d$. SIGReg mengukur seberapa dekat distribusi embedding ke $\mathcal{N}(0, \boldsymbol{I})$ via:

$$\text{SIGReg}(\boldsymbol{Z}) \triangleq \frac{1}{M} \sum_{m=1}^M T(\boldsymbol{h}^{(m)}), \quad \boldsymbol{h}^{(m)} = \boldsymbol{Z} \boldsymbol{u}^{(m)}, \quad \boldsymbol{u}^{(m)} \in \mathbb{S}^{d-1}$$

di mana $\boldsymbol{u}^{(m)}$ adalah $M$ arah unit-norm yang diambil seragam di hypersphere, dan $T(\cdot)$ adalah **Epps–Pulley univariate normality test statistic** dengan empirical characteristic function $\phi_N(t; \boldsymbol{h}) = \frac{1}{N}\sum_n e^{it h_n}$:

$$T^{(m)} = \int_{-\infty}^\infty w(t) \, | \phi_N(t; \boldsymbol{h}^{(m)}) - \phi_0(t) |^2 \, dt$$

dengan $\phi_0(t)$ = characteristic function standar $\mathcal{N}(0,1)$ dan $w(t) = e^{-t^2/(2\lambda^2)}$ weighting function. Integral dikomputasi praktis dengan quadrature trapezoidal di $[0.2, 4]$.

**Jaminan teoretis (Cramér–Wold, Appendix A)**: 
$$\text{SIGReg}(\boldsymbol{Z}) \to 0 \iff \mathbb{P}_{\boldsymbol{Z}} \to \mathcal{N}(0, \boldsymbol{I})$$

Yakni, mencocokkan semua 1D marginal sepanjang projeksi random acak ekuivalen dengan mencocokkan distribusi joint lengkap. Ini yang disebut paper sebagai **provable anti-collapse**.

**Loss total**:

$$\mathcal{L}_{\text{LeWM}} \triangleq \mathcal{L}_{\text{pred}} + \lambda \cdot \text{SIGReg}(\boldsymbol{Z})$$

Default: $M = 1024$ projeksi, $\lambda = 0.1$. Ablation menunjukkan $\lambda$ robust di range $[0.01, 0.2]$ dengan success rate >80%; degrade tajam hanya di $\lambda = 0.5$ (regularizer menenggelamkan prediction loss).

### Perbandingan dengan pipeline JEPA existing

| Aspect | BYOL/DINO | I-JEPA / V-JEPA | PLDM (VICReg-based) | DINO-WM | **LeWM** |
|---|---|---|---|---|---|
| Stop-gradient | Ya | Ya | Tidak | Tidak (frozen) | **Tidak** |
| EMA target encoder | Ya | Ya | Tidak | Tidak (frozen) | **Tidak** |
| Frozen pretrained encoder | Tidak | Tidak | Tidak | **Ya (DINOv2)** | **Tidak** |
| End-to-end from pixels | Tidak | Tidak | **Ya** | Tidak | **Ya** |
| # loss terms | ~2 | ~2 | **7** (var, cov, time-sim, time-var, time-cov, pred, IDM) | 1 | **2** |
| # tunable hyperparams | ~3 | ~3 | **6** | 0 | **1** (λ) |
| Anti-collapse guarantee | Heuristic | Heuristic | Empirical | Via frozen | **Provable (Cramér–Wold)** |

VICReg/PLDM approach: regularize **per-dimensi** (variance hinge + covariance decorrelate + invariance). Fragile di practice — 6 koefisien perlu tuning eksponensial per environment. SIGReg approach: regularize **distribusi penuh** lewat projeksi random → 1D normality tests, Cramér–Wold memastikan match penuh.

## Formulasi loss 2-term — detail matematis

### Mengapa 2-term bisa cukup?

Paper argumen: prediction loss sendiri adalah **collapsing incentive** (push encoder ke trivial constant map). Anti-collapse regularizer perlu **cukup kuat untuk menolak tarikan itu** dan **tidak boleh konflik dengan predictor**. SIGReg memenuhi keduanya karena:
- Isotropic Gaussian adalah **maximum entropy distribution** untuk mean 0 + covariance identity → tidak ada direction bias yang bisa di-exploit predictor untuk cheat.
- Regularizer bekerja di level distribusi, tidak per-sampel → tidak mengganggu geometri lokal yang dibutuhkan predictor.

### Kenapa bukan langsung estimate density $d$-dim?

Paper mengakui (Section 3.1) bahwa classical normality tests di high-dim tidak scalable. SIGReg bypass lewat:
1. **Random projections** $\boldsymbol{u}^{(m)} \sim \text{Unif}(\mathbb{S}^{d-1})$ reduce ke 1D.
2. **Cramér–Wold theorem**: match all 1D marginals ≡ match full $d$-dim joint.
3. **Univariate Epps–Pulley** test statistic → characteristic function comparison, smooth dan differentiable.

Kelebihan dibanding alternative (e.g., match mean + covariance saja, like Gaussianization in whitening): SIGReg memaksa **higher moments** match juga (skewness, kurtosis, dst. via characteristic function). Ini yang bikin claim "provable" lebih kuat daripada sekedar decorrelation VICReg.

### Step-wise vs global SIGReg

Dalam algoritma (Algorithm 1), SIGReg dihitung **per-time-step** (batch axis + history axis), lalu di-mean. Dipanggil sebagai:

```python
sigreg_loss = mean(SIGReg(emb.transpose(0, 1)))
```

Artinya: untuk setiap timestep $t$, distribusi embedding di seluruh batch harus Gaussian. Ini subtil — bukan trajectory-level Gaussian tapi marginal-per-step.

### Pseudo-code lengkap training (Algorithm 1)

```python
def LeWorldModel(obs, actions, lambd=0.1):
    """
    obs: (B, T, C, H, W) raw pixel sequence
    actions: (B, T, A) action sequence
    lambd: (float) SIGReg loss weight
    """
    emb = encoder(obs)                   # (B, T, D)
    next_emb = predictor(emb, actions)   # (B, T, D)

    # next-embedding prediction loss (teacher forcing)
    pred_loss = F.mse_loss(emb[:, 1:], next_emb[:, :-1])

    # step-wise sigreg (anti-collapse, Cramér–Wold guarantee)
    sigreg_loss = mean(SIGReg(emb.transpose(0, 1)))

    return pred_loss + lambd * sigreg_loss
```

Yang menarik dari implementasi ini:
- **Tidak ada stop-gradient call** (eksplisit maupun implisit).
- **Tidak ada EMA target update schedule**.
- **Tidak ada separate optimizer** untuk encoder/predictor.
- **Penanganan time steps**: prediction membandingkan `emb[:, 1:]` (target dari encoder next frame) vs `next_emb[:, :-1]` (predicted dari predictor di step sebelumnya). Ini teacher-forcing — target dihitung dari encoder pass yang sama.

### Training hyperparameter (Appendix D, Table 2)

Default LeWM:
- $\lambda = 0.1$ (SIGReg weight)
- $M = 1024$ random projections
- Integration knots SIGReg: default quadrature di $[0.2, 4]$
- Batch size 128
- Sub-trajectory 4 frame + 4 action block (frame-skip 5)
- Resolution 224×224
- 10 epochs per environment
- Single NVIDIA L40S GPU

PLDM (baseline) untuk perbandingan:
- $\alpha = 18.0$ (variance)
- $\beta = 12$ (covariance)
- $\gamma = 0.2$ (time-sim)
- $\zeta = 0.7$ (time-var)
- $\nu = 0$ (time-cov)
- $\mu = 0$ (IDM)

Dari 6 koefisien PLDM, 4 non-zero — butuh grid search 256 konfigurasi pada Push-T sebelum settle. LeWM tuning: bisection search 1-D di $\lambda$.

## Design rationale arsitektur

Beberapa keputusan arsitektur non-obvious yang worth catat:

### Projection step setelah encoder
LeWM menambah 1-layer MLP + BatchNorm **setelah** `[CLS]` token encoder. Kenapa? Paper eksplisit (Section 3.1):
> "This step is necessary because the final ViT layer applies a Layer Normalization, which prevents our anti-collapse objective from being optimized effectively."

LayerNorm di ViT final membuat output berada pada shell (norm konstan), sehingga Gaussian-at-marginals tidak bisa di-achieve tanpa projector tambahan. BatchNorm di projector **menghancurkan shell constraint** dan memberikan kebebasan geometric untuk SIGReg bekerja.

**Insight**: ini adalah interplay penting antara encoder normalization dan regularizer. Kalau kita ganti encoder (misal: BERT untuk text), harus perhatikan normalization scheme-nya berinteraksi dengan SIGReg.

### AdaLN untuk action conditioning
Action $a_t$ tidak di-inject sebagai concat ke predictor input, melainkan via **Adaptive Layer Normalization (AdaLN)** yang parameternya di-init zero. Alasan:
- Di awal training, action conditioning near-zero → predictor belajar representation dynamics dulu.
- Gradually, action weights naik → conditioning progresif.
- Stabilisasi training dibanding concat yang langsung "paksa" action info masuk.

Teknik ini dari Peebles & Xie 2023 (Diffusion Transformer) — AdaLN zero initialization jadi standar di generative transformer.

### Temporal causal masking di predictor
Predictor menerima history $N$ frame, tapi dengan **temporal causal masking** untuk tidak "lihat" future embeddings. Ini karena predictor punya access ke full sequence (training dengan teacher forcing), tapi tidak boleh cheat dengan melihat $z_{t+2}$ saat memprediksi $z_{t+1}$.

### History length $N$
Berbeda per environment:
- Push-T, OGBench-Cube: $N = 3$
- TwoRoom: $N = 1$

Environment lebih kompleks (manipulation) butuh history lebih panjang (context dynamics). TwoRoom cukup Markov 1-step karena navigasi simple.

## Properti emergen menarik

Beberapa observasi yang paper highlight sebagai "emergent" (tidak di-enforce eksplisit di loss):

### 1. Temporal path straightening (Section 5.1, Appendix H)
Inspired by Hénaff, Goris, Simoncelli (2019) neuroscience hypothesis: visual cortex straightens temporal trajectories. Paper measure cosine similarity antara consecutive latent velocity vectors. Finding: **LeWM latent trajectories become increasingly straight over training** — tanpa regularizer eksplisit untuk itu.

Remarkably, LeWM **lebih straight** dari PLDM yang punya dedicated time-similarity regularizer. Hypothesis: Gaussian prior + prediction loss naturally encourage smooth temporal dynamics.

### 2. Decodability (Section 5.1, Figure 8)
Meskipun reconstruction **tidak pernah dipakai saat training**, decoder yang di-train terpisah (post-hoc) dari 192-dim CLS embedding bisa recover visual scene fairly well. Menunjukkan latent retain cukup info untuk visual reconstruction, tanpa supervisi rekonstruksi.

Figure 8 menunjukkan evolution: di 0 steps, decoded = noise. Di 10k-40k steps, decoded = blurry scene. Di 200k steps, decoded $\approx$ ground truth. Fenomena "slow feature learning early" consistent dengan previous reports (Sobal et al. 2022).

### 3. Physical structure preservation (Figure 9, t-SNE)
Grid of physical states (agent + block positions) di Push-T, ketika encoded dan di-t-SNE, preserve topology grid. Neighbor di state space = neighbor di embedding space. Latent adalah **isometric approximation** ke physical manifold.

### 4. Sensitivity to physical vs visual perturbation (Section 5.2, Figure 10)
VoE experiment: perturb trajectory dengan (a) color change (visual) atau (b) teleport object (physical). Surprise signal (prediction error spike) **significantly higher untuk physical perturbation** (paired t-test $p < 0.01$), non-significant untuk visual perturbation.

Interpretasi paper: LeWM **prioritize physical structure over visual appearance** di latent. Ini konsisten dengan JEPA philosophy — representation focus di predictable dynamics, discard irrelevant visual detail.

## Planning di latent space (Section 3.2, Figure 4)

Inference-time planning pakai **Cross-Entropy Method (CEM)** di ruang aksi:

Given observasi awal $o_1$ dan goal $o_g$:
1. Encode $z_1 = \text{enc}(o_1)$, $z_g = \text{enc}(o_g)$.
2. Sample action sequence $a_{1:H}$ dari Gaussian $\mathcal{N}(\mu, \Sigma)$.
3. Rollout latent: $\hat{z}_{t+1} = \text{pred}(\hat{z}_t, a_t)$.
4. Cost $\mathcal{C}(\hat{z}_H) = \| \hat{z}_H - z_g \|_2^2$.
5. CEM update: pilih top-$K$ elites, refit $(\mu, \Sigma)$.
6. MPC receding horizon: execute $K$ aksi pertama, replan.

Setup: 300 candidate per iterasi, 30 iterasi di PushT / 10 di environment lain, horizon $H=5$. Action block "frame skip 5" — 1 aksi encode 5 environment step, efisien.

**48× speedup terhadap DINO-WM** datang dari:
- Latent $z \in \mathbb{R}^{192}$ (1 CLS token) vs DINO-WM yang butuh ~256 patch token.
- Token count ~200× lebih kecil → setiap predictor call jauh lebih murah.
- CEM butuh banyak rollout, jadi amplifikasi speedup.

## Asumsi Gaussian — critique

Paper tidak eksplisit mengcritique asumsi Gaussian-nya sendiri, tapi beberapa isu yang perlu kita catat:

### Yang dibenarkan paper
- **Isotropic** (mean 0, cov $I$): menghindari rotational bias; feature-feature decorrelate otomatis.
- **Tractable**: characteristic function $\mathcal{N}(0,1)$ punya bentuk tertutup $e^{-t^2/2}$.
- **Cramér–Wold** memberikan covergence asymptotic untuk $M \to \infty$.
- **Maximum entropy** under 2nd-moment constraint → tidak bias terhadap direction tertentu.

### Yang bermasalah (critique kita)
- **Intrinsic dimensionality mismatch**: paper sendiri mengakui (Section 4.2, Figure 6) bahwa di **TwoRoom** (environment 2D sederhana dengan intrinsic dimensionality rendah), LeWM **underperform** PLDM dan DINO-WM. Alasan mereka: memaksa Gaussian di high-dim latent ketika data intrinsik low-dim mengurangi kualitas struktur representasi. Ini bukan masalah implementasi, tapi **masalah asumsi**.
- **Bukan neutral prior**: Gaussian mengasumsikan unimodal, symmetric, thin-tail. Banyak fenomena fisik (kontak robot, tumbukan) punya distribusi **multimodal** atau **heavy-tailed**. Memaksa Gaussian di marginal univariat bisa merapikan latent tapi **menghapus multimodality yang seharusnya direpresentasikan**.
- **Step-wise, bukan trajectory-wise**: Gaussianitas ditegakkan per timestep. Ini bisa konflik dengan dinamika yang punya slow/fast mode — trajectory bisa non-Gaussian joint distribution padahal setiap marginal-nya Gaussian (sifat dependence diabaikan).
- **Scalabilty belum diuji**: $M = 1024$ projeksi di $d = 192$ (embedding ViT-Tiny) OK; tapi di encoder yang lebih besar ($d \to 1024+$) perlu berapa projeksi supaya Cramér–Wold convergence approximation tetap tight?

### Hubungan dengan existing frameworks
- **VAE prior**: VAE juga Gaussian-at-latent. Tapi VAE adalah **generative** (KL ke prior di encoder output langsung), sementara SIGReg adalah **distribution matching** via random projections + normality test — lebih dekat ke Gaussianization literature (Chen & Gopinath, Friedman) daripada VAE.
- **Whitening (Barlow Twins)**: hanya 2nd moment match. SIGReg lebih ketat (semua moment via ECF).
- **Sliced Wasserstein** (optimal transport): ide "reduce high-dim ke 1D via random projection" sama persis. SIGReg bisa dilihat sebagai SW-variant dengan distance function = Epps-Pulley instead of 1D Wasserstein. Paper tidak secara eksplisit menghubungkan ini.
- **MMD (Maximum Mean Discrepancy)**: MMD dengan Gaussian kernel adalah ide serupa di space of distributions. SIGReg dengan Epps-Pulley + ECF juga bekerja di characteristic function space, tapi di-sliced ke 1D. Koneksi: SIGReg = sliced MMD-variant? Belum di-explicit di paper.
- **Normalizing flows**: flow learn invertible map dari complex ke simple distribution. SIGReg enforce simple distribution at output tanpa requirement invertibility → lebih lemah asumsinya, tapi lebih murah komputasi.
- **Contrastive learning**: InfoNCE maximize mutual info antara views. SIGReg alternative — bukan maximize info, tapi enforce **distribution shape** yang secara implisit memastikan info content (karena collapse = low entropy = non-Gaussian di-batch).

### Mengapa Epps-Pulley spesifik?

Paper tidak banyak bahas kenapa Epps-Pulley, tapi beberapa alasan plausible:
- **Differentiable** (important untuk gradient-based training). Integration against smooth weighting function $w(t) = e^{-t^2/(2\lambda^2)}$ menghasilkan smooth gradient.
- **Characteristic function**: robust terhadap heavy-tail, well-defined untuk semua distribusi (Fourier dari density).
- **Computationally cheap**: ECF $\phi_N(t) = \frac{1}{N}\sum_n e^{i t h_n}$ adalah $O(N)$ per evaluation point. Quadrature dengan few knots ($\leq 32$) sudah cukup.
- Alternative seperti Kolmogorov-Smirnov statistic (CDF-based) tidak smooth differentiable, dan Wasserstein distance 1D perlu sorting (less batch-friendly).

## Eksperimen

### Environments (Section 4.1, Figure 5)

- **Push-T** (2D manipulation): push T-blok ke target config. 20k episodes @ 196 steps. Train 10 epochs.
- **OGBench-Cube** (3D): robotic arm grasp cube, place at target. 10k episodes @ 200 steps. Train 10 epochs.
- **TwoRoom** (2D navigation): agent lewat pintu antar dua ruangan. 10k episodes @ 92 steps. Train 10 epochs.
- **Reacher** (DMControl): 2-joint arm ke target 2D. 10k episodes @ 200 steps. Train 10 epochs.

Semua continuous action space, offline dataset, reward-free. Frame resolusi 224×224.

### Planning performance (Section 4.2, Figure 3, 6)

- **Push-T**: LeWM 90% success rate vs DINO-WM 10% (fixed FLOPs, pixel-only). LeWM juga beat PLDM by 18%.
- **OGBench-Cube (fixed FLOPs)**: LeWM ~78% vs DINO-WM ~48%.
- **Full planning time**: LeWM ~0.98s, DINO-WM ~47s → ~48× speedup.
- **TwoRoom**: LeWM **kalah** dari PLDM dan DINO-WM (kemungkinan karena Gaussian-in-high-dim vs low intrinsic dim environment).
- **Reacher**: LeWM kompetitif.

### Physical understanding (Section 5, Table 1, 3, 4)

**Probing Push-T**: linear dan MLP probe dari embedding ke agent location / block location / block angle. LeWM kompetitif dengan DINOv2-backed DINO-WM, mengalahkan PLDM.

**Probing OGBench-Cube (Table 4)**: LeWM match atau outperform PLDM; DINO-WM retain advantage di dinamis/rotational quantities (joint velocity, end-effector yaw) — paper attribute ke pretraining priors DINOv2 dari ~124M images.

**Decoder visualization (Figure 8)**: walaupun reconstruction tidak pernah dipakai saat training, decoder yang dilatih terpisah bisa recover scene dari 192-dim latent. Menunjukkan latent retain sufficient info.

**t-SNE (Figure 9)**: latent Push-T preserving spatial neighborhood dari state grid → embeds dunia's topology.

**Temporal latent path straightening (Section 5.1, Appendix H)**: inspired by neuroscience temporal straightening hypothesis (Hénaff et al. 2019). LeWM latent trajectory become increasingly straight over training **secara emergen** (tanpa regularizer untuk itu); LeWM lebih straight daripada PLDM yang punya explicit temporal smoothness term.

**Violation-of-Expectation (Section 5.2, Figure 10)**: three environment, dua tipe perturbation (visual color change, physical teleport). LeWM menunjukkan **surprise spike** di physical perturbation (significant paired t-test $p < 0.01$), **tidak significant** di visual perturbation saja → model lebih sensitif ke physical violation daripada visual — indikasi model tangkap physical continuity.

### Ablations (Section 4.3, Appendix G, Figure 15, 16)

- **SIGReg parameters** (jumlah projeksi $M \in \{8, 32, 128, 512, 1024\}$, jumlah integration knots $\in \{4, 8, 12, 17, 32\}$) → performa **insensitive**. Hanya $\lambda$ yang effective hyperparam.
- **Embedding dimension** $d \in \{8, 24, 96, 192, 288, 384\}$: performa drop kalau $d < 184$, saturate di atas itu. Threshold mungkin berkorelasi dengan intrinsic dimensionality task.
- **SIGReg weight $\lambda$** (Figure 16): success rate >80% di range $\lambda \in [0.01, 0.2]$, peak di $\lambda \approx 0.09$. Sharp drop di $\lambda = 0.5$ (regularizer menenggelamkan prediction loss).
- **Encoder architecture** (Table 8): ViT-Tiny vs ResNet-18 → **LeWM works with both** → largely encoder-agnostic.
- **Training curves** (Figure 18-19): LeWM loss smooth dan monotonic; PLDM 7-term loss noisy dan non-monotonic → LeWM training **lebih stabil**. SIGReg term drop tajam di early training lalu plateau (latent quick approach Gaussian), prediction loss decrease steady.
- **Training variance across seeds** (Section Appendix G): success rate tinggi & variance rendah across random seeds → reproducible.

### Detailed probing (Appendix F.2, Table 1, 3, 4)

**Push-T (Table 1)** — MLP probe $r \uparrow$ di sebagian besar kuantitas:
| Property | DINO-WM | PLDM | LeWM |
|---|---|---|---|
| Agent Location | 0.999 | 0.993 | 0.998 |
| Block Location | 0.999 | 0.994 | **0.999** |
| Block Angle | 0.995 | 0.972 | 0.990 |

LeWM match DINO-WM (DINOv2 frozen, ~86M params) dengan jauh lebih sedikit parameter.

**OGBench-Cube (Table 4)** — LeWM superior di positional:
| Property | DINO-WM | PLDM | LeWM |
|---|---|---|---|
| Block Position (MLP $r$) | 0.998 | 0.999 | **0.999** |
| End-Effector Position (MLP $r$) | 0.999 | 0.993 | 0.998 |
| Joint Velocity (MLP $r$) | **0.852** | 0.536 | 0.386 |
| End-Effector Yaw (MLP $r$) | **0.917** | 0.117 | 0.213 |

DINO-WM retain advantage di **dinamik & rotational properties** — paper attribute ke pretraining DINOv2 di large natural video dataset (~124M images). Semua metode struggle dengan **block rotation** (quaternion/yaw) → rotational info sulit di-encode di compact latent.

**TwoRoom (Table 3)** — LeWM match PLDM untuk agent position:
| | DINO-WM | PLDM | LeWM |
|---|---|---|---|
| Agent Position (linear $r$) | 0.824 | 0.996 | **0.996** |

Planning gap di TwoRoom **bukan dari kurangnya informasi di latent** (probing sama bagus), tapi dari **dinamika model** atau **planning procedure** itu sendiri. Paper hipotesis: Gaussian prior di high-dim latent tidak cocok untuk low-dim environment.

## Kritik & keterbatasan (paper sendiri + kita)

### Yang paper akui (Section 6, Limitations & Future Work)

1. **Short-horizon planning**. Autoregressive rollout accumulate error. Long-horizon butuh **hierarchical world modeling** — direction masa depan, bukan solved.
2. **Dataset coverage dependence**. Butuh offline trajectory yang cover dinamika environment. Untuk domain dengan data sparse/mahal, ini problematic. Pretraining di large natural video dataset diusulkan sebagai mitigation.
3. **Action labels required**. LeWM butuh action sequence $a_{1:T}$. Banyak domain (video natural, observation-only data) tidak punya ini. Future work: learn future action representation via **inverse dynamics modeling**, potentially reducing kebutuhan action annotations.
4. **SIGReg di environment low intrinsic dim**: paper eksplisit (Section 4.2) bahwa TwoRoom underperformance kemungkinan karena mismatch high-dim Gaussian prior vs low-dim intrinsic data.

### Tambahan dari kita (tidak dibahas paper)

5. **Asumsi unimodal Gaussian**. Multimodal fenomena (contact, bifurkasi) mungkin perlu mixture of Gaussian atau non-Gaussian prior.
6. **Tidak ada latent $z$ di predictor** (variabel latent JEPA klasik untuk multimodality). Predictor di LeWM adalah deterministik $\hat{z}_{t+1} = \text{pred}(z_t, a_t)$. Environment stokastik tidak di-address. LeCun 2022 H-JEPA eksplisit tentang perlunya latent $z$ — LeWM tidak memakainya. Trade-off apa? Paper tidak diskusi.
7. **Belum ada hierarchy** (H-JEPA). LeWM adalah flat JEPA single-level. Untuk long-horizon reasoning butuh ini.
8. **Belum diuji di text**. Semua eksperimen visual + kontrol. Apakah SIGReg + 2-term loss generalize ke text embedding?
9. **Decoder bukan bagian training**: baik untuk claim "reconstruction-free", tapi decoder visualization dipakai untuk argumen representasi informative. Sedikit circular — decoder di-train retrospective.
10. **Single run planning evaluation variance** → paper report ±std across 50 runs tapi tidak cross-seed untuk training stability sepenuhnya. Appendix G sebut retraining with multiple seeds memberi low variance — bagus, tapi tidak banyak detail.

## Relevansi & peluang untuk riset kita

### Yang bisa kita adopsi langsung
- **Framework 2-term loss**: adalah template minimalis yang bisa kita modifikasi. Prediction + distribution regularizer.
- **Cramér–Wold + random projection trick**: generalizable ke domain kita (e.g., text embedding → bisa regularize dengan target distribution apapun).
- **Evaluation suite**: probing + VoE + temporal straightening + t-SNE. Siap pakai sebagai benchmark kalau kita build world model sendiri.
- **Single-GPU feasibility**: ~15M params, L40S. Scale ini reachable untuk eksperimen lokal.

### Titik serang (research opportunities)
1. **Alternative to Gaussian prior**: apa yang terjadi kalau target distribution = **student-t** (heavy-tailed), **mixture**, atau **learned non-parametric**? Ada paper mission: "Beyond Isotropic Gaussian: distribution-matching regularizers for JEPA".
2. **Information-theoretic framework untuk collapse**: LeWM solve empirically + Cramér-Wold. Tapi belum ada kerangka yang **memprediksi** kapan JEPA collapse secara analitik. Apakah bisa kita formalisasi via rate-distortion atau predictive information?
3. **Text-JEPA dengan SIGReg**: bidang user (NLP). Apa encoder (BERT-style? masked? decoder?)? Apa "next-embedding" di text (next sentence? masked span?)? Apa target distribution (Gaussian? atau distribusi discrete-aware seperti von Mises-Fisher di hypersphere)?
4. **Trajectory-level distribution matching**: LeWM SIGReg step-wise. Apa yang terjadi kalau kita regularize **joint trajectory distribution** ke e.g. Gaussian process? Lebih mahal, tapi mungkin menangkap structure dinamis.
5. **Compose dengan latent variable $z$**: kombinasi SIGReg (untuk main embedding) + separate prior untuk $z$ multimodal (VQ/mixture). LeWM tidak melakukannya.
6. **Hierarchical LeWM**: LeWM + H-JEPA. Apa regularizer yang sesuai di setiap level hierarki (apakah semua Gaussian, atau semakin atas makin discrete)?

### Hubungan ke thesis kerja
- Paper ini **menguatkan arm "JEPA bisa di-scale stabil"** dari narasi LeCun. Thesis kita sebelumnya "null hypothesis: LLM cukup" jadi lebih genting — sekarang ada metode JEPA yang benar-benar simple & reproducible.
- Tapi LeWM masih di **vision + kontrol**. Edge kita (NLP) belum tersentuh. Ruang penelitian kita tetap luas.

## Lihat juga

- [JEPA](../concepts/jepa.md)
- [Representation Collapse](../concepts/collapse.md) — khususnya section "Solusi LeWM"
- [VICReg](../concepts/vicreg.md)
- [Gaussian Regularization](../concepts/gaussian-regularization.md)
- [End-to-End JEPA](../concepts/end-to-end-jepa.md)
- [World Model](../concepts/world-model.md)
- [Hierarchical JEPA](../concepts/hierarchical-jepa.md)
- [LeCun 2022 AMI](lecun-2022-path-ami.md)
- Entitas: [LeWM](../entities/lewm.md), [Randall Balestriero](../entities/randall-balestriero.md), [Yann LeCun](../entities/yann-lecun.md)

## Referensi penting yang disebut paper (belum di-ingest)

- Balestriero & LeCun (2025) **LeJEPA** [arXiv:2511.08544] — paper yang introduce SIGReg (reference [25] di LeWM). Kita perlu ingest ini untuk detail mathematical backing.
- Sobal et al. (2022) **PLDM** [arXiv:2211.10831] — JEPA end-to-end dengan VICReg 7-term, baseline utama LeWM.
- Zhou et al. (2025) **DINO-WM** [ICML 2025] — foundation-model-based world model, baseline utama dari sisi frozen-encoder pipeline.
- Ponce, Terver, Hebert, Arbel (2026) **Dual perspectives on non-contrastive SSL** [ICLR 2026] — referensi [17] — theoretical perspective on EMA/SG yang disinggung LeWM sebagai "limited".
- Nam, Le Lidec, Maes, LeCun, Balestriero (2026) **Causal-JEPA** [arXiv:2602.11389] — object-level latent interventions — relevan untuk future direction.
