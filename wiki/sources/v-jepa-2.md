---
type: source
created: 2026-04-23
updated: 2026-04-23
sources: [lecun-2022-path-ami, i-jepa]
tags: [jepa, world-model, video, robotics, planning]
authors: [Mahmoud Assran, Adrien Bardes, Quentin Garrido, Nicolas Ballas, Michael Rabbat, Yann LeCun (et al., FAIR)]
year: 2025
venue: arXiv (Meta AI)
url: https://arxiv.org/abs/2506.09985
code: https://github.com/facebookresearch/vjepa2
status: ingested-partial (pages 1-20+, paper panjang)
---

# V-JEPA 2 — Self-Supervised Video Models Enable Understanding, Prediction and Planning

## Ringkasan

Ekstensi skala-besar JEPA ke video, di-post-training jadi **action-conditioned world model** (V-JEPA 2-AC) untuk zero-shot robot planning. Dua stage:

1. **Action-free SSL pretraining**: encoder (ViT sampai 1B param) dilatih mask-denoising di representation space pada VideoMix22M (22M sampel, >1M jam video internet + ImageNet).
2. **Action-conditioned post-training**: encoder dibekukan; latent predictor baru (~300M) dilatih predict frame berikutnya conditioned pada (action, end-effector pose) dari Droid — hanya **62 jam** robot video unlabeled.

Hasil: SOTA motion understanding (SSv2 77.3), action anticipation (EK100 recall@5 39.7, +44% vs PlausiVL), video QA 8B tier (PerceptionTest 84.0, TempCompass 76.9), dan **zero-shot deployment di Franka arm di 2 lab berbeda** untuk pick-&-place tanpa training di robot target.

Paper ini adalah **instansiasi konkret paling matang dari program "learn world model from observation, then plan"** yang dicetuskan LeCun 2022.

## Kontribusi utama

1. **Multi-stage training pipeline** — SSL stage besar + AC stage kecil. Encoder frozen di stage 2 → cegah catastrophic forgetting.
2. **4 scaling ingredients** yang angkat avg accuracy 84.2 → 88.2 (+4.0):
   - Data scaling (2M → 22M video).
   - Model scaling (300M → 1B, ViT-L → ViT-g).
   - Longer training (90K → 252K iter via warmup-constant-decay, bukan cosine).
   - Higher resolution + longer clips (16 fr @ 256 → 64 fr @ 384) via **progressive resolution training** (8.4× GPU-time reduction).
3. **3D-RoPE** menggantikan sincos absolute pos embed — stabilkan training skala besar.
4. **Zero-shot robot planning** via MPC + Cross-Entropy Method: minimize $L_1$ antara predicted embedding dan goal embedding — **energy minimization di latent space**, persis framing EBM LeCun.
5. **Alignment ke LLM tanpa language supervision**: V-JEPA 2 ViT-g384 + Llama 3.1 8B = SOTA 8B video QA — encoder yang **tidak pernah disupervisi bahasa** tetap bisa bridge ke LLM. Menantang wisdom CLIP/SigLIP.

## Arsitektur

### V-JEPA 2 (pretraining)
- Encoder $E_\theta$: ViT (L=300M, H=600M, g=1B). Predictor $P_\phi$: ViT-small (22M).
- Patchify video jadi tubelet 2×16×16 (T×H×W).
- **Objective (eq. 1)**: $\min \|P_\phi(\Delta_y, E_\theta(x)) - \text{sg}(E_{\bar\theta}(y))\|_1$
  - $x$ = masked view, $y$ = full video.
  - $\Delta_y$ = learnable mask token menunjuk lokasi patch yang di-drop.
  - sg = stop-gradient; $E_{\bar\theta}$ = EMA encoder.
- Loss hanya di patch yang di-mask. 3D-RoPE untuk positional encoding spatiotemporal.

### V-JEPA 2-AC (action-conditioned post-training)
- Encoder frozen; predictor baru 300M transformer, 24 layer, 16 heads, 1024-dim, GELU.
- Input per frame: (action $a_k$ 7-DoF, end-effector $s_k$ 7-D, feature map $z_k \in \mathbb{R}^{16 \times 16 \times 1408}$).
- Block-causal attention: patch di $t$ attend hanya ke (action, pose, patches) di $t$ dan sebelumnya.
- Loss (eq. 2, 4): teacher-forcing L1 + 2-step rollout L1.

### Planning (eq. 5)
$$E(\hat{a}_{1:T}; z_k, s_k, z_g) = \|P(\hat{a}_{1:T}; s_k, z_k) - z_g\|_1$$
$$a^* = \arg\min_a E(\cdot)$$
- Optimizer: CEM, 800 samples, 10 refinement iter.
- ~16 detik/action di RTX 4090 (vs ~4 menit Cosmos pixel-space).

## Dataset

### Pretraining: VideoMix22M
| Sumber | Samples | Jam |
|---|---|---|
| SSv2 | 168K | 168 |
| Kinetics 400/600/700 | 733K | 614 |
| HowTo100M | 1.1M | 134K |
| YT-Temporal-1B (curated) | 19M | 1.6M |
| ImageNet | 1M | – |

YT1B curation: scene extraction + cluster retrieval ke target distribusi. **Tanpa supervisi bahasa.**

### Post-training: Droid (62 jam)
Franka Panda teleoperated, table-top exo camera. 23K trajectory (success + failure). Klip 4 detik, 16 frame @ 4 fps. **Unlabeled**: no reward, no task label.

## Eksperimen

### Understanding (frozen attentive probe, ViT-g384)
| Benchmark | Score |
|---|---|
| SSv2 (motion) | **77.3** top-1 |
| Diving-48 | 90.2 |
| K400 (appearance) | 87.3 |
| IN1K | 85.1 |
| **Avg 6 tasks** | **88.2** |

Outperform DINOv2, SigLIP2, PE-core-G, InternVideo2, VideoMAEv2 di motion.

### Action anticipation (EK100)
- PlausiVL (SOTA sebelumnya, 8B): action recall@5 27.6.
- V-JEPA 2 ViT-L (300M): **32.7**.
- V-JEPA 2 ViT-g384 (1B): **39.7** (+44% relatif).

### Zero-shot Franka planning (10 trials, 2 lab berbeda, NOT di Droid)
| Method | Reach | Grasp Cup | Pick-&-Place Cup |
|---|---|---|---|
| Octo (VLA, fine-tuned on Droid) | 100% | 15% | 15% |
| Cosmos (latent diffusion) | 80% | 0% | 0% |
| **V-JEPA 2-AC** | **100%** | **65%** | **80%** |

Cosmos butuh ~4 min/action; V-JEPA 2-AC 16s. **Energy landscape untuk reach task locally convex** (Figure 9) — empirical evidence untuk EBM minimization via CEM.

### Video QA + Llama 3.1 8B alignment
| Benchmark | V-JEPA 2 ViT-g384 + Llama 3.1 8B |
|---|---|
| PerceptionTest | **84.0** |
| MVP | **44.5** |
| TempCompass | **76.9** |
| TemporalBench | **36.7** |

Outperform InternVL 2.5, Qwen2VL, Qwen2.5VL, PLM-8B di kebanyakan task temporal.

## Klaim robot planning zero-shot

> "Without training on any additional data from robots in our labs, and without any task-specific training or reward, the model successfully handles prehensile manipulation tasks."

Klaim kuat: (i) encoder tidak lihat Franka target; (ii) predictor hanya 62 jam Droid; (iii) planner = L1 minimization di embedding. Ini realisasi **Mode-2** (deliberative) konkret dari arsitektur LeCun 2022.

## Kritik / keterbatasan

### Diakui paper (Section 4.3 & 9)
1. **Sensitivity camera position**: penulis manual coba beberapa posisi kamera → hyperparameter tersembunyi.
2. **Long-horizon planning**: error autoregressive menumpuk; pick-&-place butuh 3 sub-goal image manual.
3. **Goal = image only**. Tidak ada interface bahasa untuk specify goal.
4. **Scale modest**: 1B encoder; scaling law di atas itu belum diselidiki.

### Kritik saya
5. Droid = Franka + 2-finger + table-top. Generalisasi ke morfologi lain (humanoid, dexterous hand) belum didemo.
6. 16s/action = tidak real-time. Reactive control butuh distillation predictor ke policy.
7. 10 trial/task — bar statistik tipis.
8. Tidak ada komparasi dengan H-JEPA. V-JEPA 2 masih flat — belum multi-scale abstraction (meskipun LeCun 2022 argumen H-JEPA prasyarat untuk long-horizon).
9. Tidak ada ablation "end-to-end predictor+encoder vs stage-wise frozen". Choice arsitektur penting tapi tidak diinterogasi.

## Relevansi untuk riset kita

### Yang bisa dipinjam langsung
- **Stage-wise training** (SSL besar observasi + AC kecil action) = cetak-biru ekonomis. Untuk text: SSL pada corpus besar tanpa label + predictor kecil AC pada data behavior (tool call, edit trajectory).
- **Planning = energy minimization di latent space** via CEM. Bisa adaptasi ke text JEPA (action = token sequence / tool call, search di embedding).
- **Frozen encoder + small predictor** = modular; re-use lintas task.

### Yang bisa diserang/extend
- **Hierarchical JEPA**: masih kosong di V-JEPA 2. Paper eksplisit sebut "promising direction" — gap yang terbuka.
- **Language-grounded goal di AC-JEPA**: belum ada. Thesis bisa masuk di sini.
- **Text JEPA**: belum ada yang matang. Objective mask-denoising di representation space di-port ke sequence modeling → "T-JEPA" predict embedding masked span.
- **Reactive policy via distillation**: amortize CEM planning ke feed-forward policy untuk real-time.

### Koneksi NLP/text
- Paper menantang asumsi representasi bahasa-first (Table 6): encoder non-linguistic bisa outperform CLIP-style setelah alignment minor. Hint: pretraining tanpa supervisi label (apapun) bisa route untuk language model — paper ini tidak test ide itu untuk text-only.

## Lihat juga

- [JEPA](../concepts/jepa.md)
- [World Model](../concepts/world-model.md)
- [Action-Conditioned JEPA](../concepts/action-conditioned-jepa.md)
- [Latent Planning](../concepts/latent-planning.md)
- [Mode-1 vs Mode-2](../concepts/mode-1-mode-2.md)
- [Hierarchical JEPA](../concepts/hierarchical-jepa.md)
- [V-JEPA 2 model card](../entities/v-jepa-2.md)
- [Meta FAIR](../entities/meta-fair.md)
- [I-JEPA](i-jepa.md)
- [LeCun 2022 AMI](lecun-2022-path-ami.md)
