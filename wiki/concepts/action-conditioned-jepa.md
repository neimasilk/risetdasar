---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [v-jepa-2, lecun-2022-path-ami]
tags: [jepa, world-model, robotics, planning]
---

# Action-Conditioned JEPA

## Definisi

Varian JEPA di mana predictor tidak hanya memprediksi representasi masa depan dari context, tapi **juga dikondisikan pada action sequence** $a_k$ dan proprioceptive state $s_k$. Formulasi umum:
$$P_\phi(z_{k+1} \mid z_{\leq k}, a_{\leq k}, s_{\leq k})$$
dengan block-causal attention (patch di $t$ attend hanya ke info $\leq t$).

## Mengapa stage-wise (SSL → AC)

Biasanya dilatih **dua tahap**:
1. **Observational pretraining** (action-free, frozen-encoder-eventually) pada data besar.
2. **Action-conditioned post-training** pada data interaksi kecil (embodied demonstrations, *unlabeled* dalam arti tanpa reward/task/success).

Alasan:
- Data observasi (video internet) tersedia dalam skala **juta-jam**; data interaksi robot jauh lebih mahal (puluhan jam).
- Freezing encoder stage 2 cegah catastrophic forgetting dari representasi yang kaya.
- Compute efficiency: predictor kecil (~300M di V-JEPA 2) cukup.

## Instansiasi konkret

- **V-JEPA 2-AC** (Assran et al. 2025) — 1B ViT-g encoder + 300M transformer predictor. Dilatih pada 62 jam Droid (Franka Panda teleoperated). Deploy zero-shot ke Franka arm di 2 lab lain via planning.
- **DINO-WM** (Zhou/LeCun/Pinto 2024) — prekursor dengan DINOv2 frozen encoder. Skala lebih kecil.

## Koneksi ke World Model & Planning

Action-conditioned JEPA = **instansiasi praktis world model** yang bisa digunakan dalam MPC loop. Energy untuk planning:
$$E(a_{1:T}) = \|P(a_{1:T} \mid z_0, s_0) - z_{\text{goal}}\|_1$$
Minimisasi via CEM (gradient-free) atau gradient (karena predictor differentiable — belum demo di real robot).

## Keterbatasan

- **Long-horizon error accumulation** di autoregressive rollout. V-JEPA 2-AC butuh 3 sub-goal image manual untuk pick-&-place.
- **Multi-modal goal specification**: image-only di V-JEPA 2. Language-grounded goal = research gap.
- **Generalisasi lintas morfologi**: V-JEPA 2-AC terikat Franka + 2-finger gripper + table-top exo camera. Humanoid/dexterous hand belum didemo.
- **Quasi-deterministic assumption**: deterministic predictor underfit environment stokastik dengan multiple plausible futures.

## Relevansi untuk text/NLP (spekulatif)

**Klaim saya (bukan dari paper V-JEPA 2):** analog action-conditioned di text — predictor memprediksi embedding next-state dokumen/konteks diberi "action" berupa:
- Tool call (code execution, API call).
- Edit intervention (diff, refactor).
- Token generation dengan plan di embedding space.

Domain terbuka. Belum ada paper matang.

## Lihat juga

- [V-JEPA 2](../sources/v-jepa-2.md)
- [World Model](world-model.md)
- [Latent Planning](latent-planning.md)
- [Mode-1 vs Mode-2](mode-1-mode-2.md)
