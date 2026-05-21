---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [v-jepa-2, lecun-2022-path-ami]
tags: [world-model, planning, ebm, robotics]
---

# Latent-space Planning

## Definisi

Planning di mana sekuens action dioptimasi dengan meminimalkan energy function yang bekerja pada **embedding / representation** — bukan pada pixel / reconstructed state. Formulasi umum:
$$a^*_{1:T} = \arg\min_a \|P(a_{1:T}; z_0, s_0) - z_{\text{goal}}\|$$

dengan $P$ = action-conditioned predictor, $z$ = learned representation, goal dispesifikasi lewat image atau language yang juga di-encode ke latent yang sama.

## Kontras dengan alternatif

| Pendekatan | State space | Compute/action | Fidelity eval |
|---|---|---|---|
| **Latent planning** (V-JEPA 2-AC, DINO-WM) | Learned representation | Detik | di embedding |
| Pixel-space generative (Cosmos, GAIA-1) | Raw video | Menit | Visual quality |
| Behavior cloning (Octo, π0, OpenVLA) | Policy direct | – (tidak planning) | Success rate |

**V-JEPA 2-AC vs Cosmos**: ~15× lebih cepat per action (16s vs 4min) dan success rate lebih tinggi di Franka manipulation. Alasan: (i) tidak perlu render pixel, (ii) representation sudah abstract → buang detail tidak-prediktabel (daun, texture — ignored by design).

## Optimizer

- **CEM (Cross-Entropy Method)**: gradient-free, robust, paralel. Default di V-JEPA 2-AC.
- **Gradient-based**: possible karena predictor differentiable. Belum demo real robot.
- **Policy distillation**: train feed-forward policy pada imagination world model untuk amortize cost (future work).

## Kelebihan konseptual

- **Ignore unpredictable details** (argumen LeCun: pretraining generatif di pixel habiskan kapasitas untuk detail tidak berguna).
- **Energy landscape smooth + locally convex** untuk reach task (Figure 9 V-JEPA 2 paper) — cocok untuk optimisasi.
- **Murah secara inference**.

## Keterbatasan

- Quality of planning **bounded by quality of representation**. Kalau encoder tidak encode info relevan → planner tidak bisa recover.
- **Long-horizon**: error autoregressive menumpuk; butuh sub-goal decomposition manual.
- **Goal representation harus kompatibel** (image goal paling natural; language goal = gap).

## Relevansi tesis

Latent planning = mekanisme **Mode-2 deliberation** paling operasional saat ini dalam JEPA paradigm. Untuk riset text/NLP, ini kerangka untuk berpikir tentang **reasoning sebagai search di embedding space** alih-alih search di token space — sebuah alternatif untuk chain-of-thought yang dominan di LLM.

## Lihat juga

- [V-JEPA 2](../sources/v-jepa-2.md)
- [Action-Conditioned JEPA](action-conditioned-jepa.md)
- [World Model](world-model.md)
- [Energy-Based Models](energy-based-models.md)
- [Mode-1 vs Mode-2](mode-1-mode-2.md)
