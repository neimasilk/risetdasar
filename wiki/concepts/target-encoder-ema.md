---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [i-jepa, v-jepa-2]
tags: [ssl, training-technique, collapse-prevention]
---

# Target Encoder dengan EMA

## Definisi

Teknik SSL di mana satu cabang jaringan (target encoder $f_{\bar\theta}$) **tidak di-update via gradient**, melainkan sebagai EMA dari cabang lain (online/context encoder $f_\theta$):

$$\bar\theta_{t+1} = \tau \bar\theta_t + (1 - \tau) \theta_{t+1}$$

dengan $\tau \in [0, 1]$ mendekati 1 (typical 0.99-0.999).

## Sejarah singkat

- **Mean Teachers** (Tarvainen & Valpola 2017) — awal EMA teacher untuk semi-supervised.
- **MoCo** (He et al. 2020) — EMA momentum encoder untuk contrastive.
- **BYOL** (Grill et al. 2020) — EMA target untuk non-contrastive. Bukti pertama: asimetri + EMA saja bisa cegah collapse.
- **DINO** (Caron et al. 2021) — EMA + centering + sharpening untuk ViT.
- **data2vec** (Baevski et al. 2022) — EMA target dengan layer-averaged representation.
- **I-JEPA** (Assran et al. 2023) — EMA target dengan patch-level prediction di blocks.
- **V-JEPA 2** (Assran et al. 2025) — EMA target video, 1B param.

## Peran di JEPA family

Paper I-JEPA klaim EMA target-encoder "proven essential for training JEAs with Vision Transformers". Schedule momentum: 0.996 → 1.0 linear. Target encoder tidak pernah menerima gradient.

V-JEPA 2 sama. Semua JEPA "era standar" (2020-2025) pakai EMA.

## Mengapa mencegah collapse? (teori vs praktek)

Secara teoretis **belum fully understood**. Tian et al. (2021, ICML) memberikan analisis BYOL dalam setting simplifikasi — intinya, dynamics EMA + predictor menciptakan eigenspace non-degenerate selama momentum tinggi. Untuk I-JEPA klaim ini belum divalidasi dengan spectral analysis.

## Status paska LeWM (2026)

LeWM (Maes et al. Mar 2026) — lihat [source](../sources/lewm.md) — menunjukkan EMA **tidak wajib**: distribution-matching regularizer (SIGReg) cukup. Ini geser frontier:
- Sebelum LeWM: JEPA ≡ EMA target (folk wisdom).
- Setelah LeWM: JEPA bisa **symmetric, end-to-end, no target network**.

Konsekuensi: EMA adalah **salah satu** cara prevent collapse, bukan satu-satunya. Trade-off EMA vs SIGReg vs VICReg vs frozen-foundation adalah open question empiris.

## Trade-off

- **Pro**: no negatives, no explicit variance regularizer, simple implementation.
- **Con**: compute overhead (~1 forward ekstra/step), sensitivitas ke momentum schedule, diagnostic collapse tidak principled.

## Lihat juga

- [Collapse](collapse.md)
- [JEPA](jepa.md)
- [I-JEPA](../sources/i-jepa.md)
- [V-JEPA 2](../sources/v-jepa-2.md)
- [LeWM](../sources/lewm.md) — alternatif tanpa EMA
