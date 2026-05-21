---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [i-jepa]
tags: [ssl, vision, pretraining]
---

# Masked Image Modeling (MIM)

Keluarga metode SSL untuk citra di mana sebagian patch/token input di-mask, lalu model dilatih untuk merekonstruksi atau memprediksi konten yang di-mask. Analog dengan MLM (BERT) untuk vision.

## Varian utama

| Metode | Target | Space |
|---|---|---|
| MAE (He et al. 2022) | Raw pixels | Pixel space |
| BEiT (Bao et al. 2021) | Discrete visual tokens (dVAE) | Token space |
| SimMIM (Xie et al. 2021) | Raw pixels | Pixel space |
| CAE (Chen et al. 2022) | Features + alignment | Feature space |
| data2vec (Baevski et al. 2022) | EMA target encoder output | Representation space |
| [I-JEPA](../sources/i-jepa.md) | EMA target encoder output, block-level | Representation space |

## Axis desain penting

1. **Target space**: pixel / discrete token / learned representation. I-JEPA menunjukkan **representation space > pixel space** untuk linear probe semantic (Table 7: 66.9 vs 40.7).
2. **Mask granularity**: per-patch random (MAE, BEiT, SimMIM) vs block-based (I-JEPA multi-block). I-JEPA ablation: multi-block 54.2 vs random 17.6.
3. **Target source**: frozen tokenizer (BEiT) vs online target encoder (data2vec, I-JEPA) vs raw input (MAE). Online EMA dominan di 2023+.
4. **Masking location**: di input (semua kecuali I-JEPA) vs di **output target-encoder** (I-JEPA). Table 11: 67.3 vs 56.1.

## Trade-off umum

- Pixel-space MIM: kuat di fine-tuning, lemah di off-the-shelf linear probe.
- Representation-space MIM: kuat di linear probe, overhead compute target encoder.
- Token-space MIM: butuh pre-trained tokenizer (extra step); performance bergantung tokenizer.

## Analog untuk NLP

Text-MIM = MLM (BERT, RoBERTa, ELECTRA). Semua masih "masking-at-input, predict-in-token-space". Analog JEPA-style **"masking-at-output, predict-in-representation-space" untuk text belum ada paper matang** — ruang kosong yang langsung kelihatan dari I-JEPA.

## Lihat juga

- [I-JEPA](../sources/i-jepa.md)
- [JEPA](jepa.md)
- [Target Encoder EMA](target-encoder-ema.md)
- [Multi-Block Masking](multi-block-masking.md)
