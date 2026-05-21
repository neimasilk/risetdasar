---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [i-jepa]
tags: [masking, ssl, inductive-bias]
---

# Multi-Block Masking

## Definisi

Strategi masking yang diperkenalkan di [I-JEPA](../sources/i-jepa.md) (Assran et al. 2023) untuk memandu JEPA mempelajari representasi semantik. Bukan per-patch random masking, bukan block tunggal, tapi **beberapa target block besar + satu context block besar**.

## Parameter default (I-JEPA)

- **Target blocks**: $M = 4$
- Target block scale: $(0.15, 0.2)$ dari luas gambar
- Target block aspect ratio: $(0.75, 1.5)$
- **Context block**: scale $(0.85, 1.0)$, unit aspect
- Overlap: region context yang overlap target di-eliminate

## Bukti empiris (ablation Table 6, 1% ImageNet-1K, ViT-B/16)

| Strategi | Top-1 |
|---|---|
| **Multi-block (I-JEPA)** | **54.2** |
| Rasterized (quadrant) | 15.5 |
| Block (single) | 20.2 |
| Random patches | 17.6 |

Selisih **3×+** membuktikan bahwa "bentuk" masking bukan detail — ia adalah inductive bias yang menentukan apakah representasi jadi semantik atau low-level.

## Intuisi

- Target block harus cukup **besar** agar memuat struktur semantik (object part, texture region), bukan cuma edge lokal.
- Target block harus **multiple** agar signal gradient kaya (ablation Table 10: 1→9%, 4→54.2%).
- Context block harus **informatif dan tersebar** — hanya blok kecil → tidak cukup.

## Generalisasi (spekulatif)

**Klaim saya (bukan dari paper):** ide "multi-block structural masking" bisa diterapkan di:
- **Text**: multi-span masking ala SpanBERT, tapi predict **di representation space** (beda dari SpanBERT yang generative di token space). Kandidat unit: span 15-30 token, 2-4 span per dokumen.
- **Audio**: multi-segment masking di waveform/mel-spec.
- **Video**: multi-cuboid masking (sudah di V-JEPA 2 sebagian).
- **Graph**: multi-subgraph masking.

Belum ada studi sistematis. Ini angle riset.

## Lihat juga

- [I-JEPA](../sources/i-jepa.md)
- [Masked Image Modeling](masked-image-modeling.md)
- [JEPA](jepa.md)
