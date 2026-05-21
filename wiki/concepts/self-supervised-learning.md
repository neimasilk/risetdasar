---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [lecun-2022-path-ami]
tags: [ssl, core]
---

# Self-Supervised Learning (SSL)

## Ringkasan

**SSL** = paradigma training di mana system belajar capture mutual dependencies antara parts of its inputs, tanpa label eksternal. Supervision signal berasal dari struktur internal data.

Definisi LeCun (2022): "training a system to tell us if various parts of its input are consistent with each other."

Given $x$ (observed) dan $y$ (possibly-unobserved), belajar apakah $y$ kompatibel dengan $x$.

## Kenapa SSL central untuk AI

LeCun argumen: mayoritas knowledge yang hewan/manusia punya diperoleh via observasi pasif, bukan label eksplisit. "Cake analogy" LeCun (dari talks-nya):
- Reinforcement learning = ceri di atas kue (sangat kecil, tapi dramatis).
- Supervised learning = frosting (tipis lapisan atas).
- **SSL = kue itu sendiri** (bulk dari intelligence).

## Bentuk SSL

### Pattern completion
Given $x$ (part of input observed), predict/verify $y$ (other part). Contoh:
- Language modeling: predict next word.
- Masked autoencoder (MAE): predict masked pixels.
- Next frame prediction.

### Contrastive / similarity learning
Dua views dari item yang sama harus "dekat", dua items berbeda harus "jauh". Contoh: SimCLR, MoCo, CLIP.

### Generative SSL
Fit a generative model $p(x)$. Contoh: VAE, autoregressive LM, diffusion.

### Predictive / joint-embedding (JEPA family)
Predict representasi $y$ dari representasi $x$. Non-generative. Contoh: BYOL, SimSiam, VICReg, I-JEPA, V-JEPA. Lihat [JEPA](jepa.md).

## Trade-off: input space vs representation space

Pivotal question: di space mana kita rumuskan objective SSL?

| Space | Pro | Con |
|---|---|---|
| **Input space** (generative) | Eksplisit, interpretable, full information | Harus predict semua detail, boros computation, high-dim multi-modality hard |
| **Representation space** (JEPA) | Bisa buang detail irrelevant, efisien | Risiko collapse, harder to evaluate, tidak bisa generate samples |

LeCun strongly prefer representation space (JEPA). Tapi argumen ini belum settled empirically di semua domain.

## Rumusan EBM untuk SSL

Rumusan paling umum: SSL = belajar scalar compatibility function $F_w(x, y)$ yang low kalau $x,y$ consistent. Ini adalah [Energy-Based Model](energy-based-models.md). 

Inference: $\hat{y} = \arg\min_y F_w(x, y)$.

## SSL dan bahasa (NLP)

LLM modern = SSL generative di token space. Secara framing, ini adalah SSL (supervision-nya next-token prediction, tidak butuh label eksternal).

**Pertanyaan penting untuk bidang user**: apakah rumusan SSL non-generative (JEPA-style) di-text bisa jadi jalan alternatif? Apa analogi "patch masking" untuk bahasa di representation space?

Masked LM (BERT) sudah close dengan SSL non-autoregressive, tapi dia generative (predict token id). JEPA-text akan predict embedding, bukan token.

## Lihat juga

- [Energy-Based Models](energy-based-models.md)
- [JEPA](jepa.md)
- [Representation Collapse](collapse.md)
- [LeCun 2022 AMI](../sources/lecun-2022-path-ami.md)
