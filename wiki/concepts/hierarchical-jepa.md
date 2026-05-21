---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [lecun-2022-path-ami]
tags: [jepa, hierarchy, planning]
---

# Hierarchical JEPA (H-JEPA)

## Ringkasan

**H-JEPA** = stack of JEPAs di multiple levels of abstraction. Level bawah prediksi pendek-pendek + detail. Level atas prediksi panjang + abstrak. LeCun argue ini essential untuk planning di skala waktu yang bervariasi.

## Arsitektur (Figure 15 LeCun 2022)

```
Level 2 (abstract, long-term):
  s2[0] ── Enc2 ── Pred2(z2) ── s2[1], s2[2] ...
                                  ↑ R2(z2) regularizer

Level 1 (concrete, short-term):
  x0 ── Enc1 ── s1[0] ── Pred1(z1) ── s1[1], s1[2], ...
                                  ↑ R1(z1) regularizer
```

Encoder level 2 mengambil representasi level 1 sebagai input. Abstract representations ignore detail yang susah prediksi jangka panjang.

**Insight**: arsitektur ini **bertahan hanya karena JEPA non-generative**. Kalau dia generative, tiap level akan dipaksa reconstruct detail — tidak bisa abstract. JEPA bebas buang detail lewat encoder.

LeCun explicit: "generative latent-variable models are **not capable** of eliminating irrelevant details." Ini alasan dia against generative architectures.

## Training

- **Level-wise**: train Level 1 dulu sampai stabil, freeze, lalu train Level 2 di atas.
- **Joint / global**: train all levels end-to-end dengan loss di setiap level.

Paper tidak prescribe; keduanya feasible.

## Hierarchical planning (Section 4.7)

Menggunakan H-JEPA untuk Mode-2 planning di multiple time scales:

```
         [high-level cost]
              ↓
  Level 2 actor → a2[t] = "subgoal"
              ↓ 
  Level 1 actor → a1[t] = primitive actions
              ↓
       effectors
```

**"Action" di level atas ≠ aksi primitive**. Ia adalah *kondisi yang harus dipenuhi di level bawah*. Contoh level 2: "be at train station at 8am". Level 1: urutan gerakan walking, opening doors, etc.

### Optimasi: top-down greedy vs joint
- **Top-down greedy**: level 2 infer dulu, pass subgoals ke level 1 yang execute.
- **Joint**: optimize semua level simultan — lebih baik, lebih mahal.

## Koneksi ke control theory

LeCun draw paralel ke **servomechanism** klasik: action level atas = target state level bawah. Level bawah = closed-loop controller yang minimize distance ke target.

Ini bukan ide baru — hierarchical RL, options framework (Sutton 1999), feudal networks. Yang baru: **hierarchy learned end-to-end dari data via JEPA**, tidak di-hand-craft.

## Uncertainty handling

Di planning probabilistic, tiap level punya latent $z^{(k)}[t]$ yang sampled dari distribusi yang diparametrize regularizer $R_k$. Multiple trajectories explored.

Tapi: trajectories grow exponentially (branching factor $k^t$). Butuh directed search / pruning (MCTS-style).

## Relevansi untuk riset

- **H-JEPA + language**: kalau abstraksi tingkat tinggi bisa di-anchor ke bahasa, ini jembatan menarik antara LLM dan JEPA. Bahasa sebagai "subgoal language" antar level.
- **Empirical results**: belum banyak. Paper sketsakan, tapi implementasi konkret masih terbatas (V-JEPA 2 mulai gerakan ke arah ini).
- **Depth of hierarchy**: paper stop di 2 level. Bisa deeper? Diminishing returns?

## Pertanyaan terbuka

- Cara otomatis mendeteksi berapa level hierarki yang sesuai untuk domain?
- Apakah level atas harus discrete/symbolic untuk cocok dengan language?
- Bagaimana level atas and level bawah di-synchronize secara temporal? (Level atas prediksi per menit, level bawah per ms?)

## Lihat juga

- [JEPA](jepa.md)
- [World Model](world-model.md)
- [Mode-1 vs Mode-2](mode-1-mode-2.md)
- [LeCun 2022 AMI](../sources/lecun-2022-path-ami.md) — Section 4.6-4.7
