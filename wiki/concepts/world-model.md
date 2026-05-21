---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [lecun-2022-path-ami]
tags: [world-model, core, planning]
---

# World Model

## Ringkasan

**World model** = model internal dari bagaimana dunia bekerja, yang bisa digunakan agent untuk memprediksi konsekuensi aksi, mengisi informasi yang hilang, dan melakukan planning di ruang imajinasi sebelum bertindak di dunia nyata.

Terminologi ini diambil oleh LeCun dari psikologi (Craik, 1943) dan optimal control ("forward model" di model-predictive control sejak 1950-an).

## Definisi operasional (LeCun 2022)

World model di arsitektur AMI adalah **predictor** di atas representasi state:

$$s[t+1] = \text{Pred}(s[t], a[t], z)$$

Di mana:
- $s[t]$ = representasi state dunia saat ini (dari modul Perception).
- $a[t]$ = aksi yang diusulkan actor.
- $z$ = latent variable yang menangkap info tidak-prediktabel dari $s[t], a[t]$ saja.

World model harus bisa:
1. **Estimate missing information** — fill-in percept yang incomplete.
2. **Predict plausible future states** — dari proposed action sequence.
3. **Represent multiple plausible predictions** — dunia tidak deterministic; butuh cara represent distribusi (via latent $z$).

## Dua jenis: generative vs joint-embedding

### Generative world model
Prediksi langsung di ruang input (pixel untuk video, byte untuk audio, token untuk text). Ini framing yang paling umum dipakai sebelum JEPA. Problem utamanya: **harus prediksi setiap detail**, termasuk yang irrelevant/impossible to predict.

Contoh: Dreamer (Hafner et al.), World Models (Ha & Schmidhuber), generative video models.

### Joint-embedding predictive (JEPA)
Prediksi di **representation space**, bukan input space. Encoder bebas buang detail irrelevant. Ini yang LeCun advocate — lihat [JEPA](jepa.md).

## Mengapa world model penting

Argumen LeCun: hewan/manusia sample-efficient karena mereka punya world model yang extensive. Remaja belajar nyetir ~20 jam, bukan karena jagoan RL, tapi karena sudah punya intuitive physics dari dekade observasi dunia.

Implikasi untuk AI: **rute paling menjanjikan bukan scale-up RL atau scale-up LLM, tapi belajar world model yang kaya dari observasi.**

## Peran dalam planning (Mode-2)

Mode-2 perception-action cycle:
1. Perception → $s[0]$.
2. Actor propose action sequence $a[0], \ldots, a[T]$.
3. World model unroll: $s[1], \ldots, s[T]$.
4. Cost module: $F(x) = \sum_t C(s[t])$.
5. Gradient descent (atau search) on actions → minimize $F$.
6. Execute first action, observe, re-plan.

Ini adalah **model-predictive control dengan receding horizon** — classic optimal control, tapi world model & cost-nya dipelajari bukan di-hand-craft.

## Konfigurabilitas (hipotesis LeCun)

Hipotesis berani: otak hewan punya **satu world model engine** yang dikonfigurasi ulang untuk tugas berbeda oleh configurator module. Ini bikin knowledge tentang dunia bisa dishare lintas task — "reasoning by analogy".

Alternatif (yang LeCun rejects): satu world model terpisah per task.

## Pertanyaan terbuka

- Apa skala minimum untuk world model yang useful?
- Bagaimana training data collected? Passive observation cukup, atau butuh active agency?
- Bagaimana konfigurator learn men-decompose task jadi world-model-configuration?

## Referensi

- [LeCun 2022 AMI](../sources/lecun-2022-path-ami.md) — rumusan formal.
- Craik 1943 (psikologi klasik) — asal istilah.
- Ha & Schmidhuber 2018, Hafner et al. 2018/2020 — instansiasi model-based RL.

---

_Halaman ini akan di-update ketika paper turunan (V-JEPA 2, LeWM) di-ingest._
