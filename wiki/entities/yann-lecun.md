---
type: entity
created: 2026-04-23
updated: 2026-04-23
sources: [lecun-2022-path-ami, lewm]
tags: [person, godfather, ami]
---

# Yann LeCun

## Profil singkat

- Turing Award 2018 (bersama Bengio, Hinton) untuk deep learning.
- Mantan Chief AI Scientist Meta FAIR (sampai akhir 2025).
- Courant Institute, NYU — professor.
- Pendiri **AMI Labs** (Paris, late 2025) setelah keluar dari Meta. AMI Labs fokus world models (non-LLM); raise $1.03B @ $3.5B valuasi Maret 2026.

## Thesis utama

**LLM/autoregressive bukan jalan ke AGI**. Alasan teknis (dari [LeCun 2022 AMI](../sources/lecun-2022-path-ami.md)):

1. **No world model**: LLM tidak punya model fisika/sebab-akibat yang koheren. Output "plausible next token", bukan reasoning via simulasi mental.
2. **No planning**: autoregressive decode adalah Mode-1 murni, tidak ada Mode-2 deliberate planning.
3. **No hierarchy**: flat token-level prediction, tidak ada abstraksi multi-skala.
4. **Generative di token space**: boros prediksi detail (pilihan kata eksak), padahal banyak ekspresi equivalent. "A cat can do more than any LLM" (quote LeCun).
5. **Sample inefficient**: human learn dengan paparan kecil; LLM butuh triliunan token.

Alternatif dia: **JEPA + world model + hierarchical planning + intrinsic cost** (lihat AMI architecture di LeCun 2022).

## Kontribusi seminal (pre-JEPA)

- **CNN / LeNet** (1980s-90s) — convolutional neural networks, applied to digit recognition.
- **Backpropagation** (kontribusi ke practical application).
- **Energy-based learning framework** (2006 tutorial — menunggu ingest).
- **DrLIM, contrastive learning** (2006).

## Kontribusi JEPA era

- **[LeCun 2022 — A Path Towards AMI](../sources/lecun-2022-path-ami.md)** — position paper, blueprint arsitektur.
- Mentor/advisor untuk I-JEPA (Assran et al. 2023), V-JEPA (2024), V-JEPA 2 (2025).
- **[LeWM / LeWorldModel](../sources/lewm.md)** (Maes, Le Lidec, Scieur, LeCun, Balestriero, Mar 2026) — end-to-end JEPA dari pixel tanpa stop-grad/EMA. Konfirmasi empiris claim 2022 bahwa JEPA bisa simple & stable.
- **LeJEPA** (Balestriero & LeCun 2025) — originator SIGReg regularizer (belum di-ingest).

## Gaya argumen & kritik

- Sering berseberangan dengan "LLM maksimalis" (Altman, Kurzweil tradition).
- Sangat vokal di Twitter/X — kontroversial bagi komunitas LLM.
- Gaya: konfrontatif tapi prinsipnya jelas, selalu kembalikan ke **first principles** (EBM, information theory, cognitive science).

## Kolaborator & jejaring

- Mahmoud Assran (I-JEPA, V-JEPA).
- Nicolas Ballas (V-JEPA).
- Adrien Bardes (VICReg).
- Jean Ponce, David Lopez-Paz, Nicolas Carion — alumni FAIR/NYU.

## Hubungan dengan riset kita

LeCun adalah **seed inspiration, bukan dogma** (lihat [feedback_framing](../../../memory/... NA di wiki)). Kita ambil:
- Framework EBM & JEPA sebagai starting point.
- Cara berpikir non-generative, representation-centric.

Kita **tidak terikat** untuk:
- Setuju bahwa LLM adalah jalan buntu. Bisa saja hybrid terbaik.
- Stay di arena visual. Bidang user (NLP) adalah arena yang LeCun kurang sentuh — justru bisa jadi edge kita.

## Lihat juga

- [LeCun 2022 AMI](../sources/lecun-2022-path-ami.md)
- (Menunggu ingest) I-JEPA, V-JEPA 2, LeWM, EBM tutorial 2006.
