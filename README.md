# risetdasar

Lab riset fundamental personal. Fokus: mendalami arah riset non-autoregressive (JEPA, world model, energy-based model) ala Yann LeCun sebagai alternatif dari LLM.

Santai. Percobaan. Nemu godfather-level atau tidak sama sekali.

## Arsitektur

```
raw/          sumber immutable (paper, artikel)
wiki/         pengetahuan Bahasa Indonesia, dimaintain LLM
experiments/  kode + hasil eksperimen (autoresearch Karpathy-style)
AGENTS.md     schema & instruksi agent — BACA DULU
HANDOFF.md    state lengkap untuk pick-up antar sesi
```

Konstitusi proyek: [`wiki/manifesto.md`](wiki/manifesto.md). Inspirasi: [Karpathy autoresearch](raw/autoresearch/) + [llm-wiki](raw/llm-wiki.md).

## Status

- [x] Scaffolding wiki + schema (2026-04-23)
- [x] Ingest paper pondasi — 7 sumber (LeCun 2022, I-JEPA, V-JEPA 2, LeWM, LeJEPA, LLM-JEPA, EBM tutorial)
- [x] Thesis v4 "SIGReg post-training on BERT" — divalidasi run 9, lalu **FALSIFIED & ditutup** (2026-06-10): whitening post-hoc mendominasi semua rezim + catastrophic forgetting OOD. Negative result terdokumentasi penuh.
- [x] Isolasi kausal + multi-seed + fair in-domain + BEIR SciFact (2026-06-10)
- [ ] Siklus berikutnya: seleksi paradigma manifesto §4 / arXiv note negative result / benang "apa yang membuat embedding retrievable" (open-questions #7-8)
- [ ] Loop otonom aktif

Gagal itu data. Lihat [`wiki/log.md`](wiki/log.md) untuk kronologi.
