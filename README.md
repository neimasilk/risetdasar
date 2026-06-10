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
- [x] Thesis matang — v4 "SIGReg post-training on BERT" (lihat `wiki/thesis.md`)
- [x] Eksperimen skeleton + prototype tervalidasi (run 9 "GODFATHER", 2026-04-23)
- [ ] Isolasi kausal + baseline post-hoc (review 2026-06-10)
- [ ] BEIR gold-standard eval, scale, multi-base
- [ ] Loop otonom aktif

Lihat [`wiki/log.md`](wiki/log.md) untuk kronologi.
