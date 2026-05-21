# raw/papers/

Taruh paper (PDF) dan artikel (markdown) yang mau di-ingest di sini. File di folder ini **immutable** — agent hanya baca, tidak pernah menulis.

## Paper pondasi yang dibutuhkan (Jalur 0)

Drop 5 file ini supaya kita bisa mulai ingest:

1. **LeCun 2022** — "A Path Towards Autonomous Machine Intelligence" (OpenReview). File: `lecun-2022-path-ami.pdf`.
2. **I-JEPA** — Assran et al. 2023, "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture". File: `i-jepa.pdf`.
3. **V-JEPA 2** — Meta AI, Juni 2025, arXiv 2506.09985. File: `v-jepa-2.pdf`.
4. **LeWM / LeWorldModel** — Mila/NYU/Samsung, Maret 2026. File: `lewm.pdf`.
5. **EBM tutorial LeCun** — tutorial atau survey energy-based models oleh LeCun. File: `ebm-tutorial.pdf` (atau nama apa saja asal jelas).

Format file: PDF atau markdown. Kalau web article, convert ke markdown via Obsidian Web Clipper atau tool lain, taruh di sini.

## Konvensi nama

`<slug-kepala>.pdf` atau `<slug-kepala>.md` — slug = lowercase, dash-separated, maks 5-6 kata. Contoh: `lewm.pdf`, `vicreg-2022.md`.

## Setelah drop

Bilang ke agent: "ingest paper X" atau "ingest semua paper pondasi". Ikuti alur di `AGENTS.md` → Operasi → Ingest.
