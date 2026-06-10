# AGENTS.md — Schema risetdasar

File ini adalah "kontrak" antara manusia dan agent LLM yang bekerja di repo ini. Baca file ini **sebelum** melakukan ingest, query, lint, atau eksperimen apa pun.

## Identitas proyek

`risetdasar` adalah lab riset fundamental personal. Fokus awal: **mendalami arah riset non-autoregressive ala Yann LeCun** (JEPA, world model, energy-based model, self-supervised representation learning) sebagai alternatif dari LLM.

Proyek ini **bukan** tempat bikin inkremental. Kalau kita nemu sesuatu, harus godfather-level. Kalau tidak nemu, ya tidak apa-apa — kegagalan pun compound ke pemahaman karena dicatat di wiki.

Inspirasi: [Karpathy autoresearch](raw/autoresearch/) (loop otonom) + [llm-wiki](raw/llm-wiki.md) (pengetahuan yang terkompilasi).

## Arsitektur tiga lapis

```
raw/          — sumber immutable (paper, artikel, gambar). Agent BACA, tidak pernah mengubah.
wiki/         — pengetahuan markdown hasil kompilasi LLM. Agent TULIS & MAINTAIN.
experiments/  — kode + hasil eksperimen. Ada loop otonom di sini (aktif nanti).
AGENTS.md     — file ini. Schema + instruksi.
```

## Bahasa

- **Narasi, hipotesis, catatan pribadi, ringkasan per-paper**: **Bahasa Indonesia**.
- **Istilah teknis**: biarkan dalam Inggris — JEPA, embedding, collapse, energy, regularizer, loss, encoder, predictor, dst. Jangan dipaksa diterjemahkan.
- **Nama file**: Inggris, lowercase, dash-separated (`i-jepa.md`, `energy-based-models.md`).

## Struktur wiki

```
wiki/
├── index.md              — katalog semua halaman (content-oriented)
├── log.md                — kronologi ingest/query/lint/exp (append-only)
├── thesis.md             — hipotesis kerja saat ini. Ini adalah "north star".
├── open-questions.md     — daftar pertanyaan terbuka yang layak diserang.
├── sources/              — 1 halaman per sumber (paper/artikel). Nama = slug sumber.
├── concepts/             — 1 halaman per konsep (JEPA, EBM, collapse, dsb).
└── entities/             — 1 halaman per orang/org/model (LeCun, AMI Labs, V-JEPA 2).
```

### Konvensi halaman wiki

Setiap halaman wiki (di `sources/`, `concepts/`, `entities/`) punya frontmatter:

```markdown
---
type: source | concept | entity
created: 2026-04-23
updated: 2026-04-23
sources: [source-slug-1, source-slug-2]   # referensi ke wiki/sources/
tags: [jepa, world-model, self-supervised]
---

# Judul

## Ringkasan (2-3 kalimat)

## Isi

... (gunakan `[[link]]` ke halaman wiki lain dan `[citation](../sources/slug.md)` ke sumber)
```

Link antar halaman pakai relative markdown `[teks](../concepts/jepa.md)`. Jangan pakai absolute path.

## Operasi

### 1. Ingest (user drop sumber → agent cerna)

Ketika user bilang "ingest paper X" atau drop file ke `raw/papers/`:

1. **Baca sumber lengkap** di `raw/papers/` (PDF, markdown, atau URL yang di-fetch).
2. **Diskusi dulu 2-3 takeaway utama dengan user** sebelum menulis. Jangan main tulis.
3. **Buat halaman** di `wiki/sources/<slug>.md` — ringkasan 1-2 halaman (Bahasa Indonesia). Struktur: Konteks → Klaim utama → Metode → Hasil → Kritik/keterbatasan → Koneksi ke thesis kita.
4. **Update `wiki/concepts/`** — untuk setiap konsep baru atau konsep yang ter-refine dari paper ini, buat/update halamannya. Cross-reference ke sumber.
5. **Update `wiki/entities/`** — untuk orang/model/lab baru.
6. **Update `wiki/thesis.md`** — kalau paper ini menggoyang/mengkonfirmasi thesis, refleksikan. Kalau tidak, skip.
7. **Update `wiki/open-questions.md`** — tambah pertanyaan baru yang muncul dari paper.
8. **Update `wiki/index.md`** — tambah entri ke katalog.
9. **Append `wiki/log.md`** — format: `## [2026-04-23] ingest | <judul sumber>` + 1-2 kalimat ringkasan apa yang di-ingest.

Aturan: satu sumber bisa menyentuh 10-15 halaman. Itu normal. Jangan pelit edit.

### 2. Query (user tanya → agent sintesis)

1. Baca `wiki/index.md` dulu untuk orientasi.
2. Baca halaman-halaman relevan di `wiki/`. Hanya masuk ke `raw/` kalau wiki kurang.
3. Sintesis jawaban dengan sitasi `[source](wiki/sources/slug.md)`.
4. **Kalau jawabannya substantif**, tawarkan untuk di-file balik sebagai halaman wiki baru (misal `wiki/concepts/perbandingan-jepa-vs-masked-autoencoder.md`). Jawaban yang bernilai jangan hilang di chat.
5. Append `wiki/log.md`: `## [2026-04-23] query | <judul pertanyaan>`.

### 3. Lint (health-check berkala)

Ketika user bilang "lint" atau kita rasa wiki sudah kacau:

- Kontradiksi antar halaman → flag di `wiki/open-questions.md`.
- Klaim usang yang sudah disuperseded sumber baru → update + catat.
- Orphan pages (tidak ada inbound link) → delete atau tambah link masuk.
- Konsep yang disebut-sebut tapi belum punya halaman sendiri → usulkan bikin.
- Gap data yang bisa diisi web search → usulkan.
- Append `wiki/log.md`: `## [2026-04-23] lint | <ringkasan temuan>`.

### 4. Eksperimen (AKTIF sejak 2026-04-23)

Instruksi loop di `experiments/program.md`. Pipeline: `prepare.py` (IMMUTABLE — data + eval), `train.py` (agent edits — model + loss + loop), hasil di `experiments/results.tsv` + `run_*.log` (keduanya di-commit; gagal itu data). Prinsip: tempo lambat (wiki) menyiapkan, tempo cepat (loop) mengeksekusi. Setiap batch eksperimen selesai → append `wiki/log.md`, update `wiki/thesis.md` kalau hasil menggoyang, dan refresh `HANDOFF.md`.

Disiplin tambahan (review 2026-06-10): setiap klaim "X membantu" wajib (a) ablation dengan metrik LENGKAP yang sama (jangan klaim retrieval tanpa ablation retrieval), (b) dibandingkan vs baseline post-hoc termurah yang bisa meniru efeknya, (c) sadar kekuatan statistik (multi-seed kalau delta kecil).

## Disiplin

- **Jangan invent**. Kalau paper tidak bilang X, jangan nulis X di wiki. Kalau ragu, tulis "**Klaim saya (bukan dari paper):** ..." supaya jejaknya jelas.
- **Jangan hapus hanya karena update**. Kalau klaim lama terbukti salah, tandai `~~klaim lama~~` + catatan kenapa, atau pindahkan ke bagian "Revisi" di halaman itu.
- **Gagal itu data**. Eksperimen yang crash atau hasil negatif tetap di-log dan di-wiki. Justru penting untuk peta jalan buntu.
- **Simplicity criterion** (dari Karpathy): kalau dua rumusan hasilnya setara, pilih yang lebih sederhana.

## Log awal

Lihat `wiki/log.md`. Entri pertama harus `## [2026-04-23] setup | initial scaffolding` ketika scaffolding pertama dibuat.
