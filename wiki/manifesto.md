# Manifesto — Kegelisahan Transformer

**TLDR:** Transformer + scaling hypothesis menjadi orthodoxy ML 2024-2026, tapi ada kegelisahan yang disuarakan paling vokal oleh Yann LeCun (Turing Award 2018, penemu CNN): transformer bukan jalan ke AGI. Proyek ini adalah bet struktural bahwa kegelisahan itu valid — dan bahwa arah-arah yang ditinggalkan komunitas ML sebelum 2017 (DBM, Hopfield, sparse coding, predictive coding, EBM) layak direvisit dengan compute modern. Manifesto ini eksplisit tentang apa yang dipertaruhkan, apa yang spekulatif, dan apa yang concrete.

**Ditulis:** 2026-04-23
**Next review:** 2027-04-23 atau saat ada empirical result yang cukup mengubah lens

---

## 1. Dari mana kegelisahan ini?

Saya belajar machine learning sejak ~2012. Di era itu, landscape ML jauh lebih plural: DBM, RBM, sparse coding, topic models, HMM, CRF, stacked autoencoders, capsule networks, reservoir computing — semuanya paradigma hidup dengan komunitas riset aktif. Setelah AlexNet 2012 → Transformer 2017 → GPT era 2020+, field menyempit dengan kecepatan yang mengagetkan. Satu arsitektur + scaling = jawaban untuk (hampir) semua pertanyaan.

Saya tidak percaya itu. Bukan karena transformer salah — transformer jelas produktif secara komersial + saintifik — tapi karena monoculture riset adalah kondisi yang kecil kemungkinan menghasilkan lompatan berikutnya. Sejarah ML punya banyak local optima yang sempat tampak universal: expert systems 1980s, kernel methods 1990s-2000s, shallow probabilistic graphical models 2000s. Setiap kali fields pivot, orang yang mempertahankan kesetiaan pada orthodoxy tertinggal.

Ketika Yann LeCun — yang literal menemukan CNN, Turing Award 2018, Chief Scientist Meta AI — secara eksplisit, berulang-ulang, di Twitter/X, podcast Lex Fridman, Dwarkesh Patel, kuliah Collège de France, mengatakan *"LLMs are not the path to AGI"* dan *"I would not bet on autoregressive"*, ini bukan bapak tua yang tidak update. Ini pendiri subfield yang sedang melihat sesuatu yang mayoritas tidak lihat, dan taruhan karier multi-tahun sendiri (JEPA sejak ~2022) sebagai bukti keseriusannya.

Manifesto ini mengambil kegelisahan itu serius — bukan sebagai fandom LeCun, tapi sebagai thesis riset yang bisa dibela.

## 2. Argumen LeCun melawan transformer (versi steel-man)

**2.1 Eksponensial error di autoregressive generation.** Setiap token disampel independen. Probabilitas output tetap di manifold valid ~ (1 − ε)^N untuk N token panjang. Untuk reasoning panjang, P(correct) → 0 secara eksponensial. LLM menutupi ini dengan training data gigantic + RLHF + long context, tapi fundamental arsitektural tidak berubah.

**2.2 Tidak ada planning pada inference time.** Manusia berpikir sebelum bertindak. Transformer-LLM reaktif: predict next token, lanjutkan. Tidak ada deliberation yang built-in. System 1 only, no System 2 — meskipun chain-of-thought + tool use + RL post-training mencoba meniru, itu post-hoc prompting/scaffolding, bukan inductive bias arsitektur.

**2.3 Tidak ada world model.** LLM adalah surface statistik teks. Seekor kucing belajar fisika operasional dalam beberapa jam; tidak ada transformer yang bisa. Tanpa internal model kausal/fisik, LLM menghalusinasi bukan karena bug tapi karena tidak punya ground truth untuk check diri sendiri.

**2.4 Inefisiensi data yang mengerikan.** Anak 4 tahun telah memproses jauh lebih sedikit bahasa daripada GPT-4 tapi tahu lebih banyak tentang dunia. Transformer tidak bisa belajar dari video + interaksi motorik seperti manusia. Ini bukan masalah algoritma — ini arsitektur yang salah abstraksi untuk grounded learning.

**2.5 Token adalah abstraksi yang salah untuk AGI.** Diskrit token ≠ cara otak memproses. Video, stream sensori kontinu, aksi motorik — tidak bisa ditokenisasi dengan masuk akal. Paradigma text-first secara bawaan tidak scalable ke AGI embodied.

**2.6 Generative training is wasteful.** Memprediksi setiap pixel/token adalah waste compute. Manusia memprediksi di level semantik abstrak (thesis JEPA). Kebanyakan detail dunia tidak prediktabel — memaksa model memprediksinya = noise fitting.

**2.7 Tanpa grounding sensori.** LLM dilatih pada simbol tanpa referent. Meaning = pola co-occurrence statistik. Ini mengingatkan pada Chinese Room Searle — bukan jalan ke intelligence.

Setiap argumen ini bisa dibantah individual. Tapi konjungsi 7 argumen = prior signifikan bahwa transformer paradigm punya ceiling, dan ceiling itu di bawah AGI.

## 3. Counter-argument yang harus dihadapi jujur

Steel-man transformer camp:

- **Bitter Lesson (Sutton 2019):** metode sederhana + scale mengalahkan arsitektur clever. Track record historis kuat di ML.
- **In-context learning:** emergent, tidak didesain, capability mengejutkan. Mungkin ada property lain yang emerge pada scale berikutnya.
- **RL + tool use + long context:** System 2 crude tapi nyata. Mungkin tidak perlu diubah di arsitektur, cukup di-stack di atas.
- **Ekonomi riset:** miliaran dollar di-sink ke transformer scaling. Mustahil dibalik tanpa peristiwa yang mengubah industri.
- **Empirical track record:** setiap prediksi "transformer akan hit wall" dari 2020-2026 gagal. LLM terus membaik.

Kegelisahan tidak membatalkan counter-argumen ini. Tapi juga tidak dibatalkan oleh mereka. Pertanyaan yang belum terjawab: apakah field sedang menginvestasikan compute global di **lokal optimum**, bukan global optimum?

## 4. Paradigma yang ditinggalkan yang layak direvisit

Strategi bukan "invent new" tapi **revive + modernize** paradigma pra-transformer yang abandoned bukan karena salah, tapi karena compute/engineering era sebelumnya. Kandidat prioritas tinggi:

**4.1 Deep Boltzmann Machines & Energy-Based Models** — Hinton et al 2006-2012. Ditinggalkan karena intractable sampling + kalah benchmark vs backprop. Sampling sekarang jauh lebih murah (diffusion era). EBM punya property yang transformer tidak punya: probabilistic interpretation + principled uncertainty + natural anomaly detection.

**4.2 Modern Hopfield Networks** (Ramsauer 2020) — menunjukkan Hopfield memory ≈ softmax attention. Pertanyaan terbuka yang belum terjawab: dapatkah full Hopfield architecture replace transformer sepenuhnya, bukan cuma jadi lens? Hanya sedikit kelompok mengejar ini serius.

**4.3 Sparse Distributed Memory & Hyperdimensional Computing** — Kanerva 1988, revival 2020s. Binary/symbolic, gradient-free, native compositional. Berbeda fundamental dari real-valued dense representation dominan sekarang.

**4.4 Predictive Coding Networks** (Rao & Ballard 1999) — biologically grounded, gradient-free variant possible. Millidge, Tschantz groups aktif tapi kecil. Natural kandidat untuk perceptual learning tanpa backprop.

**4.5 Forward-Forward** (Hinton 2022) — bet Hinton sendiri melawan backprop. Explicit non-transformer-friendly. Tidak butuh backward pass.

**4.6 Sparse coding / dictionary learning** — Olshausen 1996. Abandoned untuk deep net tapi recent revival di interpretability (Sparse Autoencoders Anthropic). Mungkin deserve jauh lebih besar peran daripada sekedar interpretability tool.

**4.7 Neural Cellular Automata** (Mordvintsev 2020) — emergent computation dari lokal rules. Paradigma sepenuhnya berbeda, potensi scaling belum dieksplor.

**4.8 JEPA family** — LeCun's active bet. Predictive, non-generative, multi-level hierarchy. Secara filosofis paling dekat dengan argumen LeCun. Tapi belum ada decisive win empiris.

## 5. Program riset — apa yang akan dilakukan

Ini bagian yang harus jujur. Proyek ini **bukan** akan menemukan paradigma AGI berikutnya dalam 1-2 tahun. Probabilitas paradigm shift genuine ~1-3%. Target realistic per horizon:

| Horizon | Target | Deliverable |
|---------|--------|-------------|
| 3-6 bulan | Deep study + reimplementasi 2-3 paradigma abandoned | Wiki + eksperimen kecil di repo |
| 6-12 bulan | Identify 1 paradigma yang memiliki property transformer secara fundamental kekurangan | Focused bet + scaling eksperimen |
| 1-2 tahun | arXiv note empiris defensible | 1-3 paper preprint, honest framing |
| 2-5 tahun | Sisa: lihat apakah ada insight yang worth jadi paper/thesis, atau closed chapter honest | Publication atau "sudah dieksplor, selesai" |

**Prinsip seleksi paradigma:**
- Bukan yang paling populer di Twitter/X — populeritas anti-korelasi dengan underexplored
- Bukan yang butuh compute Google-scale — harus tractable di RTX 4080 + cloud sesekali
- Bukan kombinasi "transformer + X" — itu dilusi, bukan bet
- **Yang punya property fundamental yang transformer lack:** planning, compositionality, data efficiency, OOD generalization, uncertainty, embodiment compatibility

**Prinsip task seleksi:**
- Cari task yang transformer secara known weak (causal reasoning, OOD systematic, data-efficient learning, real-time streaming, continuous control) — di mana bet against transformer realistis menang
- Hindari GLUE/MMLU/retrieval — itu home turf transformer, kalah di sana tidak informative

## 6. Apa yang dipertaruhkan

**Downside** (realistic): 2-5 tahun waktu weekend + sore akhir pekan, tidak ada paradigm shift, 3-5 arXiv note tentang revival eksperimen, portfolio yang demonstrate frontier thinking tapi bukan commercial value langsung.

**Upside:** 
- ~10-20% kemungkinan kontribusi kecil yang diserap field (Hopfield-Ramsauer style)
- ~1-3% kemungkinan paradigm-level insight
- ~95% kemungkinan: intuisi ML yang jauh lebih dalam, kemampuan kritis terhadap trend ML yang rare, material substansial untuk mengajar + membimbing mahasiswa

Expected value positif bahkan di skenario no-paradigm-shift, karena downside tetap punya nilai pedagogis + intelektual tinggi.

## 7. Apa yang proyek ini TIDAK akan kerjakan

- **Tidak** menjadi substitute VOLCARCH. VOLCARCH = passion + karier (PhD leverage, KUM, Profesor). Riset dasar = lotere intelektual dengan expected value positif tapi variance besar.
- **Tidak** mengambil waktu operational tridarma (mengajar + paper target + HKI + pengabdian).
- **Tidak** dijadikan basis proposal PhD tunggal — terlalu spekulatif untuk jadi thesis. Paling jauh: jadi komponen sekunder di proposal non-VOLCARCH kalau ada supervisor yang fit (misal di foundation model lab non-transformer-biased).
- **Tidak** diklaim "godfather-level" di tempat publik sebelum ada substance. Framing jujur: *"exploratory research program on non-transformer architectures, inspired by the unease about current orthodoxy."*

## 8. Kondisi kill-switch

Proyek akan di-pause atau di-kill jika:
- Mulai mencuri waktu dari VOLCARCH atau tridarma wajib (detect via KB dashboard review bulanan)
- Setelah 2 tahun belum ada 1 arXiv note yang defensible (berarti execution stuck, bukan exploration yang produktif)
- Diagnosa emosional bahwa ini escape dari pressure VOLCARCH/tridarma (mekanisme avoidance, bukan genuine intellectual interest)

Kill-switch adalah fitur, bukan bug. Proyek eksplorasi tanpa exit criterion adalah sink waktu.

## 9. Prinsip kerja

1. **Respect abandoned paradigms.** Mereka tidak ditinggalkan karena salah — biasanya karena compute/engineering era sebelumnya, atau karena komunitas pivot sebelum paradigma matang. Baca dengan hormat, bukan dengan lens "obviously inferior."
2. **Reimplement, jangan hanya baca.** Intuition hanya datang dari coding + debugging. 1 reimplementasi > 10 paper di-skim.
3. **Honest about uncertainty.** Tidak ada overclaim, tidak ada underclaim. Laporan teknis yang bisa dibela. Negative result = result.
4. **Bet against transformer, bukan kombinasi dengan transformer.** Tujuan bukan "improve transformer with Hopfield module" — itu masih dalam paradigm. Tujuan: explore paradigms that reject transformer secara fundamental.
5. **Santai.** Paradigm shift = decade commitment. Progress per bulan kecil = normal. Kecepatan bukan metrik yang tepat.
6. **Triangulate.** Setelah sketsa ide, konsultasikan ke DeepSeek/Gemini/Claude untuk stress-test + counter-argument. Ini murah, dan mencegah blind spot solo researcher.

---

*Manifesto ini boleh direvisi kapan saja. Yang tidak boleh direvisi: komitmen pada honesty tentang apa yang dipertaruhkan vs apa yang dijanjikan.*
