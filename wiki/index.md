# Index Wiki

Katalog semua halaman di wiki. LLM baca ini dulu sebelum cari info.

## Dokumen utama

- [manifesto.md](manifesto.md) — konstitusi proyek: kegelisahan transformer, prinsip seleksi paradigma/task, kill-switch. Baca sebelum thesis.
- [thesis.md](thesis.md) — hipotesis kerja saat ini (north star).
- [open-questions.md](open-questions.md) — pertanyaan terbuka yang layak diserang.
- [log.md](log.md) — kronologi ingest/query/lint/eksperimen.

## Sumber (`sources/`)

- [lecun-2022-path-ami](sources/lecun-2022-path-ami.md) — LeCun 2022 position paper, blueprint AMI, rumusan JEPA & H-JEPA.
- [ebm-tutorial-lecun-2006](sources/ebm-tutorial-lecun-2006.md) — LeCun, Chopra, Hadsell, Ranzato, Huang 2006. Pondasi teoretis EBM: 4-komponen framework, taksonomi loss, 7 arsitektur canonical.
- [i-jepa](sources/i-jepa.md) — Assran et al. 2023. Instansiasi konkret pertama JEPA untuk citra. Multi-block masking + EMA target; 81.1% linear probe ImageNet.
- [v-jepa-2](sources/v-jepa-2.md) — Assran et al. 2025. Video + action-conditioned JEPA. Zero-shot Franka planning di 2 lab berbeda. 1B param, 16s/action.
- [lewm](sources/lewm.md) — Maes et al. Mar 2026. JEPA pertama yang end-to-end dari pixel tanpa stop-grad/EMA/frozen encoder. 2-term loss (pred + SIGReg), provable anti-collapse.
- [lejepa](sources/lejepa.md) — Balestriero & LeCun Nov 2025. Recipe JEPA paling matang: SIGReg provable optimal (iso-Gaussian), 50-line, 60+ arsitektur. In-domain beat DINOv3 transfer.
- [llm-jepa](sources/llm-jepa.md) — Huang, LeCun, Balestriero Sep 2025. JEPA augmenting LLM fine-tuning. Parasit ke NTP, butuh two-view dataset. Outperform standard NTP by 19%+ di NL-RX-SYNTH.

## Konsep (`concepts/`)

### Framework & teori
- [energy-based-models](concepts/energy-based-models.md) — framework EBM (scalar energy $F_w(x,y)$).
- [contrastive-loss-taxonomy](concepts/contrastive-loss-taxonomy.md) — taksonomi 8 loss canonical (hinge, log, LVQ2, NLL, dll).
- [ebm-architectures](concepts/ebm-architectures.md) — 7 arsitektur canonical (regressor, Siamese, LV-EBM, factor graph, GTN).
- [self-supervised-learning](concepts/self-supervised-learning.md) — paradigma SSL secara umum.

### JEPA family
- [jepa](concepts/jepa.md) — Joint-Embedding Predictive Architecture.
- [hierarchical-jepa](concepts/hierarchical-jepa.md) — H-JEPA, stack JEPA untuk multi-skala.
- [action-conditioned-jepa](concepts/action-conditioned-jepa.md) — JEPA + action conditioning untuk world model.
- [end-to-end-jepa](concepts/end-to-end-jepa.md) — JEPA dilatih full gradient tanpa heuristik stabilisasi.

### Geometri embedding & retrieval
- [retrievability-spectrum](concepts/retrievability-spectrum.md) — **temuan internal 2026-06-11**: apa yang membuat embedding retrievable (arah dominan reliabel-tapi-anti-diskriminatif; koreksi cerita isotropi; task-dependence; korpus-spesifisitas).

### Collapse & regularisasi
- [collapse](concepts/collapse.md) — failure mode di SSL/EBM, taksonomi + mitigasi (+ solusi LeWM).
- [vicreg](concepts/vicreg.md) — non-contrastive training via variance/invariance/covariance.
- [gaussian-regularization](concepts/gaussian-regularization.md) — SIGReg, distribution-matching via Cramér–Wold.
- [target-encoder-ema](concepts/target-encoder-ema.md) — EMA teacher untuk cegah collapse (BYOL/DINO/I-JEPA family).

### Planning & cognitive architecture
- [world-model](concepts/world-model.md) — model internal dunia untuk prediksi & planning.
- [mode-1-mode-2](concepts/mode-1-mode-2.md) — reactive vs deliberate planning (System 1/2).
- [latent-planning](concepts/latent-planning.md) — planning sebagai energy minimization di embedding space.

### Masking & pretraining
- [masked-image-modeling](concepts/masked-image-modeling.md) — keluarga MIM (MAE, BEiT, data2vec, I-JEPA).
- [multi-block-masking](concepts/multi-block-masking.md) — strategi masking I-JEPA (3× swing performance).

## Entitas (`entities/`)

### Orang
- [yann-lecun](entities/yann-lecun.md) — profil & thesis utama.
- [mahmoud-assran](entities/mahmoud-assran.md) — first author I-JEPA & V-JEPA 2.
- [nicolas-ballas](entities/nicolas-ballas.md) — corresponding author V-JEPA & V-JEPA 2.
- [randall-balestriero](entities/randall-balestriero.md) — theoretician SSL, co-author LeWM & SIGReg.

### Organisasi
- [meta-fair](entities/meta-fair.md) — FAIR di Meta, kontributor utama JEPA-family.

### Model
- [i-jepa](entities/i-jepa.md) — model card I-JEPA.
- [v-jepa-2](entities/v-jepa-2.md) — model card V-JEPA 2 + V-JEPA 2-AC.
- [lewm](entities/lewm.md) — model card LeWorldModel.
- [lejepa](entities/lejepa.md) — model card LeJEPA (recipe paling matang vision).
- [llm-jepa](entities/llm-jepa.md) — model card LLM-JEPA.

---

_Index ini di-update oleh LLM setiap kali ingest/lint._
