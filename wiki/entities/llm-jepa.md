---
type: entity
created: 2026-04-23
updated: 2026-04-23
sources: [llm-jepa]
tags: [model, jepa, nlp, llm]
---

# LLM-JEPA

Training objective JEPA-based untuk LLMs (Huang, LeCun, Balestriero Sep 2025). **Bukan model baru** — augmentation ke standard LLM fine-tuning/pretraining.

## Model card

| Aspect | Value |
|---|---|
| Paper | arXiv:2509.14252, Sep 2025 |
| Code | https://github.com/rbalestr-lab/llm-jepa |
| Tested models | Llama-3.2-1B, Gemma-2-2B, OpenELM-1_1B, OLMo-2-0425-1B, Qwen3-1.7B, DeepSeek-R1-Distill-Qwen-1.5B |
| Tested datasets | NL-RX-SYNTH, NL-RX-TURK, Spider (text-to-SQL), GSM8K, NQ-Open, HellaSwag, RottenTomatoes |
| Scale | 1B - 8B tested |
| Loss | $\mathcal{L}_{\text{NTP}} + \lambda \cdot \text{cos\_dist}(\text{Pred}(\text{Enc}(\text{Text})), \text{Enc}(\text{Code}))$ |
| Encoder | LLM's last-layer hidden_state at last token |
| Predictor | Tied-weights; append $k \in \{0,\ldots,4\}$ [PRED] tokens |
| Metric | Cosine similarity |
| Hyperparameters | $\lambda \in \{0.5, 1, 2, 4, ..., 1024\}$, $k \in \{0, 1, 2, 3, 4\}$ |

## Performance headline

| Setup | Dataset | Baseline NTP | LLM-JEPA | Δ |
|---|---|---|---|---|
| Llama-3.2-1B fine-tune | NL-RX-SYNTH | 51.95% | **71.10%** | +19.15 |
| Llama-3.2-1B from scratch | NL-RX-SYNTH | 54.38% | **60.59%** | +6.21 |
| Llama-3.2-1B LoRA-512 | NL-RX-SYNTH | 50.18% | **72.41%** | +22.23 |
| Qwen3-1.7B | GSM8K | 44.32% | 45.00% | +0.68 |
| DeepSeek-R1-Distill-Qwen-1.5B | GSM8K | 13.87% | 15.04% | +1.17 |
| Llama-3.2-1B | HellaSwag | 69.40% | 70.51% | +1.11 |

## Batasan utama

1. **Parasit ke NTP** — tidak menggantikan, hanya augment. Maintain generative capabilities = fitur, tapi bukan full-pivot ke JEPA.
2. **Butuh two-view dataset structure** (Text↔Code, paraphrase). Tidak jalan di corpus generic.
3. **2× compute overhead** (mitigated by loss dropout).
4. **Flat, no hierarchy**.
5. **No latent variable $z$**.
6. **Encoder = LLM hidden_state** (tidak purpose-built).
7. **Pretraining from-scratch hanya di synthetic data kecil**.

## Signifikansi

- **Pertama kali JEPA diterapkan ke LLM/text** secara serius dengan empirical validation.
- Bukti bahwa JEPA loss adalah signal orthogonal ke NTP (Figure 3 paper).
- Mapping Text→Code lies di narrow subspace (top-100 SVD beberapa magnitude lebih rendah).
- Resistensi overfitting di fine-tuning.

## Lihat juga

- [LLM-JEPA paper](../sources/llm-jepa.md)
- [LeJEPA](../sources/lejepa.md) — recipe yang lebih mature, belum diterapkan ke text.
- [JEPA](../concepts/jepa.md)
- [Yann LeCun](yann-lecun.md)
- [Randall Balestriero](randall-balestriero.md)
