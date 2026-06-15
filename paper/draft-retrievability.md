# What Makes Embeddings Retrievable? Reliable but Anti-Discriminative Dominant Directions, Not Anisotropy

*Mukhlis Amien — Informatics, Universitas Bhinneka Nusantara — amien@ubhinus.ac.id*

*Draft v0.2 — 2026-06-15. Status: semua angka final & cross-checked vs `experiments/spectral_*.tsv` (lihat §11 Reproducibility). §7 (causal reallocator) terisi penuh. Bahasa: EN untuk arXiv; draft ini campur ID di catatan.*

## Abstract (draft)

The "anisotropy" account of why frozen masked-language-model (MLM) sentence embeddings retrieve poorly — and why whitening or distribution-matching fixes them — misattributes the phenomenon. With linear interventions on frozen BERT/DistilBERT embeddings, we show: (1) on STS-B paraphrase retrieval, removing just 16 of 768 in-domain principal directions reproduces the entire gain of full whitening (+10.2pp R@1); (2) these dominant directions are *reliable* (highest paraphrase-pair correlation, ρ≈0.94) yet *anti-discriminative* (hard negatives agree with the query along them more than gold pairs do; margin −0.17) — they are coarse cluster/genre axes whose variance dominance drowns the mid-spectrum where discrimination lives; (3) the optimal treatment is task-dependent: dropping the head is right when confusables share a cluster (paraphrase mining) but damaging for cross-topic corpus retrieval (BEIR SciFact), where partial flattening (σ^−0.75) beats full whitening (0.341 vs 0.304 nDCG@10); (4) the relevant directions are corpus-specific — head subspaces across corpora are near-orthogonal, cross-corpus statistics fail in both directions, and coordinate-level "rogue dimension" ablation does nothing; (5) post-training distribution matching (a SIGReg case study) is an expensive, lossy approximation of this free post-hoc reallocation that additionally causes catastrophic forgetting out of domain; and (6) contrastive sentence encoders (MiniLM, MPNet) exhibit exactly the signature predicted if their training *learns* this reallocation: non-negative head margins, halved head dominance, no remaining post-hoc gains — while retaining the cluster information (reallocation, not removal). Retrieval quality is governed by the alignment between a space's variance allocation and its discrimination profile over the spectrum, relative to where the task's confusables live.

## 1. Introduction

- Literature: representation degeneration (Gao et al. 2019), contextual anisotropy (Ethayarajh 2019), ABTT (Mu & Viswanath 2018), BERT-flow (Li et al. 2020), whitening (Su et al. 2021), rogue dimensions (Timkey & van Schijndel 2021), IsoScore critiques (Rudman et al.).
- Contradictions in that literature: whitening helps some benchmarks, hurts others; isotropy metrics don't track gains; "rogue dimensions" framed as coordinates vs subspaces.
- Contributions = findings (1)-(6) + honest negative results (scalar predictor fails cross-basis; the failed SIGReg post-training bet as a case study).

## 1b. Related work (respectful corrections, not strawmen)

We build directly on a decade of work on embedding geometry; our contribution is to relocate the phenomenon, not to deny it. Each correction below is to the *level of attribution*, and in each case the prior method's operational advice remains partly right.

- **Representation degeneration / anisotropy (Gao et al. 2019; Ethayarajh 2019).** These works showed that pretrained LM representations occupy a narrow cone and argued this *anisotropy* harms similarity. We confirm the symptom (our `cos_random` proxy tracks retrieval rank-wise) but find the causal locus is not the global cone shape: it is roughly 16 of 768 in-domain principal directions (Finding 1). Crucially those directions are not "degenerate" — they carry the *highest* gold-pair reliability of any direction (ρ≈0.94, Finding 2). They are coarse data-manifold (genre/topic) structure that is simply wrong for the task's confusables, not noise. The anisotropy correlations in the literature were real but mis-levelled, which is why their global prescriptions (push toward isotropy everywhere) miscalibrate (Finding 6 / §9: "perfectly isotropic" transforms span R@1 0.70–0.82).

- **All-but-the-top (Mu & Viswanath 2018).** ABTT — mean-subtract and project out the top few PCs — is operationally near-optimal on STS-B (our Finding 1: ABTT-16 reproduces full whitening). But the mechanism is not "the common dominant directions are uninformative": those directions are highly informative (reliable), yet *anti-discriminative relative to the confusable set* (negative hard-negative margin). And the prescription reverses for cross-topic corpus retrieval, where the dominant directions carry the topic signal that separates documents: on SciFact, ABTT *hurts* and one must deweight, not delete (Finding 3).

- **BERT-flow / whitening (Li et al. 2020; Su et al. 2021).** Whitening the embedding covariance is a strong, parameter-free baseline — in our falsified-thesis case study it dominates an expensive distribution-matching post-training objective in every regime (§7). We add two caveats: (i) full whitening over-amplifies the noisy tail; partial flattening (softwhiten σ^−0.75) beats it on SciFact (0.341 vs 0.304) and DistilBERT STS-B; (ii) whitening statistics are *corpus-specific* — the spectrum tail is near-orthogonal across corpora, so transferring statistics across domains is unsafe (Finding 4), and *any* weight-space post-training on an off-domain corpus causes catastrophic forgetting that whitening's invertibility avoids (§7c).

- **Rogue dimensions (Timkey & van Schijndel 2021).** At the token level, a handful of *coordinate* dimensions dominate cosine similarity. At the mean-pooled sentence level we find the phenomenon lives in the in-domain *PCA basis*, not in coordinates: zeroing the top high-variance raw coordinates changes R@1 by at most +0.8–1.5pp (vs ABTT-16's +10.2pp), and the top-16 dominant coordinates overlap only 2/16 across corpora (Finding 4).

- **Isotropy measurement (Rudman et al., IsoScore and follow-ups).** This line argues that scalar isotropy metrics are poorly calibrated. Our results give a mechanistic reason: a single global scalar cannot capture a per-direction, task- and corpus-dependent margin profile. We accordingly report direction-resolved instruments (ρ, hard-negative margin, between-cluster ratio) rather than a global isotropy score, and show (§9) that our own first-order scalar predictor of transform quality, while strong within one basis, fails across bases — a concrete instance of why scalar isotropy under-determines retrieval.

- **Contrastive sentence encoders (Reimers & Gurevych 2019; Gao et al. SimCSE 2021, and the all-MiniLM/all-MPNet distillations).** These work spectacularly in practice but the *why* is usually framed as "alignment + uniformity" on the unit sphere. We give a complementary, geometry-resolved account: contrastive training performs the same head-deweighting we apply post-hoc, but *learns* it and *generalizes* it — it deweights the dominant cluster axes until their margin stops being negative while retaining the cluster information (ρ and between-cluster of the head stay high: reallocation, not removal; Finding 6). Our causal probe (§7d–e) shows the discriminative features already exist in frozen BERT; what training supplies is the allocation, and learning it requires pairs that exhibit the task's confusable structure.

## 2. Setup

- Encoders: bert-base-uncased, distilbert-base-uncased (frozen, mean-pooled); all-MiniLM-L6-v2, all-mpnet-base-v2 (contrastive references).
- Evals: STS-B dev paraphrase retrieval (R@1/MRR over 264 gold≥4 queries vs all 1500 candidates; Pearson), BEIR SciFact (nDCG@10, 300 queries, 5183 docs).
- Transform zoo: diagonal reweightings in the PCA basis of a stats corpus: ABTT-k, soft-whitening σ^−α, whiten-head-k / whiten-tail-k, ρ-weighted (diagonal CCA). Stats sources: STS-B train sentences (inductive in-domain), wikitext, SciFact corpus.
- Instruments per direction i: reliability ρ_i = pair-cov/var (gold train pairs); hard-negative margin m_i = (signal_i − hardneg_i)/var_i (top-10 non-match negatives under identity cosine); between-cluster variance ratio (k-means k=8).
- Noise floor: ±2.7pp (264 queries) / ±2.6pp (300 queries) at 1σ; only effects ≥ ~4pp interpreted.

## 3. Finding 1 — a 16-direction phenomenon (Table: ABTT sweep vs whitening)

*(See Figure 2a for the full STS-B ABTT sweep with the whitening/softwhiten reference lines; Figure 2b for the SciFact reversal in §5.)*

| k | STS-B R@1 (n=264) |
|---|---|
| 0 | 0.716 |
| 8 | 0.784 |
| 16 | **0.818** = full whitening |
| 256 | 0.811 (plateau) |

DistilBERT: plateau at k≈8–16 (0.826 vs whiten 0.833). whiten-head-k ≈ ABTT-k; whiten-tail-k ≈ full whitening ⇒ the operative ingredient is *removing head dominance*, not equalizing the tail.

## 4. Finding 2 — anatomy: reliable but anti-discriminative

*(Figure 1 plots the full per-direction spectra — margin (a), ρ (b), between-cluster (c), cumulative variance (d) — for BERT vs MiniLM; the values below are representative points read off it.)*

| direction | ρ (pair reliability) | margin vs hard-neg | between-cluster |
|---|---|---|---|
| PC0 | 0.94 (max) | **−0.17** | 0.90 |
| PC1 | 0.80 | −0.05 | 0.80 |
| mid 16–255 | 0.6–0.85 | **+0.48** | 0.025 |

(DistilBERT: −0.13 / 0.96 / 0.90.) The head is not noise and not "degeneration": gold pairs agree along it most strongly of all directions. It is coarse data-manifold structure (genre/topic) that is *wrong for the task*: same-cluster hard negatives agree along it even more. Under cosine similarity, direction weight ∝ variance, so these axes drown the discriminative mid-spectrum.

## 5. Finding 3 — task-dependence (explains the literature's contradictions)

SciFact, stats fit on its own corpus (Figure 2b):

| transform | nDCG@10 (n=300) |
|---|---|
| identity | 0.165 |
| ABTT-8 | 0.138 (**hurts**) |
| full whitening | 0.304 |
| **softwhiten σ^−0.75** | **0.341** |

Cross-topic corpus retrieval needs the coarse axes (they discriminate topics); it needs them *deweighted, not removed*. Full whitening over-amplifies the noisy tail: σ^−0.75 > σ^−1 here and on DistilBERT STS-B (0.845 > 0.833). Prescription: match the head treatment to where confusables live.

## 6. Finding 4 — corpus-specificity (no universal rogue directions at sentence level)

- Cross-domain double dissociation: SciFact-stats on STS-B: ≤+0.8pp (whiten −1.9pp); STS-B-stats on SciFact: whiten 0.131 < identity 0.165. Wikitext stats on STS-B: ≤+1.1pp.
- Head subspace overlap across corpora: top-1 PC of one corpus captures 0.4–0.9% of another's variance vs 13–26% of its own (ratio ~0.03).
- Coordinate ablation (Timkey-style rogue dims): zeroing the top-k highest-variance raw coordinates gives at most +0.8pp R@1 in the STS-B basis (k≤64) and +1.5pp in the wikitext basis — both far below ABTT-16's +10.2pp on PCA directions; top-16 coordinate overlap across corpora 2/16. The phenomenon lives in in-domain PCA bases, not coordinates.
- In the wikitext basis the top direction's margin is *positive* (+0.06): the poison axes are the *eval domain's own* dominant axes.

## 7. Finding 5 — post-training distribution matching is a lossy, expensive approximation (SIGReg case study) + causal linear reallocation

- (a) SIGReg post-training on wikitext (1500 steps, RTX 4080) reaches 0.777–0.788 R@1 ≈ free ABTT-8; whitening on top still improves (0.837) ⇒ partial reallocation, expensively learned.
- (b) Its checkpoint suppresses precisely the baseline's head subspace (variance in baseline top-16 PCs: 45%→16%).
- (c) On SciFact it catastrophically forgets (0.076 vs baseline 0.165; λ=0 control 0.047): weight-space adaptation is lossy; post-hoc transforms are (near-)invertible and safe. The earlier "eff_rank paradox" was a measurement-domain artifact.
- (d) Causal test — linear reallocator W=I+ΔW (590K params), InfoNCE, **encoder frozen**:
  - Generic pairs fail: 32K wikitext adjacent-span pairs → no effect on either eval (STS-B 0.720–0.727 ≈ identity; SciFact 0.155–0.163; 3 seeds; ≈ shuffled-pairs control; spectral signature unchanged). Diagnosis: in-batch negatives from a small homogeneous corpus are separable by the existing dominant axes — no pressure to reallocate. (Caveat: does not rule out web-scale diverse generic pairs.)
  - Paraphrase-grade pairs succeed: 1.1K STS-B gold train pairs → **R@1 0.8409, closing ~81% of the BERT→MiniLM gap** (0.716→0.871) on a frozen encoder. (+2.3pp over whitening 0.8182 — within noise at n=264; the defensible claim is the gap fraction, not superiority over whitening.)
  - Structural OOD safety made vivid: cond(W)=5.5e4 (aggressive) yet SciFact −0.2pp; SIGReg weight training: −8.9pp. Frozen-feature adaptation is aggressive in-domain, neutral OOD; weight adaptation is catastrophic even when mild.
  - Conclusion: **the features needed for near-SBERT paraphrase retrieval already exist in frozen BERT; what contrastive training must supply is the allocation, and learning it requires pairs that exhibit the task's confusable structure** — pair quality, not model capacity, is the binding constraint.
  - (e) Unsupervised in-domain pairs for corpus retrieval: W trained on 5.2K SciFact (title, abstract) pairs — no qrels/queries, same corpus access as in-domain whitening — reaches **0.421 nDCG@10** (3 seeds, ±0.005): +8pp over the best post-hoc transform (0.341), **closing 53% of the BERT→MiniLM gap** (0.165→0.647), frozen and linear. Shuffled-pairs control: 0.225 (generic title/abstract subspace alignment) — genuine pair structure contributes +19.5pp. Bonus: this W *also improves* STS-B (+4–5pp), i.e., learned reallocation transfers across domains where corpus-PCA statistics do not — matching the transfer pattern of weight training (SIGReg) without its OOD damage.
  - Full SciFact decomposition ladder: 0.165 identity → 0.187 whiten-transfer → 0.219 ABTT-64-transfer → 0.225 W-shuffled → 0.304 whiten-in-domain → 0.341 softwhiten-0.75 → 0.421 W-pairs → 0.647 MiniLM. Remaining ~47%: pair scale/diversity, hard negatives, or genuine nonlinearity — open.

## 8. Finding 6 — contrastive encoders carry the predicted signature

4 predictions confirmed on MiniLM + MPNet: head margins ≥ 0 (−0.03/+0.01 vs BERT −0.17); top-16 dominance 45%→24–29%; post-hoc transforms no longer help (SciFact: all hurt); ρ and between-cluster of head remain high ⇒ **reallocation, not removal** — the cluster information survives, deweighted below toxicity.

## 9. Honest negatives & limitations

- A first-order scalar predictor of transform quality (variance-weighted margin, fixed confusable set) achieves r=+0.97 within one basis family but **fails across bases** (Spearman −0.58): reweighting reshapes the eval covariance and the confusable structure. Open problem.
- cos_random measured on the eval set is itself a proxy for in-domain head dominance — which is why the isotropy literature's correlations were real even though the causal story and its prescriptions (global isotropy, cross-domain whitening, distribution-matching training) were wrong. Calibration failure: "perfectly isotropic" transforms span R@1 0.70–0.82.
- n=264/300 queries; English; mean pooling; 2 MLM + 2 contrastive encoders (same model family); cluster probe via k-means, not gold genres; hard negatives fixed under identity cosine; SBERT claim correlational until §7d.

## 10. Practical prescriptions

1. Fit reallocation statistics **in-domain** (on the candidate corpus); never transfer them across corpora.
2. Default to **softwhiten α≈0.75**, not full whitening.
3. For same-cluster confusable tasks (paraphrase mining), ABTT-16 is as good and cheaper.
4. Never post-train encoder weights for this — post-hoc is better in-domain and strictly safer OOD.

## Figures

- **Figure 1** (`paper/fig1_anatomy.pdf`): per-direction spectra in each model's own in-domain STS-B-train PCA basis, BERT (MLM, red) vs MiniLM (contrastive, blue). (a) hard-negative margin — BERT dips negative at the head, MiniLM stays ≥0; (b) gold-pair reliability ρ — both high at the head (information is *not* removed); (c) between-cluster ratio — both spike at the head (the head is the cluster/genre axis in both); (d) cumulative variance — BERT puts 45% in the top-16 PCs, MiniLM 29% (deweighting). Generated by `experiments/make_figures.py`.
- **Figure 2** (`paper/fig2_taskdep.pdf`): ABTT-k sweep. (a) STS-B R@1 rises as head PCs are removed, plateauing at full whitening; (b) SciFact nDCG@10 *falls* under ABTT and is maximized by partial flattening (softwhiten-0.75), not removal. Same instruments, opposite prescription.

## 11. Reproducibility

All numbers come from committed artifacts under `experiments/`; figures regenerate from them via `uv run python make_figures.py`. The figure script independently re-derives the headline values (BERT top-16 variance 0.450, margin PC0 −0.170; MiniLM 0.292 / −0.031; STS-B ABTT-16 0.818 = full whitening; SciFact ABTT-8 0.138 < identity 0.165 < softwhiten-0.75 0.341), matching the tables above.

| Claim / table | Source TSV |
|---|---|
| §3 STS-B ABTT sweep, whitening, softwhiten | `spectral_surgery.tsv` (`base/stsb-train`) |
| §3 DistilBERT plateau | `spectral_distilbert.tsv` |
| §4 margin / ρ / between-cluster spectrum | `spectral_margin.tsv`, `spectral_spectra.tsv` |
| §5 SciFact task-dependence | `spectral_scifact.tsv` (`scifact-corpus`) |
| §6 cross-domain dissociation, subspace overlap, coordinate ablation | `spectral_crossdomain.tsv`, `spectral_surgery.tsv` (axis-drop comments), `spectral_scifact.tsv` (head_universality) |
| §7a–c SIGReg case study, head suppression 45%→16% | `spectral_spectra.tsv` (subspace_overlap), `results.tsv` (BEIR), `spectral_surgery.tsv` (`sigreg/stsb-train`) |
| §7d causal reallocator (frozen W) | `spectral_reallocator.tsv` |
| §7e unsupervised SciFact reallocator | `spectral_realloc_scifact.tsv` |
| §8 contrastive signature | `spectral_contrastive.tsv` |

## TODO sebelum submit

- [x] §7d–e terisi dari `spectral_reallocator.tsv` + `spectral_realloc_scifact.tsv` (tangga dekomposisi penuh)
- [x] Figure 1 (anatomy spectra BERT vs MiniLM) + Figure 2 (ABTT sweep STS-B vs SciFact) — generated, `make_figures.py`
- [x] Related work paragraf per paper yang dikoreksi (Gao/Ethayarajh/Mu/Li/Su/Timkey/Rudman + contrastive) — nada hormat
- [x] Cek ulang angka vs TSV (independen via `make_figures.py`); n-query disclaimer di tabel utama
- [x] Konversi ke LaTeX (arXiv cs.CL) — `paper/retrievability.tex` + `related.tex`, kompilasi bersih 7 hal
- [x] Author/affiliation (Mukhlis Amien, Informatics UBN, amien@ubhinus.ac.id)
- [x] Verifikasi 9 sitasi BibTeX vs arXiv/ACL Anthology (2026-06-15): arXiv ID semua dicek; nomor halaman hanya dipasang yang terkonfirmasi (Ethayarajh/Timkey/SimCSE)
- [ ] (opsional) E5/BGE non-SBERT-family untuk merontokkan caveat "satu keluarga model" (§9)
- [ ] Pilih venue + format ulang sesuai template venue (lihat catatan venue di HANDOFF)
