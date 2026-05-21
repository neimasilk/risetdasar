---
type: entity
created: 2026-04-23
updated: 2026-04-23
sources: [lewm]
tags: [person, researcher, ssl-theory, jepa]
---

# Randall Balestriero

## Profil singkat

- **Afiliasi saat ini**: Brown University (assistant professor).
- Sebelumnya: FAIR (Meta), Rice University (PhD under Richard Baraniuk).
- Fokus: **teori self-supervised learning**, spectral methods, geometry of deep networks.

## Mengapa relevan untuk riset kita

Balestriero adalah salah satu **theoretician utama di ekosistem LeCun / JEPA**. Dia bawa perspektif informasi-teoretik / spectral analysis ke SSL — ini yang membuat paper-papernya dense matematis tapi penting untuk memahami **kenapa** metode SSL bekerja (bukan cuma bahwa mereka bekerja).

Di LeWM, Balestriero co-author dan **authoriser mathematical backing** untuk SIGReg (via paper LeJEPA 2025).

## Kontribusi relevan (sebagian)

### SIGReg & LeJEPA (2025)
- **LeJEPA**: "Provable and scalable self-supervised learning without the heuristics" (arXiv:2511.08544).
- Originator SIGReg (Sketched Isotropic Gaussian Regularizer).
- Belum di-ingest di wiki kita; harus diingest untuk detail teori.

### Contrastive & non-contrastive duality (2022)
- Balestriero & LeCun (NeurIPS 2022): "Contrastive and non-contrastive SSL methods recover global and local spectral embedding methods".
- Menunjukkan SSL methods bisa diinterpretasikan lewat spectral embedding framework (classical manifold learning).
- Penting untuk menghubungkan deep SSL dengan statistical/spectral theory.

### Framework infrastructure
- Co-author `stable-pretraining` (2025, arXiv:2511.19484) — foundation model research tooling.
- Co-author `stable-worldmodel` (2026, arXiv:2602.08968) — reproducible world-model research.

### Geometry of deep networks
- Long line of work memahami DNN sebagai spline operators, continuous piecewise linear functions.
- Relevan untuk understanding **implicit bias** dari architectures.

## Gaya riset

- **Teoretical-first** — hampir semua paper punya proofs / spectral analysis.
- **Eksperimen mendukung teori**, bukan sebaliknya.
- Prolific collaborator dengan LeCun, Assran, dan lineage FAIR.

## Relevansi untuk riset kita

- Kalau kita ingin serang **aspek teoretis** dari JEPA / collapse (e.g., information-theoretic framework for anti-collapse), papernya adalah starting point mandatory.
- Spectral / manifold perspective adalah lens alternatif selain rate-distortion yang patut kita explore.

## Kolaborator utama

- **Yann LeCun** (NYU, former Meta) — lihat [yann-lecun](yann-lecun.md).
- **Lucas Maes** (Mila) — co-author LeWM, stable-worldmodel, stable-pretraining.
- **Quentin Le Lidec** (NYU) — co-author LeWM.
- **Richard Baraniuk** (Rice) — PhD advisor, spline-of-deep-networks line.

## Lihat juga

- [LeWM](lewm.md)
- [Yann LeCun](yann-lecun.md)
- [Gaussian Regularization (SIGReg)](../concepts/gaussian-regularization.md)
