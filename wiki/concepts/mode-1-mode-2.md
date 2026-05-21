---
type: concept
created: 2026-04-23
updated: 2026-04-23
sources: [lecun-2022-path-ami]
tags: [cognitive-architecture, planning, policy]
---

# Mode-1 vs Mode-2

## Ringkasan

Dua mode perception-action di arsitektur AMI LeCun, analog dengan **Kahneman's System 1 / System 2**:

- **Mode-1** = reaktif. Percept → policy module → action. Cepat, murah, no planning.
- **Mode-2** = deliberate planning. Actor propose actions → world model simulate → cost evaluate → iterate → execute. Model-predictive control.

## Mode-1: reactive behavior

```
x → Perception → s[0] → Policy A(s[0]) → a[0]
```

Tidak pakai world model. Policy module $A(s)$ langsung produce aksi. Bisa:
- Access short-term memory untuk history.
- Di-configure oleh configurator untuk task-specific behavior.

**Analog**: refleks, skill yang sudah well-learned, drive dari intrinsic cost.

## Mode-2: reasoning and planning

```
1. Perception  → s[0]
2. Actor       → propose (a[0], a[1], ..., a[T])
3. World model → simulate (s[1], ..., s[T])
4. Cost        → F(x) = Σ C(s[t])
5. Gradient/search over actions → minimize F
6. Execute first action, observe, repeat
7. Store (state, cost) to short-term memory
```

Ini **classical model-predictive control (MPC)** dengan receding horizon. Bedanya dengan MPC klasik: world model + cost dipelajari, bukan diturunkan analitis.

## Energy minimization framing

LeCun menggunakan istilah "**reasoning = energy minimization**." Planning → cari action sequence yang minimize cumulative energy (cost). Ini menyatukan reasoning, planning, inference ke dalam satu framework EBM.

Banyak reasoning klasik bisa di-recast sebagai energy min:
- Constraint satisfaction.
- Probabilistic inference (factor graphs).
- Logical reasoning (dengan energy terms untuk logical constraints).

## Transisi Mode-2 → Mode-1 (amortized inference)

Mode-2 expensive (per step butuh world model unroll + optimization). Untuk task yang sering diulang, distill ke Mode-1:

1. Run Mode-2, collect optimal action sequences $(\check{a}[0], \ldots, \check{a}[T])$.
2. Train policy module $A(s[t])$ to minimize $D(\check{a}[t], A(s[t]))$.
3. Setelah policy reliable, pakai Mode-1.

**Ini adalah learning new skills**: planning-derived actions jadi reactive policy. Mirror dengan "praktek berulang" manusia — awalnya deliberate (nyetir pertama kali), lama-lama otomatis.

Policy juga bisa **initialize** Mode-2 — provide starting point untuk optimization, mengurangi iteration count.

## Sifat arsitektural

- **Agent hanya fokus satu task kompleks pada satu waktu** — karena world model engine cuma satu, butuh di-configure untuk task saat ini.
- **Multiple policy modules** bisa ada — untuk multi-skill execution simultan di Mode-1.

## Koneksi dengan RL modern

- **Actor-critic RL**: actor = Mode-1 policy. Critic = evaluasi value. TAPI klasik RL tidak punya world model explicit.
- **Model-based RL** (Dreamer, MuZero): ada world model + policy. Close to Mode-1+Mode-2 framework, tapi generative world model biasanya.
- **AMI**: world model non-generative (JEPA), plus cost module yang terpisah dari critic standard RL, plus configurator. 

## Open questions

- Bagaimana configurator men-decompose task kompleks jadi sequence of subgoals yang bisa di-Mode-2-plan secara terpisah?
- Bagaimana balance Mode-2 vs Mode-1 time allocation secara otomatis?
- Apakah Mode-2 planning di text domain feasible? "Action" di text = next token, sequence = paragraph. Planning di-space aksi text...?

## Lihat juga

- [World Model](world-model.md)
- [LeCun 2022 AMI](../sources/lecun-2022-path-ami.md) — Section 3.1
