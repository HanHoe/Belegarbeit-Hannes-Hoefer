---
address: c-000027
type: source
title: "Adam: A Method for Stochastic Optimization"
created: 2026-11-03
updated: 2026-11-03
status: active
source_id: src-cc85e0b271f953b9129a
year: 2015
venue: "International Conference on Learning Representations (ICLR)"
authors: "Diederik P. Kingma; Jimmy Ba"
source_kind: "foundational method"
tags:
  - source
---

# Adam: A Method for Stochastic Optimization

## Source
Kingma and Ba introduce Adam, a stochastic first-order optimization method. Published at ICLR 2015; local source PDF: `.raw/captured/section_4/1412.6980v9.pdf`. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980).

## Findings
- Adam maintains exponential moving averages of the stochastic gradient and its elementwise square, using them to adapt parameter-wise updates.
- The method applies bias correction to the moment estimates initialized at zero. The authors describe it as suitable for noisy, sparse, or non-stationary objectives.

## Limitations
This is an optimizer method, not evidence that a model trained with Adam will generalize. The convergence analysis uses stated online-convex assumptions.

## Evidence anchors
- Abstract and Section 2: moment estimates and update rule.
- Section 3: initialization-bias correction.
- Section 4: assumptions for the convergence analysis.
