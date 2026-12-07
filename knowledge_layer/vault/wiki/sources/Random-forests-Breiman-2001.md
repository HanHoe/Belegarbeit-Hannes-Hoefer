---
address: c-000030
type: source
title: "Random Forests"
created: 2026-11-03
updated: 2026-11-03
status: active
source_id: src-ce0e0c4340e1c5abee19
year: 2001
venue: "Machine Learning, 45, 5-32"
authors: "Leo Breiman"
source_kind: "foundational method"
doi: "10.1023/A:1010933404324"
tags:
  - source
---

# Random Forests

## Source
Breiman presents the random forest method for classification and regression. *Machine Learning*, 45, 5-32. DOI: [10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324). Local source PDF: `.raw/captured/section_4/A_1010933404324.pdf`.

## Findings
- A random forest combines tree predictors grown with independently sampled randomization and aggregates their predictions by voting (classification) or averaging (regression).
- The paper's generalization-error analysis relates forest performance to individual-tree strength and dependence/correlation; it also describes out-of-bag estimates for monitoring error and variable importance.

## Limitations
The theoretical relationships and experiments in this foundational paper do not determine the performance of a particular feature set, split, or implementation in the table-tennis task.

## Evidence anchors
- Abstract and Sections 1-2: forest definition, convergence, and strength/correlation analysis.
- Sections 3-4: random feature selection and out-of-bag estimates.
