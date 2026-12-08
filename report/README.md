# Report

The project report in Springer's LNCS format (`main.tex`, `references.bib`).

## Compiling

There is no LaTeX installation in this repository's environment. Compile on Overleaf:

1. New project from the Springer LNCS template (it brings `llncs.cls` and `splncs04.bst`).
2. Replace its main file with `main.tex` and add `references.bib`.
3. Compile with pdfLaTeX and BibTeX.

## What is not filled in yet

- The values of the single evaluation on final_eval (sequence 08) are filled in (9 Dec) from `scripts/final_eval.py --table` (`scripts/molab/result/23_final_eval.ipynb`); `\FE{...}` (red) would mark one that is still missing, and none is left.
- `\TODO{...}` (blue) marks the authors' decisions: names, institution, repository link, and the AI-use statement, which depends on the instructor's policy (PLAN §2, §16).
- Figures: Fig. 1 (mIoU per range bin; router minus averaging on both splits) and Fig. 2 (the router's weight per class and range bin) are pgfplots and coloured tables written by a script from the printed final_eval tables; they need `pgfplots`, which Overleaf has. Reliability diagrams are not included: their data is only in the stored scores (`final_eval/scores.json`), which one more molab cell would print.

Every number already in the text comes from a script of this repository and is recorded in `docs/PLAN.md` §16. The bibliography should be checked against the sources before submission.
