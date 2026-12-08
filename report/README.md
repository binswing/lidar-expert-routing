# Report

The project report in Springer's LNCS format (`main.tex`, `references.bib`).

## Compiling

There is no LaTeX installation in this repository's environment. Compile on Overleaf:

1. New project from the Springer LNCS template (it brings `llncs.cls` and `splncs04.bst`).
2. Replace its main file with `main.tex` and add `references.bib`.
3. Compile with pdfLaTeX and BibTeX.

## What is not filled in yet

- `\FE{...}` (red) marks every value of the single evaluation on final_eval (sequence 08). They are filled in from `scripts/final_eval.py --table` once the job has stored its scores; none is guessed.
- `\TODO{...}` (blue) marks the authors' decisions: names, institution, repository link, and the AI-use statement, which depends on the instructor's policy (PLAN §2, §16).
- Figures (the router's weight per range and class, reliability diagrams) are made from the stored final_eval scores.

Every number already in the text comes from a script of this repository and is recorded in `docs/PLAN.md` §16. The bibliography should be checked against the sources before submission.
