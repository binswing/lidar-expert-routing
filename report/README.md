# Report

The project report in Springer's LNCS format: [ML_261.pdf](ML_261.pdf), compiled from `main.tex` and `references.bib`.

## Compiling

The laptop has MiKTeX with the LNCS class: in this folder, `latexmk -pdf -outdir=../results/report main.tex` builds the report into the git-ignored `results/report/`. On Overleaf:

1. New project from the Springer LNCS template (it brings `llncs.cls` and `splncs04.bst`).
2. Replace its main file with `main.tex` and add `references.bib`, under exactly that name and in the same folder as `main.tex` (`main.tex` reads `\bibliography{references}`; the template's own sample `.bib` is not used). Upload `example_labels.png` and `example_routing.png` to the same folder.
3. Compile with pdfLaTeX and BibTeX.

If the citations come out as `[?]` and the References section is empty, BibTeX found no bibliography. The log usually says `I couldn't open database file references.bib`. Check the file's name and place, then use Overleaf's "Recompile from scratch" so that no stale `.bbl` file is reused.

## What is not filled in yet

- The values of the single evaluation on final_eval (sequence 08) are filled in (9 Dec) from `scripts/final_eval.py --table` (`scripts/molab/result/23_final_eval.ipynb`); `\FE{...}` (red) would mark one that is still missing, and none is left.
- `\TODO{...}` (blue) would mark an open decision of the author; none is left (27 Dec). The author's name uses the T5 font encoding; the fonts are Latin Modern (package `lm`). MiKTeX and Overleaf have both.
- Figs. 1 and 4 (scans seen from above) are the files `example_labels.png` and `example_routing.png` in this folder, drawn by `scripts/example_scans.py` (`scripts/molab/result/29_example_scans.ipynb`).
- Other figures: Fig. 2 (mIoU per range bin; router minus averaging on both splits) and Fig. 3 (the router's weight per class and range bin) are pgfplots and coloured tables written by a script from the printed final_eval tables; they need `pgfplots`, which Overleaf has. Fig. 5 (reliability diagrams) is written the same way from `scripts/final_eval.py --reliability` (`scripts/molab/result/24_reliability.ipynb`).

Every number already in the text comes from a script of this repository and is recorded in `docs/PLAN.md` §16. Every entry of the bibliography was checked against its publisher's record on 27 Dec 2026.
