# Report (CS-433 Project 2)

- `report.tex`: the report, in the course's IEEE template (`IEEEtran.cls`, `IEEEtran.bst`), with `literature.bib`.
- `figures/`: the two Phase 1 figures, drawn by `scripts/figures.py` from the per-run scores in `scripts/data.py`.
- `scripts/tables.py`: recomputes every mean and SD in Table I from `scripts/data.py` and checks Final = (Code + Math) / 2.

Numbers still to fill in are shown in **red** in the PDF (`\tbd{...}` in the source).

Build (from the repository root):

```bash
python report/scripts/figures.py
cd report && pdflatex report && bibtex report && pdflatex report && pdflatex report
```
