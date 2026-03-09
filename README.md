# dpo_alignment_prelim

This repo contains the DPO alignment paper bundle:

- `template.tex`, `references.bib`, `neurips_2019.sty`, `acl_natbib.bst`
- `template.pdf`
- `figures/` with the current paper figures
- `pull_and_plot.py` with cached sweep data in `data/sweep_data.json`
- `make_adherence_plots.py` with cached adherence summaries in `data/bloom_results/`

## Rebuild plots

```bash
source .venv/bin/activate
python pull_and_plot.py --plot-only
python make_adherence_plots.py
```

## Rebuild paper

```bash
latexmk -pdf -bibtex template.tex
```
