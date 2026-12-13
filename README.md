# Practice Like You Play — NFL Big Data Bowl 2027

The Combine WR **go route** tells us something about regular-season play speed that the 40 doesn't. At the same forty and weight, Go-Route Speed predicts per-game top speed: β +0.338 [+0.089, +0.586], permutation p .0071, n 63 WRs, 2023–2025 classes. This is a strong in-sample lead, not a validated tool. The limits are set out in the writeup.

- **Video (78 s):** https://youtu.be/5gPseqCEw7E
- **Writeup:** [submission/writeup.md](submission/writeup.md)
- **Notebook (rebuilds every number and figure):** [submission/notebook.ipynb](submission/notebook.ipynb). It is also on [Kaggle](https://www.kaggle.com/code/sridharsukumar/practice-like-you-play-bdb-2027).
- **Figures:** [submission/figures/](submission/figures/)
- **Evidence trail:** [analysis/final/gate/claims_ledger.md](analysis/final/gate/claims_ledger.md) is the source of every quoted number. `analysis/` also holds the exploratory work, the null results and the gate checks.

## Data

The competition data is licensed CC BY-NC and is **not** in this repo. Download it from the competition page into `data/nfl-big-data-bowl-2027/`, then run the notebook. On Kaggle, it finds the data under `/kaggle/input` automatically.

## Environment

Python 3.12 with pandas, pyarrow, numpy, scipy, statsmodels, scikit-learn and matplotlib.
