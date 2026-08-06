import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

FILE_A, FILE_B = sys.argv[1], sys.argv[2]   # A = метод (score), B = эталон (для AUC)
MIN_COV, N_BOOT, SEED = 5, 5000, 12345
MAIN_ONLY = True
THRESH, NBINS = 0.5, 1000      # порог бинаризации статуса (по эталону B); бины для AUC
COLS = ["chrom", "pos", "beta", "M", "cov"]

def load(path):
    df = pd.read_csv(path, sep="\t", header=None, names=COLS,
                     dtype={"chrom": str, "pos": np.int64, "beta": np.float64,
                            "M": np.int64, "cov": np.int64})
    df = df[df["cov"] >= MIN_COV]
    if MAIN_ONLY:
        df = df[df["chrom"].str.startswith("NC_")]
    return df[["chrom", "pos", "beta"]]

m = load(FILE_A).merge(load(FILE_B), on=["chrom", "pos"], suffixes=("_a", "_b"))
print(f"общих CpG (cov>={MIN_COV}): {len(m):,} | блоков: {m['chrom'].nunique()}")
a, b = m["beta_a"].to_numpy(), m["beta_b"].to_numpy()
codes = m["chrom"].astype("category").cat.codes.to_numpy()
nblk = codes.max() + 1

# ---- Spearman ρ: суф. статистики Пирсона по глобальным рангам ----
ra, rb = rankdata(a), rankdata(b)
S = np.zeros((nblk, 6))
for j, v in enumerate((np.ones_like(ra), ra, rb, ra*ra, rb*rb, ra*rb)):
    np.add.at(S, (codes,), 0)            # init noop
    np.add.at(S[:, j], codes, v)
def pearson(s):
    n, sx, sy, sxx, syy, sxy = s
    return (sxy - sx*sy/n) / np.sqrt((sxx - sx*sx/n)*(syy - sy*sy/n))

# ---- AUC: гистограммы score(a) по бинам, метка = (b >= THRESH) ----
label = (b >= THRESH).astype(np.float64)
binidx = np.clip((a*NBINS).astype(np.int64), 0, NBINS-1)
POS = np.zeros((nblk, NBINS)); NEG = np.zeros((nblk, NBINS))
np.add.at(POS, (codes, binidx), label)
np.add.at(NEG, (codes, binidx), 1.0-label)
def auc(pos, neg):
    Np, Nn = pos.sum(), neg.sum()
    if Np == 0 or Nn == 0: return np.nan
    below = np.cumsum(neg) - neg
    return float(np.sum(pos*(below + 0.5*neg)) / (Np*Nn))

rng = np.random.default_rng(SEED)
rho0, auc0 = pearson(S.sum(0)), auc(POS.sum(0), NEG.sum(0))
rb_, ab_ = np.empty(N_BOOT), np.empty(N_BOOT)
for i in range(N_BOOT):
    idx = rng.integers(0, nblk, nblk)
    rb_[i] = pearson(S[idx].sum(0))
    ab_[i] = auc(POS[idx].sum(0), NEG[idx].sum(0))

print("\nметрика      оценка    95% ДИ")
lo, hi = np.percentile(rb_, [2.5, 97.5]); print(f"Spearman ρ  {rho0:.4f}  [{lo:.4f}; {hi:.4f}]")
lo, hi = np.percentile(ab_, [2.5, 97.5]); print(f"AUC         {auc0:.4f}  [{lo:.4f}; {hi:.4f}]")