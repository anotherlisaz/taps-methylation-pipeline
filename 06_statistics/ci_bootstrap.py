import sys
import numpy as np
import pandas as pd

FILE_A, FILE_B = sys.argv[1], sys.argv[2]
MIN_COV, N_BOOT, SEED = 5, 5000, 12345
MAIN_ONLY = True          # True = блоки только по хромосомам NC_*, без скаффолдов
COLS = ["chrom", "pos", "beta", "M", "cov"]

def load(path):
    df = pd.read_csv(path, sep="\t", header=None, names=COLS,
                     dtype={"chrom": str, "pos": np.int64, "beta": np.float64,
                            "M": np.int64, "cov": np.int64})
    df = df[df["cov"] >= MIN_COV]            # <-- скобки, не df.cov
    if MAIN_ONLY:
        df = df[df["chrom"].str.startswith("NC_")]
    return df[["chrom", "pos", "beta"]]

m = load(FILE_A).merge(load(FILE_B), on=["chrom", "pos"], suffixes=("_a", "_b"))
print(f"общих CpG (cov>={MIN_COV}): {len(m):,} | хромосом-блоков: {m['chrom'].nunique()}")

rows = []
for _, d in m.groupby("chrom"):
    a, b = d["beta_a"].to_numpy(), d["beta_b"].to_numpy()
    rows.append((len(a), a.sum(), b.sum(), (a*a).sum(), (b*b).sum(),
                 (a*b).sum(), np.abs(a-b).sum(), ((a-b)**2).sum()))
B = np.array(rows, dtype=np.float64)

def metrics(S):
    n, sa, sb, saa, sbb, sab, sad, ssd = S
    r = (sab - sa*sb/n) / np.sqrt((saa - sa*sa/n) * (sbb - sb*sb/n))
    return r, sad/n, np.sqrt(ssd/n)

point = metrics(B.sum(0))
rng = np.random.default_rng(SEED)
boot = np.array([metrics(B[rng.integers(0, len(B), len(B))].sum(0)) for _ in range(N_BOOT)])

print("\nметрика     оценка    95% ДИ")
for j, nm in enumerate(["Pearson r", "MAE", "RMSE"]):
    lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
    print(f"{nm:10} {point[j]:.4f}  [{lo:.4f}; {hi:.4f}]")