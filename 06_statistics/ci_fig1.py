import numpy as np, pandas as pd
df = pd.read_csv("Wolf/merged_methylation_57_89.csv")
df["chrom"] = df["chrom"].astype(str)
THR, N_BOOT, SEED = 0.05, 5000, 12345

def run(d, label):
    a = d["methylation_value_57"].to_numpy()
    b = 1.0 - d["methylation_value_89"].to_numpy()          # ← ИНВЕРСИЯ TAPS
    codes = d["chrom"].astype("category").cat.codes.to_numpy(); nblk = codes.max()+1
    within = (np.abs(a-b) < THR).astype(float)
    S = np.zeros((nblk,7))
    np.add.at(S,(codes,0),1.0); np.add.at(S,(codes,1),a);   np.add.at(S,(codes,2),b)
    np.add.at(S,(codes,3),a*a); np.add.at(S,(codes,4),b*b); np.add.at(S,(codes,5),a*b)
    np.add.at(S,(codes,6),within)
    def st(s):
        n,sx,sy,sxx,syy,sxy,w = s
        return (sxy-sx*sy/n)/np.sqrt((sxx-sx*sx/n)*(syy-sy*sy/n)), w/n
    r0,f0 = st(S.sum(0))
    rng = np.random.default_rng(SEED); rb=np.empty(N_BOOT); fb=np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0,nblk,nblk); rb[i],fb[i] = st(S[idx].sum(0))
    rl,rh = np.percentile(rb,[2.5,97.5]); fl,fh = np.percentile(fb,[2.5,97.5])
    print(f"{label:26} n={len(d):>7} | r={r0:.3f} [{rl:.3f};{rh:.3f}] | <5пп={f0*100:.1f}% [{fl*100:.1f};{fh*100:.1f}]")

for cl, ctx in [("все контексты","all"),("только CG","CG")]:
    dc = df if ctx=="all" else df[df["context"]=="CG"]
    for hl, main in [("все хром.",False),("NC_ только",True)]:
        d = dc if not main else dc[dc["chrom"].str.startswith("NC_")]
        run(d, f"{cl}, {hl}")