#!/usr/bin/env python3
"""Benchmark TAPS methylation callers against methylsim truth + break down weak spots.

Callers compared per CpG (keyed by the top-strand C, 1-based genomic position):
  * bsbolt-adapt : the CORRECT "Подход A" — STRAND-AWARE count straight from the BSBolt
                   BAM using BSBolt's own XG tag (no oracle, no 1-beta inversion):
                     XG=CT (C2T read) -> count C/T at a reference CpG-C
                     XG=GA (G2A read) -> count G/A at a reference CpG-G
                   methylation = converted-base fraction (T-frac at C, A-frac at G), pooled
                   onto the top-strand C. This is what BSBolt's stock CallMethylation should
                   produce for TAPS but does not (it pools both strands per cytosine).
  * bsbolt-stock : BSBolt CallMethylation CGmap, inverted (1-meth_level) + strand-merged —
                   kept as a CONTRAST to show the ~2x dilution of the naive adaptation.
  * rastair      : rastair --bed beta_est (TAPS-native; per-strand rows folded by depth).

Usage (defaults assume ~/simulation/methylsim-human):
  compare_meth.py [reference.fa] [bam] [truth.tsv] [snps.tsv] [cgmap.gz] [rastair.bed.gz]
"""
import sys, gzip, math, bisect
from collections import Counter, defaultdict
import pysam

REF   = sys.argv[1] if len(sys.argv) > 1 else "ref/human/ncbi_dataset/data/GCF_000001405.40/chr19.fna"
BAM   = sys.argv[2] if len(sys.argv) > 2 else "out/taps/bsb_aln.sorted.bam"
TRUTH = sys.argv[3] if len(sys.argv) > 3 else "out/taps/cpg_methylation.tsv"
SNPS  = sys.argv[4] if len(sys.argv) > 4 else "out/taps/truth_snps.tsv"
CGMAP = sys.argv[5] if len(sys.argv) > 5 else "out/taps/bsbolt_calls.CGmap.gz"
RAST  = sys.argv[6] if len(sys.argv) > 6 else "out/taps/rastair_calls.bed.gz"
MIN_COV = 4

def op(p): return gzip.open(p, "rt") if p.endswith(".gz") else open(p)

# ---- truth + SNPs -----------------------------------------------------------------------
truth = {}; chrom = None
with open(TRUTH) as fh:
    next(fh)
    for ln in fh:
        f = ln.rstrip("\n").split("\t")
        if len(f) < 6 or f[5] != "CpG": continue
        chrom = f[2]; truth[int(f[3])] = float(f[4])
tpos = sorted(truth); print(f"truth: {len(truth)} CpGs on {chrom}")
win_lo, win_hi = tpos[0], tpos[-1]

snp_pos = []; snp_mimic = set()
with open(SNPS) as fh:
    next(fh)
    for ln in fh:
        f = ln.rstrip("\n").split("\t")
        if len(f) < 7: continue
        p = int(f[3]); snp_pos.append(p)
        if (f[4], f[5]) in (("C","T"), ("G","A")): snp_mimic.add(p)
snp_pos.sort(); print(f"SNPs: {len(snp_pos)} ({len(snp_mimic)} C>T/G>A)")
def dist_snp(p1):
    if not snp_pos: return 10**9, False
    best=10**9; mim=False
    for p in (p1, p1+1):
        i=bisect.bisect_left(snp_pos,p)
        for j in (i-1,i):
            if 0<=j<len(snp_pos):
                d=abs(snp_pos[j]-p)
                if d<best: best=d
                if d<=1 and snp_pos[j] in snp_mimic: mim=True
    return best,mim
def density(p1,half=500):
    return bisect.bisect_right(tpos,p1+half)-bisect.bisect_left(tpos,p1-half)-1

# ---- bsbolt-adapt: strand-aware from the BAM via the XG tag ------------------------------
ref = pysam.FastaFile(REF).fetch(chrom)
acov=Counter(); aconv=Counter(); n_reads=0
bam=pysam.AlignmentFile(BAM)
for r in bam.fetch(chrom):
    if r.is_unmapped or r.is_secondary or r.is_supplementary: continue
    seq=r.query_sequence
    if seq is None: continue
    # DIRECTIONAL single-end TAPS: the strand of origin is the read's MAPPING ORIENTATION
    # (forward = OT -> count C/T at the CpG-C; reverse = OB -> count G/A at the CpG-G).
    # query_sequence is forward-reference oriented, so a reverse read already reads G/A here.
    # (Do NOT use the XG tag: for a directional library both OT and OB are C2T reads --
    # Watson_C2T and Crick_C2T -- so XG cannot distinguish them; Watson vs Crick = orientation.)
    is_ot = not r.is_reverse
    n_reads+=1
    for qi,rp in r.get_aligned_pairs(matches_only=True):
        if rp is None or qi is None or rp>=len(ref): continue
        b=seq[qi]
        if is_ot and ref[rp]=="C" and rp+1<len(ref) and ref[rp+1]=="G":
            if b in "CT": acov[rp+1]+=1; aconv[rp+1]+=(b=="T")   # top-C 1-based = rp+1
        elif (not is_ot) and ref[rp]=="G" and rp>=1 and ref[rp-1]=="C":
            if b in "GA": acov[rp]+=1; aconv[rp]+=(b=="A")        # top-C 1-based = rp
print(f"bsbolt-adapt (orientation-based, directional SE): {n_reads} reads used")
def bsbolt_adapt(p): return (aconv[p]/acov[p], acov[p]) if acov[p] else (None,0)

# ---- bsbolt-stock: CGmap inverted + merged (contrast) -----------------------------------
cell={}
try:
    for ln in op(CGMAP):
        if ln.startswith("#"): continue
        f=ln.rstrip("\n").split("\t")
        if len(f)<8 or f[3]!="CG": continue
        try: cell[(int(f[2]),f[1])]=(int(f[6]),int(f[7]))
        except ValueError: continue
    have_stock=True
except FileNotFoundError: have_stock=False
def bsbolt_stock(p):
    mc=ac=0
    for k in ((p,"C"),(p+1,"G")):
        if k in cell: mc+=cell[k][0]; ac+=cell[k][1]
    return (1-mc/ac, ac) if ac else (None,0)

# ---- rastair: per-strand bed rows folded by informative depth ---------------------------
racc=defaultdict(lambda:[0.0,0])
try:
    for ln in op(RAST):
        if ln.startswith(("#","track","browser")): continue
        f=ln.rstrip("\n").split("\t")
        if len(f)<8: continue
        try:
            start=int(f[1]); strand=f[5]; unmod=int(f[6]); mod=int(f[7])
        except (ValueError,IndexError): continue
        w=mod+unmod
        if w==0: continue
        try: beta=float(f[4])
        except (ValueError,IndexError): beta=mod/w
        key=start+1 if strand!="-" else start
        racc[key][0]+=beta*w; racc[key][1]+=w
    ras={k:(v[0]/v[1],v[1]) for k,v in racc.items() if v[1]>0}; have_ras=True
except FileNotFoundError: have_ras=False
def rastair(p): return ras.get(p,(None,0))

# ---- metrics ----------------------------------------------------------------------------
def pearson(xs,ys):
    n=len(xs)
    if n<2: return float('nan')
    mx=sum(xs)/n; my=sum(ys)/n
    sxy=sum((a-mx)*(b-my) for a,b in zip(xs,ys)); sxx=sum((a-mx)**2 for a in xs); syy=sum((b-my)**2 for b in ys)
    return sxy/math.sqrt(sxx*syy) if sxx>0 and syy>0 else float('nan')
def spearman(xs,ys):
    def rk(v):
        o=sorted(range(len(v)),key=lambda i:v[i]); r=[0.0]*len(v); i=0
        while i<len(v):
            j=i
            while j+1<len(v) and v[o[j+1]]==v[o[i]]: j+=1
            for k in range(i,j+1): r[o[k]]=(i+j)/2.0+1
            i=j+1
        return r
    return pearson(rk(xs),rk(ys))
def st(pairs):
    if not pairs: return "n=0"
    t=[a for a,b in pairs]; o=[b for a,b in pairs]; n=len(pairs)
    return (f"n={n:6d}  MAE={sum(abs(b-a) for a,b in pairs)/n:.4f}  "
            f"RMSE={math.sqrt(sum((b-a)**2 for a,b in pairs)/n):.4f}  "
            f"bias={sum(b-a for a,b in pairs)/n:+.4f}  r={pearson(t,o):.4f}  rho={spearman(t,o):.4f}")

tools=[("bsbolt-adapt",bsbolt_adapt),("rastair",rastair)]
print("\n"+"="*80); print(f"HEADLINE (cov>={MIN_COV}, vs truth)"); print("="*80)
covered={}
for name,fn in [("bsbolt-adapt",bsbolt_adapt),("bsbolt-stock",bsbolt_stock),("rastair",rastair)]:
    if name=="bsbolt-stock" and not have_stock: continue
    if name=="rastair" and not have_ras: continue
    rows=[]; ncall=0
    for p,tb in truth.items():
        ob,c=fn(p)
        if ob is None or c==0: continue
        ncall+=1
        if c>=MIN_COV: rows.append((tb,ob,c,p))
    covered[name]=rows
    print(f"{name:14s} called={ncall:6d}/{len(truth)} ({100*ncall/len(truth):5.1f}%)  {st([(a,b) for a,b,_,_ in rows])}")

# ---- weak-spot breakdown (real callers: bsbolt-adapt + rastair) --------------------------
def report(name,rows,keyfn,bins,label):
    print(f"\n--- {name}: error by {label} ---")
    buck=defaultdict(list)
    for tb,ob,c,p in rows: buck[keyfn(tb,ob,c,p)].append((tb,ob))
    for b in bins: print(f"  {b:>16}: {st(buck.get(b,[]))}")
covk=lambda tb,ob,c,p: ("1-3" if c<4 else "4-7" if c<8 else "8-14" if c<15 else "15-29" if c<30 else "30-59" if c<60 else "60+")
betak=lambda tb,ob,c,p: ("[0,0.1]" if tb<=0.1 else "(0.1,0.3]" if tb<=0.3 else "(0.3,0.7]" if tb<=0.7 else "(0.7,0.9]" if tb<=0.9 else "(0.9,1.0]")
snpk=lambda tb,ob,c,p: (lambda d:("0" if d==0 else "1" if d==1 else "2-5" if d<=5 else "6-20" if d<=20 else "21-100" if d<=100 else ">100"))(dist_snp(p)[0])
densk=lambda tb,ob,c,p: (lambda n:("sparse(0-2)" if n<=2 else "med(3-10)" if n<=10 else "dense(11-30)" if n<=30 else "island(31+)"))(density(p))
for name in ("bsbolt-adapt","rastair"):
    if name not in covered: continue
    rows=covered[name]
    print("\n"+"="*80); print(f"WEAK-SPOT BREAKDOWN — {name} (cov>={MIN_COV})"); print("="*80)
    report(name,rows,covk,["1-3","4-7","8-14","15-29","30-59","60+"],"coverage")
    report(name,rows,betak,["[0,0.1]","(0.1,0.3]","(0.3,0.7]","(0.7,0.9]","(0.9,1.0]"],"truth beta")
    report(name,rows,snpk,["0","1","2-5","6-20","21-100",">100"],"distance to nearest SNP (bp)")
    report(name,rows,densk,["sparse(0-2)","med(3-10)","dense(11-30)","island(31+)"],"local CpG density (+/-500bp)")
    mim=[(tb,ob) for tb,ob,c,p in rows if dist_snp(p)[1]]
    print(f"\n  CpGs within 1bp of a C>T/G>A SNP: {st(mim)}")

print("\n"+"="*80); print("DROPOUT (truth CpGs a tool did not call)"); print("="*80)
for name,fn in tools:
    if name not in covered: continue
    miss=[p for p in truth if fn(p)[0] is None or fn(p)[1]==0]
    nsnp=sum(1 for p in miss if dist_snp(p)[0]<=1)
    print(f"{name:14s} dropout={len(miss):5d}/{len(truth)} ({100*len(miss)/len(truth):.1f}%)  of which <=1bp from SNP: {nsnp}")
print("\nDONE.")
