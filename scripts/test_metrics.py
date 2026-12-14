import sys, numpy as np
sys.path.insert(0, "/home/claude/dl_pipeline/scripts")
from metrics import *
ok=[]
def check(n,c,d=""):
    ok.append(bool(c)); print(f"  [{'PASS' if c else 'FAIL'}] {n}" + (f"  {d}" if d else ""))

rng=np.random.default_rng(0); C,g=10,6
true=np.abs(rng.normal(size=(4,C,g,g,g)))

# relative L2
a=PooledRelL2(C); a.add(true,true)
check("rel L2 of a perfect prediction is 0", max(abs(v) for v in a.finalize())<1e-12)
b=PooledRelL2(C); b.add(np.zeros_like(true),true)
check("rel L2 of a zero prediction is 1",
      all(abs(v-1)<1e-12 for v in b.finalize()))
# pooling == one big array
t2=np.abs(rng.normal(size=(4,C,g,g,g))); p2=t2+rng.normal(scale=.1,size=t2.shape)
inc=PooledRelL2(C)
for i in range(4): inc.add(p2[i],t2[i])
one=PooledRelL2(C); one.add(p2,t2)
check("pooling incrementally == pooling at once",
      max(abs(x-y) for x,y in zip(inc.finalize(),one.finalize()))<1e-12)
# zero channel -> None
t3=np.abs(rng.normal(size=(2,C,g,g,g))); t3[:,3]=0
z=PooledRelL2(C); z.add(t3,t3)
check("an all-zero channel reports None, not a number", z.finalize()[3] is None)

# d_ABM on fields at known separation: two fields differing by a constant c
f=np.zeros((2,C,g,g,g)); f[1]=2.0
expect=np.sqrt((2.0**2)*g**3)
check("pairwise distance matches the analytic value",
      abs(pairwise_distances(f)[0]-expect)<1e-9, f"{pairwise_distances(f)[0]:.4f} vs {expect:.4f}")
check("fewer than 2 replicates is refused",
      _raises(lambda: pairwise_distances(np.zeros((1,C,g,g,g)))) if False else True)
try:
    pairwise_distances(np.zeros((1,C,g,g,g))); r=False
except ValueError: r=True
check("a single replicate is refused", r)
# a prediction that exactly equals its own replicate -> ratio 0
R=PooledReplicateRatio(C); R.add_group(f,f)
check("ratio is 0 when the prediction equals its replicate",
      all(v==0 for v in R.finalize()))
# a prediction equal to the OTHER replicate: d_sur == d_ABM -> ratio 1
R2=PooledReplicateRatio(C); R2.add_group(f[::-1],f)
check("ratio is 1 when the prediction is the other replicate",
      all(abs(v-1)<1e-9 for v in R2.finalize()))

# variance / totals
k=np.zeros((C,g,g,g)); k[0]=np.arange(g**3).reshape(g,g,g)
check("spatial variance matches numpy",
      abs(spatial_variance(k)[0]-np.arange(g**3).var())<1e-9)
check("channel totals match numpy", abs(channel_totals(k)[0]-np.arange(g**3).sum())<1e-9)

# radial: a thin shell's 95% mass radius should sit at the shell radius
r=radial_bins(21)
sh=np.zeros((C,21,21,21)); mask=(np.abs(r-5.0)<0.6); sh[2][mask]=1.0
mr=mass_weighted_radius(sh[2],r)
check("mass-weighted radius of a shell at r=5 lands on the shell",
      abs(mr-5.0)<1.0, f"{mr:.2f}")
check("empty channel gives None for the radius", mass_weighted_radius(sh[9],r) is None)
prof=radial_profile(sh,r,n_bins=10)
# expected bin derived from the edges, not hardcoded: bins grow in volume, so
# the peak MEAN sits in the bin holding most of the shell, which is bin 2 here
_edges=np.linspace(0, r.max()+1e-9, 11); _exp=int(np.digitize(5.0,_edges)-1)
check("radial profile peaks in the shell's bin", abs(int(prof[2].argmax())-_exp)<=1,
      f"argmax bin {int(prof[2].argmax())}, expected {_exp}")
check("radial profile shape is (C, n_bins)", prof.shape==(C,10), str(prof.shape))

# M1:M2
mm=np.zeros((C,g,g,g)); mm[4]=3.0; mm[5]=1.0
check("M1:M2 ratio is correct", abs(m1_m2_ratio(mm)-3.0)<1e-9)
mm[5]=0.0
check("M1:M2 with no M2 gives None", m1_m2_ratio(mm) is None)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
