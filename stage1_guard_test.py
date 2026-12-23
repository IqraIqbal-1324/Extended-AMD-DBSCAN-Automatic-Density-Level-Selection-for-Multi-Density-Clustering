import warnings, numpy as np, pandas as pd, sys
warnings.filterwarnings("ignore")
from amd_dbscan import *
from improvement1_experiment import gen_multidensity

CAPS=[None,0.02,0.05,0.10,0.20]
def run(X,y):
    sd=sorted_distance_matrix(X); n=len(X)
    k,_,_,_=find_adaptive_k(X,sd,verbose=False)
    out={"k":k,"n":n}
    lab_db,_=single_dbscan_baseline(sd,X); out["single"]=adjusted_rand_score(y,lab_db)
    for c in CAPS:
        kk=k if c is None else min(k,max(5,int(c*n)))
        eps,_=candidate_eps_list(sd,kk,auto=True,verbose=False)
        lab=multi_density_dbscan(X,eps,verbose=False)
        out[f"cap{c}"]=adjusted_rand_score(y,lab)
    return out
def block(seeds,seed_rng):
    rng=np.random.default_rng(seed_rng); rows=[]
    for s in seeds:
        nc=int(rng.integers(4,9)); X,y=gen_multidensity(s,n_clusters=nc)
        r=run(X,y); r["seed"]=s; rows.append(r)
    return pd.DataFrame(rows)
tune=block(range(100,130),7); tune.to_csv("cap_tune.csv",index=False)
held=block(range(200,230),11); held.to_csv("cap_held.csv",index=False)
for nm,d in [("TUNE seeds100-129",tune),("HELD-OUT seeds200-229",held)]:
    print(nm); print(d[["single"]+[f"cap{c}" for c in CAPS]].mean().round(3).to_string())
    print("k/n max:",(d.k/d.n).max().round(2))
