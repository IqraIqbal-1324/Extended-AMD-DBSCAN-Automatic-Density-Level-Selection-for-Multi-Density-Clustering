import sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.cluster import KMeans
from amd_dbscan import *
from improvement1_experiment import gen_multidensity
QS=[None,0.75,0.90,0.95]   # None = paper's K-means centre
def eps_quantile(kdis, N, q):
    km=KMeans(n_clusters=N,n_init=10,random_state=0).fit(kdis.reshape(-1,1))
    if q is None: return np.sort(km.cluster_centers_.ravel())
    return np.sort([np.quantile(kdis[km.labels_==c],q) for c in range(N)])
def run(X,y):
    sd=sorted_distance_matrix(X); n=len(X)
    k,_,_,_=find_adaptive_k(X,sd,verbose=False); k=guard_k(k,n)
    kd=sd[:,min(k,n-1)]; N=auto_count_levels_silhouette(kd); out={}
    for q in QS:
        out[str(q)]=adjusted_rand_score(y,multi_density_dbscan(X,eps_quantile(kd,N,q),verbose=False))
    return out
seeds,rs,tag=(range(100,130),7,"tune") if sys.argv[1]=="tune" else (range(400,430),23,"held")
rng=np.random.default_rng(rs); rows=[]
for s in seeds:
    nc=int(rng.integers(4,9)); X,y=gen_multidensity(s,n_clusters=nc); r=run(X,y); r["seed"]=s; rows.append(r)
d=pd.DataFrame(rows); d.to_csv(f"epsq_{tag}.csv",index=False)
print(tag); print(d[[str(q) for q in QS]].mean().round(3).to_string())
