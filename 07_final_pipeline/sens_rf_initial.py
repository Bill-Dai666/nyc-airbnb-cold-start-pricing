import numpy as np, pandas as pd
from pathlib import Path; F=str(Path(__file__).resolve().parents[1]/"results")
for st in ["A","B"]:
    d=pd.read_csv(f"{F}/stage{st}/test_predictions.csv",dtype={"id":str,"host_id":str})
    ri=pd.read_csv(f"{F}/stage{st}/rf_initial_test.csv",dtype={"id":str})
    d=d.merge(ri,on=["snapshot","id"],validate="1:1")
    y,price=d.y.to_numpy(),d.price_num.to_numpy(); lg=d.long_term.astype(float).to_numpy()==1
    P={"RF initial":d.rf_init.to_numpy(),"RF tuned":d.rf.to_numpy(),"LightGBM":d.lgb.to_numpy(),
       "Avg(RF initial,LGB)":(d.rf_init+d.lgb).to_numpy()/2,"Avg(RF tuned,LGB)":d.avg.to_numpy()}
    hosts,inv=np.unique(d.host_id,return_inverse=True);H=len(hosts)
    W=np.random.default_rng(7).multinomial(H,np.ones(H)/H,size=2000).astype(float)
    G={"Combined":np.ones(len(d),bool),"Long-term":lg,"Short-term":~lg}
    def sse(p,m): return np.bincount(inv,np.where(m,(y-p)**2,0),H)
    print(f"\n=== Stage {st} ({'June' if st=='A' else 'September'}), log RMSE ===")
    rows=[]
    for k,p in P.items():
        rows.append([k]+[round(float(np.sqrt(np.mean((y[m]-p[m])**2))),4) for m in G.values()]+[round(float(np.mean(np.abs(np.exp(p)-price))),2)])
    print(pd.DataFrame(rows,columns=["model"]+list(G)+["MAE$ (combined)"]).to_string(index=False))
    for a,b in [("RF tuned","RF initial"),("Avg(RF tuned,LGB)","Avg(RF initial,LGB)"),("LightGBM","RF initial")]:
        s=[]
        for g,m in G.items():
            n=np.bincount(inv,m.astype(float),H); sa,sb=sse(P[a],m),sse(P[b],m)
            diff=np.sqrt((W@sb)/(W@n))-np.sqrt((W@sa)/(W@n))
            pt=np.sqrt(sb.sum()/n.sum())-np.sqrt(sa.sum()/n.sum()); lo,hi=np.percentile(diff,[2.5,97.5])
            s.append(f"{g} {pt:+.4f} [{lo:+.4f},{hi:+.4f}]")
        print(f"  {a} vs {b}: "+" | ".join(s))
