import sys, numpy as np, pandas as pd
O = sys.argv[1]
rf = pd.read_csv(f"{O}/rf_june_predictions.csv", dtype={"id": str})[["id","host_id","actual_log","price_num","long_term","pred_log"]].rename(columns={"pred_log":"rf"})
rt = pd.read_csv(f"{O}/residual_predictions.csv.gz", dtype={"id": str})[["id","rf_residual_text"]].rename(columns={"rf_residual_text":"rf_t"})
lg = pd.read_csv(f"{O}/lightgbm_text_predictions.csv.gz", dtype={"id": str})[["id","y","base_log","corrected_log"]].rename(columns={"base_log":"lg","corrected_log":"lg_t"})
rg = pd.read_csv(f"{O}/ridge_text_predictions.csv.gz", dtype={"id": str})[["id","ridge_structured","ridge_residual_text"]].rename(columns={"ridge_structured":"rd","ridge_residual_text":"rd_t"})
d = rf.merge(rt,on="id",validate="1:1").merge(lg,on="id",validate="1:1").merge(rg,on="id",validate="1:1")
assert len(d)==2369 and d.id.is_unique
np.testing.assert_allclose(d.actual_log, d.y)
y=d.actual_log.to_numpy(); price=d.price_num.to_numpy(); long=d.long_term.astype(float).to_numpy()==1
P={"RF":d.rf,"LGB":d.lg,"Ridge":d.rd,"RF+text":d.rf_t,"LGB+text":d.lg_t,"Ridge+text":d.rd_t}
P={k:v.to_numpy() for k,v in P.items()}
P["Avg(RF,LGB)"]=(P["RF"]+P["LGB"])/2
P["Avg(RF,LGB)+text"]=(P["RF+text"]+P["LGB+text"])/2
P["Avg(RF,LGB,Ridge)"]=(P["RF"]+P["LGB"]+P["Ridge"])/3
P["Hybrid RF long/LGB short"]=np.where(long,P["RF"],P["LGB"])
P["Hybrid +text"]=np.where(long,P["RF+text"],P["LGB+text"])
def met(p,m=None):
    m=np.ones(len(y),bool) if m is None else m
    e=y[m]-p[m]; dol=np.exp(p[m]); 
    return np.sqrt(np.mean(e**2)), np.mean(np.abs(dol-price[m])), np.mean(np.abs(dol-price[m])/price[m])*100
# sanity vs published numbers
for k,(r,m) in {"RF":(0.4148,88.91),"LGB":(0.4167,87.05),"RF+text":(0.4031,85.16),"LGB+text":(0.4092,84.97)}.items():
    a,b,_=met(P[k]); assert abs(a-r)<6e-4 and abs(b-m)<0.02,(k,a,b)
print("sanity vs published numbers: OK\n")
rows=[]
for k,p in P.items():
    o=met(p); s=met(p,~long); l=met(p,long)
    rows.append((k,)+tuple(round(x,4) if i==0 else round(x,2) for i,x in enumerate(o))+(round(l[0],4),round(s[0],4)))
t=pd.DataFrame(rows,columns=["model","log_rmse","mae_usd","mape_%","long_rmse","short_rmse"])
print(t.to_string(index=False))
# host-cluster paired bootstrap
hosts,inv=np.unique(d.host_id.to_numpy(),return_inverse=True); H=len(hosts)
def host_sums(p):
    e=(y-p); ae=np.abs(np.exp(p)-price)
    return (np.bincount(inv,e**2,H), np.bincount(inv,ae,H))
n_h=np.bincount(inv,minlength=H).astype(float)
rng=np.random.default_rng(0); B=2000
W=rng.multinomial(H,np.ones(H)/H,size=B).astype(float)   # host resample counts
den=W@n_h
def boot(a,b):
    sa,sb=host_sums(P[a]),host_sums(P[b])
    ra=np.sqrt((W@sa[0])/den); rb=np.sqrt((W@sb[0])/den)
    ma=(W@sa[1])/den; mb=(W@sb[1])/den
    d1=rb-ra; d2=mb-ma  # positive = a better than b
    return [np.percentile(d1,[2.5,97.5]).round(4), np.percentile(d2,[2.5,97.5]).round(2)]
print("\nPaired host-bootstrap, gain of A over B (positive = A better), 95% CI [rmse_log | MAE$]")
for a,b in [("Avg(RF,LGB)","RF"),("Avg(RF,LGB)","LGB"),("Avg(RF,LGB)+text","Avg(RF,LGB)"),("Avg(RF,LGB)+text","RF+text"),("RF+text","RF"),("Hybrid RF long/LGB short","Avg(RF,LGB)"),("Hybrid +text","Avg(RF,LGB)+text"),("Avg(RF,LGB,Ridge)","Avg(RF,LGB)")]:
    ga=met(P[a]);gb=met(P[b]);ci=boot(a,b)
    print(f"{a:28s} vs {b:20s} pt rmse {gb[0]-ga[0]:+.4f} CI {ci[0]} | MAE {gb[1]-ga[1]:+.2f} CI {ci[1]}")
