import sys, time, numpy as np, pandas as pd
from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_stage as R
from rf_experiment import structured_transformer, common
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits
stage=sys.argv[1]
train,test=R.load_stage(stage)
t=time.time()
with threadpool_limits(limits=1,user_api="blas"):
    enc=structured_transformer(train); xt=enc.fit_transform(train); xv=enc.transform(test)
    m=RandomForestRegressor(n_estimators=100,max_depth=15,min_samples_leaf=5,random_state=common.SEED,n_jobs=2).fit(xt,train.y)
    p=m.predict(xv)
out=R.RESULTS/f"stage{stage}"/"rf_initial_test.csv"
pd.DataFrame({"snapshot":test.snapshot,"id":test.id,"rf_init":p}).to_csv(out,index=False)
mm=common._metrics(test.y.to_numpy(),p,test.price_num.to_numpy())
print(stage,"RF initial:",{k:round(v,5) for k,v in mm.items()},"time %.0fs"%(time.time()-t))
