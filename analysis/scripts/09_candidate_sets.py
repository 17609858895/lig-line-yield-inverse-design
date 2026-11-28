"""Matched inverse-design pools and grouped-fold performance for the line models."""
import os
for variable in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[variable]="1"
import sys
import warnings
from pathlib import Path
from importlib import import_module
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"analysis"/"scripts"))
base=import_module("04_inverse_design")
laws=import_module("08_followup_tests")
from common import FEATS,repeated_group_folds
from models import JointModel,HierGP
OUT=ROOT/"analysis"/"results"

def pool_fold(rep,k,tr,te):
    warnings.filterwarnings("ignore")
    train=base.A.iloc[tr]
    ok=train[train.Q==1]
    pool=pd.concat([base.cand_table(base.A.iloc[te]),base.cand_table(base.ext)],ignore_index=True)
    x=pool[FEATS].values
    model=JointModel().fit(train)
    pred=model.predict(x)
    scale=StandardScaler().fit(np.c_[np.log(ok.P),np.log(ok.v),ok.D])
    z=scale.transform(np.c_[np.log(pool.P),np.log(pool.v),pool.D])
    net_target=scale.transform(np.c_[np.log(ok.P),np.log(ok.v),ok.D])
    nets=[make_pipeline(StandardScaler(),MLPRegressor((64,64),alpha=1e-3,max_iter=4000,random_state=j)).fit(np.c_[np.log(ok.R),np.log(ok.W)],net_target) for j in range(5)]
    kr=np.mean(np.log(ok.R)+2*np.log(ok.P/ok.v))
    kw=np.mean(np.log(ok.W)+0.5*np.log(ok.v))
    ret=[]
    for i,t in pool[pool.n_ok>=3].iterrows():
        rt,wt=t.R_gm,t.W_gm
        lv=2*(kw-np.log(wt))
        target_z=scale.transform([[lv+0.5*(kr-np.log(rt)),lv,0]])[0]
        net_z=np.mean([m.predict([[np.log(rt),np.log(wt)]])[0] for m in nets],axis=0)
        for dr,dw in base.TOLS:
            observed=np.array([base.realized(c,rt,wt,dr,dw) for _,c in pool.iterrows()])
            point=np.hypot((pred["lnR"]-np.log(rt))/np.log1p(dr),(pred["lnW"]-np.log(wt))/np.log1p(dw))
            scores={"PoS":model.spec_yield(x,rt,wt,dr,dw,pr=pred), "Point matching":-point,
                    "Two fixed laws":-np.linalg.norm(z-target_z,axis=1),"Refitted inverse network":-np.linalg.norm(z-net_z,axis=1),
                    "Retrospective maximum":observed}
            for eligible in ["All settings","Other settings"]:
                ix=np.arange(len(pool)) if eligible=="All settings" else np.flatnonzero(np.arange(len(pool))!=i)
                for name,score in scores.items():
                    pick=ix[np.argmax(score[ix])]
                    ret.append((rep,k,t.gid,dr,dw,eligible,name,observed[pick],1-pool["yield"].iloc[pick]))
                ret.append((rep,k,t.gid,dr,dw,eligible,"Random selection",observed[ix].mean(),1-pool["yield"].iloc[ix].mean()))
    return ret

def conditional(target,rep,k,tr,te):
    warnings.filterwarnings("ignore")
    a=laws.ok.iloc[tr];b=laws.ok.iloc[te]
    m=HierGP().fit(a[FEATS].values,np.log(a[target].values),a.block.values)
    y=np.log(b[target].values)
    p,_=laws.law_fit_predict(a,b,target,laws.LAWS[target][0])
    h=m.predict(b[FEATS].values)
    return [(target,rep,k,model,j,float(yy),float(vv)) for model,val in [("One-constant law",p),("Block-aware model",h)] for j,yy,vv in zip(te,y,val)]

def property_audit():
    jobs=[delayed(conditional)(t,r,k,tr,te) for t in ("R","W") for r,k,tr,te in repeated_group_folds(laws.ok.gid.values)]
    out=pd.DataFrame([x for group in Parallel(n_jobs=3)(jobs) for x in group],columns=["Property","Repeat","Fold","Model","Line","Observed","Predicted"])
    a=laws.ok;b=laws.ext_ok
    rows=[]
    for (t,name),d in out.groupby(["Property","Model"],sort=False):
        y=np.log(a[t].values);ye=np.log(b[t].values)
        if name=="One-constant law":
            pt,_=laws.law_fit_predict(a,a,t,laws.LAWS[t][0]);pe,_=laws.law_fit_predict(a,b,t,laws.LAWS[t][0])
        else:
            m=HierGP().fit(a[FEATS].values,y,a.block.values)
            pt=m.predict(a[FEATS].values);pe=m.predict(b[FEATS].values)
        cv=np.mean([r2_score(g.Observed,g.Predicted) for _,g in d.groupby("Repeat")])
        cvmin=min(r2_score(g.Observed,g.Predicted) for _,g in d.groupby(["Repeat","Fold"]))
        train=r2_score(y,pt);test=r2_score(ye,pe)
        rows.append([t,name,train,cv,cvmin,test,train-test,np.sqrt(np.mean((ye-pe)**2))])
    pd.DataFrame(rows,columns=["Property","Model","Training R²","Mean grouped CV R²","Minimum fold R²","Validation R²","Training minus validation R²","Validation log RMSE"]).to_csv(OUT/"model_scores.csv",index=False)

if __name__=="__main__":
    warnings.filterwarnings("ignore")
    results=Parallel(n_jobs=3)(delayed(pool_fold)(r,k,tr,te) for r,k,tr,te in repeated_group_folds(base.A.gid.values))
    d=pd.DataFrame([r for g in results for r in g],columns=["Repeat","Fold","Target","R tolerance","W tolerance","Candidate pool","Strategy","Hit fraction","Failed-line fraction"])
    targets=d.groupby(["Target","R tolerance","W tolerance","Candidate pool","Strategy"],as_index=False)[["Hit fraction","Failed-line fraction"]].mean()
    targets.to_csv(OUT/"pool_target_sensitivity.csv",index=False)
    original=pd.read_csv(ROOT/"analysis/results/inverse_pool_benchmark.csv")
    for name,stored in [("PoS","PoS (proposed)"),("Point matching","Point match (same surrogate)"),("Refitted inverse network","Inverse network")]:
        a=targets[(targets.Strategy==name)&(targets["Candidate pool"]=="All settings")].groupby("R tolerance")["Hit fraction"].mean()
        b=original[original.strategy==stored].set_index("tolR").sort_index().hit
        if not np.allclose(a,b,atol=2e-4): raise RuntimeError((name,a,b))
    print(targets.groupby(["Candidate pool","Strategy","R tolerance"])["Hit fraction"].mean().unstack().round(3),flush=True)
    property_audit()
