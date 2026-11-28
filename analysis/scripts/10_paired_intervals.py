"""Calculate paired, target-weighted differences in both inverse-design pools."""
from pathlib import Path
import numpy as np
import pandas as pd

def summarize(data):
    keys=["Candidate pool","R tolerance","W tolerance"]
    rows=[]
    for (pool,tr,tw),tol in data.groupby(keys):
        ref=tol.loc[tol.Strategy=="PoS"].set_index("Target")["Hit fraction"].sort_index()
        draws=np.random.default_rng(0).integers(len(ref),size=(4000,len(ref)))
        for strategy,frame in tol.groupby("Strategy"):
            indexed=frame.set_index("Target").loc[ref.index]
            delta=(ref-indexed["Hit fraction"]).to_numpy()
            lo,hi=np.quantile(delta[draws].mean(axis=1),[0.025,0.975])
            rows.append([pool,tr,tw,strategy,len(ref),indexed["Hit fraction"].mean(),indexed["Failed-line fraction"].mean(),delta.mean(),lo,hi])
    return pd.DataFrame(rows,columns=keys+["Strategy","Targets","Hit fraction","Failed-line fraction","PoS minus strategy","Gain lower 95%","Gain upper 95%"])

if __name__=="__main__":
    results=Path(__file__).resolve().parents[1]/"results"
    summary=summarize(pd.read_csv(results/"pool_target_sensitivity.csv"))
    summary.to_csv(results/"paired_target_intervals.csv",index=False)
    print(summary.to_string(index=False))
