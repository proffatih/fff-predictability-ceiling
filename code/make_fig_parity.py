#!/usr/bin/env python3
"""Parity figuru (kosul-bazli OOF) -> vektor PDF, figur icinde baslik YOK."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("PDF"); import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, KFold, GridSearchCV
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
import xgboost as xgb
SEED=42
plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"ps.fonttype":42})

# ---------- parity ----------
d=pd.read_csv("supplementary/data/nyu_ml_dataset.csv"); d["n_defects"]=d.n_defects.fillna(0)
d=d[d.group!="weight_reduced"].copy()
X=pd.get_dummies(d[["group"]],drop_first=True).astype(float); X["n_defects"]=d.n_defects.values
Xv=X.values; cond=d.specimen.values
BEST={"UTS":"XGBoost","toughness":"Ridge","E":"Ridge","strain_UTS":"XGBoost"}
LAB={"UTS":"UTS (MPa)","strain_UTS":"Strain at UTS (mm/mm)","E":"Elastic modulus (MPa)","toughness":"Toughness (MPa)"}
CEIL=pd.read_csv("supplementary/results/noise_ceiling.csv").set_index("target")
def mk(name):
    if name=="Ridge": return Pipeline([("s",StandardScaler()),("m",Ridge())]),{"m__alpha":[0.1,1.0,10.0]}
    return xgb.XGBRegressor(random_state=SEED,verbosity=0,n_estimators=300,n_jobs=1),{"max_depth":[2,3],"learning_rate":[0.03,0.08]}
fig,axes=plt.subplots(1,4,figsize=(13,3.4))
for ax,t in zip(axes,["UTS","toughness","E","strain_UTS"]):
    m=d[t].notna().values; y=d.loc[m,t].values; Xi=Xv[m]; g=cond[m]
    est,grid=mk(BEST[t]); oof=np.zeros_like(y)
    for tr,te in GroupKFold(n_splits=5).split(Xi,y,g):
        mdl=GridSearchCV(est,grid,cv=KFold(3,shuffle=True,random_state=SEED),
                         scoring="neg_mean_absolute_error",n_jobs=1).fit(Xi[tr],y[tr]).best_estimator_
        oof[te]=mdl.predict(Xi[te])
    df=pd.DataFrame({"y":y,"p":oof,"c":g})
    gm=df.groupby("c").agg(ym=("y","mean"),ys=("y","std"),pm=("p","mean"))
    ax.scatter(df.p,df.y,s=11,alpha=.35,color="#4878a8",label="specimens")
    ax.errorbar(gm.pm,gm.ym,yerr=gm.ys,fmt="o",ms=5,capsize=2.5,lw=1,color="#b4442e",label="condition mean $\\pm$ SD")
    lo=min(df.y.min(),df.p.min()); hi=max(df.y.max(),df.p.max()); pad=.06*(hi-lo)
    ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],"k--",lw=.8,label="identity")
    ax.set_xlim(lo-pad,hi+pad); ax.set_ylim(lo-pad,hi+pad)
    ax.set_xlabel("predicted"); ax.set_ylabel("observed")
    ax.set_title(f"{LAB[t]}\n{BEST[t]}: $R^2$={r2_score(y,oof):.2f}, ceiling={CEIL.loc[t,'ceiling']:.2f}",fontsize=8)
    ax.grid(alpha=.3)
axes[0].legend(fontsize=6.5,loc="upper left")
fig.tight_layout(); fig.savefig("fig5_parity.pdf",bbox_inches="tight"); plt.close(fig)
print("[ok] fig5_parity.pdf")
