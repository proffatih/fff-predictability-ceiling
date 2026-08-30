#!/usr/bin/env python3
"""Iki veri setinde tekrar-tabanli tavan analizi.

A) PLA / gomulu ic kusurlar (NYU, Sci Data 2024)      -> kusur tanimlayicilari
B) PETG / proses parametreleri (Chiang Mai, Zenodo)   -> 12 proses parametresi

Her ikisinde: tekrar sacilimi, KUME-bootstrap gurultu tavani, nested CV (rastgele vs kosul-bazli),
eslestirilmis testler, fold bazli SHAP. Cikti: results/
"""
import os, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import KFold, GroupKFold, GridSearchCV
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy import stats
import xgboost as xgb, lightgbm as lgb, shap

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE)
OUT=os.path.join(ROOT,"results"); os.makedirs(OUT,exist_ok=True)
SEED=42; N_OUT=5; N_IN=3; SCORING="neg_mean_absolute_error"; N_BOOT=2000
rng=np.random.default_rng(SEED)

# ---------------- veri ----------------
def load_pla():
    d=pd.read_csv(os.path.join(ROOT,"data","pla_defect_dataset.csv"))
    d["n_defects"]=d.n_defects.fillna(0)
    d=d[d.group!="weight_reduced"].copy()
    X=pd.get_dummies(d[["group"]],drop_first=True).astype(float); X["n_defects"]=d.n_defects.values
    return dict(name="PLA / embedded defects", tag="pla", X=X, cond=d.specimen.values,
                targets={"UTS":d["UTS"].values,"strain_UTS":d["strain_UTS"].values,
                         "E":d["E"].values,"toughness":d["toughness"].values},
                descr="defect mechanism and defect count")
def load_petg():
    d=pd.read_excel(os.path.join(ROOT,"data","petg_raw.xlsx"))
    d["cond"]=d["Exp"].astype(str)+"_"+d["OR"].astype(str)
    X=pd.get_dummies(d[["OR","SP","IP"]],drop_first=True).astype(float)
    for c in ["NT","LH","LW","WL","SL","ID","VW","VI","VS","FL"]: X[c]=d[c].values
    return dict(name="PETG / process parameters", tag="petg", X=X, cond=d["cond"].values,
                targets={"UTS":d["UTS"].values.astype(float)},
                descr="twelve process parameters")

# ---------------- gurultu tavani (KUME bootstrap) ----------------
def ceiling_point(y, cond):
    df=pd.DataFrame({"y":y,"c":cond}).dropna()
    tot=df.y.var(ddof=1)
    w=df.groupby("c").y.apply(lambda v: v.var(ddof=1) if len(v)>1 else np.nan).mean()
    return 1-w/tot
def ceiling_ci(y, cond, n_boot=N_BOOT):
    """Kume (cluster) bootstrap: KOSULLAR yeniden ornekleniyor, kosul ICI degil.
    Kosul ici yeniden ornekleme, kucuk tekrar sayilarinda (n=3) tekrar eden degerler
    uretip grup-ici varyansi asagi cekiyor ve tavani yukari yanlıyor."""
    df=pd.DataFrame({"y":y,"c":cond}).dropna()
    groups=[g.y.values for _,g in df.groupby("c") if len(g)>1]
    if len(groups)<3: return (np.nan,np.nan)
    boots=[]
    for _ in range(n_boot):
        idx=rng.integers(0,len(groups),len(groups))
        vals=np.concatenate([groups[i] for i in idx])
        lab=np.concatenate([[k]*len(groups[i]) for k,i in enumerate(idx)])
        s=pd.DataFrame({"y":vals,"c":lab})
        tot=s.y.var(ddof=1); w=s.groupby("c").y.apply(lambda v: v.var(ddof=1)).mean()
        boots.append(1-w/tot)
    return tuple(np.nanpercentile(boots,[2.5,97.5]))
def replicate_cv(y, cond):
    df=pd.DataFrame({"y":y,"c":cond}).dropna()
    return df.groupby("c").y.apply(lambda v: 100*v.std(ddof=1)/v.mean() if len(v)>1 else np.nan)

def zoo():
    return {"Baseline(mean)":(DummyRegressor(strategy="mean"),{}),
            "Ridge":(Pipeline([("s",StandardScaler()),("m",Ridge())]),{"m__alpha":[0.1,1.0,10.0,100.0]}),
            "RandomForest":(RandomForestRegressor(random_state=SEED,n_estimators=300,n_jobs=1),
                            {"max_depth":[None,4,8],"min_samples_leaf":[1,2]}),
            "XGBoost":(xgb.XGBRegressor(random_state=SEED,verbosity=0,n_estimators=300,n_jobs=1),
                       {"max_depth":[2,3,4],"learning_rate":[0.03,0.08]}),
            "LightGBM":(lgb.LGBMRegressor(random_state=SEED,verbose=-1,n_estimators=300,n_jobs=1),
                        {"num_leaves":[3,7,15],"learning_rate":[0.03,0.08]})}

rows=[]; ceil_rows=[]; shap_rows=[]; params=[]
for ds in (load_pla(), load_petg()):
    Xv=ds["X"].values; feat=list(ds["X"].columns); cond=ds["cond"]
    for tname,y in ds["targets"].items():
        m=~pd.isna(y); yy=np.asarray(y)[m]; Xi=Xv[m]; g=np.asarray(cond)[m]
        pt=ceiling_point(yy,g); lo,hi=ceiling_ci(yy,g); cv=replicate_cv(yy,g)
        ceil_rows.append(dict(dataset=ds["tag"],target=tname,ceiling=pt,ci_low=lo,ci_high=hi,
                              mean_replicate_CV_pct=cv.mean(),median_replicate_CV_pct=cv.median(),
                              n=len(yy),n_conditions=len(np.unique(g))))
        print(f"[{ds['tag']}/{tname}] tavan={pt:.3f} GA[{lo:.3f},{hi:.3f}] CV={cv.mean():.1f}% n={len(yy)} kosul={len(np.unique(g))}",flush=True)
        schemes={"random":list(KFold(N_OUT,shuffle=True,random_state=SEED).split(Xi)),
                 "condition":list(GroupKFold(n_splits=N_OUT).split(Xi,yy,g))}
        for sname,splits in schemes.items():
            for mname,(est,grid) in zoo().items():
                for k,(tr,te) in enumerate(splits):
                    if grid:
                        gs=GridSearchCV(est,grid,cv=KFold(N_IN,shuffle=True,random_state=SEED),
                                        scoring=SCORING,n_jobs=1).fit(Xi[tr],yy[tr])
                        mdl=gs.best_estimator_; params.append(dict(dataset=ds["tag"],target=tname,scheme=sname,
                                                                   model=mname,fold=k+1,best=json.dumps(gs.best_params_)))
                    else: mdl=est.fit(Xi[tr],yy[tr])
                    p=mdl.predict(Xi[te])
                    rows.append(dict(dataset=ds["tag"],target=tname,cv=sname,model=mname,fold=k+1,
                                     R2=r2_score(yy[te],p),MAE=mean_absolute_error(yy[te],p),
                                     RMSE=float(np.sqrt(mean_squared_error(yy[te],p)))))
        # fold bazli SHAP (kosul-bazli fold'larda)
        imps=[]
        for tr,te in schemes["condition"]:
            gs=GridSearchCV(lgb.LGBMRegressor(random_state=SEED,verbose=-1,n_estimators=300,n_jobs=1),
                            {"num_leaves":[3,7,15],"learning_rate":[0.03,0.08]},
                            cv=KFold(N_IN,shuffle=True,random_state=SEED),scoring=SCORING,n_jobs=1).fit(Xi[tr],yy[tr])
            sv=shap.TreeExplainer(gs.best_estimator_).shap_values(Xi[te]); imps.append(np.abs(sv).mean(axis=0))
        M=np.vstack(imps); ranks=np.vstack([stats.rankdata(-r) for r in M])
        rho=[stats.spearmanr(ranks[i],ranks[j]).statistic for i in range(len(ranks)) for j in range(i+1,len(ranks))]
        for i,f in enumerate(feat):
            shap_rows.append(dict(dataset=ds["tag"],target=tname,feature=f,mean_abs_shap=float(M[:,i].mean()),
                                  std_across_folds=float(M[:,i].std()),mean_rank=float(ranks[:,i].mean()),
                                  rank_std=float(ranks[:,i].std())))
        print(f"    SHAP sira kararliligi rho={np.nanmean(rho):.3f}",flush=True)

PF=pd.DataFrame(rows); PF.to_csv(os.path.join(OUT,"per_fold_metrics.csv"),index=False)
pd.DataFrame(ceil_rows).to_csv(os.path.join(OUT,"noise_ceiling.csv"),index=False)
pd.DataFrame(shap_rows).to_csv(os.path.join(OUT,"shap_stability.csv"),index=False)

# eslestirilmis testler + sizinti (rastgele - kosul farki)
comp=[]; leak=[]
for (dsn,t),sub0 in PF.groupby(["dataset","target"]):
    for sname in ["random","condition"]:
        sub=sub0[(sub0.cv==sname)&(sub0.model!="Baseline(mean)")]
        order=sub.groupby("model").R2.mean().sort_values(ascending=False); best=order.index[0]
        for other in order.index[1:]:
            a=sub[sub.model==best].sort_values("fold").R2.values; b=sub[sub.model==other].sort_values("fold").R2.values
            tp=stats.ttest_rel(a,b).pvalue; wp=stats.wilcoxon(a,b).pvalue if not np.allclose(a,b) else 1.0
            comp.append(dict(dataset=dsn,target=t,cv=sname,best=best,other=other,mean_best=a.mean(),
                             mean_other=b.mean(),diff=a.mean()-b.mean(),t_p=tp,wilcoxon_p=wp,
                             distinguishable=bool(min(tp,wp)<0.05)))
    for mname in sub0.model.unique():
        r=sub0[(sub0.cv=="random")&(sub0.model==mname)].sort_values("fold").R2.values
        c=sub0[(sub0.cv=="condition")&(sub0.model==mname)].sort_values("fold").R2.values
        tp=stats.ttest_rel(r,c).pvalue if not np.allclose(r,c) else 1.0
        leak.append(dict(dataset=dsn,target=t,model=mname,R2_random=r.mean(),R2_condition=c.mean(),
                         inflation=r.mean()-c.mean(),paired_p=tp))
pd.DataFrame(comp).to_csv(os.path.join(OUT,"model_comparison.csv"),index=False)
LK=pd.DataFrame(leak); LK.to_csv(os.path.join(OUT,"leakage_inflation.csv"),index=False)
json.dump(dict(seed=SEED,outer=N_OUT,inner=N_IN,scoring=SCORING,bootstrap=N_BOOT,
               bootstrap_type="cluster (conditions resampled)",
               versions=dict(numpy=np.__version__,pandas=pd.__version__,xgboost=xgb.__version__,
                             lightgbm=lgb.__version__,shap=shap.__version__),
               per_fold_best_params=params),
          open(os.path.join(OUT,"reproducibility.json"),"w"),indent=2)
print("\n=== SIZINTI SISMESI (rastgele - kosul) ===")
print(LK[LK.model!="Baseline(mean)"].round(3).to_string(index=False))
print("\n[bitti]",OUT)
