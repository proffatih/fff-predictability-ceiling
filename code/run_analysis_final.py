#!/usr/bin/env python3
"""
Yeni makale analizi — "FFF mekanik verisinde ne kadari ongorulebilir?"
Veri: NYU / Scientific Data 2024 (CC-BY), data_NYU/nyu_ml_dataset.csv

Uretilenler (results_R1/):
  per_fold_metrics.csv   fold bazli tum metrikler (R4-7)
  model_comparison.csv   eslestirilmis t / Wilcoxon karsilastirmalari (R4-7)
  noise_ceiling.csv      bootstrap GA'li gurultu tavani (R4-5)
  shap_stability.csv     fold bazli SHAP onem + kararlilik (R4-6)
  reproducibility.json   seed/izgara/surum kaydi (R4-10)
  fig1..fig4.png         figurler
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
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE)
OUT=os.path.join(ROOT,"results_R1"); os.makedirs(OUT,exist_ok=True)
SEED=42; N_OUT=5; N_IN=3; SCORING="neg_mean_absolute_error"; N_BOOT=2000
TARGETS=["UTS","strain_UTS","E","toughness"]
LABEL={"UTS":"Ultimate tensile strength (MPa)","strain_UTS":"Strain at UTS (mm/mm)",
       "E":"Elastic modulus (MPa)","toughness":"Toughness (MPa)"}
rng=np.random.default_rng(SEED)

d_all=pd.read_csv(os.path.join(ROOT,"data_NYU","nyu_ml_dataset.csv"))
d_all["n_defects"]=d_all.n_defects.fillna(0)
d=d_all[d_all.group!="weight_reduced"].copy()          # M-Q: sayisal tanimlayici yok
X=pd.get_dummies(d[["group"]],drop_first=True).astype(float); X["n_defects"]=d.n_defects.values
feat=list(X.columns); Xv=X.values; cond=d.specimen.values

def grids():
    return {
      "Baseline(mean)":(DummyRegressor(strategy="mean"),{}),
      "Ridge":(Pipeline([("s",StandardScaler()),("m",Ridge())]),{"m__alpha":[0.1,1.0,10.0]}),
      "RandomForest":(RandomForestRegressor(random_state=SEED,n_estimators=300,n_jobs=1),
                      {"max_depth":[None,3,5],"min_samples_leaf":[1,2]}),
      "XGBoost":(xgb.XGBRegressor(random_state=SEED,verbosity=0,n_estimators=300,n_jobs=1),
                 {"max_depth":[2,3],"learning_rate":[0.03,0.08]}),
      "LightGBM":(lgb.LGBMRegressor(random_state=SEED,verbose=-1,n_estimators=300,n_jobs=1),
                  {"num_leaves":[3,7],"learning_rate":[0.03,0.08]}),
    }

def mape(y,p):
    m=np.abs(y)>1e-12
    return float(np.mean(np.abs((y[m]-p[m])/y[m]))*100)

# ---------- 1) gurultu tavani + bootstrap GA (R4-5) ----------
def ceiling(df,t):
    s=df.dropna(subset=[t])
    tot=s[t].var(ddof=1)
    w=s.groupby("specimen")[t].apply(lambda v: v.var(ddof=1) if len(v)>1 else np.nan).mean()
    return 1-w/tot
ceil_rows=[]
for t in TARGETS:
    s=d.dropna(subset=[t])
    point=ceiling(s,t)
    boots=[]
    pos_by_cond=[np.flatnonzero(s.specimen.values==c) for c in s.specimen.unique()]
    for _ in range(N_BOOT):                      # kosul icinde numune yeniden ornekleme
        take=np.concatenate([rng.choice(p,size=len(p),replace=True) for p in pos_by_cond])
        boots.append(ceiling(s.iloc[take].reset_index(drop=True),t))
    lo,hi=np.nanpercentile(boots,[2.5,97.5])
    cv=s.groupby("specimen")[t].apply(lambda v: 100*v.std(ddof=1)/v.mean() if len(v)>1 else np.nan).mean()
    ceil_rows.append(dict(target=t,ceiling=point,ci_low=lo,ci_high=hi,mean_replicate_CV_pct=cv,n=len(s)))
    print(f"[tavan] {t:11s} {point:.3f}  %95 GA [{lo:.3f}, {hi:.3f}]  tekrar CV={cv:.1f}%")
CEIL=pd.DataFrame(ceil_rows); CEIL.to_csv(os.path.join(OUT,"noise_ceiling.csv"),index=False)

# ---------- 2) nested CV, iki CV semasi, fold bazli metrikler ----------
rows=[]; params_log=[]
for t in TARGETS:
    m=d[t].notna().values; y=d.loc[m,t].values; Xi=Xv[m]; g=cond[m]
    schemes={"random":list(KFold(N_OUT,shuffle=True,random_state=SEED).split(Xi)),
             "condition":list(GroupKFold(n_splits=N_OUT).split(Xi,y,g))}
    for sname,splits in schemes.items():
        for mname,(est,grid) in grids().items():
            for k,(tr,te) in enumerate(splits):
                if grid:
                    gs=GridSearchCV(est,grid,cv=KFold(N_IN,shuffle=True,random_state=SEED),
                                    scoring=SCORING,n_jobs=1).fit(Xi[tr],y[tr])
                    mdl=gs.best_estimator_; params_log.append(dict(target=t,scheme=sname,model=mname,fold=k+1,
                                                                   best=json.dumps(gs.best_params_)))
                else:
                    mdl=est.fit(Xi[tr],y[tr])
                p=mdl.predict(Xi[te])
                rows.append(dict(target=t,cv=sname,model=mname,fold=k+1,
                                 R2=r2_score(y[te],p),MAE=mean_absolute_error(y[te],p),
                                 RMSE=float(np.sqrt(mean_squared_error(y[te],p))),MAPE=mape(y[te],p)))
PF=pd.DataFrame(rows); PF.to_csv(os.path.join(OUT,"per_fold_metrics.csv"),index=False)
print("[ok] per_fold_metrics.csv")

# ---------- 3) eslestirilmis model karsilastirmasi (R4-7) ----------
comp=[]
for t in TARGETS:
    for sname in ["random","condition"]:
        sub=PF[(PF.target==t)&(PF.cv==sname)&(PF.model!="Baseline(mean)")]
        order=sub.groupby("model").R2.mean().sort_values(ascending=False)
        best=order.index[0]
        for other in order.index[1:]:
            a=sub[sub.model==best].sort_values("fold").R2.values
            b=sub[sub.model==other].sort_values("fold").R2.values
            tp=stats.ttest_rel(a,b).pvalue
            wp=stats.wilcoxon(a,b).pvalue if not np.allclose(a,b) else 1.0
            comp.append(dict(target=t,cv=sname,best=best,other=other,mean_best=a.mean(),
                             mean_other=b.mean(),diff=a.mean()-b.mean(),t_p=tp,wilcoxon_p=wp,
                             distinguishable=bool(min(tp,wp)<0.05)))
pd.DataFrame(comp).to_csv(os.path.join(OUT,"model_comparison.csv"),index=False)
print("[ok] model_comparison.csv")

# ---------- 4) fold bazli SHAP kararliligi (R4-6) ----------
shap_rows=[]
for t in TARGETS:
    m=d[t].notna().values; y=d.loc[m,t].values; Xi=Xv[m]; g=cond[m]
    imps=[]
    for tr,te in GroupKFold(n_splits=N_OUT).split(Xi,y,g):
        gs=GridSearchCV(lgb.LGBMRegressor(random_state=SEED,verbose=-1,n_estimators=300,n_jobs=1),
                        {"num_leaves":[3,7],"learning_rate":[0.03,0.08]},
                        cv=KFold(N_IN,shuffle=True,random_state=SEED),scoring=SCORING,n_jobs=1).fit(Xi[tr],y[tr])
        sv=shap.TreeExplainer(gs.best_estimator_).shap_values(Xi[te])
        imps.append(np.abs(sv).mean(axis=0))
    M=np.vstack(imps); ranks=np.vstack([stats.rankdata(-r) for r in M])
    rho=[stats.spearmanr(ranks[i],ranks[j]).statistic for i in range(len(ranks)) for j in range(i+1,len(ranks))]
    for i,f in enumerate(feat):
        shap_rows.append(dict(target=t,feature=f,mean_abs_shap=float(M[:,i].mean()),
                              std_across_folds=float(M[:,i].std()),mean_rank=float(ranks[:,i].mean()),
                              rank_std=float(ranks[:,i].std())))
    print(f"[shap] {t:11s} fold-ciftleri arasi ortalama Spearman rho = {np.nanmean(rho):.3f}")
pd.DataFrame(shap_rows).to_csv(os.path.join(OUT,"shap_stability.csv"),index=False)

# ---------- 5) yeniden uretilebilirlik (R4-10) ----------
json.dump(dict(seed=SEED,outer=N_OUT,inner=N_IN,scoring=SCORING,bootstrap=N_BOOT,
               features=feat,n_modelled=int(len(d)),n_total=int(len(d_all)),
               excluded="weight_reduced (M-Q): sayisal kusur tanimlayicisi yok",
               note="x_delay ile n_defects birebir eslesiyor -> yalnizca n_defects kullanildi",
               grids={k:{kk:list(map(str,vv)) for kk,vv in g.items()} for k,(_,g) in grids().items()},
               per_fold_best_params=params_log,
               versions=dict(numpy=np.__version__,pandas=pd.__version__,xgboost=xgb.__version__,
                             lightgbm=lgb.__version__,shap=shap.__version__)),
          open(os.path.join(OUT,"reproducibility.json"),"w"),indent=2)

# ---------- 6) figurler ----------
plt.rcParams.update({"figure.dpi":300,"font.size":9,"axes.grid":True,"grid.alpha":.3})
# Fig 1: tekrar sacilimi
fig,axes=plt.subplots(1,4,figsize=(13,3.2))
for ax,t in zip(axes,TARGETS):
    o=d_all.dropna(subset=[t]).groupby("specimen")[t]
    order=o.mean().sort_values().index
    ax.errorbar(range(len(order)),[o.mean()[s] for s in order],yerr=[o.std()[s] for s in order],
                fmt="o",ms=3,capsize=2,lw=.8)
    ax.set_title(LABEL[t],fontsize=8); ax.set_xlabel("condition (sorted)")
fig.suptitle("Replicate scatter per condition (mean ± SD)",fontsize=10); fig.tight_layout()
fig.savefig(os.path.join(OUT,"fig1_replicate_scatter.png"),bbox_inches="tight"); plt.close(fig)
# Fig 2: tavan vs model
fig,ax=plt.subplots(figsize=(7,3.6))
best=PF[(PF.cv=="condition")&(PF.model!="Baseline(mean)")].groupby(["target","model"]).R2.mean().reset_index()
xs=np.arange(len(TARGETS)); w=.18
for i,mn in enumerate(["Ridge","RandomForest","XGBoost","LightGBM"]):
    v=[best[(best.target==t)&(best.model==mn)].R2.values[0] for t in TARGETS]
    ax.bar(xs+i*w,v,w,label=mn)
for j,t in enumerate(TARGETS):
    r=CEIL[CEIL.target==t].iloc[0]
    ax.hlines(r.ceiling,xs[j]-.12,xs[j]+4*w-.06,color="k",lw=1.6)
    ax.fill_between([xs[j]-.12,xs[j]+4*w-.06],r.ci_low,r.ci_high,color="k",alpha=.12)
ax.set_xticks(xs+1.5*w); ax.set_xticklabels(TARGETS); ax.set_ylabel("R² (condition-wise CV)")
ax.set_title("Model performance against the replicate-based noise ceiling (black line, 95% CI)")
ax.legend(fontsize=7,ncol=4); fig.tight_layout()
fig.savefig(os.path.join(OUT,"fig2_ceiling_vs_models.png"),bbox_inches="tight"); plt.close(fig)
# Fig 3: mekanizma
fig,axes=plt.subplots(1,3,figsize=(10,3.2))
for ax,t in zip(axes,["UTS","E","toughness"]):
    order=["pristine","delay_end","delay_next","weight_reduced"]
    dat=[d_all[d_all.group==gname][t].dropna().values for gname in order]
    ax.boxplot(dat,tick_labels=["pristine","delay\nend","delay\nnext","weight\nreduced"],widths=.6)
    ax.set_title(LABEL[t],fontsize=8)
fig.suptitle("Defect mechanism matters more than defect count",fontsize=10); fig.tight_layout()
fig.savefig(os.path.join(OUT,"fig3_mechanism.png"),bbox_inches="tight"); plt.close(fig)
# Fig 4: SHAP kararlilik
S=pd.read_csv(os.path.join(OUT,"shap_stability.csv"))
fig,axes=plt.subplots(1,4,figsize=(13,3))
for ax,t in zip(axes,TARGETS):
    s=S[S.target==t]
    ax.barh(s.feature,s.mean_abs_shap,xerr=s.std_across_folds,capsize=3)
    ax.set_title(LABEL[t],fontsize=8)
fig.suptitle("Fold-wise SHAP importance (mean ± SD across outer folds)",fontsize=10); fig.tight_layout()
fig.savefig(os.path.join(OUT,"fig4_shap_stability.png"),bbox_inches="tight"); plt.close(fig)

# ---------- ozet ----------
summ=PF.groupby(["target","cv","model"]).R2.agg(["mean","std"]).round(3)
summ.to_csv(os.path.join(OUT,"summary_R2.csv"))
print("\n=== ozet (kosul-bazli CV) ===")
print(summ.xs("condition",level="cv").to_string())
print(f"\n[bitti] {OUT}")
