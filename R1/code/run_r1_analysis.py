#!/usr/bin/env python3
"""R1 analizi (IMMJ-D-26-00226, major revision).

v1'e gore duzeltmeler (Hakem 2 + kendi denetimimiz):
  * PLA kusursuz numuneler TEK kosul (10 tekrar); v1'de 10 ayri tekil kosuldu -> kosul-bazli CV'de sizinti.
  * PLA tanimlayicilari: mekanizma (delay-next=1) + kusur sayisi; group_pristine (n_defects==0 ile ozdes) atildi.
  * Ic dongu dis tasarimla ayni gruplamayi kullanir (gruplu dis -> gruplu ic).
  * 10x tekrarli 5-kat CV; birincil olcut havuzlanmis katdisi (OOF) R2 ve RMSE.
  * Tasarim/model karsilastirmasi: kat-duzeyi MSE uzerinde Nadeau-Bengio duzeltilmis t testi.
  * Tavan - model farki: kosullar uzerinden eslestirilmis kume-bootstrap araligi.
  * Ic dongude ic ice ogrenici secimi ("Selected"): en iyi model degerlendirme katlarinda secilmez.
  * Kaba gruplama (PETG: yonelim; PLA: kesinti duzeyi), PETG ogrenme egrisi, PLA 2x6 faktoriyel ANOVA.
Cikti: results_R1/
"""
import os, json, warnings, itertools, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
from sklearn.model_selection import KFold, GroupKFold, GridSearchCV
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from scipy import stats
import xgboost as xgb, lightgbm as lgb, shap, sklearn

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE)
OUT=os.path.join(ROOT,"results"); os.makedirs(OUT,exist_ok=True)
SEED=42; K=5; K_IN=3; REPEATS=10; N_BOOT=2000; SCORING="neg_mean_absolute_error"
LEARNERS=["Ridge","RandomForest","XGBoost","LightGBM"]

# ---------------- veri ----------------
def load_petg():
    d=pd.read_csv(os.path.join(os.path.dirname(ROOT),"data","petg_process_parameter_dataset.csv"))
    X=pd.get_dummies(d[["OR","SP","IP"]],drop_first=True).astype(float)
    for c in ["NT","LH","LW","WL","SL","ID","VW","VI","VS","FL"]: X[c]=d[c].values
    return dict(tag="petg", X=X, cond=d["Exp"].astype(str).values, coarse=d["OR"].astype(str).values,
                targets={"UTS":d["UTS"].values.astype(float)})
def load_pla():
    d=pd.read_csv(os.path.join(os.path.dirname(ROOT),"data","pla_defect_dataset.csv"))
    d=d[d.group!="weight_reduced"].copy(); d["n_defects"]=d.n_defects.fillna(0)
    # kusursuz numuneler nominal olarak ozdes -> tek kosul
    cond=np.where(d.group=="pristine","pristine",d.group+"_"+d.specimen.astype(str))
    coarse=np.where(d.group=="pristine","pristine","x"+d.x_delay.astype(str))
    X=pd.DataFrame({"mechanism":(d.group=="delay_next").astype(float).values,"n_defects":d.n_defects.values})
    return dict(tag="pla", X=X, cond=cond, coarse=coarse, family=d.group.values, xdelay=d.x_delay.values,
                targets={t:d[t].values.astype(float) for t in ["UTS","strain_UTS","E","toughness"]})

def zoo():
    return {"Baseline":(DummyRegressor(strategy="mean"),{}),
            "Ridge":(Pipeline([("s",StandardScaler()),("m",Ridge())]),{"m__alpha":[0.1,1.0,10.0,100.0]}),
            "RandomForest":(RandomForestRegressor(random_state=SEED,n_estimators=300,n_jobs=1),
                            {"max_depth":[None,4,8],"min_samples_leaf":[1,2]}),
            "XGBoost":(xgb.XGBRegressor(random_state=SEED,verbosity=0,n_estimators=300,n_jobs=1),
                       {"max_depth":[2,3,4],"learning_rate":[0.03,0.08]}),
            "LightGBM":(lgb.LGBMRegressor(random_state=SEED,verbose=-1,n_estimators=300,n_jobs=1),
                        {"num_leaves":[3,7,15],"learning_rate":[0.03,0.08]})}

# ---------------- tasarimlar ----------------
def outer_splits(design, X, g, gc, r):
    rs=SEED+r
    if design=="random": return list(KFold(K,shuffle=True,random_state=rs).split(X))
    if design in ("grouped","grouped_innerRandom"):
        return list(GroupKFold(K,shuffle=True,random_state=rs).split(X,groups=g))
    if design=="coarse":
        n=len(np.unique(gc)); k=min(K,n)
        return list(GroupKFold(k,shuffle=(n>k),random_state=rs if n>k else None).split(X,groups=gc))
def inner_cv(design, r):
    return (KFold(K_IN,shuffle=True,random_state=SEED+r) if design in ("random","grouped_innerRandom")
            else GroupKFold(K_IN,shuffle=True,random_state=SEED+r))

def run_task(tag, X, y, g, gc, tname, design, r, feat, do_shap):
    m=~np.isnan(y); X,y,g,gc=X[m],y[m],g[m],gc[m]; idx=np.flatnonzero(m)
    oof=[]; fold=[]; shp=[]; params=[]
    for k,(tr,te) in enumerate(outer_splits(design,X,g,gc,r)):
        scores={}; preds={}; fitted={}
        for mname,(est,grid) in zoo().items():
            if grid:
                gs=GridSearchCV(est,grid,cv=inner_cv(design,r),scoring=SCORING,n_jobs=1)
                gs.fit(X[tr],y[tr],groups=g[tr]); mdl=gs.best_estimator_; scores[mname]=gs.best_score_
                params.append(dict(dataset=tag,target=tname,design=design,repeat=r,fold=k,model=mname,
                                   best=json.dumps(gs.best_params_),inner_negMAE=gs.best_score_))
            else: mdl=est.fit(X[tr],y[tr])
            preds[mname]=mdl.predict(X[te]); fitted[mname]=mdl
        sel=max(LEARNERS,key=lambda n: scores[n]); preds["Selected"]=preds[sel]
        params.append(dict(dataset=tag,target=tname,design=design,repeat=r,fold=k,model="Selected",best=sel,
                           inner_negMAE=scores[sel]))
        for mname,p in preds.items():
            e=y[te]-p
            fold.append(dict(dataset=tag,target=tname,design=design,repeat=r,fold=k,model=mname,
                             n_test=len(te),n_train=len(tr),n_test_cond=len(np.unique(g[te])),
                             MSE=float(np.mean(e**2)),MAE=float(np.mean(np.abs(e))),
                             R2_fold=float(1-np.sum(e**2)/np.sum((y[te]-y[te].mean())**2))))
            oof+= [dict(dataset=tag,target=tname,design=design,repeat=r,model=mname,row=int(idx[i]),
                        cond=g[i],y=float(y[i]),pred=float(pp)) for i,pp in zip(te,p)]
        if do_shap:
            for mname in ("LightGBM","XGBoost"):
                sv=shap.TreeExplainer(fitted[mname]).shap_values(X[te]); imp=np.abs(sv).mean(axis=0)
                for f,v in zip(feat,imp):
                    shp.append(dict(dataset=tag,target=tname,repeat=r,fold=k,model=mname,feature=f,mean_abs_shap=float(v)))
    return oof,fold,shp,params

# ---------------- gurultu tavani ----------------
def var_components(y,g):
    df=pd.DataFrame({"y":y,"c":g}).dropna(); gb=df.groupby("c").y
    tot=df.y.var(ddof=1); within=gb.var(ddof=1).dropna().mean(); between=gb.mean().var(ddof=1)
    return tot,within,between
def ceiling(y,g):
    tot,w,_=var_components(y,g); return 1-w/tot
def cluster_resample(g, rng):
    conds=np.unique(g); pos={c:np.flatnonzero(g==c) for c in conds}
    draw=rng.integers(0,len(conds),len(conds))
    rows=np.concatenate([pos[conds[i]] for i in draw])
    lab=np.concatenate([[j]*len(pos[conds[i]]) for j,i in enumerate(draw)])
    return rows,lab

def main():
    print("sklearn",sklearn.__version__,"xgboost",xgb.__version__,"lightgbm",lgb.__version__,"shap",shap.__version__)
    DS=[load_petg(),load_pla()]
    # ---- tavanlar ve varyans bilesenleri ----
    rng=np.random.default_rng(SEED); crow=[]; cstat=[]
    for ds in DS:
        for t,y in ds["targets"].items():
            m=~np.isnan(y); yy=y[m]; g=ds["cond"][m]
            tot,w,b=var_components(yy,g); pt=1-w/tot
            boots=[]
            for _ in range(N_BOOT):
                rows,lab=cluster_resample(g,rng); boots.append(ceiling(yy[rows],lab))
            boots=np.array(boots)
            cv=pd.DataFrame({"y":yy,"c":g}).groupby("c").y.agg(lambda v:100*v.std(ddof=1)/v.mean())
            crow.append(dict(dataset=ds["tag"],target=t,n=len(yy),n_conditions=len(np.unique(g)),
                             var_total=tot,var_within=w,var_between=b,sd_within=np.sqrt(w),
                             ceiling=pt,ci_low=np.percentile(boots,2.5),ci_high=np.percentile(boots,97.5),
                             boot_share_le0=float(np.mean(boots<=0)),boot_median=float(np.median(boots)),
                             mean_replicate_CV_pct=cv.mean(),median_replicate_CV_pct=cv.median()))
            for c,v in pd.DataFrame({"y":yy,"c":g}).groupby("c").y:
                cstat.append(dict(dataset=ds["tag"],target=t,cond=c,n=len(v),mean=v.mean(),
                                  var=v.var(ddof=1),sd=v.std(ddof=1),cv_pct=100*v.std(ddof=1)/v.mean()))
            print(f"[{ds['tag']}/{t}] tavan {pt:.3f} [{crow[-1]['ci_low']:.3f},{crow[-1]['ci_high']:.3f}] "
                  f"kosul={len(np.unique(g))} n={len(yy)} sd_w={np.sqrt(w):.4g}",flush=True)
    CE=pd.DataFrame(crow); CE.to_csv(os.path.join(OUT,"noise_ceiling.csv"),index=False)
    pd.DataFrame(cstat).to_csv(os.path.join(OUT,"condition_statistics.csv"),index=False)

    # ---- CV gorevleri (paralel) ----
    tasks=[]
    for ds in DS:
        Xv=ds["X"].values; feat=list(ds["X"].columns)
        for t,y in ds["targets"].items():
            for design in ("random","grouped","grouped_innerRandom","coarse"):
                nrep=1 if (design=="coarse" and ds["tag"]=="petg") else REPEATS
                for r in range(nrep):
                    tasks.append((ds["tag"],Xv,y,ds["cond"],ds["coarse"],t,design,r,feat,design=="grouped"))
    print(len(tasks),"gorev",flush=True)
    res=Parallel(n_jobs=14,verbose=5)(delayed(run_task)(*a) for a in tasks)
    OOF=pd.DataFrame([x for o,_,_,_ in res for x in o]); FM=pd.DataFrame([x for _,f,_,_ in res for x in f])
    SH=pd.DataFrame([x for _,_,s,_ in res for x in s]); PR=pd.DataFrame([x for _,_,_,p in res for x in p])
    OOF.to_csv(os.path.join(OUT,"oof_predictions.csv.gz"),index=False); FM.to_csv(os.path.join(OUT,"fold_metrics.csv"),index=False)
    SH.to_csv(os.path.join(OUT,"shap_folds.csv"),index=False); PR.to_csv(os.path.join(OUT,"inner_selection.csv"),index=False)

    # ---- havuzlanmis OOF metrikleri (tekrar basina) ----
    def pooled(d):
        e=d.y-d.pred; return pd.Series(dict(R2=1-np.sum(e**2)/np.sum((d.y-d.y.mean())**2),
                                            RMSE=np.sqrt(np.mean(e**2)),MAE=np.mean(np.abs(e))))
    P=OOF.groupby(["dataset","target","design","model","repeat"]).apply(pooled).reset_index()
    P.to_csv(os.path.join(OUT,"pooled_by_repeat.csv"),index=False)
    S=P.groupby(["dataset","target","design","model"]).agg(R2=("R2","mean"),R2_sd=("R2","std"),R2_min=("R2","min"),
        R2_max=("R2","max"),RMSE=("RMSE","mean"),RMSE_sd=("RMSE","std"),MAE=("MAE","mean")).reset_index()

    # ---- tavan - model: eslestirilmis kume-bootstrap (gruplu tasarim) ----
    rng=np.random.default_rng(SEED+1); gap=[]
    for (dsn,t),sub in OOF[OOF.design=="grouped"].groupby(["dataset","target"]):
        piv=sub.pivot_table(index=["row","repeat"],columns="model",values="pred").reset_index()
        base=sub.drop_duplicates("row").set_index("row")[["cond","y"]]
        rows_u=base.index.values; yy=base.y.values; g=base.cond.values
        reps=sorted(sub.repeat.unique()); models=[c for c in piv.columns if c not in ("row","repeat")]
        PRED={mn:np.vstack([piv[piv.repeat==r].set_index("row").loc[rows_u,mn].values for r in reps]) for mn in models}
        B={mn:[] for mn in models}; Bc=[]
        for _ in range(N_BOOT):
            rr,lab=cluster_resample(g,rng); yb=yy[rr]; sst=np.sum((yb-yb.mean())**2)
            Bc.append(ceiling(yb,lab))
            for mn in models: B[mn].append(np.mean(1-np.sum((yb-PRED[mn][:,rr])**2,axis=1)/sst))
        Bc=np.array(Bc)
        for mn in models:
            b=np.array(B[mn]); pt=float(S[(S.dataset==dsn)&(S.target==t)&(S.design=="grouped")&(S.model==mn)].R2.iloc[0])
            gp=Bc-b
            gap.append(dict(dataset=dsn,target=t,model=mn,R2_oof=pt,R2_ci_low=np.percentile(b,2.5),R2_ci_high=np.percentile(b,97.5),
                            gap=float(CE[(CE.dataset==dsn)&(CE.target==t)].ceiling.iloc[0])-pt,
                            gap_ci_low=np.percentile(gp,2.5),gap_ci_high=np.percentile(gp,97.5),gap_share_le0=float(np.mean(gp<=0))))
    G=pd.DataFrame(gap); G.to_csv(os.path.join(OUT,"ceiling_gap.csv"),index=False)
    S=S.merge(G[["dataset","target","model","R2_ci_low","R2_ci_high"]].assign(design="grouped"),how="left")
    S.to_csv(os.path.join(OUT,"pooled_summary.csv"),index=False)

    # ---- Nadeau-Bengio duzeltilmis testler (kat-duzeyi MSE) ----
    def corr_var(v,nte,ntr): return (1/len(v)+nte/ntr)*np.var(v,ddof=1)
    comp=[]
    for (dsn,t,des),sub in FM.groupby(["dataset","target","design"]):
        for a,b in itertools.combinations(["Baseline"]+LEARNERS+["Selected"],2):
            A=sub[sub.model==a].sort_values(["repeat","fold"]); Bm=sub[sub.model==b].sort_values(["repeat","fold"])
            d=A.MSE.values-Bm.MSE.values; J=len(d); ratio=(A.n_test/A.n_train).mean()
            if J<2 or np.allclose(d,0): p=1.0; tt=0.0
            else: tt=d.mean()/np.sqrt(corr_var(d,A.n_test.mean(),A.n_train.mean())); p=2*stats.t.sf(abs(tt),J-1)
            comp.append(dict(dataset=dsn,target=t,design=des,model_a=a,model_b=b,J=J,mean_MSE_a=A.MSE.mean(),
                             mean_MSE_b=Bm.MSE.mean(),diff_MSE=d.mean(),t=tt,p_corrected=p,
                             p_naive_paired=(stats.ttest_rel(A.MSE,Bm.MSE).pvalue if J>1 and not np.allclose(d,0) else 1.0)))
    pd.DataFrame(comp).to_csv(os.path.join(OUT,"model_comparison_corrected.csv"),index=False)
    leak=[]
    for (dsn,t),sub in FM.groupby(["dataset","target"]):
        for mn in ["Baseline"]+LEARNERS+["Selected"]:
            for des in ("grouped","coarse","grouped_innerRandom"):
                R_=sub[(sub.design=="random")&(sub.model==mn)]; G_=sub[(sub.design==des)&(sub.model==mn)]
                if len(G_)<2: continue
                se=np.sqrt(corr_var(R_.MSE.values,R_.n_test.mean(),R_.n_train.mean())+
                           corr_var(G_.MSE.values,G_.n_test.mean(),G_.n_train.mean()))
                tt=(G_.MSE.mean()-R_.MSE.mean())/se; df=min(len(R_),len(G_))-1
                r2r=S[(S.dataset==dsn)&(S.target==t)&(S.design=="random")&(S.model==mn)].R2.iloc[0]
                r2g=S[(S.dataset==dsn)&(S.target==t)&(S.design==des)&(S.model==mn)].R2.iloc[0]
                leak.append(dict(dataset=dsn,target=t,model=mn,versus=des,R2_random=r2r,R2_other=r2g,
                                 inflation=r2r-r2g,MSE_random=R_.MSE.mean(),MSE_other=G_.MSE.mean(),
                                 t=tt,df=df,p_corrected=2*stats.t.sf(abs(tt),df)))
    pd.DataFrame(leak).to_csv(os.path.join(OUT,"leakage_inflation.csv"),index=False)

    # ---- SHAP kararliligi ----
    st=[]
    for (dsn,t,mn),sub in SH.groupby(["dataset","target","model"]):
        M=sub.pivot_table(index=["repeat","fold"],columns="feature",values="mean_abs_shap")
        R=M.rank(axis=1,ascending=False)
        rho=[stats.spearmanr(R.iloc[i],R.iloc[j]).statistic for i in range(len(R)) for j in range(i+1,len(R))] if M.shape[1]>2 else [np.nan]
        for f in M.columns:
            st.append(dict(dataset=dsn,target=t,model=mn,feature=f,mean_abs_shap=M[f].mean(),sd_abs_shap=M[f].std(),
                           mean_rank=R[f].mean(),sd_rank=R[f].std(),share_rank1=float((R[f]==1).mean()),
                           n_fits=len(M),mean_spearman_pairs=np.nanmean(rho)))
    pd.DataFrame(st).to_csv(os.path.join(OUT,"shap_stability.csv"),index=False)

    # ---- PETG ogrenme egrisi (gruplu ic+dis) ----
    ds=DS[0]; Xv=ds["X"].values; y=ds["targets"]["UTS"]; g=ds["cond"]
    def lc_task(frac,r):
        out=[]; rr=np.random.default_rng(SEED+100+r)
        for k,(tr,te) in enumerate(GroupKFold(K,shuffle=True,random_state=SEED+r).split(Xv,groups=g)):
            cu=np.unique(g[tr]); keep=rr.choice(cu,int(round(frac*len(cu))),replace=False)
            tr2=tr[np.isin(g[tr],keep)]
            for mname,(est,grid) in zoo().items():
                if mname=="Baseline": continue
                gs=GridSearchCV(est,grid,cv=GroupKFold(K_IN,shuffle=True,random_state=SEED+r),scoring=SCORING,n_jobs=1)
                gs.fit(Xv[tr2],y[tr2],groups=g[tr2]); p=gs.best_estimator_.predict(Xv[te])
                out+=[dict(frac=frac,repeat=r,fold=k,model=mname,n_train_cond=len(keep),y=float(a),pred=float(b)) for a,b in zip(y[te],p)]
        return out
    lc=Parallel(n_jobs=14,verbose=2)(delayed(lc_task)(f,r) for f in (0.2,0.4,0.6,0.8,1.0) for r in range(5))
    LC=pd.DataFrame([x for o in lc for x in o])
    LCs=LC.groupby(["frac","model","repeat"]).apply(lambda d: pd.Series(dict(
        R2=1-np.sum((d.y-d.pred)**2)/np.sum((d.y-d.y.mean())**2),n_train_cond=d.n_train_cond.mean()))).reset_index()
    LCs.groupby(["frac","model"]).agg(R2=("R2","mean"),R2_sd=("R2","std"),n_train_cond=("n_train_cond","mean")).reset_index()\
       .to_csv(os.path.join(OUT,"learning_curve_petg.csv"),index=False)

    # ---- PLA: faktoriyel ANOVA + aile ortalamalari ----
    import statsmodels.formula.api as smf; from statsmodels.stats.anova import anova_lm
    ds=DS[1]; an=[]; fam=[]; pair=[]
    base=pd.DataFrame({"family":ds["family"],"x":ds["xdelay"],"cond":ds["cond"]})
    rng=np.random.default_rng(SEED+2)
    for t,y in ds["targets"].items():
        d=base.assign(y=y).dropna(subset=["y"])
        f=d[d.family!="pristine"].copy(); f["x"]=f.x.astype(int).astype(str)
        mdl=smf.ols("y ~ C(family)*C(x)",data=f).fit(); A=anova_lm(mdl,typ=2); sse=A.loc["Residual","sum_sq"]
        for term in A.index[:-1]:
            an.append(dict(target=t,term=term,df=A.loc[term,"df"],F=A.loc[term,"F"],p=A.loc[term,"PR(>F)"],
                           partial_eta2=A.loc[term,"sum_sq"]/(A.loc[term,"sum_sq"]+sse),
                           eta2=A.loc[term,"sum_sq"]/A.sum_sq.sum()))
        cm=f.groupby(["family","x"]).y.mean().unstack(0)
        dd=cm["delay_end"]-cm["delay_next"]
        pair.append(dict(target=t,n_pairs=len(dd),mean_diff_end_minus_next=dd.mean(),n_end_higher=int((dd>0).sum()),
                         paired_t_p=stats.ttest_rel(cm["delay_end"],cm["delay_next"]).pvalue,
                         wilcoxon_p=stats.wilcoxon(cm["delay_end"],cm["delay_next"]).pvalue))
        pri=d[d.family=="pristine"].y.values
        for fm in ("delay_end","delay_next"):
            sub=d[d.family==fm]; groups=[v.values for _,v in sub.groupby("cond").y]
            bs=[]
            for _ in range(N_BOOT):
                gi=rng.integers(0,len(groups),len(groups)); m1=np.concatenate([groups[i] for i in gi]).mean()
                bs.append(m1-rng.choice(pri,len(pri),replace=True).mean())
            fam.append(dict(target=t,family=fm,mean=sub.y.mean(),pristine_mean=pri.mean(),diff=sub.y.mean()-pri.mean(),
                            ci_low=np.percentile(bs,2.5),ci_high=np.percentile(bs,97.5),share_le0=float(np.mean(np.array(bs)<=0))))
    pd.DataFrame(an).to_csv(os.path.join(OUT,"pla_factorial_anova.csv"),index=False)
    pd.DataFrame(pair).to_csv(os.path.join(OUT,"pla_mechanism_matched_pairs.csv"),index=False)
    pd.DataFrame(fam).to_csv(os.path.join(OUT,"pla_family_vs_pristine.csv"),index=False)

    json.dump(dict(seed=SEED,outer_folds=K,inner_folds=K_IN,repeats=REPEATS,scoring=SCORING,bootstrap=N_BOOT,
                   designs=dict(random="KFold outer, KFold inner",grouped="GroupKFold(condition) outer and inner",
                                grouped_innerRandom="GroupKFold outer, KFold inner (v1 sensitivity)",
                                coarse="PETG: leave-one-orientation-out; PLA: GroupKFold over interruption level"),
                   versions=dict(numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,xgboost=xgb.__version__,
                                 lightgbm=lgb.__version__,shap=shap.__version__)),
              open(os.path.join(OUT,"reproducibility.json"),"w"),indent=2)
    print(S[S.design!="grouped_innerRandom"].round(3).to_string(index=False))
    print("[bitti]",OUT)

if __name__=="__main__": main()
