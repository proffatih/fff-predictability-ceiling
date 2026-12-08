#!/usr/bin/env python3
"""R1 tablolari: results_R1/*.csv -> tables/*.tex (elle sayi aktarimi YOK). Ana metin: tab_ceiling, tab_main.
ESM: S2 tavan/kosul, S3 tasarim farklari, S4 tum ikili karsilastirmalar, S5 SHAP, S6 ANOVA+aile, S7 ogrenme egrisi."""
import os, json, numpy as np, pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R=os.path.join(ROOT,"results")
T=os.path.join(ROOT,"tables"); os.makedirs(T,exist_ok=True)
C=pd.read_csv(f"{R}/noise_ceiling.csv"); S=pd.read_csv(f"{R}/pooled_summary.csv"); G=pd.read_csv(f"{R}/ceiling_gap.csv")
LK=pd.read_csv(f"{R}/leakage_inflation.csv"); MC=pd.read_csv(f"{R}/model_comparison_corrected.csv")
SH=pd.read_csv(f"{R}/shap_stability.csv"); AN=pd.read_csv(f"{R}/pla_factorial_anova.csv")
FA=pd.read_csv(f"{R}/pla_family_vs_pristine.csv"); MP=pd.read_csv(f"{R}/pla_mechanism_matched_pairs.csv")
LC=pd.read_csv(f"{R}/learning_curve_petg.csv"); CS=pd.read_csv(f"{R}/condition_statistics.csv")
KEYS=[("petg","UTS"),("pla","UTS"),("pla","toughness"),("pla","E"),("pla","strain_UTS")]
TL={"UTS":"tensile strength","strain_UTS":"strain at UTS","E":"elastic modulus","toughness":"toughness"}
UNIT={"UTS":"MPa","strain_UTS":"mm/mm","E":"MPa","toughness":"MJ\\,m$^{-3}$"}
DS={"petg":"A","pla":"B"}
SYM={"UTS":"UTS (MPa)","strain_UTS":"$\\varepsilon_{\\mathrm{UTS}}$ (mm/mm)","E":"$E$ (MPa)","toughness":"$U_T$ (MJ\\,m$^{-3}$)"}
MN={"Baseline":"Baseline (mean)","Ridge":"Ridge","RandomForest":"Random forest","XGBoost":"XGBoost","LightGBM":"LightGBM","Selected":"Selected (nested)"}
def f(x,d=3): return "--" if pd.isna(x) else (f"$-${abs(x):.{d}f}" if x<0 else f"{x:.{d}f}")
def g(x):
    if pd.isna(x): return "--"
    s=f"{abs(x):#.3g}"
    if "e" in s:
        m,e=s.split("e"); s=f"${m.rstrip('.')}\\times10^{{{int(e)}}}$"
    else: s=s.rstrip(".")
    return ("$-$" if x<0 else "")+s
def pv(p): return "$<$0.001" if p<0.001 else f"{p:.3f}"
def ci(lo,hi,d=3): return f"[{f(lo,d)}, {f(hi,d)}]"
def W(name,txt): open(os.path.join(T,name),"w").write(txt); print("[ok]",name)

# ---- ana metin: tavan ve varyans bilesenleri ----
rows=[]
for d,t in KEYS:
    c=C[(C.dataset==d)&(C.target==t)].iloc[0]
    rows.append(f"{DS[d]} & {SYM[t]} & {int(c.n_conditions)} & {g(c.var_total)} & {g(c.var_within)} & "
                f"{c.var_between/c.var_within:.2f} & {g(c.sd_within)} & {c.mean_replicate_CV_pct:.1f} & {f(c.ceiling)} {ci(c.ci_low,c.ci_high)} \\\\")
W("tab_ceiling.tex","\n".join(rows)+"\n")

# ---- ana metin: havuzlanmis OOF performans (R2: sutun ust basliklari + +/- hizalama, Hakem 2) ----
# sutunlar: Model | R2 kosul-bazli | R2 rastgele | R2 kaba | RMSE (kosul-bazli) | tavan farki ; her R2 = deger & +/-sd
def pm(x,sd): return f"{f(x)} & " + ("" if pd.isna(sd) else f"$\\pm$\\,{sd:.3f}")
rows=[]
for d,t in KEYS:
    c=C[(C.dataset==d)&(C.target==t)].iloc[0]
    rows.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{DS[d]}, {TL[t]}: ceiling {f(c.ceiling)}, RMSE floor {g(c.sd_within)} {UNIT[t]}}}}} \\\\")
    for m in ["Baseline","Ridge","RandomForest","XGBoost","LightGBM","Selected"]:
        q=lambda des: S[(S.dataset==d)&(S.target==t)&(S.design==des)&(S.model==m)].iloc[0]
        a,b,k=q("grouped"),q("random"),q("coarse")
        rows.append(f"\\quad {MN[m]} & {pm(a.R2,a.R2_sd)} & {pm(b.R2,b.R2_sd)} & {pm(k.R2,k.R2_sd)} & {g(a.RMSE)} & "
                    f"{f(c.ceiling-a.R2) if m!='Baseline' else '--'} \\\\")
    if (d,t)!=KEYS[-1]: rows.append("\\addlinespace")
W("tab_main.tex","\n".join(rows)+"\n")

# ---- ESM S2: kosul istatistikleri (PLA) ----
rows=[]
for t in ["UTS","toughness","E","strain_UTS"]:
    for _,r in CS[(CS.dataset=="pla")&(CS.target==t)].iterrows():
        rows.append(f"{TL[t]} & {r.cond.replace('pristine','defect-free').replace('_','-')} & {int(r.n)} & {g(r['mean'])} & {g(r['sd'])} & {r.cv_pct:.1f} \\\\")
W("esm_condstats_pla.tex","\n".join(rows)+"\n")
rows=[]
for d,t in KEYS:
    c=C[(C.dataset==d)&(C.target==t)].iloc[0]
    rows.append(f"{DS[d]} & {TL[t]} & {int(c.n)} & {int(c.n_conditions)} & {f(c.ceiling)} & {ci(c.ci_low,c.ci_high)} & {f(c.boot_median)} & {100*c.boot_share_le0:.1f} & {c.mean_replicate_CV_pct:.1f} & {c.median_replicate_CV_pct:.1f} \\\\")
W("esm_ceiling.tex","\n".join(rows)+"\n")
# ---- ESM S3: tavan farki (eslestirilmis kume bootstrap) ----
rows=[]
for d,t in KEYS:
    for m in ["Ridge","RandomForest","XGBoost","LightGBM","Selected"]:
        r=G[(G.dataset==d)&(G.target==t)&(G.model==m)].iloc[0]
        rows.append(f"{DS[d]} & {TL[t]} & {MN[m]} & {f(r.R2_oof)} & {ci(r.R2_ci_low,r.R2_ci_high)} & {f(r.gap)} & {ci(r.gap_ci_low,r.gap_ci_high)} \\\\")
W("esm_gap.tex","\n".join(rows)+"\n")
# ---- ESM S4: tasarim farklari ----
rows=[]
for d,t in KEYS:
    for m in ["Ridge","RandomForest","XGBoost","LightGBM","Selected"]:
        for v,lab in [("grouped","condition-wise"),("grouped_innerRandom","cond.-wise, random inner"),("coarse","coarser grouping")]:
            r=LK[(LK.dataset==d)&(LK.target==t)&(LK.model==m)&(LK.versus==v)].iloc[0]
            rows.append(f"{DS[d]} & {TL[t]} & {MN[m]} & {lab} & {f(r.R2_random)} & {f(r.R2_other)} & {f(r.inflation)} & {r.t:.2f} & {int(r.df)} & {pv(r.p_corrected)} \\\\")
W("esm_designs.tex","\n".join(rows)+"\n")
# ---- ESM S5: tum ikili ogrenici karsilastirmalari ----
rows=[]; L4=["Ridge","RandomForest","XGBoost","LightGBM"]
sub=MC[MC.design.isin(["grouped","random"])&MC.model_a.isin(L4)&MC.model_b.isin(L4)]
for d,t in KEYS:
    for des in ["grouped","random"]:
        for _,r in sub[(sub.dataset==d)&(sub.target==t)&(sub.design==des)].iterrows():
            rows.append(f"{DS[d]} & {TL[t]} & {'condition-wise' if des=='grouped' else 'random'} & {MN[r.model_a]} -- {MN[r.model_b]} & "
                        f"{g(r.diff_MSE)} & {r.t:.2f} & {pv(r.p_corrected)} & {pv(r.p_naive_paired)} \\\\")
W("esm_pairs.tex","\n".join(rows)+"\n")
# ---- ESM S6: SHAP ----
NAME={"OR_Y":"OR: Y","OR_Z":"OR: Z","SP_Monotonic line":"SP: monotonic line","SP_Rectilinear":"SP: rectilinear",
      "IP_Grid":"IP: grid","IP_Rectilinear":"IP: rectilinear","mechanism":"mechanism (delay-next)","n_defects":"defect count"}
rows=[]
for d,t in KEYS:
    for m in ["LightGBM","XGBoost"]:
        s=SH[(SH.dataset==d)&(SH.target==t)&(SH.model==m)].sort_values("mean_rank")
        for _,r in s.iterrows():
            rho="--" if pd.isna(r.mean_spearman_pairs) else f"{r.mean_spearman_pairs:.2f}"
            rows.append(f"{DS[d]} & {TL[t]} & {m} & {NAME.get(r.feature,r.feature)} & {g(r.mean_abs_shap)} & {g(r.sd_abs_shap)} & "
                        f"{r.mean_rank:.2f} & {100*r.share_rank1:.0f} & {rho} \\\\")
W("esm_shap.tex","\n".join(rows)+"\n")
# ---- ESM S7: ANOVA, eslesmis cift, aile ----
TERM={"C(family)":"mechanism","C(x)":"interruption interval","C(family):C(x)":"interaction"}
rows=[f"{TL[r.target]} & {TERM[r.term]} & {int(r.df)} & {r.F:.2f} & {pv(r.p)} & {r.eta2:.3f} & {r.partial_eta2:.3f} \\\\" for _,r in AN.iterrows()]
W("esm_anova.tex","\n".join(rows)+"\n")
rows=[f"{TL[r.target]} & {g(r.mean_diff_end_minus_next)} & {int(r.n_end_higher)}/{int(r.n_pairs)} & {pv(r.paired_t_p)} & {pv(r.wilcoxon_p)} \\\\" for _,r in MP.iterrows()]
W("esm_pairs_mech.tex","\n".join(rows)+"\n")
rows=[f"{TL[r.target]} & {r.family.replace('_','-')} & {g(r['mean'])} & {g(r.pristine_mean)} & {g(r['diff'])} & [{g(r.ci_low)}, {g(r.ci_high)}] \\\\" for _,r in FA.iterrows()]
W("esm_family.tex","\n".join(rows)+"\n")
rows=[]
for fr in sorted(LC.frac.unique()):
    s=LC[LC.frac==fr].set_index("model")
    rows.append(f"{int(round(fr*100))} & {s.n_train_cond.iloc[0]:.1f} & "+" & ".join(f"{s.loc[m,'R2']:.3f} $\\pm$ {s.loc[m,'R2_sd']:.3f}" for m in L4)+" \\\\")
W("esm_learning.tex","\n".join(rows)+"\n")
