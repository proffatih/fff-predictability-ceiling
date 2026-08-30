#!/usr/bin/env python3
"""Figurler -> vektor PDF, figur ICINDE baslik YOK (Elsevier/Springer ortak kurali)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("PDF"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"ps.fonttype":42,"axes.grid":True,
                     "grid.alpha":.3,"savefig.bbox":"tight"})
R="results/"; F="results/"
ceil=pd.read_csv(R+"noise_ceiling.csv"); PF=pd.read_csv(R+"per_fold_metrics.csv")
LK=pd.read_csv(R+"leakage_inflation.csv"); SH=pd.read_csv(R+"shap_stability.csv")
DS={"pla":"PLA, embedded defects","petg":"PETG, process parameters"}
TL={"UTS":"UTS","strain_UTS":"Strain at UTS","E":"Elastic modulus","toughness":"Toughness"}
BLUE="#2f6f9f"; LIGHT="#a8c6de"; GREY="#d9d9d9"; RED="#b4442e"

# ---- Fig 1: varyans butcesi, iki veri seti ----
summ=PF[(PF.cv=="condition")&(PF.model!="Baseline(mean)")].groupby(["dataset","target","model"]).R2.mean().reset_index()
best=summ.loc[summ.groupby(["dataset","target"]).R2.idxmax()]
keys=[("petg","UTS"),("pla","UTS"),("pla","toughness"),("pla","E"),("pla","strain_UTS")]
fig,ax=plt.subplots(figsize=(9.6,4.3)); x=np.arange(len(keys)); w=.6
for i,(dsn,t) in enumerate(keys):
    c=ceil[(ceil.dataset==dsn)&(ceil.target==t)].iloc[0]
    a=float(best[(best.dataset==dsn)&(best.target==t)].R2.iloc[0]); a=max(a,0); cl=float(c.ceiling)
    ax.bar(x[i],1-cl,w,bottom=cl,color=GREY,edgecolor="white",zorder=1)
    if a<cl:
        ax.bar(x[i],a,w,color=BLUE,edgecolor="white",zorder=2)
        ax.bar(x[i],cl-a,w,bottom=a,color=LIGHT,edgecolor="white",zorder=2)
        ax.text(x[i],a+(cl-a)/2,f"{cl-a:.2f}",ha="center",va="center",fontsize=8,color="#2f4a5f")
    else: ax.bar(x[i],a,w,color=BLUE,edgecolor="white",zorder=2)
    ax.text(x[i],min(a,cl)/2,f"{a:.2f}",ha="center",va="center",color="white",fontsize=10,fontweight="bold",zorder=3)
    ax.text(x[i],cl+(1-cl)/2,f"{1-cl:.0%}",ha="center",va="center",fontsize=8.5,color="#5a5a5a",zorder=3)
    ax.hlines(cl,x[i]-w/2-.04,x[i]+w/2+.04,color="k",lw=1.8,zorder=6)
    ax.vlines(x[i],c.ci_low,c.ci_high,color="k",lw=1.0,zorder=6)
ax.set_xticks(x); ax.set_xticklabels([f"{TL[t]}\n{DS[d].split(',')[0]}\nCV {float(ceil[(ceil.dataset==d)&(ceil.target==t)].mean_replicate_CV_pct.iloc[0]):.0f}%"
                                      for d,t in keys],fontsize=8.2)
ax.axvline(0.5,color="0.7",lw=.8,ls=":")
ax.set_ylim(0,1.02); ax.set_ylabel("Share of total variance"); ax.set_axisbelow(True)
for s in ("top","right"): ax.spines[s].set_visible(False)
ax.legend(handles=[Patch(facecolor=BLUE,label="explained by the best model"),
                   Patch(facecolor=LIGHT,label="explainable, not captured"),
                   Patch(facecolor=GREY,label="irreducible replicate scatter"),
                   plt.Line2D([0],[0],color="k",lw=1.8,label="noise ceiling (bar: 95% CI)")],
          loc="upper center",bbox_to_anchor=(.5,-.20),ncol=4,fontsize=7.6,frameon=False)
fig.tight_layout(); fig.savefig(F+"fig1_variance_budget.pdf"); plt.close(fig)

# ---- Fig 2: sizinti sismesi ----
L=LK[LK.model!="Baseline(mean)"].copy()
order=["Ridge","RandomForest","XGBoost","LightGBM"]
fig,axes=plt.subplots(1,2,figsize=(10.5,4.0),sharey=True)
for ax,(dsn,ttl) in zip(axes,[("petg","PETG, process parameters (UTS)"),("pla","PLA, embedded defects (UTS)")]):
    sub=L[(L.dataset==dsn)&(L.target=="UTS")].set_index("model").loc[order]
    xx=np.arange(len(order))
    ax.bar(xx-0.19,sub.R2_condition,0.38,label="condition-wise CV",color=BLUE)
    ax.bar(xx+0.19,sub.R2_random,0.38,label="random CV",color=RED,alpha=.85)
    for i,(mn,r) in enumerate(sub.iterrows()):
        if r.inflation>0.03:
            ax.annotate("",xy=(i+0.19,r.R2_random),xytext=(i-0.19,r.R2_condition),
                        arrowprops=dict(arrowstyle="->",color="0.35",lw=.9))
            star="*" if r.paired_p<0.05 else ""
            ax.text(i+0.30,(r.R2_condition+r.R2_random)/2,f"+{r.inflation:.2f}{star}",
                    ha="left",va="center",fontsize=8.2,
                    fontweight="bold" if r.paired_p<0.05 else "normal",
                    bbox=dict(fc="white",ec="none",alpha=.85,pad=1.2))
    cl=float(ceil[(ceil.dataset==dsn)&(ceil.target=="UTS")].ceiling.iloc[0])
    ax.hlines(cl,-0.5,len(order)-0.5,color="k",lw=1.4,ls="--")
    ax.text(-0.45,cl+0.025,f"noise ceiling {cl:.2f}",ha="left",fontsize=7.5)
    ax.set_ylim(-0.05,1.05)
    ax.set_xticks(xx); ax.set_xticklabels(order,fontsize=8,rotation=12); ax.set_xlim(-0.5,len(order)-0.15)
    ax.set_xlabel(ttl,fontsize=8.5)
axes[0].set_ylabel("$R^2$"); axes[0].legend(fontsize=7.5,loc="lower left",framealpha=.95)
fig.tight_layout(); fig.savefig(F+"fig2_leakage_inflation.pdf"); plt.close(fig)

# ---- Fig 3: tekrar sacilimi ----
pla=pd.read_csv("data/pla_defect_dataset.csv"); pla["n_defects"]=pla.n_defects.fillna(0)
petg=pd.read_excel("data/petg_raw.xlsx"); petg["cond"]=petg.Exp.astype(str)+"_"+petg.OR.astype(str)
fig,axes=plt.subplots(1,2,figsize=(10.5,3.4))
o=petg.groupby("cond").UTS; idx=o.mean().sort_values().index
axes[0].errorbar(range(len(idx)),[o.mean()[c] for c in idx],yerr=[o.std()[c] for c in idx],
                 fmt="o",ms=2.5,capsize=1.5,lw=.6,color=BLUE)
axes[0].set_xlabel("condition (sorted by mean), PETG process parameters"); axes[0].set_ylabel("UTS (MPa)")
o2=pla[pla.group!="weight_reduced"].dropna(subset=["UTS"]).groupby("specimen").UTS; idx2=o2.mean().sort_values().index
axes[1].errorbar(range(len(idx2)),[o2.mean()[c] for c in idx2],yerr=[o2.std()[c] for c in idx2],
                 fmt="o",ms=4,capsize=2.5,lw=.8,color=BLUE)
axes[1].set_xlabel("condition (sorted by mean), PLA embedded defects"); axes[1].set_ylabel("UTS (MPa)")
fig.tight_layout(); fig.savefig(F+"fig3_replicate_scatter.pdf"); plt.close(fig)

# ---- Fig 4: SHAP kararlilik (iki veri seti) ----
FNP={"group_delay_next":"mechanism (delay-next)","group_pristine":"mechanism (pristine)","n_defects":"defect count"}
fig,axes=plt.subplots(1,2,figsize=(11,3.9))
s=SH[(SH.dataset=="petg")].sort_values("mean_abs_shap",ascending=True).tail(10)
axes[0].barh([FNP.get(f,f) for f in s.feature],s.mean_abs_shap,xerr=s.std_across_folds,capsize=2.5,color=BLUE)
axes[0].set_xlabel("mean |SHAP| (MPa), PETG process parameters",fontsize=8.5)
s2=SH[(SH.dataset=="pla")&(SH.target=="UTS")]
axes[1].barh([FNP.get(f,f) for f in s2.feature],s2.mean_abs_shap,xerr=s2.std_across_folds,capsize=2.5,color=BLUE)
axes[1].set_xlabel("mean |SHAP| (MPa), PLA embedded defects",fontsize=8.5)
fig.tight_layout(); fig.savefig(F+"fig4_shap_stability.pdf"); plt.close(fig)
print("[ok] 4 figur -> results/*.pdf")
