#!/usr/bin/env python3
"""TUM figurler -> vektor PDF, figur ICINDE baslik YOK (Springer: 'Do not include titles
or captions within your illustrations'). Kayitli artefaktlardan uretilir."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("PDF")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"ps.fonttype":42,
                     "axes.grid":True,"grid.alpha":.3,"savefig.bbox":"tight"})
D="supplementary/data/nyu_ml_dataset.csv"; R="supplementary/results/"
d_all=pd.read_csv(D); d_all["n_defects"]=d_all.n_defects.fillna(0)
ceil=pd.read_csv(R+"noise_ceiling.csv").set_index("target")
summ=pd.read_csv(R+"summary_R2.csv")
TARG=["UTS","strain_UTS","E","toughness"]
LAB={"UTS":"UTS (MPa)","strain_UTS":"Strain at UTS (mm/mm)","E":"Elastic modulus (MPa)","toughness":"Toughness (MPa)"}

# --- Fig 3: tekrar sacilimi ---
fig,axes=plt.subplots(1,4,figsize=(13,3.2))
for ax,t in zip(axes,TARG):
    o=d_all.dropna(subset=[t]).groupby("specimen")[t]; order=o.mean().sort_values().index
    ax.errorbar(range(len(order)),[o.mean()[s] for s in order],yerr=[o.std()[s] for s in order],
                fmt="o",ms=3,capsize=2,lw=.8,color="#2f6f9f")
    ax.set_xlabel("condition (sorted by mean)"); ax.set_ylabel(LAB[t],fontsize=8)
fig.tight_layout(); fig.savefig("fig3_replicate_scatter.pdf"); plt.close(fig)

# --- Fig 4: tavan vs modeller ---
best=summ[(summ.cv=="condition")&(summ.model!="Baseline(mean)")]
fig,ax=plt.subplots(figsize=(7.2,3.6)); x=np.arange(len(TARG)); w=.18
for i,mn in enumerate(["Ridge","RandomForest","XGBoost","LightGBM"]):
    v=[float(best[(best.target==t)&(best.model==mn)]["mean"].iloc[0]) for t in TARG]
    ax.bar(x+i*w,v,w,label=mn)
for j,t in enumerate(TARG):
    r=ceil.loc[t]
    ax.hlines(r.ceiling,x[j]-.12,x[j]+4*w-.06,color="k",lw=1.6)
    ax.fill_between([x[j]-.12,x[j]+4*w-.06],r.ci_low,r.ci_high,color="k",alpha=.12)
ax.set_xticks(x+1.5*w); ax.set_xticklabels(["UTS","Strain at UTS","Elastic modulus","Toughness"],fontsize=8)
ax.set_ylabel("$R^2$ (condition-wise CV)"); ax.legend(fontsize=7,ncol=4)
fig.tight_layout(); fig.savefig("fig4_ceiling_vs_models.pdf"); plt.close(fig)

# --- Fig 6: mekanizma ---
fig,axes=plt.subplots(1,3,figsize=(10,3.2))
order=["pristine","delay_end","delay_next","weight_reduced"]
for ax,t in zip(axes,["UTS","E","toughness"]):
    ax.boxplot([d_all[d_all.group==g][t].dropna().values for g in order],
               tick_labels=["pristine","delay\nend","delay\nnext","weight\nreduced"],widths=.6)
    ax.set_ylabel(LAB[t],fontsize=8)
fig.tight_layout(); fig.savefig("fig6_mechanism.pdf"); plt.close(fig)

# --- Fig 7: SHAP kararlilik ---
S=pd.read_csv(R+"shap_stability.csv")
fig,axes=plt.subplots(1,4,figsize=(13,3))
for ax,t in zip(axes,TARG):
    s=S[S.target==t]
    ax.barh(s.feature,s.mean_abs_shap,xerr=s.std_across_folds,capsize=3,color="#2f6f9f")
    ax.set_xlabel(f"mean |SHAP|, {LAB[t]}",fontsize=7.5)
fig.tight_layout(); fig.savefig("fig7_shap_stability.pdf"); plt.close(fig)

# --- Fig 1: varyans butcesi (grafiksel ozet) ---
b=summ[(summ.cv=="condition")&(summ.model!="Baseline(mean)")]
bb=b.loc[b.groupby("target")["mean"].idxmax()].set_index("target")
ORDER=["UTS","toughness","E","strain_UTS"]
NAME={"UTS":"Tensile strength","toughness":"Toughness","E":"Elastic modulus","strain_UTS":"Strain at UTS"}
DIAG={"UTS":"model below ceiling","toughness":"model at ceiling","E":"descriptors are\nthe limit","strain_UTS":"model at ceiling"}
fig,ax=plt.subplots(figsize=(9.2,4.2)); x=np.arange(4); w=.62
ce,cg,cn="#2f6f9f","#a8c6de","#d9d9d9"
for i,t in enumerate(ORDER):
    ach=max(0.,float(bb.loc[t,"mean"])); cl=float(ceil.loc[t,"ceiling"]); noise=1-cl
    ax.bar(x[i],noise,w,bottom=cl,color=cn,edgecolor="white",zorder=1)
    if ach<cl:
        ax.bar(x[i],ach,w,color=ce,edgecolor="white",zorder=2)
        ax.bar(x[i],cl-ach,w,bottom=ach,color=cg,edgecolor="white",zorder=2)
        ax.text(x[i],ach+(cl-ach)/2,f"{cl-ach:.2f}",ha="center",va="center",fontsize=8,color="#2f4a5f")
    else: ax.bar(x[i],ach,w,color=ce,edgecolor="white",zorder=2)
    ax.text(x[i],min(ach,cl)/2,f"{ach:.2f}",ha="center",va="center",color="white",fontsize=10,fontweight="bold",zorder=3)
    ax.text(x[i],cl+noise/2,f"{noise:.0%}",ha="center",va="center",fontsize=8.5,color="#5a5a5a",zorder=3)
    ax.hlines(cl,x[i]-w/2-.03,x[i]+w/2+.03,color="k",lw=1.8,zorder=6)
    ax.text(x[i],1.04,DIAG[t],ha="center",va="bottom",fontsize=7.8,style="italic",color="#333")
ax.set_xticks(x); ax.set_xticklabels([f"{NAME[t]}\nreplicate CV {float(ceil.loc[t,'mean_replicate_CV_pct']):.0f}%" for t in ORDER],fontsize=8.6)
ax.set_ylim(0,1.14); ax.set_ylabel("Share of total variance"); ax.set_axisbelow(True); ax.grid(axis="y",alpha=.25)
for s in ("top","right"): ax.spines[s].set_visible(False)
ax.legend(handles=[Patch(facecolor=ce,label="explained by the best model"),
                   Patch(facecolor=cg,label="explainable, not captured"),
                   Patch(facecolor=cn,label="irreducible replicate scatter"),
                   plt.Line2D([0],[0],color="k",lw=1.6,label="noise ceiling")],
          loc="upper center",bbox_to_anchor=(.5,-.17),ncol=4,fontsize=7.8,frameon=False)
fig.tight_layout(); fig.savefig("fig1_variance_budget.pdf"); plt.close(fig)
print("[ok] fig1, fig3, fig4, fig6, fig7 -> PDF (baslıksız)")
