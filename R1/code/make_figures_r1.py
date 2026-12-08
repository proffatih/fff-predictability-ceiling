#!/usr/bin/env python3
"""R1 figurleri (results_R1/ -> figures/), vektor PDF, figur icinde baslik YOK.
Fig3 tekrar sacilimi (5 yanit) | Fig4 varyans butcesi (ic ice secilen ogrenici, havuzlanmis OOF)
Fig5 dogrulama tasarimlari (tum yanitlar) | Fig6 PETG ogrenme egrisi | Fig7 katlar arasi SHAP."""
import os, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("PDF"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
plt.rcParams.update({"font.size":10.5,"pdf.fonttype":42,"ps.fonttype":42,"axes.grid":True,"hatch.linewidth":.6,
                     "grid.alpha":.3,"savefig.bbox":"tight"})
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R=os.path.join(ROOT,"results"); F=os.path.join(ROOT,"figures")
ceil=pd.read_csv(f"{R}/noise_ceiling.csv"); CS=pd.read_csv(f"{R}/condition_statistics.csv")
S=pd.read_csv(f"{R}/pooled_summary.csv"); LK=pd.read_csv(f"{R}/leakage_inflation.csv")
SH=pd.read_csv(f"{R}/shap_folds.csv"); LC=pd.read_csv(f"{R}/learning_curve_petg.csv")
BLUE="#2f6f9f"; LIGHT="#a8c6de"; GREY="#d9d9d9"; RED="#b4442e"; AMB="#d08a2c"
KEYS=[("petg","UTS"),("pla","UTS"),("pla","toughness"),("pla","E"),("pla","strain_UTS")]
TL={"UTS":"Tensile strength","strain_UTS":"Strain at UTS","E":"Elastic modulus","toughness":"Toughness"}
UNIT={"UTS":"MPa","strain_UTS":"mm/mm","E":"MPa","toughness":"MJ/m$^3$"}
DSN={"petg":"A (PETG)","pla":"B (PLA)"}
def cl(d,t): return ceil[(ceil.dataset==d)&(ceil.target==t)].iloc[0]
def sp(ax):
    for s in ("top","right"): ax.spines[s].set_visible(False)

# ---- Fig 3: tekrar sacilimi, bes yanit ----
fig=plt.figure(figsize=(7.4,6.4)); gs=fig.add_gridspec(2,4,height_ratios=[1.0,1],hspace=.42,wspace=.75)
ax=fig.add_subplot(gs[0,:]); c=CS[(CS.dataset=="petg")].sort_values("mean")
ax.errorbar(range(len(c)),c["mean"],yerr=c["sd"],fmt="o",ms=2.5,capsize=1.5,lw=.6,color=BLUE)
ax.set_xlabel("condition, sorted by mean (Dataset A)"); ax.set_ylabel("Tensile strength (MPa)"); sp(ax)
MK={"delay_end":("^","#2a9d8f","delay-end"),"delay_next":("s","#b4442e","delay-next"),"pristine":("o","#22303c","defect-free")}
for j,t in enumerate(["UTS","toughness","E","strain_UTS"]):
    ax=fig.add_subplot(gs[1,j]); c=CS[(CS.dataset=="pla")&(CS.target==t)].sort_values("mean").reset_index(drop=True)
    for i,r in c.iterrows():
        fam="pristine" if r.cond=="pristine" else ("delay_next" if r.cond.startswith("delay_next") else "delay_end")
        m,col,_=MK[fam]; ax.errorbar(i,r["mean"],yerr=r["sd"],fmt=m,ms=4,capsize=2,lw=.8,color=col,mfc="white" if fam=="pristine" else col)
    ax.set_xlabel("condition (B)",fontsize=10); ax.set_ylabel(f"{TL[t]} ({UNIT[t]})",fontsize=10)
    ax.tick_params(labelsize=9.5); ax.set_xticks(range(0,13,4)); sp(ax)
fig.legend(handles=[Line2D([0],[0],marker=m,color=col,ls="",mfc="white" if k=="pristine" else col,label=l) for k,(m,col,l) in MK.items()],
           loc="lower center",bbox_to_anchor=(.5,-.06),ncol=3,frameon=False,fontsize=10.5)
fig.savefig(f"{F}/fig3_replicate_scatter.pdf"); plt.close(fig)

# ---- Fig 4: varyans butcesi (Selected, gruplu, havuzlanmis OOF) ----
fig,ax=plt.subplots(figsize=(7.4,4.2)); x=np.arange(len(KEYS)); w=.56
for i,(d,t) in enumerate(KEYS):
    c=cl(d,t); r=S[(S.dataset==d)&(S.target==t)&(S.design=="grouped")&(S.model=="Selected")].iloc[0]
    a=max(float(r.R2),0); cv=float(c.ceiling)
    ax.bar(x[i],1-cv,w,bottom=cv,color=GREY,edgecolor="white",hatch="..",zorder=1)
    if a<cv:
        ax.bar(x[i],a,w,color=BLUE,edgecolor="white",zorder=2)
        ax.bar(x[i],cv-a,w,bottom=a,color=LIGHT,edgecolor="white",hatch="//",zorder=2)
    else: ax.bar(x[i],a,w,color=BLUE,edgecolor="white",zorder=2)
    ax.text(x[i]-w/2-.03,a/2 if a>.08 else a+.03,f"{r.R2:.2f}",ha="right",va="center",fontsize=10,color=BLUE,fontweight="bold")
    ax.errorbar(x[i]-.12,r.R2,yerr=[[r.R2-r.R2_ci_low],[r.R2_ci_high-r.R2]],fmt="none",ecolor=BLUE,elinewidth=1,capsize=2.5,zorder=5)
    ax.hlines(cv,x[i]-w/2-.04,x[i]+w/2+.04,color="k",lw=1.8,zorder=6)
    ax.vlines(x[i]+.12,c.ci_low,c.ci_high,color="k",lw=1.0,zorder=6)
    ax.text(x[i]+w/2+.05,cv,f"{cv:.2f}",ha="left",va="center",fontsize=10,bbox=dict(fc="white",ec="none",pad=.5,alpha=.9),zorder=7)
    ax.text(x[i]-.17 if 1-cv<.12 else x[i],cv+(1-cv)/2,f"{1-cv:.0%}",ha="center",va="center",fontsize=10,color="#5a5a5a",zorder=3)
ax.set_xticks(x); SHORT={"UTS":"Strength","toughness":"Toughness","E":"Modulus","strain_UTS":"Strain"}
ax.set_xticklabels([f"{SHORT[t]}\n{DSN[d]}\nRMSE floor\n{cl(d,t).sd_within:.3g} {UNIT[t]}" for d,t in KEYS],fontsize=9.5)
ax.axvline(0.5,color="0.7",lw=.8,ls=":"); ax.set_ylim(0,1.02); ax.set_xlim(-.6,len(KEYS)-.25)
ax.set_ylabel("Share of total variance"); ax.set_axisbelow(True); sp(ax)
ax.legend(handles=[Patch(facecolor=BLUE,label="explained (nested-selected learner, pooled out-of-fold)"),
                   Patch(facecolor=LIGHT,hatch="//",edgecolor="white",label="explainable, not captured"),
                   Patch(facecolor=GREY,hatch="..",edgecolor="white",label="irreducible replicate scatter"),
                   Line2D([0],[0],color="k",lw=1.8,label="noise ceiling")],
          loc="upper center",bbox_to_anchor=(.5,-.30),ncol=2,fontsize=9.5,frameon=False)
fig.savefig(f"{F}/fig4_variance_budget.pdf"); plt.close(fig)

# ---- Fig 5: dogrulama tasarimlari, tum yanitlar ----
ORD=["Ridge","RandomForest","XGBoost","LightGBM","Selected"]; LAB=["Ridge","RF","XGB","LGBM","Sel."]
DES=[("grouped","condition-wise",BLUE,None),("random","random",RED,"///"),("coarse","coarser grouping",AMB,"..")]
fig=plt.figure(figsize=(7.6,6.6)); gs=fig.add_gridspec(2,6,hspace=.36,wspace=.38)
axes=[fig.add_subplot(gs[0,0:2]),fig.add_subplot(gs[0,2:4]),fig.add_subplot(gs[0,4:6]),fig.add_subplot(gs[1,1:3]),fig.add_subplot(gs[1,3:5])]
for k,(ax,(d,t)) in enumerate(zip(axes,KEYS)):
    xx=np.arange(len(ORD)); bw=.26
    for j,(des,lab,col,h) in enumerate(DES):
        sub=S[(S.dataset==d)&(S.target==t)&(S.design==des)].set_index("model").reindex(ORD)
        ax.bar(xx+(j-1)*bw,sub.R2,bw,color=col,hatch=h,edgecolor="white",linewidth=.3,label=lab,
               yerr=sub.R2_sd.fillna(0),error_kw=dict(lw=.6,capsize=1.2,ecolor="0.25"))
    lk=LK[(LK.dataset==d)&(LK.target==t)&(LK.versus=="grouped")].set_index("model").reindex(ORD)
    for i,(mn,r) in enumerate(lk.iterrows()):
        sig=r.p_corrected<0.05
        ax.text(i,1.05,f"{r.inflation:+.2f}",ha="center",va="bottom",fontsize=8.5,rotation=90,
                fontweight="bold" if sig else "normal",color=RED if sig else "0.35")
    c=cl(d,t); ax.axhline(c.ceiling,color="k",lw=1.2,ls="--"); ax.axhspan(c.ci_low,c.ci_high,color="k",alpha=.06,lw=0)
    ax.set_xticks(xx); ax.set_xticklabels(LAB,fontsize=8.5); ax.set_ylim(-.35,1.34); ax.set_xlim(-.55,len(ORD)-.45)
    ax.set_yticks([-.2,0,.2,.4,.6,.8,1.0]); ax.tick_params(axis="y",labelsize=9.5)
    if k not in (0,3): ax.set_yticklabels([])
    ax.set_xlabel(f"{TL[t]}, {DSN[d]}",fontsize=10); sp(ax)
axes[0].set_ylabel("pooled out-of-fold $R^2$",fontsize=10.5); axes[3].set_ylabel("pooled out-of-fold $R^2$",fontsize=10.5)
h,l=axes[0].get_legend_handles_labels()
fig.legend(h+[Line2D([0],[0],color="k",ls="--",lw=1.2)],l+["noise ceiling (band: 95% CI)"],loc="upper center",
           bbox_to_anchor=(.5,.045),ncol=2,frameon=False,fontsize=10)
fig.savefig(f"{F}/fig5_validation_designs.pdf"); plt.close(fig)

# ---- Fig 6: PETG ogrenme egrisi ----
fig,ax=plt.subplots(figsize=(4.8,3.6)); MS={"Ridge":("o",BLUE),"RandomForest":("s","#2a9d8f"),"XGBoost":("^",AMB),"LightGBM":("D",RED)}
for mn,(m,col) in MS.items():
    s=LC[LC.model==mn].sort_values("n_train_cond")
    ax.errorbar(s.n_train_cond,s.R2,yerr=s.R2_sd,marker=m,color=col,ms=4.5,capsize=2,lw=1.1,label=mn)
c=cl("petg","UTS"); ax.axhline(c.ceiling,color="k",ls="--",lw=1.2); ax.axhspan(c.ci_low,c.ci_high,color="k",alpha=.07,lw=0)
ax.text(LC.n_train_cond.min(),c.ceiling+.012,f"noise ceiling {c.ceiling:.2f}",fontsize=10,va="bottom")
ax.set_xlabel("training conditions (Dataset A)"); ax.set_ylabel("pooled out-of-fold $R^2$")
ax.set_ylim(0,1.0); ax.legend(fontsize=9.5,loc="lower right",ncol=2,framealpha=.95); sp(ax)
fig.savefig(f"{F}/fig6_learning_curve.pdf"); plt.close(fig)

# ---- Fig 7: katlar arasi SHAP ----
NAME={"OR_Y":"orientation Y (on-edge)","OR_Z":"orientation Z (upright)","SP_Monotonic line":"solid pattern: monotonic line",
      "SP_Rectilinear":"solid pattern: rectilinear","IP_Grid":"infill pattern: grid","IP_Rectilinear":"infill pattern: rectilinear",
      "NT":"nozzle temperature (NT)","LH":"layer height (LH)","LW":"line width (LW)","WL":"wall loops (WL)","SL":"surface layers (SL)",
      "ID":"infill density (ID)","VW":"wall speed (VW)","VI":"infill speed (VI)","VS":"surface speed (VS)","FL":"filament length (FL)",
      "mechanism":"mechanism (delay-next)","n_defects":"defect count"}
fig,axes=plt.subplots(2,1,figsize=(6.4,7.6),gridspec_kw=dict(height_ratios=[1.15,1],hspace=.32))
a=SH[(SH.dataset=="petg")&(SH.model=="LightGBM")]; m=a.groupby("feature").mean_abs_shap.mean().sort_values().tail(10)
ax=axes[0]
for i,f in enumerate(m.index):
    v=a[a.feature==f].mean_abs_shap.values
    ax.scatter(v,np.full(len(v),i)+np.random.default_rng(i).uniform(-.18,.18,len(v)),s=7,color=LIGHT,zorder=2)
    ax.plot([m[f]]*2,[i-.32,i+.32],color=BLUE,lw=2.2,zorder=3)
ax.set_yticks(range(len(m))); ax.set_yticklabels([NAME.get(f,f) for f in m.index],fontsize=10)
ax.set_xlabel("mean |SHAP| on held-out fold, Dataset A (MPa)",fontsize=10.5); sp(ax)
ax=axes[1]; b=SH[(SH.dataset=="pla")&(SH.model=="LightGBM")].copy()
b["share"]=b.mean_abs_shap/b.groupby(["target","repeat","fold"]).mean_abs_shap.transform("sum")
tg=["UTS","toughness","E","strain_UTS"]
for j,t in enumerate(tg):
    for k,(f,col,off) in enumerate([("mechanism",RED,-.17),("n_defects",BLUE,.17)]):
        v=b[(b.target==t)&(b.feature==f)].share.dropna().values
        ax.scatter(np.full(len(v),j+off)+np.random.default_rng(j*7+k).uniform(-.07,.07,len(v)),v,s=7,color=col,alpha=.35,zorder=2)
        ax.plot([j+off-.12,j+off+.12],[np.mean(v)]*2,color=col,lw=2.4,zorder=3)
ax.axhline(.5,color="0.5",lw=.8,ls=":"); ax.set_ylim(0,1); ax.set_xticks(range(4)); ax.set_xticklabels([TL[t] for t in tg],fontsize=10)
ax.set_ylabel("share of |SHAP|, Dataset B",fontsize=10.5); sp(ax)
ax.legend(handles=[Line2D([0],[0],color=RED,lw=2.4,label=NAME["mechanism"]),Line2D([0],[0],color=BLUE,lw=2.4,label=NAME["n_defects"])],
          fontsize=9.5,loc="upper right",framealpha=.95)
fig.savefig(f"{F}/fig7_shap_stability.pdf"); plt.close(fig)
print("[ok] R1 figurleri ->",F)
