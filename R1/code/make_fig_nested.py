#!/usr/bin/env python3
"""Fig.2 (R1) — ic ice CV semasi: dis kat (test), ic kat (hiperparametre + ogrenici secimi), uc atama birimi.
Hakem 1 (R1.7) istegi. Tumu matplotlib vektor."""
import os, numpy as np
import matplotlib; matplotlib.use("PDF"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"ps.fonttype":42})
INK="#22303c"; TEST="#d1495b"; FIT="#1b5e8f"; VAL="#e0912f"; IDLE="#e6e9ec"
CCOL=["#2a9d8f","#6a4c93","#e9c46a","#264653","#f4a261","#8ab17d"]

fig,ax=plt.subplots(figsize=(12.6,5.6)); ax.axis("off"); ax.set_xlim(0,126); ax.set_ylim(0,56)
n_cond,n_rep=6,3; N=n_cond*n_rep; W=2.15
cond=np.repeat(np.arange(n_cond),n_rep); level=np.array([0,0,1,1,2,2])[cond]   # kaba grup (or. yonelim)

def strip(x0,y0,test_mask,label,sub):
    ax.text(x0-1.2,y0+1.0,label,ha="right",va="center",fontsize=9.2,fontweight="bold",color=INK)
    ax.text(x0-1.2,y0-1.3,sub,ha="right",va="center",fontsize=7.6,color="#55606b")
    for i in range(N):
        ax.add_patch(Rectangle((x0+i*W,y0),W*.88,2.0,fc=TEST if test_mask[i] else IDLE,ec="none"))
        ax.add_patch(Rectangle((x0+i*W,y0-.9),W*.88,.6,fc=CCOL[cond[i]],ec="none"))
rng=np.random.default_rng(5)
rand_mask=np.zeros(N,bool); rand_mask[rng.choice(N,4,replace=False)]=True
grp_mask=np.isin(cond,[1,4]); crs_mask=level==1
X0=24; Y=[44,33,22]
strip(X0,Y[0],rand_mask,"random","unit: specimen")
strip(X0,Y[1],grp_mask,"condition-wise","unit: condition")
strip(X0,Y[2],crs_mask,"coarser grouping","unit: orientation / interruption level")
ax.text(X0+N*W/2,52.6,"one outer split (of 5); colour strip = condition, 3 replicates each",ha="center",fontsize=8.4,color=INK)
for i in range(n_cond):
    ax.text(X0+(i*n_rep+1)*W+W*.44,Y[2]-2.4,f"c{i+1}",ha="center",va="top",fontsize=7.2,color=INK)
ax.text(X0,Y[2]-5.6,"replicates of a condition share all inputs; in the random design\nthey can fall on both sides of the split",
        fontsize=7.6,color="#55606b",va="top")

# ---- ic dongu (condition-wise ornegi) ----
bx=68
ax.add_patch(FancyBboxPatch((bx,4),58,48,boxstyle="round,pad=.8",fc="#f7f8fa",ec="#9aa5b1",lw=1))
ax.text(bx+29,49.6,"inside each outer training portion (inner loop, 3 folds)",ha="center",fontsize=9,fontweight="bold",color=INK)
tr_conds=[c for c in range(n_cond) if c not in (1,4)]
for j in range(3):
    yy=43-j*4.2; vc=tr_conds[j]
    for k,c in enumerate(tr_conds):
        for r in range(n_rep):
            xi=bx+3+(k*n_rep+r)*3.0
            ax.add_patch(Rectangle((xi,yy),2.6,2.4,fc=VAL if c==vc else FIT,ec="none"))
            ax.add_patch(Rectangle((xi,yy-.75),2.6,.5,fc=CCOL[c],ec="none"))
    ax.text(bx+3+12*3.0+1.0,yy+1.2,f"inner fold {j+1}",va="center",fontsize=7.8,color=INK)
lines=["1. every learner and hyperparameter setting is fitted on the blue part",
       "   and scored (MAE) on the orange part; units grouped as in the outer design",
       "2. the setting, and the learner ('Selected'), with the best inner score is kept",
       "3. it is refitted on the whole training portion and predicts the red",
       "   outer test fold once; the test fold is never used for any choice",
       "4. out-of-fold predictions of all 5 outer folds are pooled into one",
       "   R$^2$ and RMSE; the whole procedure is repeated 10 times"]
for i,t in enumerate(lines): ax.text(bx+2.0,28.0-i*2.55,t,fontsize=7.7,va="top",color=INK)
for c,l,x in [(FIT,"inner fitting",bx+3),(VAL,"inner validation",bx+19),(TEST,"outer test",bx+37)]:
    ax.add_patch(Rectangle((x,5.6),2.4,1.6,fc=c,ec="none")); ax.text(x+3.1,6.4,l,va="center",fontsize=7.8,color=INK)
ax.add_patch(FancyArrowPatch((X0+N*W+1.0,Y[1]+1),(bx-0.8,Y[1]+1),arrowstyle="-|>",mutation_scale=14,lw=1.4,color="#6b7b8a"))
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","figures","fig2_nested_cv.pdf")
fig.savefig(out,bbox_inches="tight"); print("[ok]",out)
