#!/usr/bin/env python3
"""Fig.2 — ic ice CV semasi. R2 (Hakem 2): gomulu metin kaldirildi; renk kodu + grafik + altyazi anlatir.
Adim aciklamalari altyaziya tasindi. Tumu matplotlib vektor."""
import os, numpy as np
import matplotlib; matplotlib.use("PDF"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"ps.fonttype":42})
INK="#22303c"; TEST="#d1495b"; FIT="#1b5e8f"; VAL="#e0912f"; IDLE="#e6e9ec"
CCOL=["#2a9d8f","#6a4c93","#e9c46a","#264653","#f4a261","#8ab17d"]

fig,ax=plt.subplots(figsize=(9.4,2.7)); ax.axis("off"); ax.set_xlim(0,126); ax.set_ylim(7,43)
n_cond,n_rep=6,3; N=n_cond*n_rep; W=2.15
cond=np.repeat(np.arange(n_cond),n_rep); level=np.array([0,0,1,1,2,2])[cond]

def strip(x0,y0,test_mask,label):
    ax.text(x0-1.4,y0+.7,label,ha="right",va="center",fontsize=11,fontweight="bold",color=INK)
    for i in range(N):
        ax.add_patch(Rectangle((x0+i*W,y0),W*.88,2.2,fc=TEST if test_mask[i] else IDLE,ec="none"))
        ax.add_patch(Rectangle((x0+i*W,y0-1.0),W*.88,.65,fc=CCOL[cond[i]],ec="none"))
rng=np.random.default_rng(5)
rand_mask=np.zeros(N,bool); rand_mask[rng.choice(N,4,replace=False)]=True
grp_mask=np.isin(cond,[1,4]); crs_mask=level==1
X0=21; Y=[34,23,12]
strip(X0,Y[0],rand_mask,"random")
strip(X0,Y[1],grp_mask,"condition-wise")
strip(X0,Y[2],crs_mask,"coarser")
for i in range(n_cond):
    ax.text(X0+(i*n_rep+1)*W+W*.44,Y[2]-2.0,f"c{i+1}",ha="center",va="top",fontsize=9.5,color=INK)

# ---- ic dongu (condition-wise ornegi) ----
bx=68
ax.add_patch(FancyBboxPatch((bx,10.5),56,29.5,boxstyle="round,pad=.8",fc="#f7f8fa",ec="#9aa5b1",lw=1))
ax.text(bx+28,37.0,"inner loop",ha="center",fontsize=11,fontweight="bold",color=INK)
tr_conds=[c for c in range(n_cond) if c not in (1,4)]
for j in range(3):
    yy=29.5-j*5.0; vc=tr_conds[j]
    for k,c in enumerate(tr_conds):
        for r in range(n_rep):
            xi=bx+3+(k*n_rep+r)*3.0
            ax.add_patch(Rectangle((xi,yy),2.6,2.8,fc=VAL if c==vc else FIT,ec="none"))
            ax.add_patch(Rectangle((xi,yy-.85),2.6,.55,fc=CCOL[c],ec="none"))
    ax.text(bx+3+12*3.0+1.2,yy+1.4,f"{j+1}",va="center",fontsize=10.5,color=INK)
for c,l,x in [(FIT,"inner fitting",bx+1.0),(VAL,"inner validation",bx+20.5),(TEST,"outer test",bx+43.5)]:
    ax.add_patch(Rectangle((x,13.0),2.6,1.8,fc=c,ec="none")); ax.text(x+3.3,13.9,l,va="center",fontsize=9.5,color=INK)
ax.add_patch(FancyArrowPatch((X0+N*W+1.0,Y[1]+1),(bx-0.8,Y[1]+1),arrowstyle="-|>",mutation_scale=16,lw=1.6,color="#6b7b8a"))
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","figures","fig2_nested_cv.pdf")
fig.savefig(out,bbox_inches="tight"); print("[ok]",out)
