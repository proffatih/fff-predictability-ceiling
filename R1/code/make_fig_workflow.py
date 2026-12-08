#!/usr/bin/env python3
"""Fig.1 — iki veri setli is akisi. Siluet ikonlar, canli palet, buyuk tipografi.
Tumu matplotlib vektor (AI-gorsel YOK)."""
import os, numpy as np
import matplotlib; matplotlib.use("PDF"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle, Rectangle
plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"ps.fonttype":42})

INK="#22303c"; BLUE="#1b5e8f"; TEAL="#2a9d8f"; AMBER="#e0912f"; CORAL="#d1495b"; PURPLE="#6a4c93"
def tint(hexcol,a):
    c=np.array([int(hexcol[i:i+2],16) for i in (1,3,5)])/255
    return tuple(1-(1-c)*a)

fig,ax=plt.subplots(figsize=(13.4,7.0)); ax.axis("off")
ax.set_xlim(0,134); ax.set_ylim(0,70)

def panel(x,y,w,h,col,title):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.8",fc=tint(col,.13),ec=col,lw=1.3,zorder=1))
    ax.add_patch(FancyBboxPatch((x,y+h-4.6),w,4.6,boxstyle="round,pad=0.8",fc=col,ec=col,lw=1.3,zorder=2))
    ax.text(x+w/2,y+h-2.3,title,ha="center",va="center",fontsize=11.5,fontweight="bold",color="white",zorder=4)
def lines(x,y,txt,size=10.4,color=INK,ha="center"):
    ax.text(x,y,txt,ha=ha,va="top",fontsize=size,linespacing=1.45,color=color,zorder=4)
def arrow(x1,y1,x2,y2,col="#6b7b8a"):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=16,lw=1.7,color=col,zorder=3))

def dogbone(cx,cy,defects=0,sc=1.0,col=INK):
    L,W,nk=16.0*sc,6.2*sc,3.0*sc; hw,hn,hl=W/2,nk/2,L/2; g=hl*.34; s=hl*.20
    pts=[(-hl,-hw),(-hl,hw),(-hl+g,hw),(-hl+g+s,hn),(hl-g-s,hn),(hl-g,hw),(hl,hw),
         (hl,-hw),(hl-g,-hw),(hl-g-s,-hn),(-hl+g+s,-hn),(-hl+g,-hw)]
    ax.add_patch(Polygon([(cx+a,cy+b) for a,b in pts],closed=True,fc=col,ec="none",zorder=3))
    if defects:
        rng=np.random.default_rng(7)
        for _ in range(defects):
            ax.add_patch(Circle((cx+rng.uniform(-hl*.42,hl*.42),cy+rng.uniform(-hn*.5,hn*.5)),
                                .30*sc,fc="white",ec="none",zorder=4))
    for s_ in (-1,1):
        ax.add_patch(FancyArrowPatch((cx+s_*(hl+3.4),cy),(cx+s_*(hl+.8),cy),arrowstyle="-|>",
                     mutation_scale=13,lw=1.6,color=CORAL,zorder=4))
def nozzle(cx,cy,sc=1.0):
    ax.add_patch(Polygon([(cx-2.1*sc,cy+4.8*sc),(cx+2.1*sc,cy+4.8*sc),(cx+.75*sc,cy+1.1*sc),
                          (cx-.75*sc,cy+1.1*sc)],closed=True,fc=INK,zorder=4))
    ax.add_patch(Rectangle((cx-.34*sc,cy+.1*sc),.68*sc,1.05*sc,fc=INK,zorder=4))
    for i,w in enumerate([9.4*sc,8.6*sc,7.8*sc]):
        ax.add_patch(FancyBboxPatch((cx-w/2,cy-1.6-i*1.35),w,1.05,boxstyle="round,pad=.06",
                                    fc=BLUE if i==0 else "#8fa3b3",ec="none",zorder=3))

# ---------- Dataset A ----------
panel(2,37,34,31,BLUE,"Dataset A  ·  PETG")
nozzle(13.2,56.5); dogbone(13.2,47.5,sc=.86)
for i,lab in enumerate(["nozzle temp.","layer height","infill density","+ 9 more"]):
    ax.add_patch(FancyBboxPatch((21.8,57.4-i*2.6),13.0,2.0,boxstyle="round,pad=.12",fc="white",ec=BLUE,lw=.9,zorder=3))
    ax.text(22.5,58.4-i*2.6,lab,fontsize=8.4,va="center",color=INK,zorder=4)
lines(19,43.6,"process parameters\n327 tests\n109 conditions $\\times$ 3 replicates",size=9.9)

# ---------- Dataset B ----------
panel(2,2,34,31,BLUE,"Dataset B  ·  PLA")
nozzle(13.2,21.5); dogbone(13.2,12.8,sc=.86,defects=18)
ax.add_patch(FancyBboxPatch((21.4,18.0),14.0,6.4,boxstyle="round,pad=.12",fc="white",ec=BLUE,lw=.9,zorder=3))
ax.text(28.4,21.2,"defect count\nand mechanism",fontsize=8.4,ha="center",va="center",color=INK,zorder=4)
lines(19,9.0,"embedded internal defects\n93 specimens, 13 conditions\n(11 $\\times$ 7, 1 $\\times$ 6, 1 $\\times$ 10 replicates)",size=9.9)

# ---------- replicates ----------
panel(41,19,23,28,TEAL,"Replicates")
x0,y0,wq,hq=44.0,28.0,17.0,11.5
ax.add_patch(Rectangle((x0,y0),wq,hq,fc="white",ec=TEAL,lw=1.0,zorder=2))
e=np.linspace(0,1,180); base=e**.82*np.exp(-1.1*e**2.3); base/=base.max()
for k,(off,sh) in enumerate([(1.0,1.0),(.87,.94),(1.10,1.06),(.79,.90)]):
    sg=off*np.interp(e,np.clip(e*sh,0,1),base)
    ax.plot(x0+1.5+e*(wq-3.0), y0+1.5+sg*(hq-4.0), lw=1.5, color=TEAL if k==0 else "#8fcac2",
            alpha=1 if k==0 else .85, zorder=3)
ax.text(x0+wq/2,y0-.9,"strain",ha="center",va="top",fontsize=8.4,color=INK,zorder=3)
ax.text(x0-.8,y0+hq/2,"stress",ha="right",va="center",fontsize=8.4,rotation=90,color=INK,zorder=3)
lines(52.5,24.6,"one condition,\nseveral specimens",size=9.6)

# ---------- ceiling ----------
panel(69,38,30,30,AMBER,"Noise ceiling")
for i,(hh,cc) in enumerate([(8.5,"#e8b877"),(6.0,"#f0d0a6"),(10.5,"#dda44f")]):
    ax.add_patch(Rectangle((74.5+i*4.0,46.0),3.0,hh,fc=cc,ec="none",zorder=2))
ax.hlines(57.4,73.5,87.0,color=INK,lw=2.4,zorder=4)
ax.text(88.5,57.4,"ceiling",fontsize=9.2,va="center",color=INK,zorder=4)
lines(84,43.4,"within-condition variance\nRMSE floor, cluster bootstrap",size=9.6)

# ---------- CV ----------
panel(69,2,30,32,CORAL,"Fold assignment")
def grid(x0,y0,diag,col):
    for j in range(5):
        pick=list(range(5)) if diag else list(np.random.default_rng(3+j).integers(0,5,5))
        for i in range(5):
            on=(i==j) if diag else (pick[i]==j)
            ax.add_patch(Rectangle((x0+i*2.05,y0-j*1.85),1.8,1.45,
                         fc=col if on else "#f0d8d5",ec="none",zorder=3))
grid(72.5,23.5,True,BLUE); ax.text(77.0,26.0,"condition-wise",fontsize=9.5,ha="center",color=INK,zorder=4)
grid(85.5,23.5,False,CORAL); ax.text(90.0,26.0,"random",fontsize=9.5,ha="center",color=INK,zorder=4)
lines(84,13.2,"replicates kept together\nversus split across folds\n(nested, 10 repeats $\\times$ 5 folds)",size=9.6)

# ---------- outcome ----------
panel(104,10,28,45,PURPLE,"Attainable vs achieved")
ax.add_patch(Rectangle((110,22),4.4,13,fc=BLUE,ec="none",zorder=3))
ax.add_patch(Rectangle((110,35),4.4,9.5,fc="#cdd6e0",ec="none",zorder=3))
ax.add_patch(Rectangle((119,22),4.4,22.5,fc=CORAL,ec="none",zorder=3))
ax.hlines(44.5,108.5,125,color=INK,lw=2.4,zorder=4)
ax.text(116.7,45.4,"ceiling",fontsize=8.8,ha="center",va="bottom",color=INK,zorder=4)
ax.text(112.2,21.2,"condition\nwise",fontsize=8.8,ha="center",va="top",color=INK,zorder=4)
ax.text(121.2,21.2,"random",fontsize=8.8,ha="center",va="top",color=INK,zorder=4)
lines(118,17.2,"",size=8.8)
ax.text(118,16.2,"inflation from\nfold assignment",fontsize=9.6,ha="center",va="top",color=INK,zorder=4)

arrow(36.5,50,41,38); arrow(36.5,18,41,28)
arrow(64.5,40,69,50); arrow(64.5,26,69,20)
arrow(99.5,50,104,42); arrow(99.5,18,104,26)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","figures","fig1_workflow.pdf"),bbox_inches="tight")
print("[ok] fig1_workflow.pdf")
