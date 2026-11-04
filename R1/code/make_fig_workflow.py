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

fig,ax=plt.subplots(figsize=(13.4,6.4)); ax.axis("off")
ax.set_xlim(0,134); ax.set_ylim(0,64)

def panel(x,y,w,h,col,title):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.8",fc=tint(col,.13),ec=col,lw=1.3,zorder=1))
    ax.add_patch(FancyBboxPatch((x,y+h-4.6),w,4.6,boxstyle="round,pad=0.8",fc=col,ec=col,lw=1.3,zorder=2))
    ax.text(x+w/2,y+h-2.3,title,ha="center",va="center",fontsize=10.5,fontweight="bold",color="white",zorder=4)
def lines(x,y,txt,size=9.4,color=INK,ha="center"):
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
panel(2,34,34,28,BLUE,"Dataset A  ·  PETG")
nozzle(15.0,52.5); dogbone(15.0,43.5,sc=.86)
for i,lab in enumerate(["nozzle temp.","layer height","infill density","+ 9 more"]):
    ax.add_patch(FancyBboxPatch((23.5,52.4-i*2.9),11.0,2.0,boxstyle="round,pad=.12",fc="white",ec=BLUE,lw=.9,zorder=3))
    ax.text(24.2,53.4-i*2.9,lab,fontsize=7.6,va="center",color=INK,zorder=4)
lines(19,40.8,"process parameters\n327 tests\n109 conditions $\\times$ 3 replicates",size=9.0)

# ---------- Dataset B ----------
panel(2,2,34,28,BLUE,"Dataset B  ·  PLA")
nozzle(15.0,20.5); dogbone(15.0,11.5,sc=.86,defects=18)
ax.add_patch(FancyBboxPatch((23.5,17.0),11.0,5.4,boxstyle="round,pad=.12",fc="white",ec=BLUE,lw=.9,zorder=3))
ax.text(29.0,19.7,"defect count\nand mechanism",fontsize=7.6,ha="center",va="center",color=INK,zorder=4)
lines(19,8.8,"embedded internal defects\n93 specimens, 13 conditions\n(11 $\\times$ 7, 1 $\\times$ 6, 1 $\\times$ 10 replicates)",size=9.0)

# ---------- replicates ----------
panel(41,20,23,24,TEAL,"Replicates")
x0,y0,wq,hq=44.0,25.5,17.0,11.5
ax.add_patch(Rectangle((x0,y0),wq,hq,fc="white",ec=TEAL,lw=1.0,zorder=2))
e=np.linspace(0,1,180); base=e**.82*np.exp(-1.1*e**2.3); base/=base.max()
for k,(off,sh) in enumerate([(1.0,1.0),(.87,.94),(1.10,1.06),(.79,.90)]):
    sg=off*np.interp(e,np.clip(e*sh,0,1),base)
    ax.plot(x0+1.5+e*(wq-3.0), y0+1.5+sg*(hq-4.0), lw=1.5, color=TEAL if k==0 else "#8fcac2",
            alpha=1 if k==0 else .85, zorder=3)
ax.text(x0+wq/2,y0-.6,"strain",ha="center",va="top",fontsize=7.6,color=INK,zorder=3)
ax.text(x0-.8,y0+hq/2,"stress",ha="right",va="center",fontsize=7.6,rotation=90,color=INK,zorder=3)
lines(52.5,24.0,"one condition,\nseveral specimens",size=8.8)

# ---------- ceiling ----------
panel(69,36,30,26,AMBER,"Noise ceiling")
for i,(hh,cc) in enumerate([(8.5,"#e8b877"),(6.0,"#f0d0a6"),(10.5,"#dda44f")]):
    ax.add_patch(Rectangle((74.5+i*4.0,40.5),3.0,hh,fc=cc,ec="none",zorder=2))
ax.hlines(51.6,73.5,87.0,color=INK,lw=2.4,zorder=4)
ax.text(88.5,51.6,"ceiling",fontsize=8.4,va="center",color=INK,zorder=4)
lines(84,39.0,"within-condition variance\nRMSE floor, cluster bootstrap",size=8.8)

# ---------- CV ----------
panel(69,2,30,30,CORAL,"Fold assignment")
def grid(x0,y0,diag,col):
    for j in range(5):
        pick=list(range(5)) if diag else list(np.random.default_rng(3+j).integers(0,5,5))
        for i in range(5):
            on=(i==j) if diag else (pick[i]==j)
            ax.add_patch(Rectangle((x0+i*2.05,y0-j*1.85),1.8,1.45,
                         fc=col if on else "#f0d8d5",ec="none",zorder=3))
grid(72.5,22.5,True,BLUE); ax.text(77.0,25.0,"condition-wise",fontsize=8.6,ha="center",color=INK,zorder=4)
grid(85.5,22.5,False,CORAL); ax.text(90.0,25.0,"random",fontsize=8.6,ha="center",color=INK,zorder=4)
lines(84,12.2,"replicates kept together\nversus split across folds\n(nested, 10 repeats $\\times$ 5 folds)",size=8.8)

# ---------- outcome ----------
panel(104,10,28,40,PURPLE,"Attainable vs achieved")
ax.add_patch(Rectangle((110,20),4.4,13,fc=BLUE,ec="none",zorder=3))
ax.add_patch(Rectangle((110,33),4.4,8.5,fc="#cdd6e0",ec="none",zorder=3))
ax.add_patch(Rectangle((119,20),4.4,21.5,fc=CORAL,ec="none",zorder=3))
ax.hlines(41.5,108.5,125,color=INK,lw=2.4,zorder=4)
ax.text(116.7,42.6,"ceiling",fontsize=8.0,ha="center",va="bottom",color=INK,zorder=4)
ax.text(112.2,19.4,"condition\nwise",fontsize=8.0,ha="center",va="top",color=INK,zorder=4)
ax.text(121.2,19.4,"random",fontsize=8.0,ha="center",va="top",color=INK,zorder=4)
lines(118,17.2,"",size=8)
ax.text(118,14.6,"inflation from\nfold assignment",fontsize=8.8,ha="center",va="top",color=INK,zorder=4)

arrow(36.5,48,41,36); arrow(36.5,16,41,28)
arrow(64.5,36,69,45); arrow(64.5,28,69,20)
arrow(99.5,45,104,36); arrow(99.5,18,104,28)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","figures","fig1_workflow.pdf"),bbox_inches="tight")
print("[ok] fig1_workflow.pdf")
