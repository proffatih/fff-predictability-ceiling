#!/usr/bin/env python3
"""Fig.2 is akisi — siluet ikonlu. Tum sekiller matplotlib path/patch (AI-gorsel YOK)."""
import numpy as np
import matplotlib; matplotlib.use("PDF"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle, Rectangle
plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"ps.fonttype":42})
INK="#33414d"; ACC="#2f6f9f"; LIGHT="#dbe7f3"; WARM="#f2e0d2"; GREEN="#e2eed8"; PURP="#e9e2f2"

fig,ax=plt.subplots(figsize=(12.4,4.6)); ax.axis("off")
ax.set_xlim(0,124); ax.set_ylim(0,46)

def panel(x,y,w,h,fc):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.7",fc=fc,ec="0.45",lw=.9,zorder=1))
def cap(x,y,txt,size=8.2):
    ax.text(x,y,txt,ha="center",va="top",fontsize=size,linespacing=1.4,color=INK,zorder=4)
def arrow(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=12,lw=1.1,color="0.4",zorder=3))

# ---- 1) numune + kusur siluet ----
panel(2,6,26,34,LIGHT)
def dogbone(cx,cy,L=17.5,W=7.2,neck=3.4):
    hw,hn=W/2,neck/2; hl=L/2; g=hl*0.34; s=hl*0.20
    pts=[(-hl,-hw),(-hl,hw),(-hl+g,hw),(-hl+g+s,hn),(hl-g-s,hn),(hl-g,hw),(hl,hw),
         (hl,-hw),(hl-g,-hw),(hl-g-s,-hn),(-hl+g+s,-hn),(-hl+g,-hw)]
    ax.add_patch(Polygon([(cx+a,cy+b) for a,b in pts],closed=True,fc=INK,ec="none",zorder=2))
    rng=np.random.default_rng(7)
    for _ in range(16):   # gomulu ic kusurlar
        ax.add_patch(Circle((cx+rng.uniform(-hl*0.45,hl*0.45),cy+rng.uniform(-hn*0.55,hn*0.55)),
                            0.26,fc="white",ec="none",zorder=3))
    ax.add_patch(FancyArrowPatch((cx-hl-3.2,cy),(cx-hl-0.6,cy),arrowstyle="-|>",mutation_scale=10,lw=1.2,color=ACC,zorder=3))
    ax.add_patch(FancyArrowPatch((cx+hl+3.2,cy),(cx+hl+0.6,cy),arrowstyle="-|>",mutation_scale=10,lw=1.2,color=ACC,zorder=3))
# ekstruzyon nozulu + katmanlar
def nozzle(cx,cy):
    ax.add_patch(Polygon([(cx-2.0,cy+5.0),(cx+2.0,cy+5.0),(cx+0.75,cy+1.1),(cx-0.75,cy+1.1)],closed=True,fc=INK,zorder=3))
    ax.add_patch(Rectangle((cx-0.34,cy+0.15),0.68,1.0,fc=INK,zorder=3))
    for i,w in enumerate([9.2,8.4,7.6]):
        ax.add_patch(FancyBboxPatch((cx-w/2,cy-1.5-i*1.25),w,1.0,boxstyle="round,pad=0.06",
                                    fc="#7d8b96" if i else ACC,ec="none",zorder=2))
nozzle(15,31); dogbone(15,19.5)
cap(15,12.4,"Open dataset\n109 specimens, ASTM D638\n3\u201310 replicates per condition")

# ---- 2) egriler ----
panel(31,6,24,34,LIGHT)
x0,y0,wq,hq=34.0,22.0,18.0,15.0                    # egri kutusu (ana eksen koordinati)
ax.add_patch(Rectangle((x0,y0),wq,hq,fc="white",ec="0.45",lw=.8,zorder=2))
e=np.linspace(0,1,160)
base=e**0.82*np.exp(-1.1*e**2.3); base=base/base.max()
for k,(off,sh) in enumerate([(1.0,1.00),(0.88,0.94),(1.09,1.06),(0.80,0.90)]):
    sg=off*(np.interp(e,np.clip(e*sh,0,1),base))
    ax.plot(x0+1.6+e*(wq-3.2), y0+1.8+sg*(hq-4.6), lw=1.1,
            color=ACC if k==0 else "#9fb8cc", alpha=1 if k==0 else .8, zorder=3)
ax.text(x0+wq/2,y0-0.4,"strain",ha="center",va="top",fontsize=6.6,color=INK,zorder=3)
ax.text(x0-0.6,y0+hq/2,"stress",ha="right",va="center",fontsize=6.6,color=INK,rotation=90,zorder=3)
cap(43,12.4,"Curve-derived responses\nUTS, strain at UTS,\nmodulus, toughness")

# ---- 3) tavan ----
panel(58,25,29,15,GREEN)
for i,(hh,cc) in enumerate([(6.0,"#9dbf85"),(4.2,"#b9d1a6"),(7.2,"#8fb377")]):
    ax.add_patch(Rectangle((62+i*3.1,28),2.1,hh,fc=cc,ec="none",zorder=2))
ax.hlines(35.4,61.4,71.6,color=INK,lw=1.6,zorder=3)
ax.text(78,32.5,"Noise ceiling\nbootstrap over\nreplicates",ha="center",va="center",fontsize=8.2,color=INK,linespacing=1.4)

# ---- 4) capraz dogrulama ----
panel(58,6,29,15,WARM)
for i in range(5):
    for j in range(5):
        ax.add_patch(Rectangle((61.6+j*1.7,17.2-i*1.5),1.45,1.15,
                     fc=ACC if j==i else "#e6c9b1",ec="none",zorder=2))
ax.text(78,13.5,"Nested CV\nrandom vs\ncondition-wise folds",ha="center",va="center",fontsize=8.2,color=INK,linespacing=1.4)

# ---- 5) testler / SHAP ----
panel(90,6,15,34,WARM)
for i,ww in enumerate([9.0,6.6,3.0]):
    ax.add_patch(Rectangle((93,29-i*3.0),ww,1.9,fc=["#c8825f","#dba887","#ecccb6"][i],ec="none",zorder=2))
cap(97.5,19.0,"Paired tests\nfold-wise SHAP\nstability")

# ---- 6) sonuc ----
panel(108,6,14,34,PURP)
ax.add_patch(Rectangle((112,20),2.4,9,fc=ACC,ec="none",zorder=2))
ax.add_patch(Rectangle((112,29),2.4,4.5,fc="#c9d6e2",ec="none",zorder=2))
ax.add_patch(Rectangle((116,20),2.4,5,fc=ACC,ec="none",zorder=2))
ax.add_patch(Rectangle((116,25),2.4,8.5,fc="#c9d6e2",ec="none",zorder=2))
ax.hlines(33.5,111.4,119,color=INK,lw=1.6,zorder=3)
cap(115,18.0,"Attainable vs\nachieved $R^2$")

for a in [(28,23,31,23),(55,26,58,31),(55,20,58,14),(87,32,90,26),(87,13,90,20),(105,23,108,23)]:
    arrow(*a)
fig.savefig("fig2_workflow.pdf",bbox_inches="tight")
print("[ok] fig2_workflow.pdf")
