#!/usr/bin/env python3
"""R1 metnindeki yan sayilar (ana analiz disi): tavanin populasyona bagimliligi, FL'nin diger tanimlayicilarla
iliskisi, PLA kesinti-duzeyi ortalamalari ve eslesmis mekanizma farklari. Cikti: results_R1/side_numbers.json"""
import os, json, numpy as np, pandas as pd
import statsmodels.formula.api as smf
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT=os.path.join(ROOT,"results")
out={}
d=pd.read_csv(os.path.join(os.path.dirname(ROOT),"data","pla_defect_dataset.csv"))
d["cond"]=np.where(d.group=="pristine","pristine",d.group+"_"+d.specimen.astype(str))
for lab,s in [("modelling_set",d[d.group!="weight_reduced"]),("with_weight_reduced",d)]:
    s=s.dropna(subset=["UTS"]); w=s.groupby("cond").UTS.var(ddof=1).dropna().mean(); tot=s.UTS.var(ddof=1)
    out[f"pla_UTS_{lab}"]=dict(n=len(s),conditions=int(s.cond.nunique()),ceiling=1-w/tot,rmse_floor=float(np.sqrt(w)),
                               min=float(s.UTS.min()),max=float(s.UTS.max()))
f=d[d.group.isin(["delay_end","delay_next"])]
for t in ["UTS","strain_UTS","E","toughness"]:
    xm=f.groupby("x_delay")[t].mean(); cm=f.groupby(["group","x_delay"])[t].mean().unstack(0)
    out[f"pla_{t}_interval_level_means"]=dict(means={str(k):v for k,v in xm.items()},range=float(xm.max()-xm.min()))
    out[f"pla_{t}_end_minus_next_by_x"]={str(k):float(v) for k,v in (cm.delay_end-cm.delay_next).items()}
p=pd.read_csv(os.path.join(os.path.dirname(ROOT),"data","petg_process_parameter_dataset.csv"))
c=p.drop_duplicates("Exp"); m=smf.ols("FL ~ C(OR)+C(SP)+C(IP)+NT+LH+LW+WL+SL+ID+VW+VI+VS",data=c).fit()
g=p.groupby("Exp").agg(UTS=("UTS","mean"),FL=("FL","first"))
out["petg_FL"]=dict(r2_FL_from_other_descriptors=m.rsquared,corr_FL_condition_mean_UTS=float(g.corr().iloc[0,1]),
                    significant_terms={k:float(v) for k,v in m.params[m.pvalues<0.01].items()})
json.dump(out,open(os.path.join(OUT,"side_numbers.json"),"w"),indent=2)
print(json.dumps(out,indent=1))
