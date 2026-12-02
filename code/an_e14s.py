import json, numpy as np, math, sys
R=sys.argv[1]
out={}
for tc in ("10","2.5"):
    d=np.load(f"{R}/e1_delay_strat_tc{tc}.npz"); meta=json.load(open(f"{R}/e1_delay_strat_tc{tc}.json"))
    keys=sorted({"|".join(k.split("|")[:5]) for k in d.files if "|chain|" in k})
    for k in keys:
        cfg,st,tau,se,meth=k.split("|")
        for e in ("0.01","0.001"):
            n=d[k+"|chain|n"+e]; L=d[k+"|chain|loss"+e]; B=d[k+"|chain|sumB"+e]
            N=n.sum(); tot=meta["totals"][k]["slots"]
            row={"cert_frac":N/tot,"losses":int(L.sum()),"realized":(L.sum()/N if N else None),"meanB":(B.sum()/N if N else None)}
            if N>0:
                D=L-B; sd=D.std(ddof=1)
                row["z"]=float(D.mean()/(sd/math.sqrt(D.size))) if sd>0 else None
                row["pass"]= (row["z"] is None) or row["z"]<=1.645
            out[f"{tc}|{k}|{e}"]=row
json.dump(out,open(f"{R}/analysis_e14_strat.json","w"),indent=1,default=float)
for k,v in out.items():
    tc,cfg,st,tau,se,meth,e=k.split("|")
    if se!="0.01": continue
    if v["cert_frac"]==0: print(k,"certified 0"); continue
    print("%-45s cert %.4f loss %d real %.2e meanB %.2e z %s %s"%(k,v["cert_frac"],v["losses"],v["realized"],v["meanB"],("%.2f"%v["z"]) if v.get("z") is not None else "-", "pass" if v.get("pass") else "FAIL"))
