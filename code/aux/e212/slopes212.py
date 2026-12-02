import json, numpy as np, math
out={}
for law in ('gg','wo'):
    s=json.load(open('e2_12_%s_summary.json'%law))
    for key in ('T8R11|Q rep','T8R11|(-1,+1)'):
        v=s['keys'][key]; x=np.array(v['snr_dB']); P=np.array(v['P_mean']); se=np.array(v['P_se']); res=np.array(v['resolved'])
        ok=res&(P>0)
        x,P,se=x[ok],P[ok],se[ok]
        rows=[]
        for pt in [10**(-e) for e in np.arange(3,14.01,0.5)]:
            c=np.where(P>=pt)[0]
            if not c.size: continue
            i1=c[-1]; i0=np.searchsorted(x,x[i1]-5-1e-9)
            if i1-i0<2: continue
            sl=-np.polyfit(x[i0:i1+1]/10,np.log10(P[i0:i1+1]),1)[0]
            rows.append((pt,x[i1],P[i1],sl))
        out[(law,key)]=(x,P,se)
        print(law,key,' '.join('%.0e:%.2f@%.1fdB'%(a,d,b) for a,b,c_,d in rows))
# ratio of Q rep to pair at equal SNR, both laws
for law in ('gg','wo'):
    xq,Pq,_=out[(law,'T8R11|Q rep')]; xp,Pp,_=out[(law,'T8R11|(-1,+1)')]
    common=np.intersect1d(xq,xp)
    for g in common[::20]:
        print(law,'%.1f dB  Q %.3e pair %.3e  Q/pair %.3e  Q*g^2 %.3e pair*g^2 %.3e'%(g,Pq[xq==g][0],Pp[xp==g][0],Pq[xq==g][0]/Pp[xp==g][0],Pq[xq==g][0]*10**(g/5),Pp[xp==g][0]*10**(g/5)))
