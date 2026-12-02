import json, numpy as np, math
d=np.load('e2_12_%s.npz'); meta=json.load(open('e2_12_%s.json'))
o=np.argsort(d['snr_dB']); x=d['snr_dB'][o]
for key in ('T8R11|Q rep','T8R11|(-1,+1)'):
    cdf=d[key+'|cdf'][:,o]; cnt=d[key+'|cnt'][:,o]; lev=d[key+'|lev'][:,o]
    R=cdf.shape[0]
    runs=meta['runs'][key]
    print(key, 'ancestors last level per run', [r['ancestors'][-1] if r['ancestors'] else None for r in runs])
    print('   logP_end', ['%.1e'%math.exp(r['logP_end']) for r in runs])
    def slope(y, i1):
        i0=np.searchsorted(x,x[i1]-5-1e-9); return -np.polyfit(x[i0:i1+1]/10,np.log10(y[...,i0:i1+1]).T,1)[0]
    res=(cnt>=200).all(0)&(cdf>0).all(0)
    for sdb in (60,65,70,75,80,82,84,85,86,87):
        i1=int(np.argmin(np.abs(x-sdb)))
        if not res[max(0,np.searchsorted(x,x[i1]-5)):i1+1].all(): print('  ',sdb,'unresolved'); continue
        m=cdf.mean(0)
        sm=slope(m,i1)
        jk=np.array([slope(np.delete(cdf,j,0).mean(0),i1) for j in range(R)]); sej=math.sqrt((R-1)/R*((jk-jk.mean())**2).sum())
        pr=slope(cdf,i1)
        print('   %.2f dB P=%.2e  mean-curve slope %.3f +- %.3f (jackknife)   per-rep mean %.3f +- %.3f  reps %s'%(x[i1],m[i1],sm,sej,pr.mean(),pr.std(ddof=1)/math.sqrt(R),np.round(pr,2)))
