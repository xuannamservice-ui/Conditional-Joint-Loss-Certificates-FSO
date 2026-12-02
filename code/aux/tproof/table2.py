import json, sys
d=json.load(open(sys.argv[1])); R={}
for o in d['results']:
    t=o['tight']; b=o['best']; nR2=(1-t['normE_2'])/t['sigmin_FX_lb']
    R.setdefault(o['cfg'],[]).append(dict(k=o['kap'],r=b['r'],E=b['normE_inf'],ratio=b['ratio'],enc=t['K_dev'],q=t['min_abs_qhat_lb'],
      J=t['sigma_kap_Jstar_lb'],F=(1-b['normE_2'])/nR2 if b['normE_2']<1 else float('nan'),C=t['sigmin_C_minus_n0_lb'],eta=o.get('eta_margin'),it=o['newton_iters']))
print('ngrid',d.get('ngrid'),'md5',d['data_md5'])
for c,L in R.items():
    mn=lambda k: min(x[k] for x in L); mx=lambda k: max(x[k] for x in L)
    print(f"{c} & {L[0]['k']} & {len(L)} & $[{mn('r'):.0e},{mx('r'):.0e}]$ & {mx('E'):.2f} & {mx('enc'):.0e} & {mn('q'):.1e} & {mn('C'):.1e} & {mn('J'):.1e}--{mx('J'):.1e} & {mn('F'):.1e} & " + (f"{mn('eta'):.0e}--{mx('eta'):.0e}" if L[0]['eta'] is not None else '-') + r" \\")
