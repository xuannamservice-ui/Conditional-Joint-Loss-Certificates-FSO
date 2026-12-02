# Mechanism check for E2-12 T8R11: at screens close to rank deficiency, how often does the near-null vector silence
# all four modes (+-1,+-2) under MMSE (interference-limited condition of Theorem S2(ii)), compared with the pair (+-1)?
import sys, json, time, numpy as np
sys.path.insert(0, "<local> Paper/Semantic_Aware_Generative_Error_Concealment_for_Resilient_Real_Time_3D_Gaussian_Splatting_Streaming_over_Turbulent_FSO_Backhaul-2/sim")
import oamfso as of, run_modeset as rm
TX8 = list(rm.TX8); RX = list(range(-6, 7))
ch = of.OAMChannel(modes=TX8, rx_modes=RX)
tx, rx = rm.CFG["T8R11"]; rows = [RX.index(m) for m in rx]; cols = [TX8.index(m) for m in tx]
GTH = of.gamma_th_from_ber()
S_Q = [TX8.index(m) for m in (-2, -1, 1, 2)]; S_P = [TX8.index(m) for m in (-1, 1)]
eta_wo = np.array(json.load(open("wo_law.json"))["eta"]) if len(sys.argv) > 2 else None
n_tot, B = int(sys.argv[1]), 4000
rng = np.random.default_rng(2024)
keep_s, keep_q = [], []
t0 = time.time()
for a in range(0, n_tot, B):
    Z = rng.standard_normal((B, ch.j_list.size))
    C = ch.power_coupling(ch.coeffs(Z, 2.5))[:, rows, :][:, :, cols]
    U, S, Vt = np.linalg.svd(C)
    keep_s.append(S[:, -1]); keep_q.append(Vt[:, -1, :])
s = np.concatenate(keep_s); q = np.concatenate(keep_q)
print("draws", s.size, "time %.0fs" % (time.time() - t0), flush=True)
order = np.argsort(s)
def p_cond(qsel, beta, eta, S, ny=4000, seed=1):
    r = np.random.default_rng(seed)
    Y = r.gamma(beta, 1.0 / beta, size=(ny, 8))
    out = []
    for qq in qsel:
        lam = (qq[None, :] / (eta[None, :] * Y)) ** 2
        tot = lam.sum(1)
        ok = np.all(lam[:, S] * (1 + GTH) > tot[:, None], axis=1)
        out.append(ok.mean())
    return np.array(out)
res = {}
for name, beta, eta in (("GG", 23.57727712828341, np.ones(8)),
                        ("WO", 560.6471584341758, np.array([0.849647765807557, 0.8797723975692069, 0.9056435160468244,
                         0.9266240068919492, 0.9265892586230194, 0.905591020140437, 0.8797109753202441, 0.8495821670856686]))):
    for frac in (1e-2, 1e-3):
        sel = order[:max(20, int(frac * s.size))]
        pq = p_cond(q[sel], beta, eta, S_Q); pp = p_cond(q[sel], beta, eta, S_P)
        res[f"{name}_{frac:g}"] = dict(n=int(sel.size), smax=float(s[sel].max()), PQ=float(pq.mean()), Ppair=float(pp.mean()),
                                       ratio=float(pq.mean() / pp.mean()) if pp.mean() > 0 else None,
                                       frac_Q_pos=float((pq > 0).mean()), frac_pair_pos=float((pp > 0).mean()))
        print(name, frac, res[f"{name}_{frac:g}"], flush=True)
# balance statistics of the null vectors (Y = 1): share of |q|^2 on S_Q and minimum entry ratio
sel = order[:max(20, int(1e-3 * s.size))]
qq = q[sel] ** 2
print("lowest 0.1%%: median share of |q|^2 on (+-1,+-2) %.3f; on (+-1) %.3f; fraction with all four q_m^2 > |q|^2/(1+gth) %.4f; pair %.4f" % (
    np.median(qq[:, S_Q].sum(1)), np.median(qq[:, S_P].sum(1)), np.mean(np.all(qq[:, S_Q] * (1 + GTH) > 1, 1)),
    np.mean(np.all(qq[:, S_P] * (1 + GTH) > 1, 1))))
json.dump(res, open("nullbal_T8R11.json", "w"), indent=1)
