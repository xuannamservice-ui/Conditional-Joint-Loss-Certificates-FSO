"""E3-3: e2_alloc.py with the lag tau as an option (--tau; tables are read at that lag, rho^tau) and the NACK fallback
inside the allocator (--nack_study: policies ours and ours_nack only, V = 10, Pbar = 0.75). The receiver knows G_s and
reports at the end of slot s the loss of every candidate; ours_nack uses the fallback, as a rejected slot, when the
candidate it selects for slot t lost in a slot t - tau + 1, ..., t - 1 (void for tau = 1). Groups recorded for both
policies: 'nackable' = certified slots whose selected candidate lost in (t - tau, t); 'post' = certified slots whose
selected candidate lost in [t - 2 tau + 1, t - tau] and not in (t - tau, t) (the slots right after a fallback period).
Everything else is e2_alloc.py unchanged.

E2-6 (fix spec D4, D7): reliability-guaranteed allocation on Model-B traces with the PAC conditional certificate of
spec D3 (pac.certificate). Successor of e1_alloc.py.

Trace (as e1_alloc): Model B; the Zernike vector z and the copulas of X and Y_n follow stationary AR(1) chains started
from their stationary laws. The scintillation law and the column scaling of the coupling come from gpu_channel.Field
(environment variable LAW: unset = Gamma-Gamma, LAW=<wo json> = wave-optics law). The decisions of slot t use the
observations of slot t - TAU (TAU = 1): C_hat = C (1 + sigma_e E), sigma_e = SE, and the measured powers I_n = X Y_n of
ALL 8 carriers (pilots on every carrier, spec D1).

Certificate of candidate u (pac.certificate; nested node sets with thresholds EPS, so the comparisons with every eps
are those of the finest node set): f = min_{n in R_u} delta_n^2(C_hat^{M_u}); (Ghat row, lower edge ell) = PAC lookup of
the bin of f; common thresholds sqrt(gamma_th / (snr_u c ell)) for n in R_u (ell = 0: certificate 1); scintillation
bounds at the table levels with the GIG posterior of all 8 carriers and the protected powers I_R; pac.combine.
Plug-in value (as e1_alloc): Theorem 1 at the delayed geometry with the marginal laws, no margin.
The SNR of every candidate, and of the true loss, is shifted by --snr_off dB (stressed regime: -5 dB).

Policies. Each keeps its own power queue Q <- [Q + P(u) - Pbar]^+ (P(u) = power level) with its own Pbar; the decision
is the first candidate in the order of Q P(u) - V R(u) (ties by index) among the accepted ones, the fallback when none
is accepted (rejected slot):
  ours(eps, V, Pbar)                 V in VS, Pbar in PBARS; accepted: certificate <= eps
  ours_mis(eps, V, Pbar)             only with --pac_claims: the same allocator deployed with the certificates of a
                                     mis-specified table (another coherence time); monitor-detection run (spec D4)
  plugin(eps, 10, Pbar)              accepted: plug-in <= eps
  longterm(eps, 10, Pbar)            all accepted; Z <- [Z + loss - eps]^+, objective + Z p_hat(u), p_hat(u) = static
                                     loss frequency of u on the calibration trace
  conformal_pairs(eps, 10, Pbar)     accepted: plug-in <= lambda_pairs(eps), conformal risk control over all (slot,
                                     candidate) pairs of the calibration trace (definition of e1_alloc)
  conformal_selected(eps, 10, Pbar)  accepted: plug-in <= lambda_sel(eps, Pbar). The policy (own power queue) is
                                     replayed on the calibration trace for every lambda of the grid; lambda_sel is the
                                     largest lambda with (n Lhat + 1) / (n + 1) <= eps, n = number of accepted slots,
                                     Lhat = loss frequency of the SELECTED candidate on them.
Runtime monitor (Proposition 7, as e1_alloc): on the accepted slots M = mean_lambda prod (1 + lambda (1{loss} - B)),
B = claim of the policy (its certificate; the plug-in value capped at eps for plugin and conformal; eps for longterm);
alarm when M >= 1 / DELTA_MON.
--pac_claims (monitor detection, spec D4) gives two readings on the same trace: ours_mis decides and claims with the
other table (allocator deployed with it); and every ours policy (decisions of the correct table) runs a second monitor
whose claims are the --pac_claims certificates of the candidate it selected (fields mis_*).

mode calib: trace with seed + 1, NO certificates; plug-in values and losses of every candidate; p_hat, lambda_pairs,
            lambda_sel (with a replay check through the run-time rule). Writes <out>_calib.json (and, with
            --save_arrays, <out>_calib.npz with the plug-in values and losses).
mode run:   trace with seed; certificates, all policies, per-chain accumulators. Reads <calib>_calib.json
            (default <calib> = <out>); writes <out>_run.json and <out>_run.npz (per-chain sums).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")    # before CUDA initialisation

import argparse                                                                   # noqa: E402
import json                                                                       # noqa: E402
import math                                                                       # noqa: E402
import time                                                                       # noqa: E402

import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from scipy import special, stats

import gpu_channel as gc
import rtcert as rt
import alloc_common as ac
import pac
from e1_delay import MODESETS, ZMODEL, noisy, rho_of, rho_z, sub

EPS = (1e-2, 1e-3)
VS = (1.0, 10.0, 100.0)
PBARS = (0.75, 0.55)              # preregistered 0.75 and the binding 0.55 (spec D7, E2-6)
V_BASE = 10.0                     # V of the baselines (as e1_alloc)
TAU = 1                           # set from --tau in __main__
SE = 0.01
LAMS = (0.25, 0.5, 1.0, 2.0)      # runtime monitor: mixture of betting martingales (as e1_alloc)
DELTA_MON = 0.05
LAM_GRID = np.logspace(-8, 0, 161)    # conformal lambda grid (as e1_alloc)
DEV = gc.DEV
DT = torch.float64
FIELDS = ("slots", "rej", "cert_slots", "cert_loss", "claim_sum", "cert_sumB", "loss", "deliv", "power",
          "after_loss_slots", "after_loss_losses", "after_loss_cert_slots", "after_loss_cert_losses", "alarm",
          "alarm_slot", "Q_final", "mis_claim_sum", "mis_alarm", "mis_alarm_slot",
          "nackable_cert_slots", "nackable_cert_losses", "nackable_cert_claim",
          "post_cert_slots", "post_cert_losses", "post_cert_claim", "nack_fallbacks")


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


class DevicePac(pac.PacTable):
    """pac.PacTable with the bin edges and Ghat arrays kept on the device, so that a lookup makes no host copy (each
    host copy waits for a time slice of the shared GPU). The bin arithmetic is that of pac.PacTable.lookup; the
    constructor compares both lookups for every table used (f at every bin edge, at edge (1 +- 1e-12), at 0, below
    and above the range, and at random points) and falls back to pac.PacTable.lookup if any output differs."""

    def __init__(self, path):
        super().__init__(path)
        self.d = {k: self.d[k] for k in self.d.files}
        self.cache = {}
        self.fast = True
        self.fast = self._self_check()
        if not self.fast:
            print(f"warning: device lookup of {path} differs from pac.PacTable.lookup; using the latter", flush=True)

    def lookup(self, ms, modes, se, tau, f):
        if not self.fast:
            return super().lookup(ms, modes, se, tau, f)
        key = (ms, tuple(modes), se, tau, f.device)
        hit = self.cache.get(key)
        if hit is None:
            tag = f"{ms}|{','.join(map(str, modes))}|{se}"
            hit = (torch.tensor(self.d[tag + "|edges"], dtype=DT, device=f.device),
                   torch.tensor(self.d[f"{tag}|{tau}|G"], dtype=DT, device=f.device))
            self.cache[key] = hit
        e, G = hit
        bi = torch.clamp(torch.searchsorted(e, f, right=True) - 1, 0, G.shape[0] - 1)
        return G[bi], e[bi], bi

    def _self_check(self):
        rng = np.random.default_rng(0)
        for ms in ac.MS_ORDER:
            for modes, r in ac.SETS_BY_MS[ms]:
                e = self.d[f"{ms}|{','.join(map(str, modes))}|{SE}|edges"]
                fin = e[np.isfinite(e) & (e > 0)]
                f = np.concatenate((fin, fin * (1 + 1e-12), fin * (1 - 1e-12), [0.0, 1e-300, fin.min() * 0.5,
                                    fin.max() * 2.0, 1e300], rng.uniform(0, fin.max() * 1.2, 200)))
                f = torch.tensor(f, dtype=DT, device=DEV)
                a = self.lookup(ms, modes, SE, TAU, f)
                b = pac.PacTable.lookup(self, ms, modes, SE, TAU, f)
                if not all(torch.equal(x, y) for x, y in zip(a, b)):
                    return False
        return True


def load_pac(path):
    """DevicePac table and its calibration metadata (sibling .json of the .npz)."""
    t = DevicePac(path)
    meta = {"path": os.path.abspath(path), "device_lookup": t.fast}
    js = os.path.splitext(path)[0] + ".json"
    if os.path.exists(js):
        with open(js) as fh:
            m = json.load(fh)
        meta.update({k: m.get(k) for k in ("law", "tau_c", "chains", "seed", "zeta", "n_cells", "cp_level")})
    return t, meta


def law_id(s):
    return "gg" if s in (None, "", "gg") else os.path.realpath(os.path.expanduser(str(s)))


def itensor(x):
    return torch.tensor(list(x), dtype=torch.long, device=DEV)


def groups_of(cands):
    """Candidates sharing (mode set, protected set, r) differ only in the power level: one batched evaluation."""
    g = {}
    for ci, c in enumerate(cands):
        g.setdefault((c["ms"], tuple(c["modes"]), c["r"]), []).append(ci)
    out = []
    for (ms, modes, r), cis in g.items():
        c0 = cands[cis[0]]
        out.append({"ms": ms, "modes": modes, "k": c0["k"], "ridx": itensor(c0["ridx"]), "cis": itensor(cis),
                    "ng": len(cis), "icol": itensor(gc.TX8.index(m) for m in modes),
                    "snr": torch.tensor([cands[ci]["snr"] for ci in cis], dtype=DT, device=DEV)})
    return out


def plugin_values(groups, d2, tab, fine, n, n_cand, max_elems):
    """Theorem 1 at the delayed geometry, marginal laws, no margin (per-mode thresholds, as e1_alloc): (n, n_cand)."""
    out = torch.empty((n, n_cand), dtype=DT, device=DEV)
    K = fine[0].numel()
    for g in groups:
        ng, nr = g["ng"], len(g["modes"])
        d = d2[g["ms"]].index_select(1, g["ridx"])
        t = torch.sqrt(gc.GTH / (g["snr"][:, None, None] * d[None, :, :])).reshape(ng * n, nr)
        res = torch.empty(ng * n, dtype=DT, device=DEV)
        step = max(1, int(max_elems // (K * nr)))
        for s0 in range(0, ng * n, step):
            tt = t[s0:s0 + step]
            z1 = torch.zeros(tt.shape[0], dtype=DT, device=DEV)
            res[s0:s0 + step], _ = rt.cond_bound(tab, fine, tt, g["k"], z1, torch.zeros_like(tt), 0.0)
        out.index_copy_(1, g["cis"], res.reshape(ng, n).T)
    return out


def certificates(ptab, groups, d2, I8, prep, tab, otab, grids, rho_tau, n, n_cand, max_elems):
    """PAC certificates (spec D3) of all candidates: (n, n_cand)."""
    out = torch.empty((n, n_cand), dtype=DT, device=DEV)
    K = grids[-1][0].numel()
    for g in groups:
        ng, nr = g["ng"], len(g["modes"])
        f = d2[g["ms"]].index_select(1, g["ridx"]).min(1).values
        IR = I8.index_select(1, g["icol"])
        snr = g["snr"].repeat_interleave(n)                    # entry e = power level e // n, chain e % n
        chain = torch.arange(n, device=DEV).repeat(ng)
        res = torch.empty(ng * n, dtype=DT, device=DEV)
        step = max(1, int(max_elems // (prep["J"] * K * nr)))  # one level on the finest node set <= max_elems
        for s0 in range(0, ng * n, step):
            idx = chain[s0:s0 + step]
            res[s0:s0 + step] = pac.certificate(tab, otab, grids, ac.prep_sub(prep, idx), IR[idx], snr[s0:s0 + step],
                                                g["k"], f[idx], ptab, g["ms"], g["modes"], SE, TAU, rho_tau,
                                                thresholds=EPS)
        out.index_copy_(1, g["cis"], res.reshape(ng, n).T)
    return out


def loss_plan(cands):
    """Per mode set (a contiguous block of candidates): 0/1 masks over the failures of the power levels stacked as
    (n, n_pw M). Candidate u is lost when at least k_u of its protected modes fail at its power level."""
    plan = []
    for ms, tx in MODESETS.items():
        idx = [ci for ci, c in enumerate(cands) if c["ms"] == ms]
        if not idx:
            continue
        assert idx == list(range(idx[0], idx[-1] + 1))
        M, npw = len(tx), len(ac.POWER_LEVELS)
        R, O = np.zeros((npw * M, len(idx))), np.zeros((npw * M, len(idx)))
        snr = [None] * npw
        for j, ci in enumerate(idx):
            c = cands[ci]
            p = ac.POWER_LEVELS.index(c["pw"])
            snr[p] = c["snr"]
            for i in range(M):
                (R if i in c["ridx"] else O)[p * M + i, j] = 1.0
        plan.append({"cols": itensor(gc.TX8.index(m) for m in tx), "lo": idx[0], "hi": idx[-1] + 1,
                     "snr": snr, "R": torch.tensor(R, dtype=DT, device=DEV), "O": torch.tensor(O, dtype=DT, device=DEV),
                     "k": torch.tensor([float(cands[ci]["k"]) for ci in idx], dtype=DT, device=DEV),
                     "r": torch.tensor([float(cands[ci]["r"]) for ci in idx], dtype=DT, device=DEV)})
    return plan


def losses(C11, X, Y, plan, n_cand):
    """True loss of slot t of every candidate (MMSE at the candidate's SNR) and its delivered streams (r if not lost,
    plus the unprotected active modes that do not fail), as e1_alloc."""
    n = C11.shape[0]
    loss = torch.empty((n, n_cand), dtype=torch.bool, device=DEV)
    deliv = torch.empty((n, n_cand), dtype=DT, device=DEV)
    for p in plan:
        G = C11.index_select(2, p["cols"]) * (X[:, None] * Y.index_select(1, p["cols"]))[:, None, :]
        fl = torch.cat([(gc.sinr_mmse(G, s) < gc.GTH) for s in p["snr"]], 1).double()     # (n, n_pw M)
        lo = (fl @ p["R"]) >= p["k"]
        loss[:, p["lo"]:p["hi"]] = lo
        deliv[:, p["lo"]:p["hi"]] = p["r"] * (~lo).double() + (1.0 - fl) @ p["O"]
    return loss, deliv


def select(ok, Q, V, pw, rate, fb, Z=None, p_hat=None):
    """First accepted candidate in the order of Q P(u) - V R(u) [+ Z p_hat(u)] (ties by index); fallback when none.
    ok: (..., n_cand); Q, Z: (...). Returns (u, rejected)."""
    obj = Q[..., None] * pw - V * rate
    if Z is not None:
        obj = obj + Z[..., None] * p_hat
    obj = torch.where(ok, obj, torch.full_like(obj, float("inf")))
    u = torch.argmin(obj, -1)
    rej = ~ok.any(-1)
    return torch.where(rej, torch.full_like(u, fb), u), rej


def trace(a, seed, on_slot, ptabs=()):
    """Model-B trace of a.slots decision slots; on_slot(t, certs, plug, loss, deliv) with certs = one (n, n_cand)
    tensor per PAC table in ptabs. Returns per-slot timings."""
    F = gc.Field(a.s2)
    al, be = F.alpha, F.beta
    rho = rho_of(a.tau_c)
    sq = math.sqrt(1 - rho * rho)
    rz = rho_z(F, a.tau_c)
    sqz = torch.sqrt(1 - torch.as_tensor(rz, dtype=DT, device=DEV) ** 2)
    tab = rt.Tables(al, be, DEV)
    otab = rt.ObsTables(al, be, DEV)
    lev = rt.Levels(DEV)
    grids = [lev.grids[K] for K in lev.Ks]
    cands, fb = ac.candidates(a.snr_off)
    groups = groups_of(cands)
    plan = loss_plan(cands)
    mscols = {ms: itensor(gc.TX8.index(m) for m in tx) for ms, tx in MODESETS.items()}
    n, nc = a.chains, len(cands)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    z = torch.randn((n, F.J), generator=gen, dtype=DT, device=DEV)
    ux = torch.randn(n, generator=gen, dtype=DT, device=DEV)
    uy = torch.randn((n, 8), generator=gen, dtype=DT, device=DEV)
    import collections
    hist = collections.deque(maxlen=TAU)
    prev = None
    tim = {k: [] for k in ("slot", "channel", "plugin", "posterior", "cert", "cert_mis", "policies")}
    t_start = time.time()
    for t in range(a.slots + TAU):
        sync()
        c0 = time.time()
        if t:
            z = rz * z + sqz * torch.randn(z.shape, generator=gen, dtype=DT, device=DEV)
            ux = rho * ux + sq * torch.randn(ux.shape, generator=gen, dtype=DT, device=DEV)
            uy = rho * uy + sq * torch.randn(uy.shape, generator=gen, dtype=DT, device=DEV)
        C11 = sub(F.coupling(z), gc.TX8)
        X = torch.tensor(stats.gamma.ppf(special.ndtr(ux.cpu().numpy()), al, scale=1 / al), device=DEV)
        Y = torch.tensor(stats.gamma.ppf(special.ndtr(uy.cpu().numpy()), be, scale=1 / be), device=DEV)
        cur = {"Chat": noisy(C11, SE, gen), "I8": X[:, None] * Y}
        prev = hist[0] if len(hist) == TAU else None       # observations of slot t - TAU
        if prev is not None:
            loss, deliv = losses(C11, X, Y, plan, nc)
            d2 = {ms: gc.delta2(prev["Chat"].index_select(2, cols)) for ms, cols in mscols.items()}
            sync()
            c1 = time.time()
            plug = plugin_values(groups, d2, tab, grids[-1], n, nc, a.max_elems)
            sync()
            c2 = time.time()
            certs, tc, tp = [], [], 0.0
            if ptabs:
                prep = rt.obs_prepare(otab, prev["I8"], al, be, 16)       # GIG posterior of ALL 8 carriers
                sync()
                tp = time.time() - c2
                for pt in ptabs:
                    s0 = time.time()
                    certs.append(certificates(pt, groups, d2, prev["I8"], prep, tab, otab, grids, rho ** TAU, n, nc,
                                              a.max_elems))
                    sync()
                    tc.append(time.time() - s0)
            c3 = time.time()
            on_slot(t - TAU, certs, plug, loss, deliv)
            sync()
            c4 = time.time()
            tim["slot"].append(c4 - c0)
            tim["channel"].append(c1 - c0)
            tim["plugin"].append(c2 - c1)
            tim["posterior"].append(tp)
            tim["cert"].append(tc[0] if tc else 0.0)
            tim["cert_mis"].append(tc[1] if len(tc) > 1 else 0.0)
            tim["policies"].append(c4 - c3)
            if (t - TAU) % a.progress == 0 or t - TAU == a.slots - 1:
                print(f"tau_c={a.tau_c} slot {t - TAU + 1}/{a.slots} {time.time() - t_start:.0f}s "
                      f"(last slot {c4 - c0:.2f}s, certificates {sum(tc):.2f}s)", flush=True)
        hist.append(cur)
    return tim


def law_info(a):
    F = gc.Field(a.s2)
    return {"law": F.law, "alpha": F.alpha, "beta": F.beta, "s2": a.s2, "tau_c": a.tau_c, "rho": rho_of(a.tau_c),
            "zmodel": ZMODEL, "snr_off_db": a.snr_off, "tau": TAU, "sig_e": SE}


def timing_summary(tim):
    out = {}
    for k, v in tim.items():
        v = np.asarray(v)
        if v.size:
            out[k] = {"mean_s": float(v.mean()), "median_s": float(np.median(v)), "max_s": float(v.max()),
                      "mean_excl_first_s": float(v[1:].mean()) if v.size > 1 else float(v.mean())}
    return out


# ---------------------------------------------------------------------------------------------------------------
# calibration of the baselines (no certificates)

def conformal_pairs(P, L, grid):
    """Largest lambda of the grid with (n Lhat + 1) / (n + 1) <= eps over all accepted (slot, candidate) pairs
    (plug <= lambda); same result as the scan of e1_alloc. P: float64 array, L: bool array of the same shape."""
    i0 = np.searchsorted(grid, P.ravel(), side="left")          # plug <= grid[i]  <=>  i >= i0 (NaN: never)
    cnt = np.bincount(i0, minlength=grid.size + 1)[:grid.size].cumsum()
    nl = np.bincount(i0, weights=L.ravel().astype(np.float64), minlength=grid.size + 1)[:grid.size].cumsum()
    lam, diag = {}, {}
    for e in EPS:
        ok = (cnt > 0) & ((nl + 1) / (cnt + 1) <= e)
        i = int(np.nonzero(ok)[0].max()) if ok.any() else -1
        lam[str(e)] = float(grid[i]) if i >= 0 else 0.0
        diag[str(e)] = {"n": int(cnt[i]) if i >= 0 else 0, "losses": int(nl[i]) if i >= 0 else 0}
    return lam, diag


def replay_selected(plugs, loss_list, pw, rate, fb, V, pbar, grid, max_elems=2e7):
    """Replays the conformal_selected rule (own power queue) on the calibration trace for every lambda of the grid:
    returns, per lambda, the number of accepted slots and the number of losses of the selected candidate on them."""
    n, nc = plugs[0].shape
    lam = torch.tensor(grid, dtype=DT, device=DEV)
    nacc = torch.zeros(lam.numel(), dtype=DT, device=DEV)
    nlos = torch.zeros_like(nacc)
    ar = torch.arange(n, device=DEV)[None, :]
    step = max(1, int(max_elems // (n * nc)))
    for l0 in range(0, lam.numel(), step):
        lm = lam[l0:l0 + step]
        Q = torch.zeros((lm.numel(), n), dtype=DT, device=DEV)
        for P, L in zip(plugs, loss_list):
            P, L = P.to(DEV), L.to(DEV)
            u, rej = select(P[None, :, :] <= lm[:, None, None], Q, V, pw, rate, fb)
            lo = L[ar, u]
            nacc[l0:l0 + lm.numel()] += (~rej).sum(1)
            nlos[l0:l0 + lm.numel()] += (~rej & lo).sum(1)
            Q = torch.clamp(Q + pw[u] - pbar, min=0.0)
    return nacc.cpu().numpy(), nlos.cpu().numpy()


def replay_one(plugs, loss_list, pw, rate, fb, V, pbar, lam):
    """The run-time rule (per chain, scalar lambda) on the calibration trace: (accepted slots, losses)."""
    n = plugs[0].shape[0]
    ar = torch.arange(n, device=DEV)
    Q = torch.zeros(n, dtype=DT, device=DEV)
    na = torch.zeros((), dtype=torch.long, device=DEV)
    nl = torch.zeros_like(na)
    for P, L in zip(plugs, loss_list):
        P, L = P.to(DEV), L.to(DEV)
        u, rej = select(P <= lam, Q, V, pw, rate, fb)
        lo = L[ar, u]
        na += (~rej).sum()
        nl += (~rej & lo).sum()
        Q = torch.clamp(Q + pw[u] - pbar, min=0.0)
    return int(na), int(nl)


def calib(a):
    t0 = time.time()
    plugs, loss_list = [], []

    def on_slot(t, certs, plug, loss, deliv):
        plugs.append(plug.cpu())
        loss_list.append(loss.cpu())

    tim = trace(a, a.seed + 1, on_slot)
    cands, fb = ac.candidates(a.snr_off)
    pw = torch.tensor([c["pw"] for c in cands], dtype=DT, device=DEV)
    rate = torch.tensor([float(c["rate"]) for c in cands], dtype=DT, device=DEV)
    P = torch.stack(plugs).numpy()                     # (slots, chains, n_cand)
    L = torch.stack(loss_list).numpy()
    p_hat = L.reshape(-1, len(cands)).mean(0)
    lam_pairs, diag_pairs = conformal_pairs(P, L, LAM_GRID)
    lam_sel, diag_sel = {}, {}
    for pb in PBARS:
        nacc, nlos = replay_selected(plugs, loss_list, pw, rate, fb, V_BASE, pb, LAM_GRID)
        for e in EPS:
            ok = (nacc > 0) & ((nlos + 1) / (nacc + 1) <= e)
            i = int(np.nonzero(ok)[0].max()) if ok.any() else -1
            key = f"{e}|{pb}"
            lam_sel[key] = float(LAM_GRID[i]) if i >= 0 else 0.0
            d = {"n": int(nacc[i]) if i >= 0 else 0, "losses": int(nlos[i]) if i >= 0 else 0}
            if i >= 0:      # the run-time rule at the chosen lambda reproduces the replay counts
                na, nl = replay_one(plugs, loss_list, pw, rate, fb, V_BASE, pb, lam_sel[key])
                d["replay_check"] = bool(na == d["n"] and nl == d["losses"])
            diag_sel[key] = d
    res = {"mode": "calib", **law_info(a), "chains": a.chains, "slots": a.slots, "seed": a.seed + 1,
           "eps": EPS, "pbars": PBARS, "v_base": V_BASE, "lambda_grid": [float(LAM_GRID[0]), float(LAM_GRID[-1]),
                                                                         int(LAM_GRID.size)],
           "p_hat": p_hat.tolist(), "lambda_pairs": lam_pairs, "lambda_pairs_diag": diag_pairs,
           "lambda_selected": lam_sel, "lambda_selected_diag": diag_sel,
           "loss_rate_by_candidate_max": float(p_hat.max()), "timing_per_slot": timing_summary(tim),
           "runtime_s": time.time() - t0}
    if DEV.type == "cuda":
        res["gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    with open(a.out + "_calib.json", "w") as fh:
        json.dump(res, fh, indent=1)
    if a.save_arrays:
        np.savez_compressed(a.out + "_calib.npz", plug=P.astype(np.float32), loss=L, p_hat=p_hat)
    print("calib done", json.dumps({k: res[k] for k in ("lambda_pairs", "lambda_pairs_diag", "lambda_selected",
                                                        "lambda_selected_diag", "runtime_s")}), flush=True)


# ---------------------------------------------------------------------------------------------------------------
# allocation run

def policies(mis, nack=False):
    if nack:
        return [(kind, e, 10.0, 0.75) for e in EPS for kind in ("ours", "ours_nack")]
    pols = []
    for e in EPS:
        for pb in PBARS:
            pols += [("ours", e, V, pb) for V in VS]
            if mis:
                pols += [("ours_mis", e, V, pb) for V in VS]
            pols += [(kind, e, V_BASE, pb) for kind in ("plugin", "longterm", "conformal_pairs", "conformal_selected")]
    return pols


def pkey(p):
    return "|".join(map(str, p))


def run(a):
    t0 = time.time()
    if not a.pac:
        raise SystemExit("run needs --pac")
    cpre = a.calib or a.out
    with open(cpre + "_calib.json") as fh:
        cj = json.load(fh)
    me = law_info(a)
    for k in ("s2", "tau_c", "snr_off_db", "alpha", "beta"):
        if not math.isclose(float(cj[k]), float(me[k]), rel_tol=1e-12, abs_tol=1e-12):
            raise SystemExit(f"calibration {cpre}_calib.json has {k} = {cj[k]}, this run {me[k]}")
    for k, f in (("law", law_id), ("zmodel", str)):
        if f(cj.get(k)) != f(me[k]):
            raise SystemExit(f"calibration {cpre}_calib.json has {k} = {cj.get(k)}, this run {me[k]}")
    ptab, pmeta = load_pac(a.pac)
    ptabs = [ptab]
    mmeta = None
    if a.pac_claims:
        mtab, mmeta = load_pac(a.pac_claims)
        ptabs.append(mtab)
    for name, m in (("--pac", pmeta), ("--pac_claims", mmeta)):
        if m is None:
            continue
        if m.get("tau_c") is None:
            print(f"warning: {name} table has no json metadata; law and tau_c not checked", flush=True)
            continue
        # table calibrated for this law and coherence time?
        m["matches_run"] = bool(math.isclose(float(m["tau_c"]), a.tau_c) and law_id(m.get("law")) == law_id(me["law"]))
        if not m["matches_run"]:
            msg = (f"{name} table has law {m.get('law')}, tau_c {m['tau_c']}; run: law {me['law']}, tau_c {a.tau_c}")
            if name == "--pac" and not a.allow_mismatch:
                raise SystemExit("error: " + msg + " (use --allow_mismatch to run anyway)")
            print("note: " + msg, flush=True)
    lam_pairs, lam_sel = cj["lambda_pairs"], cj["lambda_selected"]
    pols = policies(bool(a.pac_claims), a.nack_study)
    lhist = []                      # loss matrices of the last 2 TAU - 1 decision slots (all candidates)
    n = a.chains
    cands, fb = ac.candidates(a.snr_off)
    pw = torch.tensor([c["pw"] for c in cands], dtype=DT, device=DEV)
    rate = torch.tensor([float(c["rate"]) for c in cands], dtype=DT, device=DEV)
    p_hat = torch.tensor(cj["p_hat"], dtype=DT, device=DEV)
    lams = torch.tensor(LAMS, dtype=DT, device=DEV)
    log_thr = math.log(1.0 / DELTA_MON)
    ar = torch.arange(n, device=DEV)
    zeros = lambda: torch.zeros(n, dtype=DT, device=DEV)
    st = {p: {"Q": zeros(), "Z": zeros(), "lastloss": torch.zeros(n, dtype=torch.bool, device=DEV),
              "logM": torch.zeros((n, len(LAMS)), dtype=DT, device=DEV),
              "alarm": torch.zeros(n, dtype=torch.bool, device=DEV),
              "logM_mis": torch.zeros((n, len(LAMS)), dtype=DT, device=DEV),
              "alarm_mis": torch.zeros(n, dtype=torch.bool, device=DEV)} for p in pols}
    acc = {p: {f: zeros() for f in FIELDS} for p in pols}
    for p in pols:
        acc[p]["alarm_slot"] -= 1.0
        acc[p]["mis_alarm_slot"] -= 1.0

    def monitor(s, A, t, ok_slot, lod, claim, lm, al, al_slot):
        """Mixture of betting martingales on the accepted slots (Proposition 7); updates s and A in place."""
        f_ = torch.log1p(lams[None, :] * (lod[:, None] - claim[:, None]))
        s[lm] = s[lm] + torch.where(ok_slot[:, None], f_, torch.zeros_like(f_))
        newal = (torch.logsumexp(s[lm], 1) - math.log(len(LAMS)) >= log_thr) & ~s[al]
        A[al_slot] = torch.where(newal, torch.full_like(claim, float(t)), A[al_slot])
        s[al] = s[al] | newal

    def on_slot(t, certs, plug, loss, deliv):
        cert = certs[0]
        for p in pols:
            kind, e, V, pb = p
            s, A = st[p], acc[p]
            if kind == "longterm":
                ok = torch.ones_like(loss)
                u, rej = select(ok, s["Q"], V, pw, rate, fb, s["Z"], p_hat)
                claim = torch.full((n,), e, dtype=DT, device=DEV)
            else:
                if kind in ("ours", "ours_nack"):
                    score, thr = cert, e
                elif kind == "ours_mis":
                    score, thr = certs[1], e
                elif kind == "plugin":
                    score, thr = plug, e
                elif kind == "conformal_pairs":
                    score, thr = plug, lam_pairs[str(e)]
                else:
                    score, thr = plug, lam_sel[f"{e}|{pb}"]
                u, rej = select(score <= thr, s["Q"], V, pw, rate, fb)
                if TAU > 1 and lhist:
                    rec = torch.zeros_like(loss, dtype=torch.bool)
                    for Lh in lhist[-(TAU - 1):]:
                        rec |= Lh
                    old = torch.zeros_like(rec)
                    for Lh in lhist[:-(TAU - 1)] if len(lhist) > TAU - 1 else []:
                        old |= Lh
                    nk, ps = rec[ar, u] & ~rej, old[ar, u] & ~rec[ar, u] & ~rej
                    if kind == "ours_nack":
                        A["nack_fallbacks"] += nk.double()
                        u = torch.where(nk, torch.full_like(u, fb), u)
                        rej = rej | nk
                        nk = torch.zeros_like(nk)
                else:
                    nk = ps = torch.zeros(n, dtype=torch.bool, device=DEV)
                claim = torch.clamp(score[ar, u], max=e)
            ok_slot = ~rej
            lo = loss[ar, u]
            okd, lod, lastd = ok_slot.double(), lo.double(), s["lastloss"].double()
            A["slots"] += 1.0
            A["rej"] += rej.double()
            A["cert_slots"] += okd
            A["cert_loss"] += okd * lod
            A["claim_sum"] += torch.where(ok_slot, claim, torch.zeros_like(claim))
            A["cert_sumB"] += torch.where(ok_slot, torch.clamp(cert[ar, u], max=1.0), torch.zeros_like(claim))
            A["loss"] += lod
            A["deliv"] += deliv[ar, u]
            A["power"] += pw[u]
            A["after_loss_slots"] += lastd
            A["after_loss_losses"] += lastd * lod
            A["after_loss_cert_slots"] += lastd * okd
            A["after_loss_cert_losses"] += lastd * okd * lod
            A["nackable_cert_slots"] += nk.double()
            A["nackable_cert_losses"] += nk.double() * lod
            A["nackable_cert_claim"] += torch.where(nk, claim, torch.zeros_like(claim))
            A["post_cert_slots"] += ps.double()
            A["post_cert_losses"] += ps.double() * lod
            A["post_cert_claim"] += torch.where(ps, claim, torch.zeros_like(claim))
            # runtime monitor on the accepted slots (Proposition 7)
            monitor(s, A, t, ok_slot, lod, claim, "logM", "alarm", "alarm_slot")
            if kind == "ours" and len(certs) > 1:
                # same decisions, claims = certificate of the selected candidate under the --pac_claims table
                mclaim = torch.clamp(certs[1][ar, u], max=e)
                A["mis_claim_sum"] += torch.where(ok_slot, mclaim, torch.zeros_like(mclaim))
                monitor(s, A, t, ok_slot, lod, mclaim, "logM_mis", "alarm_mis", "mis_alarm_slot")
            s["Q"] = torch.clamp(s["Q"] + pw[u] - pb, min=0.0)
            s["Z"] = torch.clamp(s["Z"] + lod - e, min=0.0)
            s["lastloss"] = lo
        lhist.append(loss.bool() if loss.dtype != torch.bool else loss)
        while len(lhist) > 2 * TAU - 1:
            lhist.pop(0)

    tim = trace(a, a.seed, on_slot, ptabs)
    for p in pols:
        acc[p]["alarm"] = st[p]["alarm"].double()
        acc[p]["mis_alarm"] = st[p]["alarm_mis"].double()
        acc[p]["Q_final"] = st[p]["Q"].clone()
    accn = {p: {f: v.cpu().numpy() for f, v in acc[p].items()} for p in pols}
    np.savez_compressed(a.out + "_run.npz", **{pkey(p) + "|" + f: v for p in pols for f, v in accn[p].items()})
    summ = {}
    for p in pols:
        A = accn[p]
        S = A["slots"].sum()
        cs = max(A["cert_slots"].sum(), 1.0)
        D = A["cert_loss"] - A["claim_sum"]
        Dm = float(D.mean())
        Dse = float(D.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
        al = A["alarm"] == 1
        summ[pkey(p)] = {
            "rejection_rate": A["rej"].sum() / S, "loss_rate_all": A["loss"].sum() / S,
            "certified_slots": int(A["cert_slots"].sum()), "losses_certified": int(A["cert_loss"].sum()),
            "loss_rate_certified": A["cert_loss"].sum() / cs,
            "mean_claim_on_certified": A["claim_sum"].sum() / cs,
            "mean_cert_on_certified": A["cert_sumB"].sum() / cs,
            "goodput_streams": A["deliv"].sum() / S, "power": A["power"].sum() / S, "pbar": p[3],
            "Q_final_mean": float(A["Q_final"].mean()),
            "loss_after_loss": A["after_loss_losses"].sum() / max(A["after_loss_slots"].sum(), 1.0),
            "loss_after_loss_certified": A["after_loss_cert_losses"].sum() / max(A["after_loss_cert_slots"].sum(), 1.0),
            "after_loss_certified_slots": int(A["after_loss_cert_slots"].sum()),
            "D_mean": Dm, "D_se": Dse,
            "D_p_one_sided": float(stats.norm.sf(Dm / Dse)) if Dse > 0 else (0.0 if Dm > 0 else 1.0),
            "monitor_alarm_fraction_of_chains": float(al.mean()),
            "nack_fallbacks": int(A["nack_fallbacks"].sum()),
            **{f"{g}_cert_{q}": float(A[f"{g}_cert_{q}"].sum()) for g in ("nackable", "post")
               for q in ("slots", "losses", "claim")},
            "monitor_median_alarm_slot": float(np.median(A["alarm_slot"][al])) if al.any() else None}
        if p[0] == "ours" and a.pac_claims:
            Dm2 = A["cert_loss"] - A["mis_claim_sum"]
            se2 = float(Dm2.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
            al2 = A["mis_alarm"] == 1
            summ[pkey(p)].update({
                "mis_claims_mean_on_certified": A["mis_claim_sum"].sum() / cs,
                "mis_claims_D_mean": float(Dm2.mean()), "mis_claims_D_se": se2,
                "mis_claims_D_p_one_sided": float(stats.norm.sf(Dm2.mean() / se2)) if se2 > 0 else
                (0.0 if Dm2.mean() > 0 else 1.0),
                "mis_claims_monitor_alarm_fraction_of_chains": float(al2.mean()),
                "mis_claims_monitor_median_alarm_slot": float(np.median(A["mis_alarm_slot"][al2])) if al2.any() else None})
    res = {"mode": "run", **law_info(a), "chains": n, "slots": a.slots, "seed": a.seed, "eps": EPS, "vs": VS,
           "pbars": PBARS, "v_base": V_BASE, "pac": pmeta, "pac_claims": mmeta, "calib": os.path.abspath(cpre),
           "lambda_pairs": lam_pairs, "lambda_selected": lam_sel, "n_candidates": len(cands),
           "monitor": {"lambdas": LAMS, "delta": DELTA_MON,
                       "claim": "ours/ours_mis: certificate; plugin, conformal_*: min(plug-in, eps); longterm: eps"},
           "timing_per_slot": timing_summary(tim), "runtime_s": time.time() - t0, "policies": summ}
    if DEV.type == "cuda":
        res["gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        res["gpu"] = torch.cuda.get_device_name(0)
    with open(a.out + "_run.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({"timing_per_slot": res["timing_per_slot"], "runtime_s": res["runtime_s"]}, indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("calib", "run"))
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--tau_c", type=float, required=True)
    ap.add_argument("--chains", type=int, default=2000)
    ap.add_argument("--slots", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=12601)
    ap.add_argument("--snr_off", type=float, default=0.0, help="SNR offset (dB) of all candidates and of the true loss")
    ap.add_argument("--pac", help="PAC table (.npz) of the certificates (run)")
    ap.add_argument("--pac_claims", default=None,
                    help="mis-specified PAC table (another coherence time): adds the policies ours_mis (run)")
    ap.add_argument("--allow_mismatch", action="store_true",
                    help="run even if the --pac table's law or tau_c differ from the run")
    ap.add_argument("--calib", default=None, help="prefix of the calibration outputs (default: --out)")
    ap.add_argument("--max_elems", type=float, default=2e7,
                    help="element budget of one evaluation chunk (GPU memory ~ 45 bytes x max_elems at the peak; "
                         "values do not depend on it)")
    ap.add_argument("--save_arrays", action="store_true", help="calib: also save plug-in values and losses (.npz)")
    ap.add_argument("--progress", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tau", type=int, default=1, help="E3-3: lag of the observations (tables at this lag)")
    ap.add_argument("--nack_study", action="store_true", help="E3-3: policies ours and ours_nack only")
    a = ap.parse_args()
    TAU = a.tau
    (calib if a.mode == "calib" else run)(a)
