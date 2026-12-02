"""E2-4 (fix spec D3, D7): delayed-observation evaluation of the PAC conditional certificate (successor of
e1_delay.py 'eval').

Stationary Model-B traces: Zernike vector z (AR(1), rho_z), Gaussian copulas u_X, u_Y of the common factor X and of the
mode-specific factors Y_n (AR(1), rho = exp(-(T_f / tau_c)^{5/3})); scintillation law from gpu_channel.Field (LAW unset:
Gamma-Gamma over the port; LAW=<wo json>: wave-optics law, mean eta absorbed into the coupling).
Observations of slot s (spec D1, A5'): C_hat_s = max(C_s (1 + sigma_e E_s), 0) and the powers I_s = X_s Y_s of ALL 8
carriers (pilots on every laser). In every slot t >= max(TAUS), for every configuration of e1_delay (EVAL_CFGS with
their SNR offsets, EVAL_SETS), lag tau in TAUS and sigma_e in SIG_E, each method maps the observations of slot t - tau
to a value B; the slot is certified at level eps when B <= eps; the loss is the true MMSE loss of slot t.

Methods
  pac           certificate of the PAC theorem (spec D3) on the finest node set, K = 17 levels of the table:
                f = min_{n in R} delta_n^2(C_hat^{ms}_{t-tau}); (Ghat rows, ell, bin) = PacTable.lookup;
                t_n = sqrt(gth / (snr ell)) for every n in R (ell = 0: certificate 1); Btil(c_k) = scintillation bounds
                at t_n / sqrt(c_k) with the GIG posterior of X_{t-tau} from all 8 carriers and the protected powers I_R;
                B = pac.combine(Btil, Ghat), i.e. the value of pac.certificate (see 'Arithmetic' below).
  pac_k1        single-level ablation pac.single_level(Btil, Ghat) (same Btil and Ghat)
  plugin        Theorem 1 at the delayed geometry with the marginal laws (rho = 0), per-mode thresholds
                sqrt(gth / (snr delta_hat_n^2)), no margin (as in e1_delay), finest node set
  pac_div{D}    negative controls, D = 3, 10, 30: pac.combine(Btil, Ghat / D)
  pac_mismatch  only with --pac_mismatch: the pac certificate with the tables of another coherence time (bins,
                thresholds and Ghat from those tables; the scintillation part keeps the true rho)
Per chain, method and eps: certified slots (n), losses on certified slots (loss), sum of B on certified slots (sumB).
Subgroups of the certified slots of 'pac' (per chain and eps, the same three fields):
  afterloss     the same configuration (cfg, protected set) had a loss in slot t - 1
  lowbin        bin of f < b10, b10 = position of 0.1 in the table's QB (= 10): bins 0..9, whose pilot quantile ranges
                [QB[b], QB[b+1]) lie in the lowest 10% of the pilot law of f (bin 0 is never certified)
  deepfade      posterior mode of ln X_{t-tau} (closed form, GIG posterior of all 8 carriers with the powers used by the
                certificate: u* = ln((a + sqrt(a^2 + 4 alpha beta Q)) / (2 alpha)), a = alpha - 8 beta, Q = sum_n I_n)
                below the 1% quantile of ln X (marginal law of the evaluated scintillation model)
Pooled over chains, the json also gives every subgroup's slots and losses (certified or not).

E2-11 robustness options (defaults: off; the base trace z, u_X, u_Y, E is the same with or without them, because their
random numbers come from a separate generator):
  --tap_noise eta_m   measured powers I_meas = I (1 + nu), nu ~ U[-eta_m, eta_m] i.i.d. per carrier and slot; every PAC
                      method (posterior of X, protected powers I_R, deepfade subgroup) uses I_meas / (1 + eta_m)
                      (<= true I); the true loss is unchanged.
  --tap_noise_cert    E2-11b (with --tap_noise): the certificate of the noisy-tap theorem (F_theory.tex, thm:noisytap)
                      for this noise model. Error box: lower powers I^-_n = I_meas_n / (1 + eta_m) (no common gain,
                      Upsilon_c = 1), per-carrier factor Upsilon = (1 + eta_m) / (1 - eta_m), so that
                      I^-_n <= I_n <= Upsilon I^-_n. The GIG posterior (cells, masses, tail) uses I^- of all 8 carriers
                      (as --tap_noise alone); the protected corners use I^-_R / Upsilon, i.e. y^(j) = I^-_n /
                      (Upsilon x_j), paired with the lower cell edge x_(j-1) as before. The deepfade subgroup keeps the
                      posterior powers I^-. Every slot also counts the draws outside the error box (expected 0).
                      Without this flag every output is bitwise unchanged.
  --tap_common kc     E2-11c common-gain variant (requires --tap_noise_cert): one gain g ~ U[1 - kc, 1 + kc] per slot and
                      chain, common to all 8 carriers, independent of the channel, drawn from its own generator (the
                      per-carrier nu are the same draws as without it): I_meas = g I (1 + nu). Error box of thm:noisytap
                      for multiplicative errors (common gain in [kappa-, kappa+] = [1 - kc, 1 + kc]):
                      I^-_n = I_meas_n / ((1 + kc)(1 + eta_m)), Upsilon_c = (1 + kc) / (1 - kc), Upsilon as above.
                      Posterior from I^-; protected corners I^-_n / (Upsilon x_j): Upsilon_c does NOT enter the corners
                      (Lemma coupling: a common shift of the log-powers moves the posterior quantile of ln X by at most
                      the same amount, so it cancels in ln I_n - ln X); it enters only through kappa+ in I^- (and the
                      price bound (iii)). The box check also verifies the common and per-carrier factors separately.
  --sorter_xt_db x    fixed sorter crosstalk on the TRUE channel only: port powers P' = S P over the 13 ports, S =
                      (1 - x) I + (x / 2) (shift +1 + shift -1), x = 10^(x_db / 10) (each port loses x of its power,
                      half to each neighbouring port; -20 dB: x = 0.01). The losses use S C; the observations C_hat
                      and every certificate use the nominal C (crosstalk not in the certificate's model).
  --cert_alpha_scale a, --cert_beta_scale b   E2-14 (parameter misspecification; defaults 1.0 = bitwise unchanged): the
                      data keep the true law (alpha, beta) of gpu_channel.Field; every certificate method (pac, pac_k1,
                      plugin, pac_div*, pac_mismatch and the pac.certificate check) uses the scintillation law
                      (a alpha, b beta): rt.Tables, rt.ObsTables and the GIG posterior rt.obs_prepare. The subgroup
                      definitions (deepfade: posterior mode with the TRUE alpha, beta; lnX_q01 of the true law) are
                      unchanged, so the subgroups are the same slots in every variant.
  --table_se_scale s  E2-14: the PAC table is read at sigma_e_table = s sigma_e (the observations keep the true sigma_e):
                      bins, lower edges and Ghat from the table key of s sigma_e (e.g. 0.005 for sigma_e = 0.01; such a
                      table comes from pac.py --sig_e 0.005). Default 1.0: unchanged.
  --reduced           the reduced E2-4 of the preregistration (pair (-1,+1), tau = 1, sigma_e = 0.01; both cfgs).
  --stat scalefree    E2-11c (preregistration_E2.md deviation 7): geometry statistic of the PAC methods
                      f~ = min_{n in R} delta_n^2(C_hat) / ||c_hat_n||^2 (pac.geom_stat; scale-free, so f~(G_hat) =
                      f~(C_hat) and the receiver needs no powers for it); the table must have been calibrated with the same
                      statistic (pac.py --stat scalefree). Thresholds sqrt(gth / (snr c ell)) with ell the lower edge of
                      the f~-bin, as for the default 'abs'. The plugin method keeps delta_hat^2. Default: 'abs' (bitwise
                      unchanged).
  --stat robust       E2-11d (preregistration_E2.md deviation 9; noisytap_v2_prereg_source.md Section 7): the MEASURED
                      statistic f^m = min_{n in R} delta_n^2(C_hat) (I_n / I^-_n)^2 = min_n delta_n^2(G_hat diag(I^-)^-1),
                      computed with the same I^- that enters the posterior (requires --tap_noise_cert), read with a
                      box-robust table (pac.py --stat robust) whose (Ups, Ups_c) must equal those of the run; lower edge
                      ell_b from the table ('|ell' key, e_b / (Ups_c Ups)^2).
  --stat measured     E2-11d negative control: the same f^m read with an 'abs' (exact-power) table (invalid reading).
  --snr_off T8R11=x,T6R11=y   override the SNR offsets (dB) of EVAL_CFGS (E2-11d stressed arm); default: unchanged.
  Coarse tables (pac.py --edge_step): the lowbin subgroup uses the largest table quantile level <= 0.1 (recorded).

E2-4n options (preregistration_E2.md, deviation log item 12; defaults: off, every output bitwise unchanged):
  --nack_fallback     NACK rule: the NACK of slot t - 1 is available at the start of slot t. From a loss in slot s, the
                      allocator uses the fallback configuration in every slot t whose certifying observation (slot
                      t - tau) is older than the loss, i.e. t - tau < s: the tau - 1 slots s + 1, ..., s + tau - 1.
                      'A loss' is a loss of the evaluated configuration (cfg, protected set) in any slot, the event of
                      the afterloss subgroup (E2-4 evaluates every configuration as if it were transmitted in every
                      slot, so every loss of it is NACKed). With d = t - (last loss slot before t) (inf if none):
                        fallback  d <= tau - 1            post  tau <= d <= 2 tau - 1 (first tau slots after the
                                                                fallback period; a later loss restarts the period)
                      Adds the method pac_nack = pac, but 1 (not certified) on fallback slots (validity test, diagram
                      and pooled summaries like every method), and per-chain subgroups of pac_nack:
                        post, afterloss (d = 1; empty for tau >= 2),
                      plus fallback_pac: pac (no rule) on the fallback slots (what the rule removed). The pac method and
                      its subgroups are computed exactly as without the option (paired comparison with E2-4).
  --only_cfg, --only_set, --only_tau   evaluate only this configuration / protected set / lag (E2-4n: the failing
                      cell T6R11, (-1,+1), tau = 5). The trace (z, u_X, u_Y, E, losses of every configuration) and
                      the evaluated slots (t >= max(TAUS)) are the same as without them.

Arithmetic. Btil is computed by fast_levels, a rearrangement of ac.strat_levels (the call made by pac.certificate)
with the same elementwise operations and bitwise identical results: the PAC thresholds are equal for all modes of R,
so psi is read once per (chain, cell, node) and shared by the modes (spec D6), and x = xi(.) is shared by the levels.
On the first evaluated slot every run recomputes pac, pac_k1 (and pac_mismatch) with pac.certificate itself on
CHECK_CHAINS chains of every configuration and stops if any value differs by more than CHECK_TOL (observed: 0).
--reference evaluates Btil with ac.strat_levels instead (about 3x slower at 4000 chains).

Output: <out>.npz (per-chain arrays '<cfg>|<set>|<tau>|<se>|<method>|chain|<n|loss|sumB><eps>', reliability diagram
'...|diag|<n|loss|sumB>' over RBINS, subgroups '<cfg>|<set>|<tau>|<se>|pac|sub_<group>|<n|loss|sumB><eps>') and
<out>.json (settings, table metadata, checks, pooled summaries, timing).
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
from scipy import special, stats                                                  # noqa: E402

import alloc_common as ac                                                         # noqa: E402
import gpu_channel as gc                                                          # noqa: E402
import pac as pm                                                                  # noqa: E402
import rtcert as rt                                                               # noqa: E402
from e1_delay import (EPS, EVAL_CFGS, EVAL_SETS, MODESETS, RBINS, SIG_E, TAUS, ZMODEL, noisy, rho_of,  # noqa: E402
                      rho_z, sub)

DIVS = (3, 10, 30)
SUBGROUPS = ("afterloss", "lowbin", "deepfade")
NACK_SUB = ("post", "afterloss", "fallback_pac")    # E2-4n subgroups (--nack_fallback)
LOWBIN_Q = 0.1          # lowbin: bins whose pilot quantile range lies below this quantile of the pilot law of f
DEEP_Q = 0.01           # deepfade: posterior mode of ln X below this quantile of ln X
CHECK_CHAINS = 256      # chains of the first evaluated slot recomputed with pac.certificate (pieces of CHECK_PIECE)
CHECK_PIECE = 64
CHECK_TOL = 1e-12
CACHE_ELEMS = 5.12e6    # automatic chunk of the fast path: chains * J * nodes * |R| per level ~ 41 MB (L2-resident)
REF_CHUNK = 2000        # automatic chunk of the reference path
FIELDS = ("n", "loss", "sumB")
REDUCED = {"sets": ("(-1,+1)",), "taus": (1,), "sig_e": (0.01,)}     # reduced E2-4 (E2-8, E2-10, E2-11)


def seed_int(*key):
    """63-bit seed of a torch generator from an integer key (as e2_oracle.seed_int)."""
    return int(np.random.SeedSequence([int(k) for k in key]).generate_state(1, np.uint64)[0] >> np.uint64(1))


def crosstalk_matrix(xt_db, dev):
    """Fixed sorter crosstalk on the 13 ports RX_ALL: S = (1 - x) I + (x / 2) (shift +1 + shift -1), x = 10^(xt_db/10)."""
    x = 10.0 ** (xt_db / 10.0)
    P = len(gc.RX_ALL)
    S = torch.eye(P, dtype=torch.float64, device=dev) * (1.0 - x)
    i = torch.arange(P - 1, device=dev)
    S[i, i + 1] = x / 2
    S[i + 1, i] = x / 2
    return S, x


def gig_mode(I_all, alpha, beta):
    """Mode of the GIG posterior of ln X given the powers of all carriers (formula of rt.obs_prepare)."""
    a = alpha - I_all.shape[1] * beta
    Q = I_all.sum(1)
    return torch.log((a + torch.sqrt(a * a + 4 * alpha * beta * Q)) / (2 * alpha))


# ---------------------------------------------------------------------------------------------- tables and checks
def law_id(s):
    return "gg" if s in (None, "", "gg") else os.path.realpath(os.path.expanduser(str(s)))


def load_pac(path):
    t = pm.PacTable(path)
    t.d = {k: t.d[k] for k in t.d.files}            # decompress once (lookup reads the arrays at every call)
    mp = os.path.splitext(path)[0] + ".json"
    meta = json.load(open(mp)) if os.path.exists(mp) else {}
    return t, meta


def check_keys(t, path, sets=EVAL_SETS, taus=TAUS, ses=SIG_E):
    miss = []
    for ms, off in EVAL_CFGS.values():
        for modes, _ in sets.values():
            if not all(m in MODESETS[ms] for m in modes):
                continue
            for se in ses:
                tag = f"{ms}|{','.join(map(str, modes))}|{se}"
                miss += [x for x in [tag + "|edges"] + [f"{tag}|{tau}|G" for tau in taus] if x not in t.d]
    if miss:
        raise KeyError(f"{path}: {len(miss)} table entries missing, e.g. {miss[:4]}")
    if len(t.levels) != len(pm.LEVELS):
        print(f"WARNING {path}: {len(t.levels)} levels (expected {len(pm.LEVELS)})", flush=True)


def table_warnings(a, F, pmeta, mmeta):
    w = []
    law = law_id(F.law)
    for name, meta, same_tc in (("pac", pmeta, True), ("pac_mismatch", mmeta, False)):
        if name == "pac_mismatch" and not a.pac_mismatch:
            continue
        if not meta:
            w.append(f"{name}: no json next to the table, law/tau_c not checked")
            continue
        if law_id(meta.get("law", "gg")) != law:
            w.append(f"{name}: table law {meta.get('law')} != evaluated law {F.law}")
        if "s2" in meta and abs(float(meta["s2"]) - a.s2) > 1e-12:
            w.append(f"{name}: table s2 {meta['s2']} != {a.s2}")
        tc = meta.get("tau_c")
        if tc is not None and (abs(float(tc) - a.tau_c) < 1e-12) != same_tc:
            w.append(f"{name}: table tau_c {tc}, evaluated tau_c {a.tau_c} (expected {'equal' if same_tc else 'different'})")
    for x in w:
        print("WARNING", x, flush=True)
    return w


def meta_view(path, meta):
    keep = ("s2", "law", "tau_c", "chains", "seed", "zeta", "n_cells", "cp_level")
    return {"path": path, **{k: meta[k] for k in keep if k in meta}} if path else None


# ---------------------------------------------------------------------------------------------- scintillation part
def fast_levels(tab, otab, grid, t0, k, IR, prep, rho_tau, sqc):
    """Btil at the levels, (B, K), for thresholds t0 (B, n) whose columns are EQUAL (PAC thresholds).
    Bitwise identical to ac.strat_levels(tab, otab, grid, t0, k, IR, prep, rho_tau, levels): the elementwise operations
    of rt.obs_bound_prepared and rt.cond_bound on the same inputs, except that psi(log t - log x), which does not
    depend on the mode, is evaluated once per (chain, cell, node) and broadcast over the modes, x = xi(rho u' + s w) is
    evaluated once for all levels, and the rule 'P = 1 where x <= 0' is applied to h = P(at least k of n) instead
    (h = 1 exactly when all P = 1). sqc = torch.sqrt of the levels (float64 tensor), as in ac.strat_levels."""
    B, n = t0.shape
    J = prep["J"]
    w, m, p1 = grid
    s = math.sqrt(1.0 - rho_tau * rho_tau)
    x = tab.xi_down(rho_tau * prep["ux"].reshape(-1)[:, None] + s * w[None, :])           # (B J, nodes)
    lx = torch.log(torch.clamp(x, min=1e-300))[:, :, None]
    xle0 = x <= 0
    vy = torch.clamp(otab.down(otab.py, torch.log(IR)[:, None, :] - prep["uj"][:, 1:, None]), min=-40.0)
    rv = rho_tau * vy.reshape(B * J, n)[:, None, :]
    out = torch.empty((B, sqc.numel()), dtype=t0.dtype, device=t0.device)
    for ci in range(sqc.numel()):
        tt = (t0[:, :1] / sqc[ci]).repeat_interleave(J, 0)                                  # (B J, 1)
        ps = tab.psi_up(torch.log(tt)[:, None, :] - lx)                                     # (B J, nodes, 1)
        h = rt.tail_at_least(rt.Phi((ps - rv) / s), k).masked_fill_(xle0, 1.0)              # (B J, nodes)
        U = p1 + (h * m[None, :]).sum(-1)
        U = (U.reshape(B, J) * prep["mass"]).sum(1) + prep["tail"]
        out[:, ci] = torch.clamp(U, max=1.0)
    return out


class Ctx:
    def __init__(self, tab, otab, grid, reference, chunk):
        self.tab, self.otab, self.grid, self.reference, self.chunk = tab, otab, grid, reference, chunk


def scint_levels(ctx, t0, k, IR, prep, rho_tau, levels, sqc):
    B, n = t0.shape
    if ctx.reference:
        ch = ctx.chunk or REF_CHUNK
        fn = lambda sl: ac.strat_levels(ctx.tab, ctx.otab, ctx.grid, t0[sl], k, IR[sl], ac.prep_sub(prep, sl),
                                        rho_tau, levels)
    else:
        ch = ctx.chunk or max(1, int(CACHE_ELEMS // (prep["J"] * ctx.grid[0].numel() * n)))
        fn = lambda sl: fast_levels(ctx.tab, ctx.otab, ctx.grid, t0[sl], k, IR[sl], ac.prep_sub(prep, sl), rho_tau,
                                    sqc)
    return torch.cat([fn(slice(i, min(B, i + ch))) for i in range(0, B, ch)], 0)


def pac_parts(ctx, ptab, sqc, ms, modes, se, tau, f, snr, k, IR, prep, rho_tau):
    """The operations of pac.certificate before the combination: Ghat rows, lower edges, bins, Btil at the levels."""
    G, ell, bi = ptab.lookup(ms, modes, se, tau, f)
    t0 = torch.where(ell > 0, torch.sqrt(gc.GTH / (snr * torch.clamp(ell, min=1e-300))), torch.full_like(ell, 1e150))
    t0 = t0[:, None].expand(-1, IR.shape[1]).contiguous()
    return G, ell, bi, scint_levels(ctx, t0, k, IR, prep, rho_tau, ptab.levels, sqc)


# ---------------------------------------------------------------------------------------------- accumulators
def zeros3(n, dev):
    return {f"{q}{e}": torch.zeros(n, dtype=torch.float64, device=dev) for e in EPS for q in FIELDS}


def add(A, b, lost, mask=None):
    """Per-chain sums on the slots certified at each eps (and inside mask, if given)."""
    for e in EPS:
        c = b <= e
        if mask is not None:
            c = c & mask
        A[f"n{e}"] += c
        A[f"loss{e}"] += c & lost
        A[f"sumB{e}"] += torch.where(c, b, torch.zeros_like(b))


def add_diag(D, b, lost, rb):
    """Reliability diagram over RBINS (one-hot sums: deterministic on the GPU)."""
    nb = rb.numel() - 1
    i = torch.clamp(torch.searchsorted(rb, b, right=True) - 1, 0, nb - 1)
    oh = (i[:, None] == torch.arange(nb, device=b.device)[None, :]).double()
    D["n"] += oh.sum(0)
    D["loss"] += (oh * lost.double()[:, None]).sum(0)
    D["sumB"] += (oh * b[:, None]).sum(0)


def pooled(A, slots):
    out = {}
    for e in EPS:
        nc, lc, sb = (float(A[f"{q}{e}"].sum()) for q in FIELDS)
        out[str(e)] = {"certified": nc, "losses": lc, "sum_cert": sb, "cert_frac": nc / max(slots, 1),
                       "loss_rate_cert": lc / max(nc, 1.0), "mean_cert": sb / max(nc, 1.0)}
    return out


# ---------------------------------------------------------------------------------------------- evaluation
def evaluate(a):
    t_start = time.time()
    dev = gc.DEV
    cuda = dev.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    F = gc.Field(a.s2)
    al, be = F.alpha, F.beta
    rho = rho_of(a.tau_c)
    sq = math.sqrt(1 - rho * rho)
    rz = rho_z(F, a.tau_c)
    sqz = torch.sqrt(1 - torch.as_tensor(rz, dtype=torch.float64, device=dev) ** 2)
    # E2-14: scintillation law of the certificates (data keep al, be); defaults: the same objects (bitwise unchanged)
    mis_ab = (a.cert_alpha_scale, a.cert_beta_scale) != (1.0, 1.0)
    al_c, be_c = (al * a.cert_alpha_scale, be * a.cert_beta_scale) if mis_ab else (al, be)
    tse = (lambda s_: s_ * a.table_se_scale) if a.table_se_scale != 1.0 else (lambda s_: s_)   # table sigma_e
    tab = rt.Tables(al_c, be_c, dev)
    otab = rt.ObsTables(al_c, be_c, dev)
    lev = rt.Levels(dev)
    Kn = lev.Ks[-1]
    grid = lev.grids[Kn]                                   # finest node set
    ctx = Ctx(tab, otab, grid, a.reference, a.chunk)
    sets = {k: v for k, v in EVAL_SETS.items() if not a.reduced or k in REDUCED["sets"]}
    taus = tuple(x for x in TAUS if not a.reduced or x in REDUCED["taus"])
    if a.only_set is not None:                             # E2-4n: one cell (default: unchanged)
        if a.only_set not in sets:
            raise ValueError(f"--only_set {a.only_set} not in {list(sets)}")
        sets = {a.only_set: sets[a.only_set]}
    if a.only_tau is not None:
        if a.only_tau not in taus:
            raise ValueError(f"--only_tau {a.only_tau} not in {taus}")
        taus = (a.only_tau,)
    if a.only_cfg is not None and a.only_cfg not in EVAL_CFGS:
        raise ValueError(f"--only_cfg {a.only_cfg} not in {list(EVAL_CFGS)}")
    ses = tuple(x for x in SIG_E if not a.reduced or x in REDUCED["sig_e"])
    assert sets and taus and ses
    ptab, pmeta = load_pac(a.pac)
    check_keys(ptab, a.pac, sets, taus, tuple(tse(x) for x in ses))
    mtab, mmeta = None, {}
    if a.pac_mismatch:
        mtab, mmeta = load_pac(a.pac_mismatch)
        check_keys(mtab, a.pac_mismatch, sets, taus, tuple(tse(x) for x in ses))
    tstat = "abs" if a.stat == "measured" else a.stat           # E2-11d negative control reads 'abs' tables
    for t_, p_ in ((ptab, a.pac), (mtab, a.pac_mismatch)):      # E2-11c: table statistic must match --stat
        if t_ is not None and t_.stat != tstat:
            raise ValueError(f"{p_} was calibrated for statistic '{t_.stat}', evaluation uses --stat {a.stat}")
    sfree = a.stat == "scalefree"
    meas = a.stat in ("robust", "measured")                      # E2-11d: statistic from the measured powers I^-
    if meas and not a.tap_noise_cert:
        raise ValueError(f"--stat {a.stat} requires --tap_noise_cert (the statistic uses I^- of the noisy-tap theorem)")
    if meas and mtab is not None:
        raise ValueError("--pac_mismatch is not supported with --stat robust/measured")
    snr_off = {}
    for kv in (a.snr_off or "").split(","):
        if kv:
            k_, v_ = kv.split("=")
            if k_ not in EVAL_CFGS:
                raise ValueError(f"--snr_off: unknown configuration {k_}")
            snr_off[k_] = float(v_)
    # E2-11 options
    if a.tap_noise < 0 or a.tap_noise >= 1:
        raise ValueError("--tap_noise must be in [0, 1)")
    gen_tap = torch.Generator(device=dev).manual_seed(seed_int(a.seed, 1101)) if a.tap_noise > 0 else None
    if a.tap_common < 0 or a.tap_common >= 1:
        raise ValueError("--tap_common must be in [0, 1)")
    if a.tap_common > 0 and not a.tap_noise_cert:
        raise ValueError("--tap_common requires --tap_noise_cert")
    kc = a.tap_common
    gen_com = torch.Generator(device=dev).manual_seed(seed_int(a.seed, 1102)) if kc > 0 else None
    if a.tap_noise_cert and not (a.tap_noise > 0 or kc > 0):
        raise ValueError("--tap_noise_cert requires --tap_noise > 0")
    ups = (1.0 + a.tap_noise) / (1.0 - a.tap_noise) if a.tap_noise_cert else None    # E2-11b: Upsilon
    ups_c = (1.0 + kc) / (1.0 - kc) if kc > 0 else 1.0                               # E2-11c: Upsilon_c
    if a.stat == "robust":                                     # E2-11d: the table's error box must be the run's
        tu, tuc = float(ptab.d["ups"]), float(ptab.d["ups_c"])
        if abs(tu - ups) > 1e-12 * ups or abs(tuc - ups_c) > 1e-12 * ups_c:
            raise ValueError(f"{a.pac}: table box (Ups, Ups_c) = ({tu}, {tuc}) != run box ({ups}, {ups_c})")
    box = {"draws": 0, "below_lower": 0, "above_upper": 0, "max_ratio_I_over_Iminus": 0.0}  # E2-11b error-box check
    if kc > 0:
        box.update({"common_below_1": 0, "common_above_Upsilon_c": 0, "carrier_below_1": 0,
                    "carrier_above_Upsilon": 0, "max_common_ratio": 0.0, "max_carrier_ratio": 0.0})
    S_xt, x_xt = crosstalk_matrix(a.sorter_xt_db, dev) if a.sorter_xt_db is not None else (None, 0.0)
    sqrt_lev = lambda t: torch.sqrt(torch.tensor(t.levels, dtype=torch.float64, device=dev))
    psq = sqrt_lev(ptab)
    msq = sqrt_lev(mtab) if mtab is not None else None
    warns = table_warnings(a, F, pmeta, mmeta)
    qb = np.asarray(ptab.d["qb"], dtype=float)
    b10 = int(np.argmin(np.abs(qb - LOWBIN_Q)))            # bins b < b10 have QB[b + 1] <= LOWBIN_Q
    if abs(qb[b10] - LOWBIN_Q) > 1e-12:
        if len(qb) == len(pm.QB):
            raise ValueError(f"{LOWBIN_Q} is not a quantile level of the table's QB")
        b10 = int(np.searchsorted(qb, LOWBIN_Q, side="right") - 1)   # coarse table: largest level <= LOWBIN_Q
    q01 = float(np.log(stats.gamma.ppf(DEEP_Q, al, scale=1 / al)))
    tmax = max(TAUS)                                       # same evaluated slots with or without --reduced
    if a.slots <= tmax:
        raise ValueError(f"--slots must exceed max(TAUS) = {tmax}")

    meths = ["pac", "pac_k1", "plugin"] + [f"pac_div{d}" for d in DIVS] + (["pac_mismatch"] if mtab is not None else [])
    if a.nack_fallback:                                       # E2-4n
        meths.append("pac_nack")
    combos = []                 # (cfg, modeset, snr, set name, modes, k, indices in the modeset, columns in TX8)
    for cname, (ms, off) in EVAL_CFGS.items():
        if a.only_cfg is not None and cname != a.only_cfg:   # E2-4n: one cell (default: unchanged)
            continue
        off = snr_off.get(cname, off)                         # E2-11d stressed arm (default: unchanged)
        tx = MODESETS[ms]
        for sname, (modes, k) in sets.items():
            if all(m in tx for m in modes):
                combos.append((cname, ms, gc.snr0(len(tx)) * 10 ** (off / 10), sname, tuple(modes), k,
                               [tx.index(m) for m in modes], [gc.TX8.index(m) for m in modes]))
    ms_used = list(dict.fromkeys(c[1] for c in combos))
    base = [(c[0], c[3], tau, se) for c in combos for tau in taus for se in ses]
    keys = [b + (m,) for b in base for m in meths]
    n = a.chains
    pc = {key: zeros3(n, dev) for key in keys}
    rb = torch.tensor(RBINS, dtype=torch.float64, device=dev)
    diag = {key: {q: torch.zeros(RBINS.size - 1, dtype=torch.float64, device=dev) for q in FIELDS} for key in keys}
    sg = {b + (g,): zeros3(n, dev) for b in base for g in SUBGROUPS}
    sgtot = {b + (g,): torch.zeros(2, dtype=torch.float64, device=dev) for b in base for g in SUBGROUPS}
    tot_loss = {b: torch.zeros((), dtype=torch.float64, device=dev) for b in base}
    nbad = torch.zeros((), dtype=torch.float64, device=dev)
    nbad_s = torch.zeros((), dtype=torch.float64, device=dev)
    if a.nack_fallback:         # E2-4n: slots since the last loss of each (cfg, set); subgroups of pac_nack
        dlast = {(c[0], c[3]): torch.full((n,), float("inf"), dtype=torch.float64, device=dev) for c in combos}
        sgn = {b + (g,): zeros3(n, dev) for b in base for g in NACK_SUB}
        sgntot = {b + (g,): torch.zeros(2, dtype=torch.float64, device=dev) for b in base for g in NACK_SUB}
        nack_mis = torch.zeros((), dtype=torch.float64, device=dev)     # (d == 1) != afterloss mask (expected 0)
    check = {"chains_per_configuration": min(n, CHECK_CHAINS), "configurations": 0, "values_compared": 0,
             "max_abs_diff": {}, "tolerance": CHECK_TOL}

    ref_p = pm.PacTable(a.pac)                         # plain tables for the check against pac.certificate
    ref_m = pm.PacTable(a.pac_mismatch) if mtab is not None else None

    def upd(name, d):
        check["max_abs_diff"][name] = max(check["max_abs_diff"].get(name, 0.0), float(d.abs().max()))

    gen = torch.Generator(device=dev).manual_seed(a.seed)
    z = torch.randn((n, F.J), generator=gen, dtype=torch.float64, device=dev)
    ux = torch.randn(n, generator=gen, dtype=torch.float64, device=dev)
    uy = torch.randn((n, 8), generator=gen, dtype=torch.float64, device=dev)
    zero_n = torch.zeros(n, dtype=torch.float64, device=dev)
    hist, prev_lost = [], None
    t_eval, t_warm = [], []
    print(f"e2_delay law={F.law} alpha={al:.4g} beta={be:.4g} tau_c={a.tau_c} rho={rho:.6f} chains={n} slots={a.slots} "
          f"seed={a.seed} nodes={Kn} levels={len(ptab.levels)} methods={meths} b10={b10} lnX_q01={q01:.4f} "
          f"path={'reference' if a.reference else 'fast'} chunk={a.chunk or 'auto'} reduced={a.reduced} "
          f"tap_noise={a.tap_noise} sorter_xt_db={a.sorter_xt_db}"
          + (f" tap_noise_cert=True Upsilon={ups:.17g}" if ups is not None else "")
          + (f" tap_common={kc} Upsilon_c={ups_c:.17g}" if kc > 0 else "")
          + (f" stat={a.stat}" if a.stat != "abs" else "") + (f" snr_off={snr_off}" if snr_off else "")
          + (f" E2-14 cert_alpha={al_c:.6g} cert_beta={be_c:.6g}" if mis_ab else "")
          + (f" E2-14 table_se_scale={a.table_se_scale}" if a.table_se_scale != 1.0 else ""),
          flush=True)
    for t in range(a.slots):
        ts = time.time()
        if t:
            z = rz * z + sqz * torch.randn(z.shape, generator=gen, dtype=torch.float64, device=dev)
            ux = rho * ux + sq * torch.randn(ux.shape, generator=gen, dtype=torch.float64, device=dev)
            uy = rho * uy + sq * torch.randn(uy.shape, generator=gen, dtype=torch.float64, device=dev)
        Call = F.coupling(z)                                                    # (n, 13, 8)
        C11 = sub(Call, gc.TX8)                                                 # (n, 11, 8) nominal channel
        C11_true = C11 if S_xt is None else sub(torch.matmul(S_xt, Call), gc.TX8)   # E2-11 sorter crosstalk
        X = torch.tensor(stats.gamma.ppf(special.ndtr(ux.cpu().numpy()), al, scale=1 / al), device=dev)
        Y = torch.tensor(stats.gamma.ppf(special.ndtr(uy.cpu().numpy()), be, scale=1 / be), device=dev)
        I8 = X[:, None] * Y
        # observations of slot t (used in slots t + tau): delta_hat^2 per active mode set and sigma_e, GIG posterior.
        # Noise is drawn for every sigma_e of SIG_E (also with --reduced), so the trace does not depend on the options.
        Chat = {se: noisy(C11, se, gen) for se in SIG_E}
        if gen_com is not None:                                                 # E2-11c common gain (+ per-carrier)
            g_c = 1.0 + kc * (2.0 * torch.rand((n, 1), generator=gen_com, dtype=torch.float64, device=dev) - 1.0)
            I_meas = I8 * g_c
            if gen_tap is not None:
                nu = a.tap_noise * (2.0 * torch.rand(I8.shape, generator=gen_tap, dtype=torch.float64, device=dev) - 1.0)
                I_meas = I_meas * (1.0 + nu)
            I_obs = I_meas / ((1.0 + kc) * (1.0 + a.tap_noise))                # I^- of thm:noisytap
        elif gen_tap is not None:                                               # E2-11 power-tap noise
            nu = a.tap_noise * (2.0 * torch.rand(I8.shape, generator=gen_tap, dtype=torch.float64, device=dev) - 1.0)
            I_obs = I8 * (1.0 + nu) / (1.0 + a.tap_noise)
        else:
            I_obs = I8
        prep = rt.obs_prepare(otab, I_obs, al_c, be_c, 16)                      # all 8 carriers
        hist.append({"d2h": {(ms, se): gc.delta2(Chat[se][:, :, [gc.TX8.index(m) for m in MODESETS[ms]]])
                             for ms in ms_used for se in ses},
                     "I8": I_obs, "prep": prep, "deep": gig_mode(I_obs, al, be) < q01})
        if meas:                                  # E2-11d: true / lower power a_n = I_n / I^-_n of all carriers
            hist[-1]["a8"] = I8 / I_obs
        if sfree:                                 # E2-11c: squared column norms of C_hat (scale-free statistic)
            hist[-1]["cn2"] = {(ms, se): (Chat[se][:, :, [gc.TX8.index(m) for m in MODESETS[ms]]] ** 2).sum(1)
                               for ms in ms_used for se in ses}
        if ups is not None:                       # E2-11b: corner powers I^-_n / Upsilon (thm:noisytap); box check
            hist[-1]["I8c"] = I_obs / ups
            r_ = I8 / I_obs                       # true / lower power; the box requires 1 <= r_ <= Upsilon
            box["draws"] += r_.numel()
            box["below_lower"] += int((r_ < 1.0 - 1e-12).sum())
            box["above_upper"] += int((r_ > ups * ups_c * (1.0 + 1e-12)).sum())
            box["max_ratio_I_over_Iminus"] = max(box["max_ratio_I_over_Iminus"], float(r_.max()))
            if kc > 0:                            # common factor (1 + kc) / g in [1, Upsilon_c], rest in [1, Upsilon]
                rc_ = (1.0 + kc) / g_c
                rn_ = r_ / rc_
                box["common_below_1"] += int((rc_ < 1.0 - 1e-12).sum())
                box["common_above_Upsilon_c"] += int((rc_ > ups_c * (1.0 + 1e-12)).sum())
                box["carrier_below_1"] += int((rn_ < 1.0 - 1e-12).sum())
                box["carrier_above_Upsilon"] += int((rn_ > ups * (1.0 + 1e-12)).sum())
                box["max_common_ratio"] = max(box["max_common_ratio"], float(rc_.max()))
                box["max_carrier_ratio"] = max(box["max_carrier_ratio"], float(rn_.max()))
        if len(hist) > tmax + 1:
            hist.pop(0)
        # true losses of slot t (also in the warm-up slots: subgroup afterloss)
        fm = {}
        for cname, (ms, off) in EVAL_CFGS.items():
            off = snr_off.get(cname, off)                     # E2-11d stressed arm (default: unchanged)
            cols = [gc.TX8.index(m) for m in MODESETS[ms]]
            G = C11_true[:, :, cols] * (X[:, None] * Y[:, cols])[:, None, :]
            fm[cname] = gc.sinr_mmse(G, gc.snr0(len(cols)) * 10 ** (off / 10)) < gc.GTH
        lost = {(c[0], c[3]): fm[c[0]][:, c[6]].sum(1) >= c[5] for c in combos}
        if t >= tmax:
            first = not t_eval
            for cname, ms, snr, sname, modes, k, idx, rcols in combos:
                L = lost[(cname, sname)]
                PL = prev_lost[(cname, sname)]
                for tau in taus:
                    h = hist[-1 - tau]
                    IR = h["I8c" if ups is not None else "I8"][:, rcols]
                    rt_ = rho ** tau
                    for se in ses:
                        b = (cname, sname, tau, se)
                        d2 = h["d2h"][(ms, se)][:, idx]
                        bad = ~(d2 > 0) | ~torch.isfinite(d2)          # never seen; mapped to delta^2 = 0 (B = 1)
                        nbad += bad.sum()
                        d2 = torch.where(bad, torch.zeros_like(d2), d2).contiguous()
                        if sfree:                              # E2-11c: f~ = min delta_n^2 / ||c_hat_n||^2
                            fs = d2 / h["cn2"][(ms, se)][:, idx]
                            bad_s = ~(fs > 0) | ~torch.isfinite(fs)
                            nbad_s += (bad_s & ~bad).sum()
                            f = torch.where(bad_s, torch.zeros_like(fs), fs).min(1).values
                        elif meas:                             # E2-11d: f^m = min_n d_n (I_n / I^-_n)^2
                            f = (d2 * h["a8"][:, rcols] ** 2).min(1).values
                        else:
                            f = d2.min(1).values
                        Up, _ = rt.cond_bound(tab, grid, torch.sqrt(gc.GTH / (snr * d2)), k, zero_n,
                                              torch.zeros_like(d2), 0.0)
                        G, ell, bi, Bc = pac_parts(ctx, ptab, psq, ms, modes, tse(se), tau, f, snr, k, IR, h["prep"],
                                                   rt_)
                        vals = {"pac": pm.combine(Bc, G), "pac_k1": pm.single_level(Bc, G),
                                "plugin": torch.clamp(Up, max=1.0)}
                        for d in DIVS:
                            vals[f"pac_div{d}"] = pm.combine(Bc, G / d)
                        if mtab is not None:
                            G2, _, _, Bc2 = pac_parts(ctx, mtab, msq, ms, modes, tse(se), tau, f, snr, k, IR,
                                                      h["prep"], rt_)
                            vals["pac_mismatch"] = pm.combine(Bc2, G2)
                        if a.nack_fallback:                        # E2-4n NACK rule
                            dl_ = dlast[(cname, sname)]
                            fbm = dl_ <= tau - 1
                            postm = (dl_ >= tau) & (dl_ <= 2 * tau - 1)
                            nack_mis += ((dl_ == 1) != PL).sum()
                            vals["pac_nack"] = torch.where(fbm, torch.ones_like(vals["pac"]), vals["pac"])
                            for g, msk, v_ in (("post", postm, vals["pac_nack"]), ("afterloss", PL, vals["pac_nack"]),
                                               ("fallback_pac", fbm, vals["pac"])):
                                add(sgn[b + (g,)], v_, L, msk)
                                sgntot[b + (g,)] += torch.stack((msk.sum(), (msk & L).sum())).double()
                        if first:                                # values of pac.certificate itself
                            for i0 in range(0, min(n, CHECK_CHAINS), CHECK_PIECE):
                                sl = slice(i0, min(n, CHECK_CHAINS, i0 + CHECK_PIECE))
                                pr = ac.prep_sub(h["prep"], sl)
                                rc, rk = pm.certificate(tab, otab, [grid], pr, IR[sl], snr, k, f[sl], ref_p,
                                                        ms, modes, tse(se), tau, rt_, ablation=True)
                                upd("pac", rc - vals["pac"][sl])
                                upd("pac_k1", rk - vals["pac_k1"][sl])
                                if mtab is not None:
                                    rmm = pm.certificate(tab, otab, [grid], pr, IR[sl], snr, k, f[sl],
                                                         ref_m, ms, modes, tse(se), tau, rt_)
                                    upd("pac_mismatch", rmm - vals["pac_mismatch"][sl])
                                check["values_compared"] += rc.numel()
                            check["configurations"] += 1
                        for meth, v in vals.items():
                            add(pc[b + (meth,)], v, L)
                            add_diag(diag[b + (meth,)], v, L, rb)
                        tot_loss[b] += L.sum()
                        masks = {"afterloss": PL, "lowbin": bi < b10, "deepfade": h["deep"]}
                        for g, msk in masks.items():
                            add(sg[b + (g,)], vals["pac"], L, msk)
                            sgtot[b + (g,)] += torch.stack((msk.sum(), (msk & L).sum())).double()
            if first:
                dmax = max(check["max_abs_diff"].values())
                print(f"pac.certificate check: {check['configurations']} configurations x "
                      f"{check['chains_per_configuration']} chains, max |diff| {check['max_abs_diff']}", flush=True)
                if dmax > CHECK_TOL:
                    raise RuntimeError(f"certificate differs from pac.certificate by {dmax}")
        prev_lost = lost
        if a.nack_fallback:                                    # E2-4n: d of slot t + 1
            for key_ in dlast:
                dlast[key_] = torch.where(lost[key_], torch.ones_like(dlast[key_]), dlast[key_] + 1.0)
        if cuda:
            torch.cuda.synchronize()
        (t_eval if t >= tmax else t_warm).append(time.time() - ts)
        if t % 10 == 0 or t == a.slots - 1:
            print(f"eval tau_c={a.tau_c} slot {t + 1}/{a.slots} {time.time() - t_start:.0f}s "
                  f"(last slot {t_eval[-1] if t >= tmax else t_warm[-1]:.2f}s)", flush=True)

    n_eval = a.slots - tmax
    slots_total = n * n_eval
    flat = {}
    for key in keys:
        p = "|".join(map(str, key))
        for q, v in pc[key].items():
            flat[f"{p}|chain|{q}"] = v.cpu().numpy()
        for q, v in diag[key].items():
            flat[f"{p}|diag|{q}"] = v.cpu().numpy()
    for key in sg:
        p = "|".join(map(str, key[:4])) + f"|pac|sub_{key[4]}"
        for q, v in sg[key].items():
            flat[f"{p}|{q}"] = v.cpu().numpy()
    nack_block = None
    if a.nack_fallback:                                        # E2-4n: per-chain subgroup arrays of pac_nack
        for key in sgn:
            p = "|".join(map(str, key[:4])) + f"|pac_nack|sub_{key[4]}"
            for q, v in sgn[key].items():
                flat[f"{p}|{q}"] = v.cpu().numpy()
        nack_block = {"rule": "fallback on slots t with t - tau < s (s = last loss of the same (cfg, set) before t), "
                              "i.e. d = t - s <= tau - 1; post = first tau slots after the fallback period "
                              "(tau <= d <= 2 tau - 1); pac_nack = pac with 1 on fallback slots",
                      "afterloss_mask_mismatch": float(nack_mis), "subgroups": {}}
        for key in sgn:
            s_, l_ = (float(x) for x in sgntot[key].cpu())
            nack_block["subgroups"]["|".join(map(str, key[:4])) + f"|{key[4]}"] = {
                "slots": s_, "losses": l_, "slot_frac": s_ / max(n * (a.slots - tmax), 1),
                **pooled(sgn[key], n * (a.slots - tmax))}
    np.savez_compressed(a.out + ".npz", **flat, rbins=RBINS)

    totals = {"|".join(map(str, key)): {"slots": slots_total, "loss": int(round(float(tot_loss[key[:4]])))}
              for key in keys}
    summary = {"|".join(map(str, key)): pooled(pc[key], slots_total) for key in keys}
    sub_summary = {}
    for key in sg:
        s_, l_ = (float(x) for x in sgtot[key].cpu())
        sub_summary["|".join(map(str, key[:4])) + f"|pac|{key[4]}"] = {"slots": s_, "losses": l_,
                                                                      **pooled(sg[key], slots_total)}
    by_method = {}
    for m in meths:
        A = {q: sum(float(pc[b + (m,)][q].sum()) for b in base) for q in pc[keys[0]]}
        by_method[m] = {str(e): {"certified": A[f"n{e}"], "losses": A[f"loss{e}"], "sum_cert": A[f"sumB{e}"]}
                        for e in EPS}
    by_sub = {}
    for g in SUBGROUPS:
        A = {q: sum(float(sg[b + (g,)][q].sum()) for b in base) for q in sg[base[0] + (g,)]}
        by_sub[g] = {"slots": sum(float(sgtot[b + (g,)][0]) for b in base),
                     "losses": sum(float(sgtot[b + (g,)][1]) for b in base),
                     **{str(e): {"certified": A[f"n{e}"], "losses": A[f"loss{e}"], "sum_cert": A[f"sumB{e}"]}
                        for e in EPS}}
    runtime = time.time() - t_start
    timing = {"runtime_s": runtime, "eval_slots": len(t_eval), "warmup_slots": len(t_warm),
              "mean_eval_slot_s": float(np.mean(t_eval)), "median_eval_slot_s": float(np.median(t_eval)),
              "mean_eval_slot_s_excl_first": float(np.mean(t_eval[1:])) if len(t_eval) > 1 else None,
              "mean_warmup_slot_s": float(np.mean(t_warm)) if t_warm else None,
              "path": "reference" if a.reference else "fast", "chunk": a.chunk or "auto",
              "gpu_peak_alloc_GB": torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None,
              "gpu_peak_reserved_GB": torch.cuda.max_memory_reserved() / 2 ** 30 if cuda else None}
    with open(a.out + ".json", "w") as fh:
        json.dump({"experiment": "E2-4 delayed evaluation (e2_delay.py)", "s2": a.s2, "law": F.law, "alpha": al,
                   "beta": be, "tau_c_ms": a.tau_c, "rho": rho, "zmodel": ZMODEL, "chains": n, "slots": a.slots,
                   "eval_slots_per_chain": n_eval, "seed": a.seed, "nodes": Kn, "levels": list(ptab.levels),
                   "eps": EPS, "divs": DIVS, "methods": meths, "taus": taus, "sig_e": ses, "reduced": a.reduced,
                   "cfgs": EVAL_CFGS, "sets": {k: [list(v[0]), v[1]] for k, v in sets.items()},
                   "e2_11": {"tap_noise_eta_m": a.tap_noise,
                             "tap_noise_model": "I_meas = I (1 + nu), nu ~ U[-eta_m, eta_m]; certificates use "
                                                "I_meas / (1 + eta_m)" if a.tap_noise > 0 else None,
                             "sorter_xt_db": a.sorter_xt_db, "sorter_xt_fraction": x_xt,
                             "sorter_xt_model": "true port powers S C, S = (1 - x) I + (x / 2)(shift +1 + shift -1) on "
                                                "the 13 ports; observations and certificates use C"
                             if S_xt is not None else None,
                             **({"tap_noise_cert": {
                                 "theorem": "thm:noisytap (F_theory.tex, F4), E2-11b (preregistration_E2.md, deviation 6)",
                                 "I_minus": "I_meas / (1 + eta_m) (all 8 carriers; GIG posterior cells, masses, tail)",
                                 "Upsilon": ups, "Upsilon_c": 1.0,
                                 "corners": "(x_(j-1), I^-_n / (Upsilon x_j)), n in R",
                                 "error_box_check": box}} if ups is not None and kc == 0 else {}),
                             **({"tap_common": kc,
                                 "tap_common_model": "I_meas = g I (1 + nu), g ~ U[1 - kc, 1 + kc] per slot and chain, "
                                                     "common to all carriers, own generator (seed_int(seed, 1102))",
                                 "tap_noise_cert": {
                                 "theorem": "thm:noisytap (F_theory.tex, F4), E2-11c common-gain variant "
                                            "(preregistration_E2.md, deviation 8)",
                                 "I_minus": "I_meas / ((1 + kc)(1 + eta_m)) (all 8 carriers; GIG posterior cells, masses, "
                                            "tail)",
                                 "Upsilon": ups, "Upsilon_c": ups_c,
                                 "corners": "(x_(j-1), I^-_n / (Upsilon x_j)), n in R (Upsilon_c not in the corners: "
                                            "Lemma coupling)",
                                 "error_box_check": box}} if kc > 0 else {})},
                   "pac_table": meta_view(a.pac, pmeta), "pac_mismatch_table": meta_view(a.pac_mismatch, mmeta),
                   "table_warnings": warns,
                   "subgroups": {"afterloss": "certified slots of pac whose configuration (cfg, set) lost slot t-1",
                                 "lowbin": f"certified slots of pac with bin index < {b10} (bins whose pilot quantile "
                                           f"range lies below {LOWBIN_Q}; QB[{b10}] = {LOWBIN_Q})",
                                 "deepfade": f"certified slots of pac whose GIG posterior mode of ln X_(t-tau) (all 8 "
                                             f"carriers, powers used by the certificate) is below ln F_X^-1({DEEP_Q}) "
                                             f"= {q01:.6f}",
                                 "b10": b10, "lnX_q01": q01},
                   "check_vs_pac_certificate": check, "nonpositive_or_nonfinite_delta2": float(nbad),
                   **({"geometry_stat": {"stat": a.stat, "definition": "f~ = min_{n in R} delta_n^2(C_hat) / "
                                         "||c_hat_n||^2 (scale-free; E2-11c, preregistration_E2.md deviation 7)",
                                         "table_stat": ptab.stat,
                                         "nonpositive_or_nonfinite_scalefree_extra": float(nbad_s)}} if sfree else {}),
                   **({"geometry_stat": {"stat": a.stat, "definition": "f^m = min_{n in R} delta_n^2(C_hat) "
                                         "(I_n / I^-_n)^2 = min_n delta_n^2(G_hat diag(I^-)^-1), I^- as in the posterior "
                                         "(E2-11d, preregistration_E2.md deviation 9)",
                                         "table_stat": ptab.stat,
                                         "table_box": {k_: float(ptab.d[k_]) for k_ in ("ups", "ups_c", "J", "edge_step")
                                                       if k_ in ptab.d},
                                         "reading": "box-robust table (Theorem S4)" if a.stat == "robust" else
                                                    "exact-power table (invalid; negative control)"}} if meas else {}),
                   **({"snr_off_override": snr_off} if snr_off else {}),
                   **({"e2_14_misspecification": {
                       "cert_alpha_scale": a.cert_alpha_scale, "cert_beta_scale": a.cert_beta_scale,
                       "cert_alpha": al_c, "cert_beta": be_c, "data_alpha": al, "data_beta": be,
                       "table_se_scale": a.table_se_scale,
                       "table_sig_e": {str(x): tse(x) for x in ses},
                       "subgroups": "defined with the true law (deepfade) and the table's bins (lowbin)"}}
                      if mis_ab or a.table_se_scale != 1.0 else {}),
                   **({"lowbin_b10_coarse": b10, "lowbin_level": float(qb[b10])}
                      if len(qb) != len(pm.QB) else {}),
                   **({"e2_4n_nack": nack_block} if nack_block is not None else {}),
                   **({"only": {"cfg": a.only_cfg, "set": a.only_set, "tau": a.only_tau}}
                      if (a.only_cfg, a.only_set, a.only_tau) != (None, None, None) else {}),
                   "timing": timing, "totals": totals, "by_method": by_method, "by_subgroup": by_sub,
                   "summary": summary, "subgroup_summary": sub_summary}, fh, indent=1)
    print("pooled over configurations (certified, losses, sum of certificates):", flush=True)
    for m, r in by_method.items():
        print(f"  {m:13s} " + "  ".join(f"eps={e}: {r[str(e)]['certified']:.0f} {r[str(e)]['losses']:.0f} "
                                        f"{r[str(e)]['sum_cert']:.3g}" for e in EPS), flush=True)
    for g, r in by_sub.items():
        print(f"  pac|{g:9s} slots {r['slots']:.0f} losses {r['losses']:.0f}  " +
              "  ".join(f"eps={e}: {r[str(e)]['certified']:.0f} {r[str(e)]['losses']:.0f} {r[str(e)]['sum_cert']:.3g}"
                        for e in EPS), flush=True)
    if nack_block is not None:
        print(f"  E2-4n afterloss-mask mismatches {nack_block['afterloss_mask_mismatch']:.0f}", flush=True)
        for k_, r in nack_block["subgroups"].items():
            print(f"  nack {k_:38s} slots {r['slots']:.0f} losses {r['losses']:.0f}  " +
                  "  ".join(f"eps={e}: {r[str(e)]['certified']:.0f} {r[str(e)]['losses']:.0f} "
                            f"{r[str(e)]['sum_cert']:.3g}" for e in EPS), flush=True)
    peak = timing["gpu_peak_alloc_GB"]
    print(f"done {runtime:.0f}s; mean evaluated slot {timing['mean_eval_slot_s']:.2f}s; "
          f"GPU peak allocated {peak:.2f} GB" if peak is not None else f"done {runtime:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--tau_c", type=float, required=True)
    ap.add_argument("--chains", type=int, default=4000)
    ap.add_argument("--slots", type=int, default=250)
    ap.add_argument("--seed", type=int, default=12401)
    ap.add_argument("--pac", required=True, help="PAC table npz (pac.py calib)")
    ap.add_argument("--pac_mismatch", default=None, help="PAC table of another coherence time (negative control)")
    ap.add_argument("--chunk", type=int, default=0,
                    help="chains per scintillation-bound call; 0 = automatic (fast path: 400 for |R| = 2, 200 for "
                         f"|R| = 4; reference path: {REF_CHUNK})")
    ap.add_argument("--reference", action="store_true", help="Btil with ac.strat_levels (slow reference path)")
    ap.add_argument("--tap_noise", type=float, default=0.0,
                    help="E2-11: relative power-tap error eta_m (I_meas = I (1 + U[-eta_m, eta_m]); certificates use "
                         "I_meas / (1 + eta_m)); 0 = off")
    ap.add_argument("--tap_noise_cert", action="store_true",
                    help="E2-11b (with --tap_noise): certificate of thm:noisytap, posterior from I^- = I_meas / "
                         "(1 + eta_m), protected corners I^-_n / (Upsilon x_j), Upsilon = (1 + eta_m) / (1 - eta_m)")
    ap.add_argument("--tap_common", type=float, default=0.0,
                    help="E2-11c (with --tap_noise_cert): common gain g ~ U[1 - kc, 1 + kc] per slot and chain; "
                         "I^- = I_meas / ((1 + kc)(1 + eta_m)), Upsilon_c = (1 + kc) / (1 - kc); 0 = off")
    ap.add_argument("--snr_off", default="", help="E2-11d: override SNR offsets, e.g. T8R11=-20,T6R11=-25")
    ap.add_argument("--stat", choices=pm.STATS + ("measured",), default="abs",
                    help="geometry statistic of the PAC methods (E2-11c: scalefree; the table must match)")
    ap.add_argument("--sorter_xt_db", type=float, default=None,
                    help="E2-11: fixed nearest-neighbour sorter crosstalk (dB, e.g. -20) on the true channel only")
    ap.add_argument("--cert_alpha_scale", type=float, default=1.0,
                    help="E2-14: certificates use alpha x this (data keep the true alpha); 1.0 = unchanged")
    ap.add_argument("--cert_beta_scale", type=float, default=1.0,
                    help="E2-14: certificates use beta x this (data keep the true beta); 1.0 = unchanged")
    ap.add_argument("--table_se_scale", type=float, default=1.0,
                    help="E2-14: read the PAC table at sigma_e x this (observations keep sigma_e); 1.0 = unchanged")
    ap.add_argument("--reduced", action="store_true",
                    help="reduced E2-4: pair (-1,+1), tau = 1, sigma_e = 0.01 (E2-8, E2-10, E2-11)")
    ap.add_argument("--nack_fallback", action="store_true",
                    help="E2-4n: add pac_nack (NACK rule: fallback for tau - 1 slots after a loss) and its subgroups")
    ap.add_argument("--only_cfg", default=None, help="E2-4n: evaluate only this configuration (e.g. T6R11)")
    ap.add_argument("--only_set", default=None, help="E2-4n: evaluate only this protected set (e.g. '(-1,+1)')")
    ap.add_argument("--only_tau", type=int, default=None, help="E2-4n: evaluate only this lag (e.g. 5)")
    ap.add_argument("--out", required=True)
    evaluate(ap.parse_args())
