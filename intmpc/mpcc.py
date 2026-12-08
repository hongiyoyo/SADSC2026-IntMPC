"""MPCC planner (§9, §10, D-11, D-12, D-13) with CasADi + IPOPT.

Decision variables: inputs u_0..u_{N-1} = [ua, ud] and states s_1..s_N = [x, y, psi, v, lam]
(s_0 is a parameter). Constraints (g blocks, in this order):
  dyn   s_{k+1} = F(s_k, u_k), lam_{k+1} = lam_k + v_k dt          k = 0..N-1   (5 each)
  ay    |v_k^2 sin(beta(u_k)) / lr| <= ay_max                       k = 0..N-1
  road  3 discs: e_lo(lam_c) <= e_c <= e_hi(lam_c)   (D-11)         k = 1..N     (6 each)
  coll  3 discs x m obstacles, ellipse value >= 1 + margin          k = 1..N     (eval only)
        (coll_shape="discs": 3 x 3 disc pairs per obstacle, |c_av - c_tv|^2 / (2r)^2 >= 1 + margin)
        D-25: margin = coll_margin at k >= 2 (k = 1 position is fixed by s_0 under Forward Euler)
Constraints at k = 0 depend only on parameters; they are checked before the solve.
Experiment (cfg.soft_road / soft_coll, default off): slack variables appended to the decision vector
(road: 1 per stage, coll: 1 per stage x TV), cost slack_l1 * sum + slack_l2 * sum of squares, and the
matching k = 0 check is skipped. A solve with an active slack returns reason "ok_soft".

Reference path inside the NLP (cfg.path_mode):
  "poly"     quintic x_r(lam), y_r(lam) fitted to the path on lam_0 + poly_window at every solve
             (coefficients are NLP parameters; plain SX, fast Hessians)
  "bspline"  CasADi bspline tables of the whole path (exact, slower Hessians)
Disc contour offsets use the tangent line at lam_k (geometry.RefPath.disc_lam_e); the D-11
tables are eroded by road_margin to cover both approximations.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import casadi as ca
import numpy as np

from .config import EnvConfig
from .geometry import RefPath
from .vehicle import bicycle_step_sym

COLL_MARGIN_NLP = 2.0   # NLP lower bound 1 + 2*tol_coll so that the 1 + tol_coll check passes


@dataclass
class PlanResult:
    feasible: bool
    u0: np.ndarray
    reason: str                       # "ok" or the fallback reason
    solve_time: float                 # wall clock incl. checks [s]
    status: str = ""
    iters: int = 0
    n_obs: int = 0
    plan: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))


class MPCC:
    def __init__(self, cfg: EnvConfig, path: RefPath, collision: bool):
        self.cfg, self.path, self.collision = cfg, path, collision
        g = [path.lam]
        self.f_lo = ca.interpolant("elo", "linear", g, path.e_lo)
        self.f_hi = ca.interpolant("ehi", "linear", g, path.e_hi)
        self.poly = cfg.path_mode == "poly"
        if self.poly:
            a, b = cfg.poly_window
            self.fit_t = np.linspace(a, b, int(round(4 * (b - a))) + 1)
            A = np.vander(self.fit_t, cfg.poly_degree + 1, increasing=True)
            self.fit_pinv = np.linalg.pinv(A)
            self.n_path = 2 * (cfg.poly_degree + 1)
        else:
            self.f_xr = ca.interpolant("xr", "bspline", g, path.xr)
            self.f_yr = ca.interpolant("yr", "bspline", g, path.yr)
            self.f_c = ca.interpolant("cr", "bspline", g, path.cos)
            self.f_s = ca.interpolant("sr", "bspline", g, path.sin)
            self.n_path = 0
        self._solvers = {}
        self.prev = None                                  # warm start (U, X): last solution or D-22 iterate
        self.last_ok, self.n_fail = None, 0               # D-24: last verified plan, failures since
        s, lam = ca.SX.sym("s", 4), ca.SX.sym("lam")
        pp, l0 = ca.SX.sym("pp", self.n_path), ca.SX.sym("l0")
        o = ca.SX.sym("o", 4)
        self.road_fun = ca.Function("road", [s, lam, l0, pp], [self._road(s, lam, l0, pp)])
        self.coll_fun = ca.Function("coll", [s, o], [self._coll(s, o, 0)])

    # --- symbolic pieces ---------------------------------------------------------------------
    def _clamp(self, lam):
        return ca.fmin(ca.fmax(lam, 0.0), self.path.length)

    def _ref(self, lam, lam0, pp):
        """(x_r, y_r, cos, sin) at lam."""
        if not self.poly:
            lam = self._clamp(lam)
            return self.f_xr(lam), self.f_yr(lam), self.f_c(lam), self.f_s(lam)
        d = self.cfg.poly_degree
        cx, cy = pp[:d + 1], pp[d + 1:]
        t = lam - lam0
        x, y, dx, dy = cx[d], cy[d], d * cx[d], d * cy[d]
        for i in range(d - 1, -1, -1):                    # Horner
            x, y = x * t + cx[i], y * t + cy[i]
            if i >= 1:
                dx, dy = dx * t + i * cx[i], dy * t + i * cy[i]
        nrm = ca.sqrt(dx ** 2 + dy ** 2)
        return x, y, dx / nrm, dy / nrm

    def _road(self, st, lam, lam0, pp, ref=None):
        """D-11: [e_c - e_lo(lam_c), e_hi(lam_c) - e_c] for the 3 discs (all >= 0 when feasible)."""
        xr, yr, c, s = ref if ref is not None else self._ref(lam, lam0, pp)
        out = []
        for off in self.cfg.disc_offsets:
            dx = st[0] + off * ca.cos(st[2]) - xr
            dy = st[1] + off * ca.sin(st[2]) - yr
            lc = self._clamp(lam + c * dx + s * dy)
            ec = -s * dx + c * dy
            out += [ec - self.f_lo(lc), self.f_hi(lc) - ec]
        return ca.vertcat(*out)

    def _coll(self, st, ob, k):
        """§9.3 ellipse values of the 3 AV discs w.r.t. one TV predicted k stages ahead (CV).
        coll_shape="discs" (experiment): TV = 3 discs too, 9 values |c_av - c_tv|^2 / (2 r)^2."""
        cfg = self.cfg
        al, be = cfg.ell_alpha, cfg.ell_beta                        # D-16
        t = k * cfg.dt
        ox, oy = ob[0] + ob[3] * ca.cos(ob[2]) * t, ob[1] + ob[3] * ca.sin(ob[2]) * t
        co, so = ca.cos(ob[2]), ca.sin(ob[2])
        out = []
        if cfg.coll_shape == "discs":
            rr = (2 * cfg.r_disc) ** 2
            for oa in cfg.disc_offsets:
                ax, ay = st[0] + oa * ca.cos(st[2]), st[1] + oa * ca.sin(st[2])
                for ob_ in cfg.disc_offsets:
                    out.append(((ax - ox - ob_ * co) ** 2 + (ay - oy - ob_ * so) ** 2) / rr)
            return ca.vertcat(*out)
        for off in cfg.disc_offsets:
            dx = st[0] + off * ca.cos(st[2]) - ox
            dy = st[1] + off * ca.sin(st[2]) - oy
            d1, d2 = co * dx + so * dy, -so * dx + co * dy
            out.append(d1 ** 2 / al ** 2 + d2 ** 2 / be ** 2)
        return ca.vertcat(*out)

    def _build(self, m):
        cfg, N, npth = self.cfg, self.cfg.horizon_n, self.n_path
        U = ca.SX.sym("U", 2, N)
        X = ca.SX.sym("X", 5, N)
        P = ca.SX.sym("P", 6 + npth + 4 * m)
        s0, lam0, vref, pp = P[0:4], P[4], P[5], P[6:6 + npth]
        ob0 = 6 + npth
        S = [ca.vertcat(s0, lam0)] + [X[:, k] for k in range(N)]
        n_sr = N if cfg.soft_road else 0                  # slack per stage (road), per stage x TV (coll)
        n_sc = N * m if cfg.soft_coll else 0
        SL = ca.SX.sym("SL", n_sr + n_sc)
        J = cfg.slack_l1 * ca.sum1(SL) + cfg.slack_l2 * ca.sumsqr(SL) if n_sr + n_sc else 0
        g_dyn, g_ay, g_road, g_coll = [], [], [], []
        for k in range(N + 1):
            ref = self._ref(S[k][4], lam0, pp)
            xr, yr, c, s = ref
            dx, dy = S[k][0] - xr, S[k][1] - yr
            ec, el = -s * dx + c * dy, c * dx + s * dy
            J += cfg.q_c * ec ** 2 + cfg.q_l * el ** 2 + cfg.q_v * (vref - S[k][3]) ** 2
            if k >= 1:
                rd = self._road(S[k][:4], S[k][4], lam0, pp, ref)
                g_road.append(rd + SL[k - 1] if n_sr else rd)
                for j in range(m):
                    cl = self._coll(S[k][:4], P[ob0 + 4 * j: ob0 + 4 * j + 4], k)
                    g_coll.append(cl + SL[n_sr + (k - 1) * m + j] if n_sc else cl)
        for k in range(N):
            J += cfg.q_a * U[0, k] ** 2 + cfg.q_d * U[1, k] ** 2
            nxt = ca.vertcat(bicycle_step_sym(S[k][:4], U[:, k], cfg), S[k][4] + S[k][3] * cfg.dt)
            g_dyn.append(S[k + 1] - nxt)
            beta = ca.atan(cfg.lr / (cfg.lf + cfg.lr) * ca.tan(U[1, k]))
            g_ay.append(S[k][3] ** 2 * ca.sin(beta) / cfg.lr)
        g = ca.vertcat(*g_dyn, *g_ay, *g_road, *g_coll)
        w = ca.vertcat(ca.vec(U), ca.vec(X), SL)
        npc = 9 if cfg.coll_shape == "discs" else 3                 # collision values per TV and stage
        n_dyn, n_ay, n_road, n_coll = 5 * N, N, 6 * N, npc * N * m
        base = COLL_MARGIN_NLP * cfg.tol_coll
        stage_lb = 1 + np.r_[base, np.full(N - 1, max(base, cfg.coll_margin))]       # D-25, k = 1..N
        lbg = np.r_[np.zeros(n_dyn), -cfg.ay_max * np.ones(n_ay), np.zeros(n_road),
                    np.repeat(stage_lb, npc * m)]
        ubg = np.r_[np.zeros(n_dyn), cfg.ay_max * np.ones(n_ay), np.inf * np.ones(n_road),
                    np.inf * np.ones(n_coll)]
        lbu = np.tile([cfg.ua_min, -cfg.ud_max], N)
        ubu = np.tile([cfg.ua_max, cfg.ud_max], N)
        lbs = np.tile([-np.inf, -np.inf, -np.inf, 0.0, -np.inf], N)
        ubs = np.tile([np.inf, np.inf, np.inf, cfg.v_lim, np.inf], N)
        opts = {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes",
                "ipopt.max_iter": cfg.ipopt_max_iter, "ipopt.max_wall_time": cfg.solver_deadline,
                "ipopt.tol": 1e-6, "ipopt.constr_viol_tol": 1e-6}
        solver = ca.nlpsol(f"mpcc{m}", "ipopt", {"x": w, "p": P, "f": J, "g": g}, opts)
        blocks = np.cumsum([0, n_dyn, n_ay, n_road, n_coll])
        n_sl = n_sr + n_sc
        return dict(solver=solver, lbg=lbg, ubg=ubg, lbx=np.r_[lbu, lbs, np.zeros(n_sl)],
                    ubx=np.r_[ubu, ubs, np.full(n_sl, np.inf)], blocks=blocks, n_sl=n_sl)

    def solver_for(self, m):
        if m not in self._solvers:
            self._solvers[m] = self._build(m)
        return self._solvers[m]

    def path_params(self, lam0):
        """Quintic coefficients of x_r, y_r around lam0 (poly mode), else empty."""
        if not self.poly:
            return np.zeros(0)
        x, y, _ = self.path.at(lam0 + self.fit_t)
        return np.r_[self.fit_pinv @ x, self.fit_pinv @ y]

    # --- initial guess -------------------------------------------------------------------------
    def _guess(self, s0, lam0):
        cfg, N = self.cfg, self.cfg.horizon_n
        if self.prev is not None:                         # shift the previous warm start
            U, X = self.prev
            return np.c_[U[:, 1:], U[:, -1:]], np.c_[X[:, 1:], X[:, -1:]]
        v = max(float(s0[3]), 0.0)
        lam = lam0 + v * cfg.dt * np.arange(1, N + 1)
        xr, yr, th = self.path.at(lam)
        return np.zeros((2, N)), np.vstack([xr, yr, th, np.full(N, v), lam])

    def reset(self):
        self.prev = None
        self.last_ok, self.n_fail = None, 0

    def plan_tail(self):
        """D-24: input of the last verified plan for the current cycle (None once it is used up)."""
        if self.last_ok is None or self.n_fail >= self.cfg.horizon_n:
            return None
        return self.last_ok[:, self.n_fail].copy()

    # --- solve -------------------------------------------------------------------------------
    def solve(self, s0, lam0, vref, obstacles=None):
        """s0 = [x, y, psi, v]; obstacles (m, 4) rows [x, y, heading, v] (ignored if not collision)."""
        cfg, N = self.cfg, self.cfg.horizon_n
        obs = np.zeros((0, 4)) if (obstacles is None or not self.collision) else np.asarray(obstacles)
        m = len(obs)
        S = self.solver_for(m)                            # one-off build, outside the deadline
        t0 = time.perf_counter()
        U0, X0 = self._guess(s0, lam0)

        def fail(reason, status="", iters=0, w=None):
            # D-22: keep a warm start for the next cycle, aligned with this cycle's stages
            # (last IPOPT iterate if a solve ran, else the shifted guess); False -> cold start
            if not cfg.fb_warm_start:
                self.prev = None
            elif w is not None and np.all(np.isfinite(w)):
                self.prev = (w[:2 * N].reshape(2, N, order="F"), w[2 * N:7 * N].reshape(5, N, order="F"))
            else:
                self.prev = (U0, X0)
            self.n_fail += 1
            return PlanResult(False, np.zeros(2), reason, time.perf_counter() - t0, status, iters, m)

        pp = self.path_params(lam0)
        # k = 0 constraints depend on parameters only (§9.2)
        if not cfg.soft_road and float(np.min(self.road_fun(s0, lam0, lam0, pp))) < -cfg.tol_road:
            return fail("k0_road")
        if not cfg.soft_coll and m and min(float(np.min(self.coll_fun(s0, o))) for o in obs) < 1 + cfg.tol_coll:
            return fail("k0_collision")
        p = np.r_[np.asarray(s0, float), lam0, vref, pp, obs.ravel()]
        try:
            sol = S["solver"](x0=np.r_[U0.ravel(order="F"), X0.ravel(order="F"), np.zeros(S["n_sl"])], p=p,
                              lbx=S["lbx"], ubx=S["ubx"], lbg=S["lbg"], ubg=S["ubg"])
        except RuntimeError as e:                         # numerical error inside IPOPT
            return fail("numerical", str(e)[:80])
        st = S["solver"].stats()
        status, iters = st.get("return_status", ""), int(st.get("iter_count", 0))
        w = np.asarray(sol["x"]).ravel()
        gv = np.asarray(sol["g"]).ravel()
        if status in ("Maximum_WallTime_Exceeded", "Maximum_CpuTime_Exceeded"):
            return fail("timeout", status, iters, w)
        if not st.get("success", False):                  # D-13: Succeeded or Acceptable
            return fail("solver", status, iters, w)
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(gv))):
            return fail("nonfinite", status, iters)
        b = S["blocks"]
        if np.max(np.abs(gv[b[0]:b[1]])) > cfg.tol_dyn:                       # D-12
            return fail("check_dyn", status, iters, w)
        if np.min(gv[b[2]:b[3]]) < -cfg.tol_road:
            return fail("check_road", status, iters, w)
        if m and np.min(gv[b[3]:b[4]]) < 1 + cfg.tol_coll:
            return fail("check_collision", status, iters, w)
        if time.perf_counter() - t0 > cfg.solver_deadline:                   # §10 deadline
            return fail("deadline", status, iters, w)
        U = w[:2 * N].reshape(2, N, order="F")
        X = w[2 * N:7 * N].reshape(5, N, order="F")
        self.prev = (U, X)
        self.last_ok, self.n_fail = U, 0
        u0 = np.clip(U[:, 0], [cfg.ua_min, -cfg.ud_max], [cfg.ua_max, cfg.ud_max])
        plan = np.vstack([np.r_[s0, lam0], X.T])
        reason = "ok_soft" if S["n_sl"] and float(np.max(w[7 * N:])) > 1e-4 else "ok"     # a slack is active
        return PlanResult(True, u0, reason, time.perf_counter() - t0, status, iters, m, plan)
