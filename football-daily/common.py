"""Shared helpers: score matrices, market-implied goal rates, sequential team features, name matching."""
import itertools, re, unicodedata, difflib
import numpy as np
from scipy.stats import poisson

MAXG = 10
RHO = -0.05  # Dixon-Coles low-score dependence


def score_matrix(lh, la, rho=RHO, maxg=MAXG):
    """lh, la arrays (n,) -> (n, maxg+1, maxg+1) DC-adjusted score probabilities."""
    lh = np.atleast_1d(lh).astype(float); la = np.atleast_1d(la).astype(float)
    g = np.arange(maxg + 1)
    ph = poisson.pmf(g[None, :], lh[:, None]); pa = poisson.pmf(g[None, :], la[:, None])
    S = ph[:, :, None] * pa[:, None, :]
    S[:, 0, 0] *= 1 - lh * la * rho
    S[:, 0, 1] *= 1 + lh * rho
    S[:, 1, 0] *= 1 + la * rho
    S[:, 1, 1] *= 1 - rho
    S = np.clip(S, 0, None)
    return S / S.sum(axis=(1, 2), keepdims=True)


GH_X, GH_W = np.polynomial.hermite_e.hermegauss(7)
GH_W = GH_W / GH_W.sum()


def mixed_score_matrix(lh, la, sigma, rho=RHO):
    """Integrate over log-normal uncertainty in each rate (independent); sigma scalar or (n,)."""
    lh = np.atleast_1d(lh).astype(float); la = np.atleast_1d(la).astype(float)
    sigma = np.broadcast_to(np.atleast_1d(sigma).astype(float), lh.shape)
    if np.all(sigma == 0):
        return score_matrix(lh, la, rho)
    out = np.zeros((len(lh), MAXG + 1, MAXG + 1))
    for xi, wi in zip(GH_X, GH_W):
        for xj, wj in zip(GH_X, GH_W):
            fh = np.exp(sigma * xi - sigma ** 2 / 2); fa = np.exp(sigma * xj - sigma ** 2 / 2)
            out += wi * wj * score_matrix(lh * fh, la * fa, rho)
    return out


def implied_probs(odds):
    inv = 1.0 / np.asarray(odds, float)
    return inv / inv.sum(axis=1, keepdims=True)


# ---- market-implied goal rates via grid search
_GRID = np.arange(0.10, 4.61, 0.04)
_LH, _LA = np.meshgrid(_GRID, _GRID, indexing='ij')
_S = score_matrix(_LH.ravel(), _LA.ravel())
_i = np.arange(MAXG + 1)
_DIFF = _i[:, None] - _i[None, :]
_TOT = _i[:, None] + _i[None, :]
_GH = (_S * (_DIFF > 0)).sum(axis=(1, 2)); _GD = (_S * (_DIFF == 0)).sum(axis=(1, 2)); _GA = 1 - _GH - _GD
_GO = (_S * (_TOT > 2)).sum(axis=(1, 2))
_GLH = _LH.ravel(); _GLA = _LA.ravel()


def market_rates(pH, pD, pA, pO=None, prior_total=None):
    """Least-squares match to 1X2 (+ over 2.5) probabilities. Returns (lh, la)."""
    pH, pD, pA = (np.asarray(x, float) for x in (pH, pD, pA))
    n = len(pH)
    pO = np.full(n, np.nan) if pO is None else np.asarray(pO, float)
    pt_all = np.full(n, np.nan) if prior_total is None else np.asarray(prior_total, float)
    lh = np.full(n, np.nan); la = np.full(n, np.nan)
    for s in range(0, n, 400):
        sl = slice(s, s + 400)
        h, d, a, o, pt = pH[sl], pD[sl], pA[sl], pO[sl], pt_all[sl]
        ok = ~np.isnan(h)
        h0, d0, a0 = np.nan_to_num(h), np.nan_to_num(d), np.nan_to_num(a)
        err = (_GH[None] - h0[:, None]) ** 2 + (_GD[None] - d0[:, None]) ** 2 + (_GA[None] - a0[:, None]) ** 2
        has_o = ~np.isnan(o)
        err = err + np.where(has_o[:, None], 1.5 * (_GO[None] - np.nan_to_num(o)[:, None]) ** 2, 0)
        use_pt = (~has_o & ~np.isnan(pt))[:, None]
        err = err + np.where(use_pt, 0.002 * ((_GLH + _GLA)[None] - np.nan_to_num(pt)[:, None]) ** 2, 0)
        k = np.argmin(err, axis=1)
        lh[sl] = np.where(ok, _GLH[k], np.nan); la[sl] = np.where(ok, _GLA[k], np.nan)
    return lh, la


# ---- goal-order tables (1UP / 2UP / 3-in-a-row); every order of the final-score goals equally likely
def sequence_tables(maxg=MAXG):
    keys = ['L1h', 'L1a', 'L2h', 'L2a', 'R3h', 'R3a', 'R3any']
    T = {k: np.zeros((maxg + 1, maxg + 1)) for k in keys}
    for h in range(maxg + 1):
        for a in range(maxg + 1):
            n = h + a
            if n > 14:  # negligible probability mass
                T['L1h'][h, a] = 1.0 if h > a else 0.5; T['L1a'][h, a] = 1.0 if a > h else 0.5
                T['L2h'][h, a] = 1.0 if h > a + 1 else 0.3; T['L2a'][h, a] = 1.0 if a > h + 1 else 0.3
                T['R3h'][h, a] = float(h >= 3); T['R3a'][h, a] = float(a >= 3); T['R3any'][h, a] = 1.0
                continue
            cnt = {k: 0 for k in keys}; tot = 0
            for pos in itertools.combinations(range(n), h):
                ps = set(pos); d = mx = mn = 0; run_t = None; run = 0; r3h = r3a = False
                for i in range(n):
                    t = 'h' if i in ps else 'a'
                    d += 1 if t == 'h' else -1
                    mx = max(mx, d); mn = min(mn, d)
                    run = run + 1 if t == run_t else 1; run_t = t
                    if run >= 3:
                        if t == 'h': r3h = True
                        else: r3a = True
                tot += 1
                cnt['L1h'] += mx >= 1; cnt['L1a'] += mn <= -1
                cnt['L2h'] += mx >= 2; cnt['L2a'] += mn <= -2
                cnt['R3h'] += r3h; cnt['R3a'] += r3a; cnt['R3any'] += (r3h or r3a)
            for k in keys:
                T[k][h, a] = cnt[k] / tot
    return T


SEQ = None


def market_probs(S):
    """S (n, G, G) -> dict of market probability arrays."""
    global SEQ
    if SEQ is None:
        SEQ = sequence_tables()
    i = np.arange(S.shape[1])
    D = i[:, None] - i[None, :]; T = i[:, None] + i[None, :]
    H = i[:, None] + 0 * i[None, :]; A = 0 * i[:, None] + i[None, :]
    P = lambda mask: (S * mask).sum(axis=(1, 2))
    win_h, win_a = (D > 0).astype(float), (D < 0).astype(float)
    m = {}
    m['H_WIN'] = P(win_h); m['A_WIN'] = P(win_a); m['DRAW'] = P(D == 0)
    m['H_1UP'] = P(np.maximum(SEQ['L1h'], win_h)); m['A_1UP'] = P(np.maximum(SEQ['L1a'], win_a))
    m['H_2UP'] = P(np.maximum(SEQ['L2h'], win_h)); m['A_2UP'] = P(np.maximum(SEQ['L2a'], win_a))
    m['R3_ANY'] = P(SEQ['R3any']); m['R3_H'] = P(SEQ['R3h']); m['R3_A'] = P(SEQ['R3a'])
    m['O05'] = P(T >= 1); m['O15'] = P(T >= 2)
    m['H_O05'] = P(H >= 1); m['H_O15'] = P(H >= 2); m['A_O05'] = P(A >= 1); m['A_O15'] = P(A >= 2)
    m['U55'] = P(T <= 5); m['U65'] = P(T <= 6)
    m['U5'] = P(T <= 4); m['U5_PUSH'] = P(T == 5); m['U6'] = P(T <= 5); m['U6_PUSH'] = P(T == 6)
    m['DC1X_1UP'] = P(np.maximum(SEQ['L1h'], (D >= 0).astype(float)))
    m['DCX2_1UP'] = P(np.maximum(SEQ['L1a'], (D <= 0).astype(float)))
    m['DC1X'] = P(D >= 0); m['DCX2'] = P(D <= 0); m['DC12'] = P(D != 0)
    m['HC01_1'] = P(D >= 2); m['HC01_X'] = P(D == 1); m['HC01_2'] = P(D <= 0)
    m['HC02_1'] = P(D >= 3); m['HC02_X'] = P(D == 2); m['HC02_2'] = P(D <= 1)
    m['HC10_1'] = P(D >= 0); m['HC10_X'] = P(D == -1); m['HC10_2'] = P(D <= -2)
    return m


def outcome_flags(hg, ag):
    """Actual outcome per market for backtesting (sequence markets excluded). Returns dict of 0/1 arrays."""
    hg = np.asarray(hg); ag = np.asarray(ag); D = hg - ag; T = hg + ag
    return {'H_WIN': D > 0, 'A_WIN': D < 0, 'O05': T >= 1, 'O15': T >= 2, 'H_O05': hg >= 1, 'H_O15': hg >= 2,
            'A_O05': ag >= 1, 'A_O15': ag >= 2, 'U55': T <= 5, 'U65': T <= 6, 'U5': T <= 4, 'U6': T <= 5,
            'DC1X': D >= 0, 'DCX2': D <= 0, 'HC01_1': D >= 2, 'HC02_2': D <= 1, 'HC10_2': D <= -2,
            'HC01_2': D <= 0, 'HC10_1': D >= 0}


# ---- sequential (pre-match) team features
class LeagueState:
    def __init__(self, k=20.0, hfa=55.0, alpha=0.10):
        self.k, self.hfa, self.alpha = k, hfa, alpha
        self.elo, self.att, self.dfn, self.atth, self.dfh, self.atta, self.dfa, self.n = ({} for _ in range(8))
        self.lg_h = 1.45; self.lg_a = 1.15; self.last_date = None
        self.last = {}; self.h2h = {}  # team -> [(gf, ga)] (last 10); pair -> [(home, hg, ag)]

    def _init_team(self, t):
        if t not in self.elo:
            self.elo[t] = np.mean(list(self.elo.values())) - 40 if len(self.elo) >= 6 else 1500.0
            g = (self.lg_h + self.lg_a) / 2
            self.att[t] = g * 0.9; self.dfn[t] = g * 1.1
            self.atth[t] = self.lg_h * 0.9; self.dfh[t] = self.lg_a * 1.1
            self.atta[t] = self.lg_a * 0.9; self.dfa[t] = self.lg_h * 1.1
            self.n[t] = 0

    def new_season_check(self, date):
        if self.last_date is not None and (date - self.last_date).days > 40 and self.elo:
            mu = np.mean(list(self.elo.values()))
            for t in self.elo:
                self.elo[t] = mu + 0.8 * (self.elo[t] - mu)
        self.last_date = date

    def features(self, h, a, tier):
        self._init_team(h); self._init_team(a)
        g = (self.lg_h + self.lg_a) / 2
        mu = np.mean(list(self.elo.values()))
        f = dict(elo_d=self.elo[h] + self.hfa - self.elo[a], elo_h=self.elo[h] - mu, elo_a=self.elo[a] - mu,
                 h_att=self.att[h] / g, h_def=self.dfn[h] / g, a_att=self.att[a] / g, a_def=self.dfn[a] / g,
                 h_att_h=self.atth[h] / self.lg_h, h_def_h=self.dfh[h] / self.lg_a,
                 a_att_a=self.atta[a] / self.lg_a, a_def_a=self.dfa[a] / self.lg_h,
                 lg_h=self.lg_h, lg_a=self.lg_a, n_h=min(self.n[h], 60), n_a=min(self.n[a], 60), tier=tier)
        hh = self.h2h.get((h, a) if h < a else (a, h), [])[-5:]
        f.update(form_stats(self.last.get(h, []), self.last.get(a, []),
                            [(e[1], e[2]) if e[0] == h else (e[2], e[1]) for e in hh]))
        return f

    def update(self, h, a, hg, ag):
        self._init_team(h); self._init_team(a)
        exp_h = 1 / (1 + 10 ** (-(self.elo[h] + self.hfa - self.elo[a]) / 400))
        res = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        gd = abs(hg - ag); G = 1 if gd <= 1 else (1.5 if gd == 2 else (11 + gd) / 8)
        dlt = self.k * G * (res - exp_h)
        self.elo[h] += dlt; self.elo[a] -= dlt
        al = self.alpha
        self.att[h] += al * (hg - self.att[h]); self.dfn[h] += al * (ag - self.dfn[h])
        self.att[a] += al * (ag - self.att[a]); self.dfn[a] += al * (hg - self.dfn[a])
        self.atth[h] += al * (hg - self.atth[h]); self.dfh[h] += al * (ag - self.dfh[h])
        self.atta[a] += al * (ag - self.atta[a]); self.dfa[a] += al * (hg - self.dfa[a])
        self.lg_h += 0.01 * (hg - self.lg_h); self.lg_a += 0.01 * (ag - self.lg_a)
        self.n[h] += 1; self.n[a] += 1
        self.last.setdefault(h, []).append((hg, ag)); self.last[h] = self.last[h][-10:]
        self.last.setdefault(a, []).append((ag, hg)); self.last[a] = self.last[a][-10:]
        self.h2h.setdefault((h, a) if h < a else (a, h), []).append((h, hg, ag))


def form_stats(h_last, a_last, h2h):
    """h_last / a_last: [(goals for, goals against)] most recent <=10 games of each team; h2h: [(home-team goals, away-team goals)]."""
    def agg(L):
        if not L:
            return np.nan, np.nan, np.nan, 0
        gf = np.array([x[0] for x in L], float); ga = np.array([x[1] for x in L], float)
        pts = np.where(gf > ga, 3, np.where(gf == ga, 1, 0))
        return gf.mean(), ga.mean(), pts.mean(), len(L)
    hgf, hga, hpts, hn = agg(h_last); agf, aga, apts, an = agg(a_last)
    return dict(hgf10=hgf, hga10=hga, hpts10=hpts, hn10=hn, agf10=agf, aga10=aga, apts10=apts, an10=an,
                h2h_n=len(h2h), h2h_hg=np.mean([x[0] for x in h2h]) if h2h else np.nan,
                h2h_ag=np.mean([x[1] for x in h2h]) if h2h else np.nan)


def form_rates(df, k_h2h=10.0):
    """'Form & H2H' expected goals from last-10 averages (shrunk to league level), pulled towards the last-5 H2H scoring."""
    lg_h = df['lg_h'].values.astype(float); lg_a = df['lg_a'].values.astype(float); g = (lg_h + lg_a) / 2
    sh = lambda m, n: (np.nan_to_num(m * n) + 3 * g) / (n + 3)
    hn = df['hn10'].values.astype(float); an = df['an10'].values.astype(float)
    lh = lg_h * sh(df['hgf10'].values, hn) / g * sh(df['aga10'].values, an) / g
    la = lg_a * sh(df['agf10'].values, an) / g * sh(df['hga10'].values, hn) / g
    n2 = df['h2h_n'].values.astype(float); w = n2 / (n2 + k_h2h)
    lh = (1 - w) * lh + w * np.nan_to_num(df['h2h_hg'].values.astype(float))
    la = (1 - w) * la + w * np.nan_to_num(df['h2h_ag'].values.astype(float))
    return np.clip(lh, 0.15, 4.5), np.clip(la, 0.15, 4.5)


TIER = {'E0': 1, 'D1': 1, 'I1': 1, 'SP1': 1, 'F1': 1, 'T1': 1, 'NOR': 1, 'SWE': 1, 'DNK': 1,
        'E1': 2, 'D2': 2, 'I2': 2, 'SP2': 2, 'F2': 2, 'E2': 3, 'SWE2': 2, 'DEN2': 2, 'TUR2': 2,
        'GER3': 3, 'ITA3A': 3, 'ITA3B': 3, 'ITA3C': 3, 'ESP3A': 3, 'ESP3B': 3, 'FRA3': 3, 'POR3B': 3, 'TAN1': 2,
        'POR2': 2, 'NOR2': 2, 'TUR3W': 3, 'TUR3R': 3, 'SC0': 1}

# ---- name matching
STOP = {'fc', 'afc', 'cf', 'sc', 'sk', 'fk', 'if', 'bk', 'club', 'de', 'cd', 'ud', 'sd', 'ac', 'as', 'us', 'ss',
        'calcio', 'town', 'city', 'united', 'utd', '1907', '1909', '04', 'vfb', 'vfl', 'tsg', 'sv', 'boldklub'}


def norm(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()
    s = s.replace('oe', 'o').replace('ae', 'a').replace('aa', 'a').replace("'", '')
    return ' '.join(t for t in re.split(r'[^a-z0-9]+', s) if t and t not in STOP)


def sim(a, b):
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return 0.0
    r = difflib.SequenceMatcher(None, na, nb).ratio()
    ta, tb = set(na.split()), set(nb.split())
    if ta & tb:
        r = max(r, 0.75 + 0.25 * len(ta & tb) / max(len(ta), len(tb)))
    if na in nb or nb in na:
        r = max(r, 0.85)
    return r
