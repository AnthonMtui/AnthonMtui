"""Daily check: W/D/L, 3-in-a-row No, Over 1.5-4.5, Under 4.5, no 1st-half sub (top leagues), no substitute goal (top leagues),
weak-team handicap 2:0 / 3:0, 1st-half cards Under 1.5, shots on target 10.5 Under/Over pick (top + 2nd tiers), discipline / suspension flags.
Writes Version 1 (full grid, like before) and Version 2 (my selections per market)."""
import sys, os, json, re, glob, datetime
import numpy as np, pandas as pd
from scipy.stats import nbinom
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

WORK = sys.argv[1]; OUT1 = sys.argv[2]; OUT2 = sys.argv[3]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import score_matrix, mixed_score_matrix, market_probs, form_stats, form_rates, sim, implied_probs  # noqa
D = WORK
FX = json.load(open(os.path.join(D, 'fixtures.json')))
EAT = datetime.timezone(datetime.timedelta(hours=3))
TODAY = datetime.datetime.now(EAT).strftime('%Y%m%d')
TITLE = datetime.datetime.now(EAT).strftime('%A %d %B %Y')
SOT_LINE = 10  # main shots-on-target line is 10.5 (person's request, 26 Dec): Under = 10 or fewer
SOT_INFL_U, SOT_INFL_O = 1.15, 1.0  # miss-chance multipliers; 26-Dec walk-forward (320 games): Under 80-88% band was 83.1% predicted vs 80.0% actual


def load(sub, eid):
    p = os.path.join(D, sub, f'{eid}.json')
    try:
        return json.load(open(p)) if os.path.getsize(p) > 60 else None
    except Exception:
        return None


rows = []
for f in glob.glob(os.path.join(D, 'ls', 'st_*.json')):
    key = os.path.basename(f)[3:-5]
    try:
        d = json.load(open(f))
    except Exception:
        continue
    for s in d.get('Stages', []):
        for e in s.get('Events', []):
            if e.get('Eps') not in ('FT', 'AET', 'AP'):
                continue
            m = dict(key=key, eid=e['Eid'], date=str(e['Esd'])[:8], home=e['T1'][0]['Nm'], away=e['T2'][0]['Nm'], hg=int(e['Tr1']), ag=int(e['Tr2']))
            inc, lu, st = load('inc', e['Eid']), load('lu', e['Eid']), load('stat', e['Eid'])
            scorers = []
            if inc and inc.get('Incs') is not None:
                I = inc['Incs']
                m['has_cards'] = int(any(x.get('IT') in (43, 44, 45) for h_ in I.values() for x in h_))
                m['c1h'] = sum(1 for x in I.get('1', []) if x.get('IT') in (43, 44, 45))
                m['reds_h'] = [x.get('Pn', '?') for h_ in I.values() for x in h_ if x.get('IT') in (44, 45) and x.get('Nm') == 1]
                m['reds_a'] = [x.get('Pn', '?') for h_ in I.values() for x in h_ if x.get('IT') in (44, 45) and x.get('Nm') == 2]
                prev = [0, 0]
                for half in ('1', '2'):
                    for x in sorted(I.get(half, []), key=lambda x: (x.get('Min', 0), x.get('Sor', 0))):
                        sc = x.get('Sc')
                        if sc and list(sc) != prev and sum(sc) == sum(prev) + 1:
                            cand = [y for y in [x] + x.get('Incs', []) if y.get('IT') in (36, 37, 38) and y.get('Sc') == sc] or [x]
                            scorers.append((str(cand[0].get('ID') or cand[0].get('Aid')), x.get('Min', 0), cand[0].get('IT')))
                            prev = list(sc)
            if lu and lu.get('Subs'):
                subs_in = {str(s_.get('ID') or s_.get('Aid')): s_.get('Min', 99) for h_ in lu['Subs'].values() for s_ in h_ if s_.get('IT') == 5}
                m['sub1h'] = sum(1 for s_ in lu['Subs'].get('1', []) if s_.get('IT') == 5)
                if 'c1h' in m:
                    m['subgoal'] = int(any(p in subs_in and subs_in[p] <= mn and it != 39 for p, mn, it in scorers))
            if st and st.get('Stat'):
                S_ = {t.get('Tnb'): t for t in st['Stat']}
                if 1 in S_ and 2 in S_ and 'Shon' in S_[1] and 'Shon' in S_[2]:
                    m['sot_h'], m['sot_a'] = S_[1]['Shon'], S_[2]['Shon']
            rows.append(m)
MD = pd.DataFrame(rows).drop_duplicates('eid')
for c in ['has_cards', 'c1h', 'sub1h', 'subgoal', 'sot_h', 'sot_a', 'reds_h', 'reds_a']:
    if c not in MD:
        MD[c] = np.nan
print('history', len(MD), '| incidents', int(MD['c1h'].notna().sum()), '| lineups', int(MD['sub1h'].notna().sum()), '| shots', int(MD['sot_h'].notna().sum()))


def comp(key):
    g = MD[MD['key'] == key]
    r = dict(n=len(g), lg_h=g['hg'].mean() if len(g) >= 10 else 1.4, lg_a=g['ag'].mean() if len(g) >= 10 else 1.1)
    gi = g.dropna(subset=['c1h']); r['card_cov'] = float(gi['has_cards'].mean()) if len(gi) else 0.0
    gi = gi[gi['has_cards'] == 1] if r['card_cov'] >= 0.9 else gi.iloc[0:0]
    r['n_c1'] = len(gi); r['c1u15'] = float(((gi['c1h'] <= 1).sum() + 10 * 0.55) / (len(gi) + 10)) if len(gi) >= 20 else np.nan
    gs = g.dropna(subset=['sub1h']); r['n_sub'] = len(gs)
    raw = ((gs['sub1h'] == 0).sum() + 12 * 0.789) / (len(gs) + 12) if len(gs) >= 20 else np.nan
    r['no1h'] = float(1 - (1 - raw) * 1.3) if not np.isnan(raw) else np.nan
    gg = g.dropna(subset=['subgoal']); r['n_sg'] = len(gg)
    r['sgno'] = float(((gg['subgoal'] == 0).sum() + 12 * 0.62) / (len(gg) + 12)) if len(gg) >= 20 else np.nan
    gt = g.dropna(subset=['sot_h']); r['n_sot'] = len(gt); r['gt'] = gt
    if len(gt) >= 20:
        tot = gt['sot_h'] + gt['sot_a']; mu, var = tot.mean(), tot.var()
        r.update(s_h=gt['sot_h'].mean(), s_a=gt['sot_a'].mean(), s_disp=float(np.clip(mu ** 2 / max(var - mu, 1e-3), 3, 200)) if var > mu else 200.0,
                 s_emp=float((tot <= 13).mean()), s_tot=tot.values)
    return r, g


def team_sot(gt, team, prior, k=10):
    hm = gt[gt['home'] == team]; aw = gt[gt['away'] == team]
    L = sorted([(x.date, x.sot_h, x.sot_a) for x in hm.itertuples()] + [(x.date, x.sot_a, x.sot_h) for x in aw.itertuples()])[-10:]
    return (sum(x[1] for x in L) + k * prior) / (len(L) + k), (sum(x[2] for x in L) + k * prior) / (len(L) + k), len(L)


def discipline(g, team):
    tm = g[(g['home'] == team) | (g['away'] == team)].sort_values('date')
    if not len(tm) or not isinstance(tm.iloc[-1]['reds_h'], list):
        return ''
    last = tm.iloc[-1]
    reds = last['reds_h'] if last['home'] == team else last['reds_a']
    return f"{team}: red card in last match ({', '.join(reds)}) - likely suspended" if reds else ''


def am2dec(s):
    try:
        v = float(str(s).replace('+', ''))
    except Exception:
        return np.nan
    return 1 + v / 100 if v > 0 else 1 + 100 / abs(v)


ODDS = []
for f in glob.glob(os.path.join(D, 'espn', '*.json')):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    for e in d.get('events', []):
        c = e['competitions'][0]; o = (c.get('odds') or [None])[0]
        if not o or not o.get('moneyline'):
            continue
        ml = o['moneyline']; t = {x['homeAway']: x['team']['displayName'] for x in c['competitors']}
        dec = [am2dec(((ml.get(k) or {}).get('close') or {}).get('odds')) for k in ('home', 'draw', 'away')]
        tot = o.get('total') or {}; ov = ((tot.get('over') or {}).get('close') or {}); un = ((tot.get('under') or {}).get('close') or {})
        line = re.sub('[^0-9.]', '', str(ov.get('line', '')))
        ODDS.append(dict(home=t.get('home'), away=t.get('away'), dec=dec, line=float(line) if line else np.nan, over=am2dec(ov.get('odds')), under=am2dec(un.get('odds'))))
_G = np.arange(0.10, 5.01, 0.04); LH, LA = np.meshgrid(_G, _G, indexing='ij'); LH = LH.ravel(); LA = LA.ravel()
SG = score_matrix(LH, LA); ii = np.arange(SG.shape[1]); DIF = ii[:, None] - ii[None, :]; TOT = ii[:, None] + ii[None, :]
GH = (SG * (DIF > 0)).sum((1, 2)); GD = (SG * (DIF == 0)).sum((1, 2)); GA = 1 - GH - GD


def market_lambda(o):
    p = implied_probs(np.array([o['dec']]))[0]
    err = (GH - p[0]) ** 2 + (GD - p[1]) ** 2 + (GA - p[2]) ** 2
    if not (np.isnan(o['line']) or np.isnan(o['over']) or np.isnan(o['under'])):
        po = implied_probs(np.array([[o['over'], o['under']]]))[0][0]
        pov = (SG * (TOT > o['line'])).sum((1, 2))
        if float(o['line']).is_integer():
            pov = pov / np.clip(1 - (SG * (TOT == o['line'])).sum((1, 2)), 1e-6, None)
        err = err + 1.5 * (pov - po) ** 2
    k = int(np.argmin(err)); return float(LH[k]), float(LA[k])


def form_page(eid):
    try:
        h = open(os.path.join(D, 'h2h_html', f'{eid}.html'), encoding='utf-8', errors='ignore').read()
        hh = json.loads(re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', h, re.S).group(1))['props']['pageProps']['initialEventData']['event'].get('headToHead') or {}
    except Exception:
        hh = {}
    def evs(k):
        L = []
        for g in hh.get(k) or []:
            for e in g['events']:
                try:
                    L.append(dict(date=e['startDateTimeString'][:8], home=e['homeName'], away=e['awayName'], hs=int(e['homeScore']), as_=int(e['awayScore'])))
                except Exception:
                    pass
        return sorted(L, key=lambda x: x['date'], reverse=True)
    return evs('home')[:10], evs('away')[:10], evs('h2h')[:5]


res = lambda gf, ga: 'W' if gf > ga else ('D' if gf == ga else 'L')
cut = (datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=3))) + datetime.timedelta(minutes=20)).strftime('%Y%m%d%H%M%S')


def verdict(p, good, ok, low=False, support=None, sup_min=0.75):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return 'N/A'
    if low:
        good, ok = good + 0.03, ok + 0.03
    v = 'GOOD' if p >= good else ('OK' if p >= ok else 'AVOID')
    if v != 'AVOID' and support is not None and support[1] >= 10 and support[0] / support[1] < sup_min:
        v = 'OK' if v == 'GOOD' else 'AVOID'
    return v


CACHE = {}; OUT = []
for f in FX:
    if f['ko'] <= cut:
        continue
    key = f"{f['ccd']}_{f['stage']}"
    if key not in CACHE:
        CACHE[key] = comp(key)
    cr, g = CACHE[key]
    H, A = f['home'], f['away']
    hl_, al_, h2_ = form_page(f['eid'])
    pp = lambda L, team: [(e['hs'], e['as_']) if e['home'] == team else (e['as_'], e['hs']) for e in L]
    hl, al = pp(hl_, H), pp(al_, A)
    h2 = [(e['hs'], e['as_']) if e['home'] == H else (e['as_'], e['hs']) for e in h2_]
    best, bs = None, 0
    for o in ODDS:
        s_ = sim(o['home'], H) + sim(o['away'], A)
        if s_ > bs:
            best, bs = o, s_
    if best is not None and bs >= 1.3 and not any(np.isnan(best['dec'])):
        lh, la = market_lambda(best); sig = 0.0; q = 'High'; odds = best['dec']
    else:
        st_ = form_stats(hl, al, h2); st_.update(lg_h=cr['lg_h'], lg_a=cr['lg_a'])
        a, b = form_rates(pd.DataFrame([st_]), 5.0); lh, la = float(a[0]), float(b[0]); sig = 0.25; q = 'Low'; odds = [np.nan] * 3
    S = mixed_score_matrix(np.array([lh]), np.array([la]), sig)[0]; mp = {k: float(v[0]) for k, v in market_probs(S[None]).items()}
    Tm = ii[:, None] + ii[None, :]; Dm = ii[:, None] - ii[None, :]
    ov = {l: float((S * (Tm > l)).sum()) for l in (1.5, 2.5, 3.5, 4.5)}
    fav_h = mp['H_WIN'] >= mp['A_WIN']; fav, weak = (H, A) if fav_h else (A, H)
    marg = Dm if fav_h else -Dm
    w2 = float((S * (marg <= 1)).sum()); w3 = float((S * (marg <= 2)).sum()); fav_p = max(mp['H_WIN'], mp['A_WIN'])
    sot_side, p_sot = '-', np.nan; sot_note = 'no shots data'; sot_over = {l: np.nan for l in (6.5, 7.5, 8.5, 9.5)}
    if f['grp'] in ('TOP', 'T2', 'SHOTS') and cr.get('s_h') is not None:
        gm = (cr['s_h'] + cr['s_a']) / 2
        hf, ha, nh = team_sot(cr['gt'], H, gm); af, aa, na = team_sot(cr['gt'], A, gm)
        mu = cr['s_h'] * (hf / gm) * (aa / gm) + cr['s_a'] * (af / gm) * (ha / gm)
        # main shots line 10.5: Under = 10 or fewer. Pick the likelier side; its miss chance is raised per the backtest.
        pu = 0.7 * float(nbinom.cdf(SOT_LINE, cr['s_disp'], cr['s_disp'] / (cr['s_disp'] + mu))) + 0.3 * float((cr['s_tot'] <= SOT_LINE).mean())
        k = 1 + (SOT_INFL_U - 1) * min(1.0, max(0.0, pu - 0.6) / 0.2)  # margin ramps in from 60% to full at 80%+
        sot_side, p_sot = ('Under', 1 - (1 - pu) * k) if pu >= 0.5 else ('Over', 1 - pu * SOT_INFL_O)
        if p_sot < 0.55: sot_side = f'Coin flip (lean {sot_side})'
        sot_note = f'expected shots on target {mu:.1f}'
        for line, infl in ((6.5, 1.15), (7.5, 1.25), (8.5, 1.25), (9.5, 1.25)):  # miss chance raised per backtest (8,504 matches)
            pm = 1 - float(nbinom.cdf(int(line), cr['s_disp'], cr['s_disp'] / (cr['s_disp'] + mu)))
            raw = 0.7 * pm + 0.3 * float((cr['s_tot'] > line).mean())
            sot_over[line] = 1 - (1 - raw) * infl
    top = f['grp'] in ('TOP', 'T2')  # tier 1-2 of ENG/ESP/GER/ITA/FRA/NED (incl. Championship) + England League One
    news = '; '.join(x for x in (discipline(g, H), discipline(g, A)) if x)
    n10 = len(hl) + len(al)
    chk = lambda fn: (sum(bool(fn(a, b)) for a, b in hl + al), n10)
    side = max([('H', mp['H_WIN']), ('D', mp['DRAW']), ('A', mp['A_WIN'])], key=lambda x: x[1])
    sup = None
    if side[0] == 'H':
        sup = (sum(res(a, b) == 'W' for a, b in hl) + sum(res(a, b) != 'W' for a, b in al), n10); sel = f'{H} to win'
    elif side[0] == 'A':
        sup = (sum(res(a, b) == 'W' for a, b in al) + sum(res(a, b) != 'W' for a, b in hl), n10); sel = f'{A} to win'
    else:
        sel = 'Draw'
    low = q == 'Low'
    v1 = 'AVOID' if side[0] == 'D' else verdict(side[1], 0.65, 0.55, low, sup, 0.6)
    pick_team = H if side[0] == 'H' else A
    if v1 in ('GOOD', 'OK') and news and pick_team + ':' in news:
        v1 = 'OK' if v1 == 'GOOD' else 'AVOID'
    u45 = chk(lambda a, b: a + b <= 4); h2u = (sum(a + b <= 4 for a, b in h2), len(h2))
    vu = verdict(mp['U5'], 0.90, 0.85, low, u45, 0.8)
    if vu in ('GOOD', 'OK') and h2u[1] >= 3 and h2u[0] / h2u[1] < 0.6:
        vu = 'OK' if vu == 'GOOD' else 'AVOID'
    L = lambda t: f'{t[0]}/{t[1]}'
    o15c, o25c = chk(lambda a, b: a + b >= 2), chk(lambda a, b: a + b >= 3)
    markets = [
        ('Win/Draw/Lose', sel, side[1], v1, ('' if side[0] == 'D' else f'last 10 back it {L(sup)}')),
        ('3 goals in a row - No', 'No', 1 - mp['R3_ANY'], verdict(1 - mp['R3_ANY'], 0.82, 0.76, low), ''),
        ('Over 1.5', 'Over 1.5 goals', ov[1.5], verdict(ov[1.5], 0.85, 0.78, low, o15c, 0.75), f'last 10 {L(o15c)}'),
        ('Over 2.5', 'Over 2.5 goals', ov[2.5], verdict(ov[2.5], 0.80, 0.70, low, o25c, 0.7), f'last 10 {L(o25c)}'),
        ('Over 3.5', 'Over 3.5 goals', ov[3.5], verdict(ov[3.5], 0.80, 0.70, low), ''),
        ('Over 4.5', 'Over 4.5 goals', ov[4.5], verdict(ov[4.5], 0.80, 0.70, low), ''),
        ('Under 4.5', 'Under 4.5 goals', mp['U5'], vu, f'last 10 {L(u45)}, H2H {L(h2u)}'),
        ('No sub in 1st half', 'No substitution before half-time', cr['no1h'] if top else np.nan,
         verdict(cr['no1h'], 0.85, 0.80) if top else 'N/A', f"competition rate ({cr['n_sub']} games)" if top else 'top leagues, Championship & League One only'),
        ('No goal by a substitute', 'Substitute to score: No', cr['sgno'] if top else np.nan,
         verdict(cr['sgno'], 0.75, 0.68) if top else 'N/A', f"competition rate ({cr['n_sg']} games)" if top else 'top leagues, Championship & League One only'),
        ('Weak team handicap +2', f"{weak} +2 (handicap {'2:0' if weak == H else '0:2'})", w2 if fav_p >= 0.45 else np.nan,
         verdict(w2, 0.88, 0.82, low) if fav_p >= 0.45 else 'N/A', f'wins unless {fav} win by 2+' if fav_p >= 0.45 else 'no clear favourite'),
        ('Weak team handicap +3', f"{weak} +3 (handicap {'3:0' if weak == H else '0:3'})", w3 if fav_p >= 0.45 else np.nan,
         verdict(w3, 0.93, 0.88, low) if fav_p >= 0.45 else 'N/A', f'wins unless {fav} win by 3+' if fav_p >= 0.45 else 'no clear favourite'),
        ('1st-half cards Under 1.5', '0 or 1 card before half-time', cr['c1u15'], verdict(cr['c1u15'], 0.80, 0.72),
         f"competition rate ({cr['n_c1']} games)" if not np.isnan(cr['c1u15']) else 'no reliable card data'),
        ('Shots on target 10.5 Under/Over', f'{sot_side} {SOT_LINE}.5 shots on target' if sot_side != '-' else '-', p_sot, verdict(p_sot, 0.88, 0.80),
         sot_note + (f' - Under = {SOT_LINE} or fewer, Over = {SOT_LINE + 1} or more' if sot_side != '-' else '')),
    ] + [(f'Shots on target Over {l}', f'Over {l} shots on target', sot_over[l], verdict(sot_over[l], 0.82, 0.75), sot_note)
         for l in (6.5, 7.5, 8.5, 9.5)]
    if q == 'Low' and n10 == 0:  # no bookmaker odds AND no recent results: goal markets would be a pure default, so do not rate them
        GM = {'Win/Draw/Lose', '3 goals in a row - No', 'Over 1.5', 'Over 2.5', 'Over 3.5', 'Over 4.5', 'Under 4.5', 'Weak team handicap +2', 'Weak team handicap +3'}
        markets = [(m[0], m[1], np.nan, 'N/A', 'no odds and no recent results for these teams') if m[0] in GM else m for m in markets]
    OUT.append(dict(f=f, q=q, lh=lh, la=la, sig=sig, n10=n10, odds=odds, m=markets, news=news or '-', fav=fav, weak=weak,
                    extra=dict(c1u15=cr['c1u15'], no1h=cr['no1h'] if top else np.nan, sgno=cr['sgno'] if top else np.nan,
                               sot_main=p_sot, sot_side=sot_side, sot_over=sot_over, sot_note=sot_note),
                    form_h=' '.join(res(a, b) for a, b in hl), form_a=' '.join(res(a, b) for a, b in al),
                    h2h='; '.join(f"{e['home']} {e['hs']}-{e['as_']} {e['away']} ({e['date'][:4]})" for e in h2_) or 'no meetings',
                    ko=f['ko'][8:10] + ':' + f['ko'][10:12] + ('' if f['ko'][:8] == TODAY else ' (next day)')))
OUT.sort(key=lambda x: (x['f']['ko'], x['f']['league'], x['f']['home']))
if not OUT:
    print('No matches left to analyse today'); sys.exit(2)
MK = [m[0] for m in OUT[0]['m']]
_nan = lambda v: None if (isinstance(v, float) and np.isnan(v)) else v
json.dump([dict(ko=x['f']['ko'], league=x['f']['league'], home=x['f']['home'], away=x['f']['away'], data=x['q'], news=x['news'],
                odds=[_nan(float(v)) for v in x['odds']], market=m[0], selection=m[1], p=_nan(float(m[2])), verdict=m[3], note=m[4])
           for x in OUT for m in x['m']], open(os.path.join(D, 'picks.json'), 'w'))
# per-match model inputs, used by sportybet_markets.py to price every SportyBet market and Bet Builder combination
json.dump([dict(ko=x['f']['ko'], league=x['f']['league'], home=x['f']['home'], away=x['f']['away'], data=x['q'], n10=x['n10'],
                lh=x['lh'], la=x['la'], sig=x['sig'], news=x['news'], verdicts={m[0]: m[3] for m in x['m']},
                extra={k: ({kk: _nan(float(vv)) for kk, vv in v.items()} if isinstance(v, dict) else (v if isinstance(v, str) else _nan(float(v))))
                       for k, v in x['extra'].items()})
           for x in OUT], open(os.path.join(D, 'models.json'), 'w'))
print('matches analysed', len(OUT), '| with odds', sum(x['q'] == 'High' for x in OUT))

AR = 'Arial'
HF = PatternFill('solid', fgColor='1F3864'); HFo = Font(name=AR, bold=True, color='FFFFFF', size=10)
B = Font(name=AR, size=10); BB = Font(name=AR, size=10, bold=True)
TF = Font(name=AR, size=14, bold=True, color='1F3864'); SUB = Font(name=AR, size=10, italic=True, color='555555')
FILL = {'GOOD': PatternFill('solid', fgColor='C6EFCE'), 'OK': PatternFill('solid', fgColor='FFEB9C'), 'AVOID': PatternFill('solid', fgColor='FFC7CE'),
        'N/A': PatternFill('solid', fgColor='EDEDED')}
thin = Side(style='thin', color='D9D9D9'); BRD = Border(left=thin, right=thin, top=thin, bottom=thin)
WR = Alignment(wrap_text=True, vertical='top'); CE = Alignment(horizontal='center', vertical='top')


def header(ws, row, cols, widths):
    for j, c in enumerate(cols, 1):
        x = ws.cell(row=row, column=j, value=c); x.font = HFo; x.fill = HF; x.border = BRD
        x.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[row].height = 34


def put(ws, r, c, v, fmt=None, font=B, fill=None, al=None):
    if isinstance(v, float) and np.isnan(v):
        v = None
    x = ws.cell(row=r, column=c, value=v); x.font = font; x.border = BRD
    if fmt: x.number_format = fmt
    if fill: x.fill = fill
    x.alignment = al or Alignment(vertical='top')


RULES = [('Win/Draw/Lose', 'GOOD 65%+ (70%+ Low data), OK 55%+; last 10 games must back it; downgraded if that team had a red card last match. Draw never picked.'),
         ('3 goals in a row - No', 'Neither team scores 3 goals in a row. Goal-order model (checked on 2,594 matches: 23.8% predicted vs 24.0% actual for "Yes"). GOOD 82%+, OK 76%+.'),
         ('Over 1.5 / 2.5 / 3.5 / 4.5', 'Total goals above the line. Over 1.5: GOOD 85%+, OK 78%+. Over 2.5/3.5/4.5: GOOD 80%+, OK 70%+ (rarely reached).'),
         ('Under 4.5', '4 or fewer goals. GOOD 90%+, OK 85%+; needs 80% of the last 20 team games and 3 of the last 5 H2Hs Under 4.5.'),
         ('No sub in 1st half', 'Top leagues (ENG, ESP, GER, ITA, FRA, NED tiers 1-2, incl. the Championship) plus England League One. Competition rate with the miss chance raised 30% '
                                '(22-Nov backtest: league rates were ~4 points optimistic). GOOD 85%+, OK 80%+.'),
         ('No goal by a substitute', 'Same leagues as above (incl. Championship and League One). Competition rate this season. GOOD 75%+, OK 68%+.'),
         ('Weak team handicap +2 / +3', '3-way European handicap for the underdog: "2:0" = weak home team starts 2 up, "0:2" = weak away team starts 2 up. '
                                        '+2 wins unless the favourite wins by 2+; +3 wins unless the favourite wins by 3+. Only when there is a clear favourite (45%+). '
                                        '+2: GOOD 88%+, OK 82%+; +3: GOOD 93%+, OK 88%+.'),
         ('1st-half cards Under 1.5', 'At most 1 card (yellow or red) before half-time. Competition rate this season (needs 20+ matches with card data). GOOD 80%+, OK 72%+.'),
         ('Shots on target 10.5 Under/Over', 'Both teams together: Under = 10 or fewer shots on target, Over = 11 or more. The report picks the likelier side '
                                            'for every game. Top leagues and 2nd tiers. 70% team model + 30% competition rate; walk-forward check on 320 games '
                                            '(26 Dec): Under predicted 71% vs 73% actual; miss chance raised up to 15% for 80%+ games. Under 55% either way = coin flip. GOOD 88%+, OK 80%+.'),
         ('Shots on target Over 6.5 / 7.5 / 8.5 / 9.5', 'Both teams together have MORE shots on target than the line. Same team model as the 10.5 line. '
                                                       'Backtested on 8,504 matches: Over 6.5 82% predicted vs 81.9% actual; the miss chance is raised 15% (6.5) '
                                                       'and 25% (7.5+) to remove slight over-confidence at the top. GOOD 82%+, OK 75%+.'),
         ('Data High / Low', 'High = expected goals from bookmaker odds (DraftKings via ESPN). Low = no odds: last 10 games + H2H with extra uncertainty, thresholds +3 points.'),
         ('Team news', "Red cards / second yellows in each team's most recent match in this competition are flagged as likely suspensions. "
                       'INJURIES ARE NOT INCLUDED: no injury feed is reachable from here - check team news before betting.')]

# ------------------------------------------------------------------ VERSION 1
wb = Workbook(); ws = wb.active; ws.title = 'Best Bets'
ws['A1'] = f'{TITLE} - Version 1: every market, every match'; ws['A1'].font = TF
ws['A2'] = 'GOOD selections first (strongest first), then OK. Fair odds = 1 / probability: only bet if the bookmaker pays MORE. Kick-off = EAT.'; ws['A2'].font = SUB
header(ws, 4, ['#', 'Kick-off', 'League', 'Match', 'Market', 'Selection', 'Probability', 'Fair odds', 'Verdict', 'Backing / note', 'Data', 'Team news'],
       [5, 12, 26, 38, 24, 36, 10, 8, 9, 34, 7, 40])
bets = [(x, m) for x in OUT for m in x['m'] if m[3] in ('GOOD', 'OK')]
bets.sort(key=lambda b: ({'GOOD': 0, 'OK': 1}[b[1][3]], b[0]['q'] != 'High', -b[1][2]))
for n, (x, m) in enumerate(bets, 1):
    rr = 4 + n
    vals = [n, x['ko'], x['f']['league'], f"{x['f']['home']} vs {x['f']['away']}", m[0], m[1], round(m[2], 4), None, m[3], m[4], x['q'], x['news']]
    for c, v in enumerate(vals, 1):
        put(ws, rr, c, v, '0.0%' if c == 7 else None, font=BB if c in (4, 9) else B, fill=FILL.get(v) if c == 9 else None,
            al=CE if c in (1, 2, 9, 11) else (WR if c in (6, 10, 12) else None))
    put(ws, rr, 8, f'=1/G{rr}', '0.00')
ws.freeze_panes = 'E5'; ws.auto_filter.ref = f'A4:L{max(5, 4 + len(bets))}'

w2 = wb.create_sheet('All Matches x Markets')
w2['A1'] = 'Probability for every market in every match (green GOOD, yellow OK, red AVOID, grey not applicable)'; w2['A1'].font = TF
header(w2, 3, ['Kick-off', 'League', 'Match', 'Data', 'Exp. goals', 'Team news'] + MK, [12, 26, 38, 7, 10, 30] + [11] * len(MK))
for n, x in enumerate(OUT):
    rr = 4 + n
    for c, v in enumerate([x['ko'], x['f']['league'], f"{x['f']['home']} vs {x['f']['away']}", x['q'], f"{x['lh']:.2f} - {x['la']:.2f}", x['news']], 1):
        put(w2, rr, c, v, font=BB if c == 3 else B, al=CE if c in (1, 4, 5) else (WR if c == 6 else None))
    for j, m in enumerate(x['m']):
        put(w2, rr, 7 + j, None if (isinstance(m[2], float) and np.isnan(m[2])) else round(m[2], 4), '0%', fill=FILL[m[3]], al=CE)
w2.freeze_panes = 'D4'; w2.auto_filter.ref = f'A3:{get_column_letter(6 + len(MK))}{3 + len(OUT)}'

w3 = wb.create_sheet('Selections Detail')
w3['A1'] = 'Exact selection behind each probability'; w3['A1'].font = TF
header(w3, 3, ['Kick-off', 'Match'] + MK, [12, 38] + [26] * len(MK))
for n, x in enumerate(OUT):
    put(w3, 4 + n, 1, x['ko'], al=CE); put(w3, 4 + n, 2, f"{x['f']['home']} vs {x['f']['away']}", font=BB)
    for j, m in enumerate(x['m']):
        pt = 'n/a' if (isinstance(m[2], float) and np.isnan(m[2])) else f'{m[2]:.0%}'
        put(w3, 4 + n, 3 + j, f"{m[1]} ({pt}, {m[3]})" + (f" - {m[4]}" if m[4] else ''), al=WR, fill=FILL[m[3]])

w4 = wb.create_sheet('Form, H2H & News')
w4['A1'] = 'Last 10 games (newest first), last 5 head-to-heads, bookmaker odds and discipline news'; w4['A1'].font = TF
header(w4, 3, ['Kick-off', 'League', 'Match', 'Home last 10', 'Away last 10', 'Last 5 H2H', 'Bookmaker 1 / X / 2', 'Team news (suspensions)'],
       [12, 26, 38, 22, 22, 70, 16, 40])
for n, x in enumerate(OUT):
    od = x['odds']; ot = ' / '.join(f'{v:.2f}' for v in od) if not any(np.isnan(od)) else 'n/a'
    for c, v in enumerate([x['ko'], x['f']['league'], f"{x['f']['home']} vs {x['f']['away']}", x['form_h'], x['form_a'], x['h2h'], ot, x['news']], 1):
        put(w4, 4 + n, c, v, al=WR if c in (6, 8) else None, font=BB if c == 3 else B)

w5 = wb.create_sheet('Market Rules')
header(w5, 1, ['Market', 'How it is settled and rated'], [28, 130])
for n, (a, b) in enumerate(RULES, 2):
    put(w5, n, 1, a, font=BB); put(w5, n, 2, b, al=WR)
put(w5, len(RULES) + 3, 1, 'Please gamble responsibly and only stake what you can afford to lose.', font=BB)
for w in wb.worksheets:
    w.sheet_view.showGridLines = False
wb.save(OUT1)

# ------------------------------------------------------------------ VERSION 2
wb = Workbook(); ws = wb.active; ws.title = 'My Picks by Market'
ws['A1'] = f'{TITLE} - Version 2: what I would pick in each market'; ws['A1'].font = TF
ws['A2'] = ('For every market you asked about: the selections I would actually take, strongest first (up to 8 per market; matches with bookmaker odds preferred). '
            'If a market has no good option today, it says so.'); ws['A2'].font = SUB
header(ws, 4, ['Market', '#', 'Kick-off', 'League', 'Match', 'My selection', 'Probability', 'Fair odds', 'Why', 'Team news'],
       [26, 4, 12, 26, 38, 38, 10, 8, 40, 36])
rr = 5
for mk in MK:
    cand = [(x, m) for x in OUT for m in x['m'] if m[0] == mk and m[3] in ('GOOD', 'OK')]
    cand.sort(key=lambda b: (b[1][3] != 'GOOD', b[0]['q'] != 'High', -b[1][2]))
    picks = cand[:8]
    put(ws, rr, 1, mk, font=Font(name=AR, size=11, bold=True, color='1F3864'))
    if not picks:
        put(ws, rr, 6, 'No selection today - nothing reaches a safe level', font=Font(name=AR, size=10, italic=True)); rr += 2
        continue
    for n, (x, m) in enumerate(picks, 1):
        why = f'{m[3]}; {m[4]}' if m[4] else m[3]
        vals = [mk if n == 1 else '', n, x['ko'], x['f']['league'], f"{x['f']['home']} vs {x['f']['away']}", m[1], round(m[2], 4), None, why, x['news']]
        for c, v in enumerate(vals, 1):
            put(ws, rr, c, v, '0.0%' if c == 7 else None, font=BB if c in (1, 6) else B, fill=FILL.get(m[3]) if c == 7 else None,
                al=CE if c in (2, 3) else (WR if c in (6, 9, 10) else None))
        put(ws, rr, 8, f'=1/G{rr}', '0.00'); rr += 1
    rr += 1
ws.freeze_panes = 'A5'

w2 = wb.create_sheet('One Pick per Match')
w2['A1'] = 'My single best selection for each match (GOOD/OK only), strongest first'; w2['A1'].font = TF
header(w2, 3, ['#', 'Kick-off', 'League', 'Match', 'Market', 'Selection', 'Probability', 'Fair odds', 'Verdict', 'Team news'], [4, 12, 26, 38, 24, 38, 10, 8, 9, 36])
one = []
for x in OUT:
    c = [m for m in x['m'] if m[3] in ('GOOD', 'OK')]
    if c:
        c.sort(key=lambda m: (m[3] != 'GOOD', -m[2])); one.append((x, c[0]))
one.sort(key=lambda b: (b[1][3] != 'GOOD', b[0]['q'] != 'High', -b[1][2]))
for n, (x, m) in enumerate(one, 1):
    rr = 3 + n
    for c, v in enumerate([n, x['ko'], x['f']['league'], f"{x['f']['home']} vs {x['f']['away']}", m[0], m[1], round(m[2], 4), None, m[3], x['news']], 1):
        put(w2, rr, c, v, '0.0%' if c == 7 else None, font=BB if c in (4, 9) else B, fill=FILL.get(v) if c == 9 else None,
            al=CE if c in (1, 2, 9) else (WR if c in (6, 10) else None))
    put(w2, rr, 8, f'=1/G{rr}', '0.00')

w3 = wb.create_sheet('Suggested Slips')
w3['A1'] = 'Small combinations I would consider (different matches, GOOD picks with bookmaker odds only)'; w3['A1'].font = TF
w3['A2'] = 'Combined chance assumes the picks are independent. Smaller slips win far more often - a 10-leg slip of 90% picks wins only ~35% of the time.'; w3['A2'].font = SUB
good = [b for b in one if b[1][3] == 'GOOD' and b[0]['q'] == 'High']
rr = 4
for size in (3, 5, 8):
    legs = good[:size]
    if len(legs) < size:
        continue
    put(w3, rr, 1, f'{size}-leg slip', font=Font(name=AR, size=11, bold=True, color='1F3864')); rr += 1
    header(w3, rr, ['Leg', 'Kick-off', 'Match', 'Market', 'Selection', 'Probability'], [8, 12, 38, 24, 38, 11]); rr += 1
    first = rr
    for n, (x, m) in enumerate(legs, 1):
        for c, v in enumerate([n, x['ko'], f"{x['f']['home']} vs {x['f']['away']}", m[0], m[1], round(m[2], 4)], 1):
            put(w3, rr, c, v, '0.0%' if c == 6 else None, al=WR if c == 5 else None)
        rr += 1
    put(w3, rr, 5, 'Chance all legs win', font=BB); put(w3, rr, 6, f'=PRODUCT(F{first}:F{rr - 1})', '0.0%', font=BB)
    put(w3, rr + 1, 5, 'Fair combined odds', font=BB); put(w3, rr + 1, 6, f'=1/F{rr}', '0.00', font=BB)
    rr += 3

w4 = wb.create_sheet('Market Rules')
header(w4, 1, ['Market', 'How it is settled and rated'], [28, 130])
for n, (a, b) in enumerate(RULES, 2):
    put(w4, n, 1, a, font=BB); put(w4, n, 2, b, al=WR)
put(w4, len(RULES) + 3, 1, 'Please gamble responsibly and only stake what you can afford to lose.', font=BB)
for w in wb.worksheets:
    w.sheet_view.showGridLines = False
wb.save(OUT2)
from collections import Counter
print('saved', OUT1, OUT2, '| GOOD', sum(1 for b in bets if b[1][3] == 'GOOD'), 'OK', sum(1 for b in bets if b[1][3] == 'OK'))
print('GOOD by market', dict(Counter(b[1][0] for b in bets if b[1][3] == 'GOOD')))
print('news flags', sum(1 for x in OUT if x['news'] != '-'))
for x, m in one[:30]:
    print(f"{x['ko']:12s} {x['f']['league'][:24]:24s} {x['f']['home'][:18]:18s} v {x['f']['away'][:18]:18s} {m[0][:26]:26s} {m[1][:32]:32s} {m[2]:.3f} {m[3]} {x['q']}")
