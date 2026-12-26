"""Price every common SportyBet football market (and Bet Builder combinations) for today's games.

  python3 -I sportybet_markets.py <workdir> <out.md>

Reads <workdir>/models.json (written by daily_check.py) and writes a Markdown file that a Claude session on the person's
own computer uses with the built-in browser: compare SportyBet's odds with my chance for each selection, rate it, build
1.8 / 5 / 8 booking codes, then stop. Goal markets come from the same score model as the daily Excel; half-time markets
split each team's expected goals 45% / 55% between the halves.
"""
import sys, os, json, datetime, itertools
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import score_matrix, mixed_score_matrix, market_probs, GH_X, GH_W  # noqa

WORK, OUT = sys.argv[1], sys.argv[2]
EAT = datetime.timezone(datetime.timedelta(hours=3))
NOW = datetime.datetime.now(EAT)
CUT = (NOW + datetime.timedelta(minutes=20)).strftime('%Y%m%d%H%M%S')
H1 = 0.45  # share of goals scored in the 1st half
M = json.load(open(os.path.join(WORK, 'models.json')))
g = np.arange(11); I, J = np.meshgrid(g, g, indexing='ij'); T = I + J; D = I - J


def halves(lh, la, sig):
    """joint P(h1, a1, h2, a2) over goals per half (independent Poisson halves, same rate uncertainty as the full-time model)"""
    nodes = [(1.0, 1.0, 1.0)] if not sig else [(wi * wj, np.exp(sig * xi - sig ** 2 / 2), np.exp(sig * xj - sig ** 2 / 2))
                                               for xi, wi in zip(GH_X, GH_W) for xj, wj in zip(GH_X, GH_W)]
    P = np.zeros((11, 11, 11, 11))
    for w, fh, fa in nodes:
        A = score_matrix(H1 * lh * fh, H1 * la * fa, rho=0.0)[0]; B = score_matrix((1 - H1) * lh * fh, (1 - H1) * la * fa, rho=0.0)[0]
        P += w * A[:, :, None, None] * B[None, None, :, :]
    return P / P.sum()


pct = lambda p: f"{100 * p:.0f}%"
fair = lambda p: f"{1 / p:.2f}" if p > 0.004 else '-'
fmt = lambda name, sels: f"- {name}: " + ' · '.join(f"{s} {pct(p)} ({fair(p)})" for s, p in sels)


def game_block(m):
    lh, la, sig = m['lh'], m['la'], m['sig']; H, A = m['home'], m['away']
    S = mixed_score_matrix(np.array([lh]), np.array([la]), sig)[0]
    s = lambda mask: float((S * mask).sum())
    pH, pD, pA = s(D > 0), s(D == 0), s(D < 0)
    L = []
    # ---- full time
    L.append('**Full time**')
    L.append(fmt('1X2', [('1 ' + H, pH), ('X Draw', pD), ('2 ' + A, pA)]))
    L.append(fmt('Double Chance', [('1X', pH + pD), ('12', pH + pA), ('X2', pD + pA)]))
    L.append(f"- Draw No Bet (draw = money back): {H} fair odds {(1 - pD) / pH:.2f} · {A} fair odds {(1 - pD) / pA:.2f}")
    L.append(fmt('Over/Under', [(f'O{l}', s(T > l)) for l in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5)]))
    L.append(fmt('Over/Under (unders)', [(f'U{l}', s(T < l)) for l in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5)]))
    L.append(fmt('GG/NG (both teams score)', [('GG', s((I > 0) & (J > 0))), ('NG', 1 - s((I > 0) & (J > 0)))]))
    L.append(fmt(f'{H} goals', [(f'O{l}', s(I > l)) for l in (0.5, 1.5, 2.5)] + [(f'U{l}', s(I < l)) for l in (0.5, 1.5, 2.5)]))
    L.append(fmt(f'{A} goals', [(f'O{l}', s(J > l)) for l in (0.5, 1.5, 2.5)] + [(f'U{l}', s(J < l)) for l in (0.5, 1.5, 2.5)]))
    L.append(fmt('Odd/Even', [('Odd', s(T % 2 == 1)), ('Even', s(T % 2 == 0))]))
    L.append(fmt('Exact goals', [(str(k), s(T == k)) for k in range(6)] + [('6+', s(T >= 6))]))
    L.append(fmt('Multigoals', [(f'{a}-{b}', s((T >= a) & (T <= b))) for a, b in ((1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (2, 3), (2, 4), (2, 5), (2, 6),
                                                                              (3, 4), (3, 5), (3, 6), (4, 5), (4, 6))] + [('7+', s(T >= 7))]))
    hc = []
    for hh, ha in ((0, 1), (0, 2), (0, 3), (1, 0), (2, 0), (3, 0)):
        mg = D + hh - ha
        hc.append(f"{hh}:{ha} → 1 {pct(s(mg > 0))} ({fair(s(mg > 0))}), X {pct(s(mg == 0))} ({fair(s(mg == 0))}), 2 {pct(s(mg < 0))} ({fair(s(mg < 0))})")
    L.append('- Handicap (3-way): ' + ' | '.join(hc))
    L.append(fmt('Asian handicap', [(f'{H} {x:+}', s(D + x > 0)) for x in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)] +
                 [(f'{A} {x:+}', s(-D + x > 0)) for x in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)]))
    L.append(fmt('Win to nil / clean sheet', [(f'{H} win to nil', s((D > 0) & (J == 0))), (f'{A} win to nil', s((D < 0) & (I == 0))),
                                              (f'{H} clean sheet', s(J == 0)), (f'{A} clean sheet', s(I == 0))]))
    L.append(fmt('Winning margin', [(f'{H} by 1', s(D == 1)), (f'{H} by 2', s(D == 2)), (f'{H} by 3+', s(D >= 3)), ('Draw', pD),
                                    (f'{A} by 1', s(D == -1)), (f'{A} by 2', s(D == -2)), (f'{A} by 3+', s(D <= -3))]))
    p00 = float(S[0, 0]); L.append(fmt('First goal', [(H, (1 - p00) * lh / (lh + la)), ('No goal', p00), (A, (1 - p00) * la / (lh + la))]))
    mp = {k: float(v[0]) for k, v in market_probs(S[None]).items()}
    L.append(fmt('3 goals in a row (any team)', [('Yes', mp['R3_ANY']), ('No', 1 - mp['R3_ANY'])]))
    cs = sorted(((f'{i}-{j}', float(S[i, j])) for i in range(6) for j in range(6)), key=lambda x: -x[1])[:8]
    L.append(fmt('Correct score (most likely)', cs))
    # ---- combos (these are also the Bet Builder building blocks)
    L.append('**Combinations / Bet Builder (joint chance, worked out from the same scores)**')
    side = {'1': D > 0, 'X': D == 0, '2': D < 0}; dc = {'1X': D >= 0, '12': D != 0, 'X2': D <= 0}
    for l in (1.5, 2.5, 3.5, 4.5):
        L.append(fmt(f'1X2 & O/U {l}', [(f'{k}&O', s(v & (T > l))) for k, v in side.items()] + [(f'{k}&U', s(v & (T < l))) for k, v in side.items()]))
    for l in (1.5, 2.5, 3.5, 4.5):
        L.append(fmt(f'DC & O/U {l}', [(f'{k}&O', s(v & (T > l))) for k, v in dc.items()] + [(f'{k}&U', s(v & (T < l))) for k, v in dc.items()]))
    gg = (I > 0) & (J > 0)
    L.append(fmt('1X2 & GG/NG', [(f'{k}&GG', s(v & gg)) for k, v in side.items()] + [(f'{k}&NG', s(v & ~gg)) for k, v in side.items()]))
    L.append(fmt('DC & GG/NG', [(f'{k}&GG', s(v & gg)) for k, v in dc.items()] + [(f'{k}&NG', s(v & ~gg)) for k, v in dc.items()]))
    L.append(fmt('O/U 2.5 & GG/NG', [('O2.5&GG', s((T > 2.5) & gg)), ('O2.5&NG', s((T > 2.5) & ~gg)), ('U2.5&GG', s((T < 2.5) & gg)), ('U2.5&NG', s((T < 2.5) & ~gg))]))
    L.append(fmt('Over 1.5 & Under 4.5 (= 2-4 goals)', [('Yes', s((T >= 2) & (T <= 4)))]))
    # ---- halves
    P = halves(lh, la, sig)
    h1, a1, h2, a2 = np.meshgrid(g, g, g, g, indexing='ij')
    q = lambda mask: float((P * mask).sum())
    L.append('**Halves**')
    L.append(fmt('1st half 1X2', [('1', q(h1 > a1)), ('X', q(h1 == a1)), ('2', q(h1 < a1))]))
    L.append(fmt('1st half Double Chance', [('1X', q(h1 >= a1)), ('12', q(h1 != a1)), ('X2', q(h1 <= a1))]))
    L.append(fmt('1st half O/U', [(f'O{l}', q(h1 + a1 > l)) for l in (0.5, 1.5, 2.5)] + [(f'U{l}', q(h1 + a1 < l)) for l in (0.5, 1.5, 2.5)]))
    L.append(fmt('1st half GG/NG', [('GG', q((h1 > 0) & (a1 > 0))), ('NG', 1 - q((h1 > 0) & (a1 > 0)))]))
    L.append(fmt('1st half team to score', [(f'{H} O0.5', q(h1 > 0)), (f'{A} O0.5', q(a1 > 0))]))
    L.append(fmt('2nd half 1X2', [('1', q(h2 > a2)), ('X', q(h2 == a2)), ('2', q(h2 < a2))]))
    L.append(fmt('2nd half O/U', [(f'O{l}', q(h2 + a2 > l)) for l in (0.5, 1.5, 2.5)] + [(f'U{l}', q(h2 + a2 < l)) for l in (0.5, 1.5, 2.5)]))
    L.append(fmt('2nd half GG/NG', [('GG', q((h2 > 0) & (a2 > 0))), ('NG', 1 - q((h2 > 0) & (a2 > 0)))]))
    fh, fa = h1 + h2, a1 + a2
    ht = {'1': h1 > a1, 'X': h1 == a1, '2': h1 < a1}; ft = {'1': fh > fa, 'X': fh == fa, '2': fh < fa}
    L.append(fmt('HT/FT', [(f'{x}/{y}', q(ht[x] & ft[y])) for x in '1X2' for y in '1X2']))
    L.append(fmt('Highest scoring half', [('1st', q(h1 + a1 > h2 + a2)), ('2nd', q(h1 + a1 < h2 + a2)), ('Equal', q(h1 + a1 == h2 + a2))]))
    L.append(fmt('Goals in halves', [('Both halves O0.5', q((h1 + a1 > 0) & (h2 + a2 > 0))), ('Both halves U1.5', q((h1 + a1 < 2) & (h2 + a2 < 2)))]))
    L.append(fmt('Score in both halves', [(H, q((h1 > 0) & (h2 > 0))), (A, q((a1 > 0) & (a2 > 0)))]))
    L.append(fmt('Win either half', [(H, q((h1 > a1) | (h2 > a2))), (A, q((a1 > h1) | (a2 > h2)))]))
    # ---- non-goal markets from league history
    e = m['extra']; ng = []
    if e.get('c1u15') is not None: ng.append(('1st-half bookings Under 1.5 (cards)', e['c1u15']))
    if e.get('no1h') is not None: ng.append(('No substitution in 1st half', e['no1h']))
    if e.get('sgno') is not None: ng.append(('Substitute to score: No', e['sgno']))
    if e.get('sot_main') is not None: ng.append((f"Shots on target {e.get('sot_side', '?')} 10.5 (my pick)", e['sot_main']))
    for k, v in (e.get('sot_over') or {}).items():
        if v is not None: ng.append((f'Shots on target Over {k}', v))
    L.append('**Other markets (from league history)**')
    L.append(fmt('Cards / subs / shots', ng) if ng else '- none with enough data')
    L.append('- Corners, total bookings, player and other markets: NO DATA (do not rate them GOOD)')
    # ---- score grid for any other goal-only Bet Builder combination
    L.append('**Score grid (chance of each final score, %; rows = ' + H + ' goals, columns = ' + A + ' goals)**')
    L.append('| ' + H[:12] + ' \\ ' + A[:12] + ' | 0 | 1 | 2 | 3 | 4 | 5+ |'); L.append('|---|---|---|---|---|---|---|')
    for i in range(6):
        row = [float(S[i, j]) for j in range(5)] + [float(S[i, 5:].sum())] if i < 5 else [float(S[5:, j].sum()) for j in range(5)] + [float(S[5:, 5:].sum())]
        L.append(f"| {i if i < 5 else '5+'} | " + ' | '.join(f'{100 * v:.1f}' for v in row) + ' |')
    # ---- Bet Builder ideas: two goal legs that are both likely and pay more together than either alone
    legs = [(f'{H} win', D > 0), (f'{A} win', D < 0), ('1X', D >= 0), ('X2', D <= 0), ('12', D != 0), ('GG', gg), ('NG', ~gg)] + \
           [(f'Over {l}', T > l) for l in (0.5, 1.5, 2.5, 3.5)] + [(f'Under {l}', T < l) for l in (2.5, 3.5, 4.5, 5.5)] + \
           [(f'{H} over {l}', I > l) for l in (0.5, 1.5)] + [(f'{A} over {l}', J > l) for l in (0.5, 1.5)] + \
           [(f'{H} under {l}', I < l) for l in (1.5, 2.5)] + [(f'{A} under {l}', J < l) for l in (1.5, 2.5)]
    ideas = []
    for (n1, m1), (n2, m2) in itertools.combinations(legs, 2):
        pj, p1, p2 = s(m1 & m2), s(m1), s(m2)
        if pj >= 0.70 and pj <= min(p1, p2) - 0.04 and 1 / pj >= 1.20:
            ideas.append((pj, f'{n1} + {n2}'))
    ideas.sort(reverse=True)
    L.append('**Bet Builder ideas (two legs, joint chance ≥ 70%)**: ' + ('; '.join(f'{n} {pct(p)} (fair {fair(p)})' for p, n in ideas[:4]) or 'none strong enough'))
    return L


games = [m for m in M if m['ko'] > CUT]
strong = [m for m in games if m['data'] == 'High' and m['n10'] >= 15]
weak = [m for m in games if m not in strong]
strong.sort(key=lambda m: m['ko'])
day = NOW.strftime('%d %B %Y')
head = f"""# SportyBet: every market, my chances - {day}

## Instructions for Claude on the person's computer
The person wants every market SportyBet offers checked for the games below, rated good or not, then three booking codes.
My chances come from their daily model (each team's last 10 games, last 5 head-to-heads, bookmaker odds, cards/suspensions).
Only games with strong past history are listed. "(x.xx)" after a chance is the fair odds for that chance.

1. Use the built-in browser on https://www.sportybet.com/tz/ . The person logs in themselves if they want; never ask for or type a password.
   Booking a code does not need a login. Go slowly: no more than 5 page loads or clicks every 10 seconds.
2. For each game (start at the top), open it on SportyBet and read **all** its markets, including Bet Builder if offered.
3. Rate every selection with value = my chance x SportyBet odds:
   - **GOOD**: my chance 70% or more AND value 0.97 or more (low risk, fair price).
   - **RISKY VALUE**: value 1.05 or more but chance under 70% (good price, not low risk; never use in the slips).
   - **NOT GOOD**: anything else.
   - **NO DATA**: the market is not in my list for that game (corners, bookings, players...). Never rate these GOOD.
4. **Bet Builder**: if SportyBet offers a Bet Builder price for a combination, use my joint chance from the "Combinations" lines or
   add up the score grid cells that win. If a leg is a cards/subs/shots market, multiply my chances and then multiply by 0.95.
   Rate it with the same rule. If the best option for a game is a Bet Builder, use it.
5. Save every rating to `SportyBet_check_{NOW:%Y-%m-%d}.csv` in this folder (game, market, selection, SportyBet odds, my chance, value, rating),
   so it opens in Excel. Show the person the GOOD ones per game, best first.
6. Build three slips from GOOD options only, one option per game (a Bet Builder counts as one option), total odds:
   Slip A 1.80-2.25, Slip B 5.00-6.25, Slip C 8.00-10.00. In each range pick the options that give the highest chance of the whole
   slip winning (multiply the chances). Fewer legs at fair prices beat many tiny-odds legs. If SportyBet will not mix a Bet Builder
   with other games in one slip, use that game's best single market instead.
7. For each slip: add the legs, press **Book Bet**, copy the booking code, clear the betslip.
8. Report the three codes with their legs, total odds and win chance, and say plainly that a slip at odds X wins about 1 time in X.
   Then **STOP**. Never press Place Bet, never stake, deposit or withdraw.

## Games ({len(strong)} with strong history, by kick-off time, EAT)
"""
body = []
for m in strong:
    body.append(f"\n### {m['ko'][8:10]}:{m['ko'][10:12]} | {m['league']} | {m['home']} v {m['away']}")
    body.append(f"Expected goals {m['lh']:.2f} - {m['la']:.2f}" + (f" | News: {m['news']}" if m['news'] != '-' else ''))
    body += game_block(m)
tail = '\n\n## Not rated today (weak history, no bookmaker odds or few recent games)\n' + \
       '\n'.join(f"- {m['ko'][8:10]}:{m['ko'][10:12]} {m['league']}: {m['home']} v {m['away']}" for m in sorted(weak, key=lambda m: m['ko']))
open(OUT, 'w').write(head + '\n'.join(body) + tail + '\n')
print(f'SportyBet market sheet: {len(strong)} games priced, {len(weak)} not rated -> {OUT}')
