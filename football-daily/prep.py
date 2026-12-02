"""Daily fixture preparation.

  python3 -I prep.py fixtures <workdir>   -> fixtures.json, h2h_urls.txt, stages.txt, no_games_today.json  (needs ls_<today>.json, ls_<tomorrow>.json)
  python3 -I prep.py eids <workdir>       -> eids_all.txt, eids_top.txt                                       (needs ls/st_*.json)

Leagues are matched on LiveScore's country name + competition name, so rounds / groups that change names still map.
grp: TOP = tier 1-2 of England, Spain, Germany, Italy, France, Netherlands (substitution + shots markets);
     T2 / SHOTS = other leagues where the shots-on-target market is evaluated; '-' = goals/cards markets only.
"""
import sys, os, re, json, datetime, unicodedata

MODE, WORK = sys.argv[1], sys.argv[2]
EAT = datetime.timezone(datetime.timedelta(hours=3))
NOW = datetime.datetime.now(EAT)
TODAY = NOW.strftime('%Y%m%d'); TOMORROW = (NOW + datetime.timedelta(days=1)).strftime('%Y%m%d')

# (country-name regex, competition-name regex, label, group) - first match wins
RULES = [
    (r'^england$', r'^premier league$', 'England Premier League', 'TOP'),
    (r'^spain$', r'^laliga$', 'Spain La Liga', 'TOP'),
    (r'^germany$', r'^bundesliga$', 'German Bundesliga', 'TOP'),
    (r'^brazil$', r'^serie a$', 'Brazil Serie A', '-'),
    (r'^italy$', r'^serie a$', 'Italy Serie A', 'TOP'),
    (r'^italy$', r'^serie b$', 'Italy Serie B', 'TOP'),
    (r'^france$', r'coupe de france', 'France Coupe de France', '-'),
    (r'^france$', r'^ligue 1$', 'France Ligue 1', 'TOP'),
    (r'^tanzania$', r'^premier league$', 'Tanzania Premier League', '-'),
    (r'^africa$', r'champions league', 'CAF Champions League', '-'),
    (r'^england$', r'^championship$', 'England Championship', 'TOP'),
    (r'^england$', r'^league 1$', 'England League One', 'T2'),
    (r'^norway$', r'^eliteserien', 'Norway Eliteserien', 'SHOTS'),
    (r'^netherlands$', r'^eredivisie$', 'Netherlands Eredivisie', 'TOP'),
    (r'^portugal$', r'^primeira liga$', 'Portugal Liga Portugal', 'SHOTS'),
    (r'^scotland$', r'scottish cup', 'Scotland Scottish Cup', '-'),
    (r'^germany$', r'^2\. bundesliga$', 'German 2. Bundesliga', 'TOP'),
    (r'^africa$', r'confederation', 'CAF Confederation Cup', '-'),
    (r'^spain$', r'^laliga 2$', 'Spain La Liga Hypermotion', 'TOP'),
    (r'^turk', r'^s[uü]per lig$', 'Turkiye Super Lig', 'SHOTS'),
    (r'^czech', r'^1st league$', 'Czechia 1. Liga', '-'),
    (r'^sweden$', r'^allsvenskan', 'Sweden Allsvenskan', '-'),
    (r'^russia$', r'premier league', 'Russia Premier League', '-'),
    (r'^scotland$', r'^premiership$', 'Scotland Premiership', 'SHOTS'),
    (r'^belgium$', r'pro league', 'Belgium Pro League', 'SHOTS'),
    (r'^switzerland$', r'^super league$', 'Switzerland Super League', '-'),
    (r'^tunisia$', r'^ligue (i|1)$', 'Tunisia Ligue 1', '-'),
    (r'^saudi arabia$', r'saudi pro|saudi professional', 'Saudi Pro League', '-'),
    (r'^greece$', r'^super league$', 'Greece Super League', 'SHOTS'),
    (r'^romania$', r'^liga 1$|superliga', 'Romania Superliga', '-'),
    (r'^italy$', r'^serie c', 'Italy Serie C', '-'),
    (r'^bulgaria$', r'parva liga', 'Bulgaria Parva Liga', '-'),
    (r'^italy$', r'^serie d: group [dg]$', 'Italy Serie D', '-'),
    (r'^netherlands$', r'eerste divisie', 'Netherlands Eerste Divisie', 'TOP'),
    (r'^england$', r'^national league$', 'England National League', '-'),
    (r'^sweden$', r'superettan', 'Sweden Superettan', '-'),
    (r'^morocco$', r'botola', 'Morocco Botola Pro D1', '-'),
    (r'^austria$', r'^bundesliga$', 'Austria Bundesliga', '-'),
    (r'^wales$', r'cymru premier', 'Wales Cymru Premier', '-'),
    (r'^slovakia$', r'^super liga$', 'Slovakia Superliga', '-'),
    (r'^tunisia$', r'^ligue (ii|2)$', 'Tunisia Ligue 2', '-'),
    (r'^israel$', r'^premier league$', 'Israel Premier League', '-'),
    (r'^slovenia$', r'^prva liga$', 'Slovenia PrvaLiga', '-'),
    (r'ivory|c[oô]te', r'^ligue 1', 'Ivory Coast Ligue 1', '-'),
    (r'^senegal$', r'^ligue 1', 'Senegal Ligue 1', '-'),
    (r'^south africa$', r'^premiership$', 'South Africa Premiership', '-'),
    (r'^kenya$', r'^premier league$', 'Kenya Premier League', '-'),
    (r'^zambia$', r'super league', 'Zambia Super League', '-'),
    (r'^rwanda$', r'premier league', 'Rwanda Premier League', '-'),
    (r'^jordan$', r'pro league|jordan league', 'Jordan League', '-'),
    (r'^malta$', r'premier', 'Malta Premier League', '-'),
    (r'^iran$', r'pro league', 'Iran Pro League', '-'),
    (r'^azerbaijan$', r'^premier league$', 'Azerbaijan Premier League', '-'),
    (r'^malawi$', r'super league', 'Malawi Super League', '-'),
    (r'^kenya$', r'super league', 'Kenya Super League', '-'),
    # added 1 Dec 2026
    (r'^italy$', r'coppa italia', 'Italy Coppa Italia', '-'),
    (r'^spain$', r'copa del rey', 'Spain Copa del Rey', '-'),
    (r'^germany$', r'dfb', 'Germany DFB Pokal', '-'),
    (r"women's world cup", r'.', "FIFA Women's World Cup Qualification", '-'),
    (r'^netherlands$', r'knvb', 'Netherlands KNVB Beker', '-'),
    (r'concacaf', r'women', 'CONCACAF Championship, Women', '-'),
    (r'^scotland$', r'^championship$', 'Scotland Championship', 'SHOTS'),
    (r'^england$', r'^league 2$', 'England League Two', 'SHOTS'),
    (r'^india$', r'indian football league|^ifl', 'India IFL', '-'),
    (r'^romania$', r'roman(ia|ian) cup', 'Romania Cup', '-'),
    (r'^uganda$', r'premier league', 'Uganda Premier League', '-'),
    (r'^kuwait$', r'premier league', 'Kuwait Premier League', '-'),
    (r'^azerbaijan$', r'cup', 'Azerbaijan Cup', '-'),
    # added 2 Dec 2026
    (r'^cyprus$', r'^1st division', 'Cyprus 1st Division', '-'),
    (r'^turk', r'(turkiye|turkish) cup|kupas', 'Turkiye Cup', '-'),
]


def slug(x):
    x = unicodedata.normalize('NFKD', x).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]+', '-', x).strip('-')


def match_rule(cn, sn):
    cn_l, sn_l = cn.lower().strip(), sn.lower().strip()
    for cr, sr, label, grp in RULES:
        if re.search(cr, cn_l) and re.search(sr, sn_l):
            if ':' in sn:
                label = f"{label} - {sn.split(':', 1)[1].strip()}"
            return label, grp
    return None


if MODE == 'fixtures':
    fx, seen = [], set()
    for d in (TODAY, TOMORROW):
        p = os.path.join(WORK, f'ls_{d}.json')
        if not os.path.exists(p):
            continue
        for s in json.load(open(p)).get('Stages', []):
            hit = match_rule(s.get('Cnm', ''), s.get('Snm', ''))
            if not hit:
                continue
            for e in s.get('Events', []):
                ko = str(e['Esd'])
                if e.get('Eps') != 'NS' or ko > TOMORROW + '080000' or ko[:8] < TODAY:
                    continue
                fx.append(dict(eid=e['Eid'], league=hit[0], grp=hit[1], ko=ko, home=e['T1'][0]['Nm'], away=e['T2'][0]['Nm'],
                               stage=s['Scd'], ccd=s['Ccd'], web=slug(s.get('Cnm') or s['Ccd'])))
                seen.add(hit[0].split(' - ')[0])
    fx = list({r['eid']: r for r in fx}.values())
    json.dump(fx, open(os.path.join(WORK, 'fixtures.json'), 'w'), indent=0)
    with open(os.path.join(WORK, 'h2h_urls.txt'), 'w') as f:
        for r in fx:
            f.write(f"{r['eid']} https://www.livescore.com/en/football/{r['web']}/{r['stage']}/{slug(r['home'])}-vs-{slug(r['away'])}/{r['eid']}/h2h/\n")
    with open(os.path.join(WORK, 'stages.txt'), 'w') as f:
        for k in sorted(set((r['ccd'], r['stage'], r['grp']) for r in fx)):
            f.write(' '.join(k) + '\n')
    missing = sorted(set(r[2] for r in RULES) - seen)
    json.dump(missing, open(os.path.join(WORK, 'no_games_today.json'), 'w'))
    print(f'fixtures: {len(fx)} matches in {len(seen)} of your leagues; no games today in {len(missing)} leagues')

elif MODE == 'eids':
    all_ids, top_ids = set(), set()
    for line in open(os.path.join(WORK, 'stages.txt')):
        c, s, g = line.split()
        try:
            d = json.load(open(os.path.join(WORK, 'ls', f'st_{c}_{s}.json')))
        except Exception:
            continue
        ev = sorted([e for st in d.get('Stages', []) for e in st.get('Events', []) if e.get('Eps') in ('FT', 'AET', 'AP')],
                    key=lambda e: e['Esd'], reverse=True)[:70]
        all_ids.update(e['Eid'] for e in ev)
        if g in ('TOP', 'T2', 'SHOTS'):
            top_ids.update(e['Eid'] for e in ev)
    open(os.path.join(WORK, 'eids_all.txt'), 'w').write('\n'.join(sorted(all_ids)) + '\n')
    open(os.path.join(WORK, 'eids_top.txt'), 'w').write('\n'.join(sorted(top_ids)) + '\n')
    print(f'history: {len(all_ids)} matches for cards/goals, {len(top_ids)} for substitutions/shots')
