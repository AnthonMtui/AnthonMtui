#!/usr/bin/env bash
# Daily football check: fetch today's fixtures (EAT), form/H2H, bookmaker odds and season event data, then build
# Version 1 (full grid) and Version 2 (my picks) Excel files in football-daily/out/.
# Usage: bash football-daily/run_daily.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
# fresh cloud containers may lack the analysis packages
python3 -c "import scipy, pandas, numpy, openpyxl" 2>/dev/null || pip install -q scipy pandas numpy openpyxl >/dev/null 2>&1
TODAY=$(TZ=Africa/Dar_es_Salaam date +%Y%m%d)
TOMORROW=$(TZ=Africa/Dar_es_Salaam date -d tomorrow +%Y%m%d)
DAYLABEL=$(TZ=Africa/Dar_es_Salaam date +%Y-%m-%d)
WORK="$HERE/work/$TODAY"; OUT="$HERE/out"
mkdir -p "$WORK"/{ls,espn,h2h_html,inc,lu,stat} "$OUT"
cd "$WORK"
API="https://prod-public-api.livescore.com/v1/api/app"
echo "[1/6] LiveScore fixtures for $TODAY and early $TOMORROW (EAT)"
for d in "$TODAY" "$TOMORROW"; do curl -s --max-time 40 "$API/date/soccer/$d/3?MD=1" -o "ls_$d.json"; done
python3 -I "$HERE/prep.py" fixtures "$WORK" || { echo "fixture step failed"; exit 1; }

echo "[2/6] Last-10 form and head-to-head pages"
xargs -P 10 -n 2 sh -c 'curl -sL --max-time 40 -A "Mozilla/5.0" -o "h2h_html/$0.html" "$1"' < h2h_urls.txt

echo "[3/6] Season results per competition"
while read -r c s g; do curl -s --max-time 40 "$API/stage/soccer/$c/$s/3?MD=1" -o "ls/st_${c}_${s}.json"; done < stages.txt
python3 -I "$HERE/prep.py" eids "$WORK"

echo "[4/6] Incidents (cards, goals), line-ups (substitutions), statistics (shots on target)"
xargs -P 24 -I{} sh -c '[ -s inc/{}.json ] || curl -s --max-time 30 -o inc/{}.json "'"$API"'/incidents/soccer/{}?MD=1"' < eids_all.txt
xargs -P 24 -I{} sh -c '[ -s lu/{}.json ] || curl -s --max-time 30 -o lu/{}.json "'"$API"'/lineups/soccer/{}?MD=1"; [ -s stat/{}.json ] || curl -s --max-time 30 -o stat/{}.json "'"$API"'/statistics/soccer/{}?MD=1"' < eids_top.txt

echo "[5/6] Bookmaker odds (DraftKings closing lines via ESPN)"
for lg in eng.1 esp.1 ger.1 bra.1 ita.1 ita.2 fra.coupe_de_france fra.1 caf.champions eng.2 eng.3 nor.1 ned.1 por.1 sco.tennents ger.2 \
          caf.confed esp.2 tur.1 cze.1 swe.1 rus.1 sco.1 bel.1 sui.1 ksa.1 gre.1 rou.1 ita.3 bul.1 ned.2 eng.5 swe.2 mar.1 aut.1 wal.1 svk.1 \
          isr.1 svn.1 rsa.1 tun.1 jor.1 mlt.1 irn.1 aze.1 ken.1 zam.1 \
          ita.coppa_italia esp.copa_del_rey ger.dfb_pokal ned.cup eng.4 sco.2 rou.cup ind.1 uga.1 kuw.1 aze.cup \
          fifa.wwc.qual concacaf.w.championship cyp.1 tur.cup rwa.1; do
  for d in "$TODAY" "$TOMORROW"; do curl -s --compressed --max-time 20 "https://site.api.espn.com/apis/site/v2/sports/soccer/$lg/scoreboard?dates=$d" -o "espn/${lg}_$d.json" & done
done; wait

echo "[6/6] Analysis and Excel"
O1="$OUT/Daily_Check_${DAYLABEL}_Version1.xlsx"; O2="$OUT/Daily_Check_${DAYLABEL}_Version2_My_Picks.xlsx"
python3 -I "$HERE/daily_check.py" "$WORK" "$O1" "$O2"; rc=$?
if [ $rc -ne 0 ]; then echo "analysis step ended with code $rc"; exit $rc; fi
# every common SportyBet market + Bet Builder combinations, for the session on the person's computer (built-in browser)
O3="$OUT/SportyBet_markets_${DAYLABEL}.md"
python3 -I "$HERE/sportybet_markets.py" "$WORK" "$O3" || O3=""
# fill formula values if LibreOffice + the xlsx recalc helper are available (Excel recalculates on open anyway)
RECALC=$(ls /root/.claude/skills/synced/*/xlsx/scripts/recalc.py 2>/dev/null | head -1)
if [ -n "$RECALC" ] && command -v soffice >/dev/null; then for f in "$O1" "$O2"; do python3 "$RECALC" "$f" 90 >/dev/null 2>&1; done; fi
echo "No games today in: $(python3 -I -c "import json,sys; print(', '.join(json.load(open(sys.argv[1]))))" "$WORK/no_games_today.json")"
echo "OUTPUT_FILES: $O1 $O2 $O3"
