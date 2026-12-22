#!/bin/zsh
# run.sh BOOK FIRST LAST TAG [WORKERS=4] [CHUNK=6]: Haiku reads twice, Sonnet edits, Haiku checks.
# Text: downloads/ai_eval/novels/BOOK.jsonl. People: scripts/ai_eval/people/BOOK.txt (names as the book prints them).
# LANGUAGE=Hindi for a book in another language. Result: downloads/ai_eval/haiku-cli/BOOK.TAG.checked.jsonl
# Every step waits while the 5-hour window is above MAX5H (90) and stops when the week is above MAXWEEK (97).
# Finished pieces are kept: the same command carries on where it stopped.
cd "$(dirname "$0")/../.." || exit 1
B=$1 F=$2 L=$3 T=$4 N=${5:-4} C=${6:-6}
[ -n "$T" ] || { sed -n 2,7p "$0"; exit 1; }
PY=local/venv/bin/python; H=scripts/novel_analysis; P=scripts/ai_eval/people/$B.txt; O=downloads/ai_eval/haiku-cli
export CHAPTERS=downloads/ai_eval/novels/$B.jsonl; R=$O/$B.$T; mkdir -p $O/work; W=$O/work/$B.$T
for f in $PY $CHAPTERS $P; do [ -s $f ] || { echo "missing $f"; exit 1; }; done
LG=(); [ -n "$LANGUAGE" ] && LG=(--language $LANGUAGE)
gate() { while :; do
  u=$(python3 scripts/ai_eval/usage_snapshot.py | tail -1)
  h=$(sed -nE 's/.*5h window ([0-9]+)%.*/\1/p' <<< $u); w=$(sed -nE 's/.*week ([0-9]+)%.*/\1/p' <<< $u)
  [ -n "$w" ] && [ "$w" -gt ${MAXWEEK:-97} ] && { echo "STOPPED: week at $w%. Run the same command after the reset."; exit 3; }
  [ -n "$h" ] && [ "$h" -le ${MAX5H:-90} ] && return
  echo "$(date +%T) waiting, 5h ${h:-unknown}%"; sleep 60; done; }
have() { $PY -c "
import json,os,sys
c=set()
if os.path.exists('$1'): c={r['chapter'] for r in map(json.loads,open('$1',encoding='utf-8')) if r.get('summary') or r.get('is_story') is False or r.get('story') is False}
sys.exit(not set(range($2,$3+1))<=c)"; }
export DIRECT="$($PY -c "
import sys,json;sys.path.insert(0,'scripts/ai_eval');import sonnet_edit as E
t=' '.join(p for l in open('$CHAPTERS',encoding='utf-8') for p in json.loads(l)['paragraphs'])
lang='$LANGUAGE'
print((E.LANGUAGE.format(lang)+' Mood, delivery, gender and age words stay in English.' if lang else '')+'\n\n'+E.people_note(open('$P',encoding='utf-8').read(),t)[0].strip())")"
gate; echo "$(date +%T) first read, $N at a time"; step=$(( (L-F+N)/N ))
worker() { local seed= x y t
  for ((x=$1; x<=$2; x+=C)); do y=$((x+C-1)); ((y>$2)) && y=$2
    for t in 1 2 3; do
      have $R.c$x.jsonl $x $y && break; gate; [ $t -gt 1 ] && sleep 20
      LEAN_ONE=1 CLI_ENV=FORCE_PROMPT_CACHING_5M=1 MODEL=claude-haiku-5-5 $PY $H/read.py low-off $B $x $y $T.c$x $seed > $W.c$x.log 2>&1 ||
        echo "$(date +%T) chapters $x-$y try $t: $(tail -1 $W.c$x.log | cut -c1-200)"
    done
    have $R.c$x.jsonl $x $y || echo "NOTE chapters $x-$y have one without a summary (front matter? start at the first story chapter)"
    [ -s $R.c$x.jsonl ] && seed=$R.c$x.jsonl
  done; }
for ((a=F; a<=L; a+=step)); do b=$((a+step-1)); ((b>L)) && b=$L; worker $a $b & done; wait
$PY $H/join_reads.py $R $F $L $C || exit 1
for t in 1 2 3; do [ -s $W.ed ] && break; gate; echo "$(date +%T) second read and Sonnet edit"
  $PY scripts/ai_eval/sonnet_edit.py $R.jsonl second $CHAPTERS $W.ed --first $F --last $L --people $P $LG 2>&1 | tail -4 | cut -c1-900; done
[ -s $W.ed ] || { echo "FAILED: Sonnet edit"; exit 1; }
gate; echo "$(date +%T) summary check"
[ -s $W.out ] || $PY scripts/ai_eval/check_summaries.py $W.ed $CHAPTERS $W.out --concurrency 8 $LG > $W.chk 2>&1; tail -1 $W.chk
[ -s $W.out ] || { echo "FAILED: check"; exit 1; }
cp $W.out $R.checked.jsonl
$PY -c "import json;C=json.load(open('$R.calls.json'));print('first read:',len(C),'calls, list price $',round(sum(c['cost'] for c in C),3))"
echo "$(date +%T) ALL DONE $R.checked.jsonl"
