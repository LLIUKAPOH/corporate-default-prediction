#!/usr/bin/env bash

set -euo pipefail
RAW=${KR_RAW:-data/raw}; ROOT=${KR_ROOT:-data/us}; WORK=${KR_WORK:-$ROOT/work}
mkdir -p "$WORK/crsp_parts"; rm -f "$WORK"/crsp_parts/c*.zst
files=$(ls "$RAW"/compustat_secd_daily_*.csv.gz | sort)
G="$ROOT/data/need_secd_months.txt"
for f in $files; do gzip -dc "$f" | mawk -F, -v D="$WORK/crsp_parts" -v TAG="$(basename $f)" -v G="$G" '
BEGIN{while((getline l < G)>0) keep[l]=1}
NR==1{for(i=1;i<=NF;i++) h[$i]=i; next}
{ if(!(($h["gvkey"] "," substr($h["datadate"],1,7)) in keep)) { pg=""; next } if($h["iid"]!="01") next; if(("tpci" in h) && $h["tpci"]!="0") next; if(("curcdd" in h) && $h["curcdd"]!="" && $h["curcdd"]!="USD") next
  g=$h["gvkey"]; p=$h["prccd"]+0; if(p<=0) next
  adj=$h["ajexdi"]+0; if(adj<=0) adj=1; tr=(("trfd" in h) && $h["trfd"]!="")? $h["trfd"]+0 : 1; if(tr<=0) tr=1
  v=p*tr/adj; r=(g==pg && pv>0)? v/pv-1 : ""; pg=g; pv=v
  sh=$h["cshoc"]; cap=(sh!="")? p*sh/1000 : ""
  pn=1000000+g; k=pn%16
  print pn","$h["datadate"]","p","cap","r","$h["cshtrd"]","$h["prcld"]","$h["prchd"]",,," | ("zstd -q -1 -o " D "/c" k "_" TAG ".zst")
}'; done

for k in $(seq 0 15); do cat "$WORK"/crsp_parts/c${k}_*.zst > "$WORK/crsp_parts/c$k.zst" 2>/dev/null || true; rm -f "$WORK"/crsp_parts/c${k}_*.zst; done
for k in $(seq 0 15); do zstd -dc "$WORK/crsp_parts/c$k.zst"; done | cut -d, -f1 | uniq | sort -u | mawk '{print $1-1000000}' | mawk '{printf "%06d\n",$1}' > "$ROOT/data/secd_gvkeys.txt"
wc -l "$ROOT/data/secd_gvkeys.txt"; ls -la "$WORK/crsp_parts" | grep " c"
