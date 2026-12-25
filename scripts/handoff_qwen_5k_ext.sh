#!/usr/bin/env bash
# Detached handoff (tmux "handoff_q5k" on reg1): pull the Qwen 5K extension rows (jobs/qwen_5k_ext.jsonl, output
# qwen_5k_ext) from reg3, reg4 and reg5 as each shard ends (IDLE twice; rsync retried), then score them and the paired
# differences over both Qwen 5K dirs (qwen_5k_grid + qwen_5k_ext = n 100).
cd /data1/moghadamp/reg-research; . ./env.sh; P=/data1/moghadamp/reg_pref_venv/bin/python
N=qwen_5k_ext; O=$REG_DATA/outputs/$N; LOG=$REG_DATA/outputs/handoff_log.txt; mkdir -p $O
say() { echo "$(date '+%a %H:%M') $*" | tee -a "$LOG"; }
state() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$1" 'export PATH=$HOME/.local/bin:$PATH; tmux has-session -t job 2>/dev/null && echo BUSY || echo IDLE' 2>/dev/null | tail -n 1; }
ended() { [ "$(state "$1")" = IDLE ] && sleep 60 && [ "$(state "$1")" = IDLE ]; }
pull() {
  until rsync -a --include='*.json' --include='*.png' --include='log_*.txt' --exclude='*' "$1":$O/ $O/; do say "$1 rsync failed, retry in 5 min"; sleep 300; done
  say "$1 $N pulled: ok $(grep -l '"status": "ok"' $O/*.json 2>/dev/null | wc -l), error $(grep -l '"status": "error"' $O/*.json 2>/dev/null | wc -l)"
}
declare -A done_; left=3
while [ $left -gt 0 ]; do
  for h in reg3 reg4 reg5; do
    if [ -z "${done_[$h]}" ] && ended $h; then pull $h; done_[$h]=1; left=$((left-1)); fi
  done
  [ $left -gt 0 ] && sleep 600
done
S=$O/score_logs; mkdir -p $S
$P scripts/run_pref.py --out $O --group-by size method cfg --csv results/${N}_pref.csv > $S/pref.log 2>&1
python scripts/run_eval.py --out $O --refs $REG_DATA/datasets/aesthetic_4k/eval/size_2048/images --group-by size method cfg --skip ir --csv results/${N}_eval.csv > $S/eval.log 2>&1
python scripts/speckle.py --out $O --group-by size method cfg --csv results/${N}_speckle.csv > $S/speckle.log 2>&1
for m in hps ir clip; do
  python scripts/reg_paired.py --metric $m --size 5120 --ref reg --ref-cfg 4 --dirs qwen_5k_grid $N --csv results/reg_paired_qwen_5k_n100_$m.csv
done > $S/paired.log 2>&1
sed -i 's/\r$//' results/${N}_*.csv results/reg_paired_qwen_5k_n100_*.csv
say "Qwen 5K extension complete and scored: $(ls $O/*.png | wc -l) images on reg1"
