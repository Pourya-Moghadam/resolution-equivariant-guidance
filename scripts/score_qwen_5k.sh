#!/usr/bin/env bash
# Score the Qwen 5K grid (jobs/qwen_5k_grid.jsonl, pulled from reg3/4/5 onto reg1) and the paired differences.
cd /data1/moghadamp/reg-research; . ./env.sh; P=/data1/moghadamp/reg_pref_venv/bin/python
N=qwen_5k_grid; O=$REG_DATA/outputs/$N; S=$O/score_logs; mkdir -p $S
$P scripts/run_pref.py --out $O --group-by size method cfg --csv results/${N}_pref.csv > $S/pref.log 2>&1
python scripts/run_eval.py --out $O --refs $REG_DATA/datasets/aesthetic_4k/eval/size_2048/images --group-by size method cfg --skip ir --csv results/${N}_eval.csv > $S/eval.log 2>&1
python scripts/speckle.py --out $O --group-by size method cfg --csv results/${N}_speckle.csv > $S/speckle.log 2>&1
for m in hps ir clip; do
  python scripts/reg_paired.py --metric $m --size 5120 --ref reg --ref-cfg 4 --dirs $N --csv results/reg_paired_${N}_$m.csv
done > $S/paired.log 2>&1
sed -i 's/\r$//' results/${N}_*.csv results/reg_paired_${N}_*.csv
echo "$(date '+%a %H:%M') score_qwen_5k: qwen_5k_grid scored" | tee -a $REG_DATA/outputs/handoff_log.txt
