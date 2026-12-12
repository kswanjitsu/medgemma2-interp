#!/bin/bash
# OSF update 8, part 1, on Hugging Face Jobs with 4 cards. One process per card: cards 0 and 1 do Gemma, 2 and 3 do MedGemma.
#   bash /mnt/code/job_update8.sh <name> <Gemma batch> <MedGemma batch> [limit]
# <name> is the output folder in the bucket: "run" for the real run, "dry_run/<label>" for a dry run.
# A dry run gives a limit (questions per run) and fills every batch with repeats, so memory is tested at the full batch size.
# The bucket is mounted at /mnt and only passes files through: code in, results out. Weights stay on the job's own disk.
set -eu
name=$1; limit=${4:-}
declare -A batch=([gemma]=$2 [medgemma]=$3)
cp -r /mnt/code /work
cd /work
# The image marks its Python as externally managed. The container is thrown away after the job, so pip may install into it.
export PIP_BREAK_SYSTEM_PACKAGES=1
pip install -q transformers==5.26.0 tokenizers==0.23.3 numpy==2.5.5 accelerate==1.16.0 datasets==5.2.0 pyyaml pytest
python -c "import torch, transformers, tokenizers, numpy; assert torch.__version__.startswith('2.11.0') and (transformers.__version__, tokenizers.__version__, numpy.__version__) == ('5.26.0', '0.23.3', '2.5.5'); assert torch.cuda.device_count() == 4, torch.cuda.device_count()"
export MGI_HF_HOME=/tmp/hf PYTHONPATH=/work/src:/work/scripts
python -m pytest -q tests/test_thinking_rerun.py
out=/work/out/$name; bucket=/mnt/out/$name
mkdir -p $out/logs $bucket/logs
# A restart with the same command picks up what an interrupted job already saved to the bucket. Finished questions are kept.
cp -r $bucket/. $out/
date -u >> $out/logs/starts.txt
nvidia-smi >> $out/logs/nvidia-smi.txt || true
pip freeze > $out/logs/pip-freeze.txt
# Download once, before the four processes start.
python -c "import thinking_rerun as t; from huggingface_hub import snapshot_download as d; from mgi.paths import load_yaml; t.medcalc(); [d(load_yaml('models.yaml')[m]['repo'], revision=t.REVISIONS[m]) for m in t.MODELS]" >> $out/logs/download.log 2>&1
extra=""
[ -n "$limit" ] && extra="--limit $limit --pad"
card=0; pids=""
for model in gemma medgemma; do
    for part in 0 1; do
        python scripts/thinking_rerun.py --stage run --model $model --gpu-index $card --part $part/2 --batch ${batch[$model]} --out $out --mirror $bucket $extra \
            >> $out/logs/card$card.log 2>> $out/logs/card$card.err.log &
        pids="$pids $!"; card=$((card + 1))
    done
done
( while sleep 60; do cp $out/logs/* $bucket/logs/ 2>/dev/null || true; done ) &
copier=$!
fail=0
for p in $pids; do wait $p || fail=1; done
kill $copier
cp $out/logs/* $bucket/logs/
echo "finished, fail=$fail"
exit $fail
