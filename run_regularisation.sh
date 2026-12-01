#!/usr/bin/env bash
# Upload this entire staging directory under the project root, then run this script.
set -euo pipefail
stage=$(cd -- "$(dirname -- "$0")" && pwd)
cd -- "$stage/.."
[[ -f src/train.py && -f src/dataset.py && -f src/models/resnet.py ]] || { echo 'Incorrect project directory' >&2; exit 1; }
exec 8>.regularisation_queue.lock
flock -n 8 || { echo 'Regularisation queue already running or waiting.' >&2; exit 1; }
exec 9>.baseline_queue.lock
# Wait for the existing baseline queue to release the same lock.
echo 'Waiting for baseline queue to finish...'
flock 9
for seed in 43 44; do
    if [[ ! -s "results/B0_seed${seed}/final_test.json" ]]; then
        echo "Baseline seed ${seed} has not completed. Stopping." >&2
        exit 1
    fi
done
# Protect existing runs before installing the new code.
for id in W1 W2 D1 D2 M1 M2; do
    for seed in 42 43 44; do
        name="${id}_seed${seed}"
        if [[ -e "results/$name/history.csv" || -e "checkpoints/$name/last.pth" || -e "train_$name.log" ]]; then
            echo "Existing run/log for $name; stopping to avoid overwrite." >&2
            exit 1
        fi
    done
done
backup=$(mktemp -d baseline_source_backup.XXXXXX)
mkdir -p "$backup/src/models"
cp src/train.py "$backup/src/"
cp src/models/resnet.py "$backup/src/models/"
cp "$stage/src/train.py" src/train.py
cp "$stage/src/models/resnet.py" src/models/resnet.py
printf 'Installed updated files. Baseline code backed up at %s\n' "$backup"
python -m py_compile src/train.py src/models/resnet.py

# No official test evaluation during hyperparameter selection.
smoke_group() {
    local id="$1" flag="$2" value="$3"
    echo "Smoke testing $id"
    python -u src/train.py --experiment "$id" --seed 42 "$flag" "$value" --smoke-test --validation-only > "smoke_${id}.log" 2>&1
}
smoke_group W1 --weight-decay 0.0001
smoke_group W2 --weight-decay 0.0005
smoke_group D1 --dropout 0.2
smoke_group D2 --dropout 0.5
smoke_group M1 --mixup-alpha 0.2
smoke_group M2 --mixup-alpha 1.0

echo 'ALL SMOKE TESTS PASSED'
run_group() {
    local id="$1" flag="$2" value="$3" seed log
    for seed in 42 43 44; do
        log="train_${id}_seed${seed}.log"
        echo "Starting ${id}_seed${seed} at $(date -Is)"
        python -u src/train.py --experiment "$id" --seed "$seed" --epochs 200 "$flag" "$value" --validation-only > "$log" 2>&1
        echo "Completed ${id}_seed${seed} at $(date -Is)"
    done
}
run_group W1 --weight-decay 0.0001
run_group W2 --weight-decay 0.0005
run_group D1 --dropout 0.2
run_group D2 --dropout 0.5
run_group M1 --mixup-alpha 0.2
run_group M2 --mixup-alpha 1.0
echo 'ALL REGULARISATION TRAINING COMPLETED'
