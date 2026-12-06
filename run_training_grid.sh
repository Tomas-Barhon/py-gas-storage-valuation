#!/usr/bin/env bash
set -euo pipefail

project_root="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
cd "$project_root"
list_only=0
case "${1:-}" in
    --list) list_only=1 ;;
    '') ;;
    *) printf 'Usage: %s [--list]\n' "$0" >&2; exit 2 ;;
esac

# One logical CPU per physical core: avoid assigning both P-core siblings.
cores=(0 2 4 6 8 10 12 13 14 15 16 17 18 19)
max_parallel="${MAX_PARALLEL:-3}"
if [[ ! "$max_parallel" =~ ^[0-9]+$ ]] || (( max_parallel < 1 || max_parallel > ${#cores[@]} )); then
    printf 'MAX_PARALLEL must be between 1 and %s\n' "${#cores[@]}" >&2
    exit 2
fi
grid_stage="${GRID_STAGE:-extended}"
case "$grid_stage" in
    extended)
        timesteps=1000000
        final_eval_episodes=512
        ;;
    initial)
        timesteps=500000
        final_eval_episodes=256
        ;;
    *)
        printf 'GRID_STAGE must be extended or initial\n' >&2
        exit 2
        ;;
esac
if (( ! list_only )); then
    if ! command -v uv >/dev/null 2>&1; then
        printf 'Install uv before launching the grid.\n' >&2
        exit 2
    fi
    # Sync once before parallel jobs, rather than letting each uv run sync concurrently.
    uv sync
fi

run_root="${RUN_ROOT:-run_logs/ppo_tuning/$(date +%Y%m%d-%H%M%S)}"
if (( list_only )); then
    printf 'job\tlearning_rate\tn_steps\tbatch_size\tn_epochs\tent_coef\ttimesteps\tfinal_eval_episodes\n'
else
    if [[ -e "$run_root" ]]; then
        printf 'Run directory already exists: %s\n' "$run_root" >&2
        exit 2
    fi
    mkdir -p "$run_root"
    printf 'job\tlearning_rate\tn_steps\tbatch_size\tn_epochs\tent_coef\ttimesteps\teval_freq\teval_episodes\tfinal_eval_episodes\tseed\tcore\tpath\n' > "$run_root/manifest.tsv"
    printf 'job\tstatus\n' > "$run_root/status.tsv"
    printf 'Experiment root: %s\n' "$run_root"
    printf 'TensorBoard: uv run --no-sync tensorboard --logdir %s\n' "$run_root"
fi

pids=()
ids=()
failures=0

stop_jobs() {
    trap - INT TERM
    for pid in "${pids[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait || true
    exit 130
}
trap stop_jobs INT TERM

finish_batch() {
    local index status
    for index in "${!pids[@]}"; do
        if wait "${pids[$index]}"; then
            status=ok
        else
            status=failed
            failures=$((failures + 1))
        fi
        printf '%s\t%s\n' "${ids[$index]}" "$status" >> "$run_root/status.tsv"
        printf '%s: %s\n' "${ids[$index]}" "$status"
    done
    pids=()
    ids=()
}

launch_job() {
    local id="$1" core="$2" lr="$3" steps="$4" batch="$5" epochs="$6" entropy="$7"
    if (( list_only )); then
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$id" "$lr" "$steps" "$batch" "$epochs" "$entropy" \
            "$timesteps" "$final_eval_episodes"
        return
    fi
    local job_dir="$run_root/$id"
    mkdir -p "$job_dir"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$id" "$lr" "$steps" "$batch" "$epochs" "$entropy" \
        "$timesteps" 50000 256 "$final_eval_episodes" 42 "$core" "$job_dir" \
        >> "$run_root/manifest.tsv"
    (
        exec env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
            NUMBA_NUM_THREADS=1 taskset -c "$core" uv run --no-sync python -B main.py \
            --algorithm ppo --learning-rate "$lr" --gamma 1.0 \
            --ppo-n-steps "$steps" --ppo-batch-size "$batch" \
            --ppo-n-epochs "$epochs" --ppo-ent-coef "$entropy" \
            --timesteps "$timesteps" --num-envs 32 --buffer-size 4096 \
            --eval-freq 50000 --eval-episodes 256 \
            --final-eval-episodes "$final_eval_episodes" \
            --scale-observations --scale-rewards --decoder-backend numba \
            --seed 42 --device cpu --run-dir "$job_dir" \
            > "$job_dir/console.log" 2>&1
    ) &
    pids+=("$!")
    ids+=("$id")
    if (( ${#pids[@]} == max_parallel )); then
        finish_batch
    fi
}

if [[ "$grid_stage" == initial ]]; then
    launch_job ppo_baseline "${cores[${#pids[@]}]}" 3e-4 24 256 10 0.01
    for lr in 2e-4 4e-4; do
        for steps in 24 96; do
            launch_job "ppo_lr${lr}_steps${steps}" "${cores[${#pids[@]}]}" \
                "$lr" "$steps" 256 10 0.01
        done
    done
    for steps in 48 72; do
        launch_job "ppo_steps${steps}" "${cores[${#pids[@]}]}" \
            3e-4 "$steps" 256 10 0.01
    done
    for batch in 128 384; do
        launch_job "ppo_batch${batch}" "${cores[${#pids[@]}]}" \
            3e-4 24 "$batch" 10 0.01
    done
    for epochs in 5 15; do
        launch_job "ppo_epochs${epochs}" "${cores[${#pids[@]}]}" \
            3e-4 24 256 "$epochs" 0.01
    done
else
    # One change at a time around the best 500k-step batch-128 setting.
    launch_job ppo_long_batch128 "${cores[${#pids[@]}]}" 3e-4 24 128 10 0.01
    for lr in 2e-4 4e-4; do
        launch_job "ppo_long_lr${lr}" "${cores[${#pids[@]}]}" \
            "$lr" 24 128 10 0.01
    done
    launch_job ppo_long_steps48 "${cores[${#pids[@]}]}" 3e-4 48 128 10 0.01
    launch_job ppo_long_epochs15 "${cores[${#pids[@]}]}" 3e-4 24 128 15 0.01
    for entropy in 0 0.003 0.03; do
        launch_job "ppo_long_ent${entropy}" "${cores[${#pids[@]}]}" \
            3e-4 24 128 10 "$entropy"
    done
    launch_job ppo_long_batch256 "${cores[${#pids[@]}]}" 3e-4 24 256 10 0.01
fi
if (( list_only )); then
    exit 0
fi
if (( ${#pids[@]} )); then
    finish_batch
fi

printf 'TensorBoard: uv run --no-sync tensorboard --logdir %s\n' "$run_root"
printf 'Results: %s/manifest.tsv and %s/status.tsv\n' "$run_root" "$run_root"
if (( failures )); then
    printf '%s grid jobs failed; inspect their console.log files.\n' "$failures" >&2
    exit 1
fi
