#!/bin/bash
# Submit the scaling grid, one LSF job per run (see the plan's run grid).
#
#   bash hpc/submit_scaling.sh smoke     100k: one Lloyd and one e-means (T=5) job, seed 0
#   bash hpc/submit_scaling.sh grid      the whole grid (20k .. full), skips runs already in results/scaling
#   bash hpc/submit_scaling.sh kcheck    side check: k = 4*sqrt(n) at 300k, seed 0
#   DRY=1 bash hpc/submit_scaling.sh grid   only print the bsub commands
#   DRY=script bash hpc/submit_scaling.sh smoke   also print each job script
#
# Every job asks for the same CPU model when CPU_MODEL is set, e.g.
#   CPU_MODEL=XeonGold6226R bash hpc/submit_scaling.sh grid
# (check the exact model names with `nodestat -F hpc`).
# AFTER="done(<jobid>)" makes every job wait for another job, e.g. the smoke test.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p hpc/logs results/scaling

walltime() {   # generous hh:mm per n; Lloyd at the full set is the slowest job
    case "$1" in
        20000|100000) echo 1:00 ;;
        300000) echo 2:00 ;;
        1000000) echo 6:00 ;;
        *) echo 12:00 ;;
    esac
}

mem_gb() {   # memory per core (8 cores): the full set needs ~10 GB in one process
    case "$1" in
        20000|100000|300000) echo 2 ;;
        1000000) echo 4 ;;
        *) echo 12 ;;
    esac
}

submit() {   # submit N METHOD SEED [T] [K]
    local n=$1 method=$2 seed=$3 T=${4:-} K=${5:-}
    local name="sc_n${n}_${method}${T:+_T$T}_s${seed}${K:+_k$K}"
    local cmd=(bsub -J "$name" -W "$(walltime "$n")" -o "hpc/logs/%J_${name}.out" -e "hpc/logs/%J_${name}.err")
    [ -n "${AFTER:-}" ] && cmd+=(-w "$AFTER")   # optional LSF dependency, e.g. AFTER="done(123)"
    local m; m=$(mem_gb "$n")
    # memory goes into the script text: -R/-M on the command line would clash with the #BSUB lines
    # kill limit: +1 GB for small jobs; DTU allows only +5 % for big ones, so equal there
    local lim=$((m + 1)); [ "$m" -ge 8 ] && lim=$m
    local script; script=$(sed -e "s/rusage\[mem=4GB\]/rusage[mem=${m}GB]/" -e "s/-M 5GB/-M ${lim}GB/" hpc/scaling.lsf)
    # likewise the CPU model: a -R on the command line would replace the script's -R lines
    if [ -n "${CPU_MODEL:-}" ]; then
        script=$(sed "s/^#BSUB -q hpc$/#BSUB -q hpc\n#BSUB -R \"select[model == $CPU_MODEL]\"/" <<< "$script")
    fi
    # the run settings go into the script text too: DTU's LSF does not pass the submitting
    # shell's environment into the job (the smoke jobs failed with "N: unbound variable")
    script=$(sed "s|^source hpc/common.sh$|export N=$n METHOD=$method SEED=$seed T=$T K=$K\nsource hpc/common.sh|" <<< "$script")
    echo "N=$n METHOD=$method SEED=$seed T=$T K=$K mem=${m}GB/core ${CPU_MODEL:+model=$CPU_MODEL }${cmd[*]}"
    if [ -n "${DRY:-}" ]; then
        [ "$DRY" = script ] && printf '%s\n' "$script"
    else
        "${cmd[@]}" <<< "$script"
    fi
}

case "${1:-}" in
    smoke)
        submit 100000 lloyd 0
        submit 100000 emeans 0 5
        ;;
    grid)
        for n in 20000 100000 300000 1000000; do
            for seed in 0 1 2; do
                submit "$n" lloyd "$seed"
                for T in 1 2 3 5 10; do submit "$n" emeans "$seed" "$T"; done
            done
        done
        submit full lloyd 0
        for T in 1 3 5; do submit full emeans 0 "$T"; done
        ;;
    kcheck)
        k=$(python3 -c "import math; print(int(4 * math.sqrt(300000)))")
        submit 300000 lloyd 0 "" "$k"
        for T in 1 3 5; do submit 300000 emeans 0 "$T" "$k"; done
        ;;
    *)
        sed -n '2,13p' "$0"; exit 1 ;;
esac
