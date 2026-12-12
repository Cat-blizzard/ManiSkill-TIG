#!/usr/bin/env bash
# Run one bounded command on one previously selected, idle NVIDIA device.
# Use the same existing lock inode as the core runner, without writing to it.
set -euo pipefail
if (( $# < 3 )) || [[ ! $1 =~ ^[0-9]+$ ]] || [[ ! -f $2 ]]; then
    echo 'usage: bash idle_gpu.sh PHYSICAL_INDEX EXISTING_DEVICE_LOCK COMMAND [ARGS ...]' >&2
    exit 2
fi
index=$1
lock=$2
shift 2
wait_s=${MS4_VISION_LOCK_TIMEOUT:-0}
[[ $wait_s =~ ^(0|[1-9][0-9]{0,2})$ ]] && (( wait_s <= 300 )) || exit 2
exec 8<"$lock"
if ! flock -w "$wait_s" -x 8; then
    echo "device lock busy ($lock)" >&2
    exit 75
fi
uuid=$(nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader)
[[ $uuid == GPU-* && $uuid != *$'\n'* ]] || exit 2
echo "locked $lock at $(date -Iseconds)" >&2
# A shared host can have an otherwise idle, persistent service context.
# Only permit one explicitly pre-checked PID, at zero device utilization.
resident=${MS4_VISION_RESIDENT_PID:-}
if [[ -n "$resident" ]]; then
    [[ $resident =~ ^[1-9][0-9]*$ ]] || exit 2
    echo "shared measurement with idle context $resident" >&2
fi
nvidia-smi -i "$uuid" --query-gpu=index,name,uuid,driver_version,memory.total --format=csv >&2
for sample in 1 2 3; do
    row=$(nvidia-smi -i "$uuid" --query-gpu=utilization.gpu,memory.used,pstate --format=csv,noheader,nounits)
    echo "load %, memory MiB, state: $row" >&2
    if ! awk -F, '{exit !($1 ~ /^[ ]*[0-9]+[ ]*$/ && $2 ~ /^[ ]*[0-9]+[ ]*$/ && $1+0 <= 2 && $2+0 < 900)}' <<< "$row"; then
        echo "device is not idle" >&2
        exit 75
    fi
    active=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -n "$active" ]]; then
        if [[ $active != "$resident" || ${row%%,*} != 0 ]]; then
            echo "other compute work is present" >&2
            exit 75
        fi
    fi
    if (( sample < 3 )); then sleep 1; fi
done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid"
export MS4_VISION_GPU_UUID="$uuid"
exec nice -n 10 "$@"
