#!/bin/bash
# System usage monitor for MER-PS training
# Logs GPU utilization, VRAM, CPU load, and RAM usage every 5 seconds

OUTPUT_FILE="${1:-training_system_usage.log}"
INTERVAL=5

echo "=== MER-PS Training System Monitor ===" > "$OUTPUT_FILE"
echo "Started: $(date '+%Y-%m-%d %H:%M:%S')" >> "$OUTPUT_FILE"
echo "Logging every ${INTERVAL}s" >> "$OUTPUT_FILE"
echo "" >> "$OUTPUT_FILE"

# Header
printf "%-19s %8s %9s %10s %8s %8s\n" \
  "timestamp" "gpu_util" "vram_mb" "vram_free" "load_1m" "ram_gb" >> "$OUTPUT_FILE"
printf "%-19s %8s %9s %10s %8s %8s\n" \
  "-------------------" "--------" "---------" "----------" "--------" "--------" >> "$OUTPUT_FILE"

while true; do
  TS=$(date '+%Y-%m-%d %H:%M:%S')

  # GPU stats (first GPU only)
  GPU_STATS=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
  GPU_UTIL=$(echo "$GPU_STATS" | cut -d',' -f1 | xargs)
  VRAM_USED=$(echo "$GPU_STATS" | cut -d',' -f2 | xargs)
  VRAM_FREE=$(echo "$GPU_STATS" | cut -d',' -f3 | xargs)

  # CPU load (1-min average)
  LOAD_1M=$(cut -d' ' -f1 /proc/loadavg)

  # RAM used
  RAM_USED_GB=$(free -g | awk '/^Mem:/{print $3}')

  printf "%-19s %7s%% %8sMB %9sMB %7s %7sGB\n" \
    "$TS" "${GPU_UTIL:-N/A}" "${VRAM_USED:-N/A}" "${VRAM_FREE:-N/A}" "$LOAD_1M" "$RAM_USED_GB" >> "$OUTPUT_FILE"

  sleep "$INTERVAL"
done
