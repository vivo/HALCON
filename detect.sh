#!/bin/bash
# 用法: bash detect.sh <path>

if [ -z "$1" ]; then
  echo "Usage: bash $0 <path>"
  exit 1
fi

WORK_DIR="$1"

IH_LABELS="speech,music"

# # === Step 1: ina detector ===
echo "[INFO] Running ina detector..."
python detect_all.py detect_all --base_root "$WORK_DIR" --detector ina --ih_labels "$IH_LABELS"

# # === Step 2: yamnet detector ===
echo "[INFO] Running yamnet detector..."
python detect_all.py detect_all --base_root "$WORK_DIR" --detector yamnet --ih_labels "$IH_LABELS"

# === Step 3: panns detector ===
echo "[INFO] Running panns detector..."
python detect_all.py detect_all --base_root "$WORK_DIR" --detector panns --ih_labels "$IH_LABELS"

# # === Step 4: fuse results ===
echo "[INFO] Fusing results..."
python detect_all.py fuse_all --base_root "$WORK_DIR" --ih_labels "$IH_LABELS"

echo "[INFO] All evaluations finished successfully."
