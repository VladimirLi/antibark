#!/bin/bash
# Downloads the YAMNet TF.js model from Kaggle and extracts it into ./model/
set -e

MODEL_DIR="$(dirname "$0")/model"
ARCHIVE="/tmp/yamnet-tfjs.tar.gz"

if [ -f "$MODEL_DIR/model.json" ]; then
  echo "Model already downloaded in $MODEL_DIR"
  exit 0
fi

echo "Downloading YAMNet TF.js model from Kaggle..."
curl -L -o "$ARCHIVE" \
  "https://www.kaggle.com/api/v1/models/google/yamnet/tfJs/tfjs/1/download"

echo "Extracting to $MODEL_DIR..."
mkdir -p "$MODEL_DIR"
tar -xzf "$ARCHIVE" -C "$MODEL_DIR"
rm "$ARCHIVE"

echo "Done. Model files:"
ls -lh "$MODEL_DIR"
