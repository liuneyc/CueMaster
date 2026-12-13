#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/root/cuemaster
ART="$ROOT/training/sft/artifacts"
LOG=/root/cuemaster_train.log

exec > >(tee -a "$LOG") 2>&1
trap 'echo "FAILED at line $LINENO"; touch /root/cuemaster_train.failed' ERR

source /root/miniconda3/etc/profile.d/conda.sh
conda activate myconda

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

cd "$ROOT"
mkdir -p "$ART"

echo "START $(date -Is)"
nvidia-smi
python --version

MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct
MODEL_REV=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
MODEL_DIR=/root/models/Qwen2.5-1.5B-Instruct
MODEL_BASE="https://www.modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct/resolve/master"
mkdir -p "$MODEL_DIR"
for file in \
  config.json \
  generation_config.json \
  merges.txt \
  model.safetensors \
  tokenizer_config.json \
  tokenizer.json \
  vocab.json
do
  if [ ! -s "$MODEL_DIR/$file" ]; then
    echo "Downloading $file from ModelScope"
    curl -fL --retry 8 --retry-delay 2 --continue-at - \
      "$MODEL_BASE/$file" -o "$MODEL_DIR/$file"
  fi
done

HF_MODEL_ROOT="/root/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct"
HF_SNAPSHOT="$HF_MODEL_ROOT/snapshots/$MODEL_REV"
mkdir -p "$HF_SNAPSHOT" "$HF_MODEL_ROOT/refs"
printf '%s' "$MODEL_REV" > "$HF_MODEL_ROOT/refs/main"
for file in "$MODEL_DIR"/*; do
  ln -sfn "$file" "$HF_SNAPSHOT/$(basename "$file")"
done
export HF_HUB_OFFLINE=1

python -m pip install --upgrade \
  torch==2.9.1 \
  --index-url https://download.pytorch.org/whl/cu128

python -m pip install \
  transformers==4.57.6 \
  trl==1.18.2 \
  peft==0.22.0 \
  accelerate==1.16.0 \
  datasets==5.0.1 \
  safetensors==0.8.0 \
  tokenizers==0.22.2 \
  huggingface-hub==0.36.2 \
  hf-xet==1.8.2 \
  PyYAML==6.0.4 \
  matplotlib==3.11.2 \
  sentencepiece==0.2.3 \
  protobuf==7.37.0 \
  pytest==9.2.0

python -m training.sft.environment_check --output "$ART/environment.json"
python -m pytest training/sft/tests -q
python -m training.sft.prepare_dataset \
  --tokenizer Qwen/Qwen2.5-1.5B-Instruct \
  --max-length 4096

python -m training.sft.train_sft \
  --config training/sft/config.yaml \
  --output-dir training/sft/artifacts/sft_adapter

python -m training.sft.evaluate \
  --input data/prepared/validation.jsonl \
  --output-dir training/sft/artifacts/final_validation \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter training/sft/artifacts/sft_adapter \
  --max-new-tokens 20

python -m training.sft.plot_results \
  --training-log training/sft/artifacts/sft_adapter/training_log.json \
  --val-results training/sft/artifacts/final_validation/val_results.json \
  --figures-dir training/sft/artifacts/figures

cp training/sft/artifacts/sft_adapter/training_log.json "$ART/training_log.json"
cp training/sft/artifacts/final_validation/val_results.json "$ART/val_results.json"
cp training/sft/artifacts/final_validation/val_predictions.jsonl "$ART/val_predictions.jsonl"
cp training/sft/artifacts/final_validation/val_results.csv "$ART/val_results.csv"

python -m training.sft.validate_artifact \
  --adapter training/sft/artifacts/sft_adapter \
  --val-results training/sft/artifacts/final_validation/val_results.json \
  --output training/sft/artifacts/artifact_validation.json

python -m training.sft.make_portable_artifacts \
  training/sft/artifacts/artifact_validation.json \
  training/sft/artifacts/sft_adapter/model_metadata.json \
  training/sft/artifacts/sft_adapter/training_log.json \
  training/sft/artifacts/training_log.json

tar -czf /root/cuemaster_result.tar.gz \
  -C "$ROOT" \
  training/sft/artifacts

sha256sum /root/cuemaster_result.tar.gz > /root/cuemaster_result.tar.gz.sha256
date -Is > "$ART/READY"
echo "COMPLETED $(date -Is)"

