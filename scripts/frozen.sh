#!/usr/bin/env bash
# Frozen baselines for the encoders of encoders.sh: the encoder is not trained, only a head on its
# mean-pooled embeddings. Compared with encoders.sh, only the training of the encoder changes:
#   bert-large, deberta-v3-large  float32 (as in their full fine-tuning)
#   qwen3-0.6b ... qwen3-8b       bfloat16 (as in their LoRA fine-tuning)
#
# Two heads per encoder, both with the settings chosen for frozen BERT-large (train.py defaults), reused:
#   mlp     the same head as the fine-tuned models: the like-for-like comparison
#   logreg  logistic regression on standardized embeddings: shows how much the MLP suffers from
#           features with very different scales (large in decoders)
#
#   bash scripts/frozen.sh                          # all models, seeds 1234 1 2
#   SEEDS=1234 bash scripts/frozen.sh qwen3-0.6b    # only these
#
# The embeddings are computed once per model and seed (train is shuffled with the seed) and cached in
# embeddings_cache/. Logs go to runs/logs/, runs to runs/.
set -euo pipefail

SEEDS=${SEEDS:-"1234 1 2"}
EXTRA=${EXTRA:-}   # more train.py options, added last (so they override the ones here)
ALL_MODELS="bert-large deberta-v3-large qwen3-0.6b qwen3-1.7b qwen3-4b qwen3-8b"

# sets CHECKPOINT and DTYPE for a model name
model_settings() {
  case $1 in
    bert-large)       CHECKPOINT=google-bert/bert-large-cased; DTYPE=float32 ;;
    deberta-v3-large) CHECKPOINT=microsoft/deberta-v3-large;   DTYPE=float32 ;;
    qwen3-0.6b)       CHECKPOINT=Qwen/Qwen3-0.6B-Base; DTYPE=bfloat16 ;;
    qwen3-1.7b)       CHECKPOINT=Qwen/Qwen3-1.7B-Base; DTYPE=bfloat16 ;;
    qwen3-4b)         CHECKPOINT=Qwen/Qwen3-4B-Base;   DTYPE=bfloat16 ;;
    qwen3-8b)         CHECKPOINT=Qwen/Qwen3-8B-Base;   DTYPE=bfloat16 ;;
    *) echo "unknown model: $1 (one of: $ALL_MODELS)" >&2; exit 1 ;;
  esac
}

mkdir -p runs/logs
for name in ${@:-$ALL_MODELS}; do
  model_settings "$name"
  for seed in $SEEDS; do
    for approach in mlp logreg; do
      uv run train.py --checkpoint $CHECKPOINT --dtype $DTYPE --approach $approach --seed $seed $EXTRA \
        2>&1 | tee runs/logs/frozen-$name-$approach-seed$seed.log
    done
  done
done
