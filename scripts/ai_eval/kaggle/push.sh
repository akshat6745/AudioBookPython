#!/bin/zsh
# Push the eval as a private Kaggle GPU script kernel.
#   push.sh BUILD_DIR "book1,book2" "model1,model2" [max_chapters] [deadline_min]
set -e
here=${0:A:h}; build=$1; books=$2; models=$3; cap=${4:-0}; deadline=${5:-0}
mkdir -p $build
{
  print -r -- "import os"
  print -r -- "os.environ.setdefault('EVAL_BOOKS', '$books')"
  print -r -- "os.environ.setdefault('EVAL_MODELS', '$models')"
  print -r -- "os.environ.setdefault('EVAL_MAX_CHAPTERS', '$cap')"
  print -r -- "os.environ.setdefault('EVAL_DEADLINE_MIN', '$deadline')"
  cat $here/run_eval.py
} > $build/audiobook-ai-eval.py
cat > $build/kernel-metadata.json <<JSON
{
  "id": "akshataggarwal9812/audiobook-ai-eval",
  "title": "audiobook-ai-eval",
  "code_file": "audiobook-ai-eval.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_tpu": false,
  "enable_internet": true,
  "dataset_sources": ["akshataggarwal9812/audiobook-ai-eval-chapters"],
  "kernel_sources": [],
  "competition_sources": [],
  "model_sources": [],
  "keywords": [],
  "machine_shape": "NvidiaTeslaT4"
}
JSON
${KAGGLE:-kaggle} kernels push -p $build
