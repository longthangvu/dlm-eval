#!/usr/bin/env bash
# Run one lm-eval benchmark on a model port: the HF reference or a bare-TVM artifact. Called by
# dlmeval.run.suite, which sets every variable; it can also be run by hand.
#
#   MODEL=sdar BACKEND=bare ARTIFACT_DIR=<artifact> TASK=gsm8k LIMIT=50 RESULTS_DIR=<dir> \
#     bash dlmeval/run/eval.sh
#
# TASK: gsm8k | math500 | humaneval | humaneval_plus | mbpp | mbpp_plus | ifeval (generative, 0-shot
#   except mbpp's 3 in-prompt examples, chat template). The budget is the port's eval_defaults
#   (dlmeval/run/lm_eval.py). math500 is MATH-500 (HuggingFaceH4/MATH-500) with the Minerva MATH
#   prompt and scorer (dlmeval/run/tasks/minerva_math).
#   Long generation (protocol 1.1 [long_generation]; dlmeval/run/tasks/longgen): gsm8k_multi18 |
#   gsm8k_multi24 (18 or 24 GSM8K train problems in one prompt) | longgen_essay (ten article prompts).
#
# Env:
#   MODEL         model port under dlmeval/models/  (required)
#   BACKEND       hf | bare                          (required)
#   TASK          see above                          (required)
#   RESULTS_DIR   output directory                   (required)
#   ARTIFACT_DIR  TVM artifact directory             (BACKEND=bare)
#   DEVICE        cuda:0 | mps | ...                 (default cuda:0)
#   LIMIT         lm-eval --limit: the first LIMIT documents (default: the full set)
#   MODEL_ARGS    extra runner args, comma-separated
#   EXTRA_ARGS    extra lm-eval arguments, word-split (e.g. --log_samples)
#   DRYRUN=1      print the lm-eval command instead of running it
#
# humaneval*/mbpp* EXECUTE MODEL-GENERATED PYTHON on this machine (--confirm_run_unsafe_code).
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
tasks_dir="$root/dlmeval/run/tasks"

: "${MODEL:?set MODEL}"
: "${BACKEND:?set BACKEND=hf|bare}"
: "${TASK:?set TASK (see header)}"
: "${RESULTS_DIR:?set RESULTS_DIR}"

model_args="model=${MODEL},backend=${BACKEND},device=${DEVICE:-cuda:0}"
case "$BACKEND" in
  hf) ;;
  bare) model_args="${model_args},artifact_dir=${ARTIFACT_DIR:?set ARTIFACT_DIR}" ;;
  *) echo "BACKEND must be hf or bare, got '$BACKEND'" >&2; exit 1 ;;
esac

fewshot=()
unsafe=()
include=(--include_path "$tasks_dir")
case "$TASK" in
  gsm8k)          tasks=gsm8k_local;           fewshot=(--num_fewshot 0) ;;
  ifeval)         tasks=ifeval;                fewshot=(--num_fewshot 0); include=() ;;
  humaneval)      tasks=humaneval_local;       fewshot=(--num_fewshot 0); unsafe=(--confirm_run_unsafe_code) ;;
  humaneval_plus) tasks=humaneval_plus_local;  fewshot=(--num_fewshot 0); unsafe=(--confirm_run_unsafe_code) ;;
  mbpp)           tasks=mbpp_local;            unsafe=(--confirm_run_unsafe_code) ;;
  mbpp_plus)      tasks=mbpp_plus_local;       unsafe=(--confirm_run_unsafe_code) ;;
  math500)        tasks=minerva_math500_local ;;
  gsm8k_multi18)  tasks=gsm8k_multi18_local;   fewshot=(--num_fewshot 0) ;;
  gsm8k_multi24)  tasks=gsm8k_multi24_local;   fewshot=(--num_fewshot 0) ;;
  longgen_essay)  tasks=longgen_essay_local;   fewshot=(--num_fewshot 0) ;;
  *) echo "unknown TASK '$TASK'" >&2; exit 1 ;;
esac
model_args="${model_args},eval_kind=gen,eval_task=${TASK}"
[ -n "${MODEL_ARGS:-}" ] && model_args="${model_args},${MODEL_ARGS}"
if [ ${#unsafe[@]} -gt 0 ]; then
  export HF_ALLOW_CODE_EVAL="${HF_ALLOW_CODE_EVAL:-1}"
  echo "WARNING: $TASK executes model-generated code on this machine (--confirm_run_unsafe_code)." >&2
fi

limit_args=()
[ -n "${LIMIT:-}" ] && limit_args=(--limit "$LIMIT")
read -r -a extra_args <<< "${EXTRA_ARGS:-}"

cmd=(
  accelerate launch -m dlmeval.run.lm_eval
  --model dlm
  --tasks "$tasks" ${fewshot[@]+"${fewshot[@]}"} --batch_size 1
  --apply_chat_template --fewshot_as_multiturn
  ${include[@]+"${include[@]}"} ${unsafe[@]+"${unsafe[@]}"}
  --model_args "${model_args},results_dir=$RESULTS_DIR"
  --output_path "$RESULTS_DIR/lm_eval_results.json"
  ${limit_args[@]+"${limit_args[@]}"} ${extra_args[@]+"${extra_args[@]}"}
)
if [ "${DRYRUN:-0}" = "1" ]; then
  printf '%q ' "${cmd[@]}"; echo
else
  "${cmd[@]}"
fi
