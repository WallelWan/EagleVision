#!/bin/bash
set -x

# ---- Configuration (override these) ----
MODEL_PATH=${MODEL_PATH:-"/path/to/Qwen3-VL-7B-Instruct"}
DATASET_TRAIN=${DATASET_TRAIN:-"/path/to/vsibench/train.parquet"}
DATASET_VAL=${DATASET_VAL:-"/path/to/vsibench/val.parquet"}

PROJECT_NAME=${PROJECT_NAME:-"eaglevision"}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-"vsibench_grpo_$(date +%m%d)"}

SAVE_DIR=${SAVE_DIR:-"./output/${PROJECT_NAME}/${EXPERIMENT_NAME}"}
LOG_DIR=${LOG_DIR:-"./logs"}

# ---- Training hyperparameters ----
NNODES=${NNODES:-2}
NGPUS=${NGPUS:-8}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
ROLLOUT_N=${ROLLOUT_N:-16}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-20480}
LR=${LR:-1e-6}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-32}
MAX_TURNS=${MAX_TURNS:-5}

# ---- Create directories ----
mkdir -p "${LOG_DIR}"
mkdir -p "${SAVE_DIR}"

# ---- Launch training ----
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    --config-path=recipe/eaglevision/configs \
    --config-name='eaglevision_vsibench_grpo' \
    data.train_files="${DATASET_TRAIN}" \
    data.val_files="[${DATASET_VAL}]" \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.return_raw_chat=True \
    data.filter_overlong_prompts=True \
    algorithm.adv_estimator=grpo \
    algorithm.kl_ctrl.kl_coef=0.0 \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.optim.lr=${LR} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.checkpoint.save_contents="['model','hf_model','optimizer','extra']" \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=${MAX_TURNS} \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=${MAX_TURNS} \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=recipe/eaglevision/configs/video_image_sample_tool_config.yaml \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    trainer.critic_warmup=0 \
    trainer.logger="['console','tensorboard']" \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=${NGPUS} \
    trainer.nnodes=${NNODES} \
    trainer.save_freq=10 \
    trainer.test_freq=10000 \
    trainer.total_epochs=${TOTAL_EPOCHS} \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.default_local_dir="${SAVE_DIR}" \
    +trainer.tensorboard_dir="${SAVE_DIR}/logs/tensorboard" \
    +trainer.rl_logging_board_dir="${SAVE_DIR}/logs/rl_logging_board" \
    2>&1 | tee "${LOG_DIR}/${EXPERIMENT_NAME}.log"
