<div align="center">

  <h1 style="font-size: 32px; font-weight: bold;"> [CVPR 2026] EagleVision: A Dual-Stage Framework with BEV-grounding-based Chain-of-Thought for Spatial Intelligence </h1>
</div>

## News

- 2026/03/18: 🚀 We have released the training code. 
- 2026/02/21: 🎉 Congratulations, EagleVision is accepted by CVPR 2026. We will release the code and more soon.

## Quick Start

### Prepare Dataset

The training data should be in Parquet format with the following schema:

| Column | Type | Description |
|---|---|---|
| `prompt` | `list[dict]` | Chat messages, user message should contain `<image>` placeholder |
| `images` | `list[bytes]` | BEV overview image(s) |
| `extra_info` | `dict` | Must contain `answer`, `question`, `base_data_path`, `scene_name`, `meta_json_path`, `image_dir_path` |

Each scene needs a BEV metadata JSON file (pointed to by `meta_json_path`) with per-frame camera info:
```json
[
  {"file": "000001.jpg", "bev_cam_pos": [x, y], "bev_cam_dir": [dx, dy]},
  ...
]
```

The code of dataset will be comming soon.

### Training

```bash
# Set paths
export MODEL_PATH=/path/to/Qwen3-VL-7B-Instruct
export DATASET_TRAIN=/path/to/data/train.parquet
export DATASET_VAL=/path/to/data/val.parquet

# 2-node 16-GPU training (default)
bash recipe/eaglevision/run_eaglevision_vsibench_grpo.sh
```

### Evaluation

```bash
python3 -m verl.trainer.main_eval \
    --config-path=recipe/eaglevision/configs \
    --config-name=eaglevision_vsibench_grpo \
    actor_rollout_ref.model.path=/path/to/trained_checkpoint \
    data.val_files=/path/to/data/test.parquet
```

## Licence

This project is released under [Apache License](./LICENSE).

## Acknowledgment

This project is mainly based on the following projects:
- [Verl](https://github.com/verl-project/verl)
- [DeepEyes](https://github.com/Visual-Agent/DeepEyes)

## Citation

```
@article{wan2025eaglevision,
  title={EagleVision: A Dual-Stage Framework with BEV-grounding-based Chain-of-Thought for Spatial Intelligence},
  author={Wan, Jiaxu and Wang, Xu and Xie, Mengwei and Zhang, Hang and Xu, Mu and Han, Yang and Zhang, Hong and Yuan, Ding and Yang, Yifan},
  journal={arXiv preprint arXiv:2512.15160},
  year={2025}
}
```




