# Runwu-AtomWAM

**Runwu-AtomWAM** is a dual-system embodied manipulation policy for RoboDojo (`arx_x5`, absolute 14-DoF joint control), combining an Event-Memory high-level planner (`RynnBrain1.1-9B` LoRA with learnable `<KEEP>` / `<UPDATE>` decision tokens) with a history-conditioned World-Action Model (`Qwen3-VL-4B-Instruct` LoRA + `FLUX.2-klein-base-4B` VAE + Flow-Matching Action DiT).

This repository provides the standalone **post-training + inference** package (`runwu_atomwam`) and the official [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) full adapter (`xpolicylab_adapter/policy/Runwu_AtomWAM`).

## Repository Structure

```text
Runwu-AtomWAM/
├── runwu_atomwam/                            # Standalone WAM post-training & dual-system inference package
│   ├── data_processing.py                    # RoboDojo HDF5 -> stats & WAM index
│   ├── train_wam.py                          # Flow-Matching WAM + Qwen3-VL LoRA FSDP2/single-GPU trainer & exporter
│   ├── planner_protocol.py                   # Event-Memory schema, parser, controller, HTTP client
│   ├── planner_server.py                     # Standalone HTTP JSON planner server
│   ├── wam_backbone.py                       # Self-contained WAM model, codec, normalizer, loader
│   └── policy.py                             # Dual-system RunwuAtomWAMPolicy & Episode buffers
├── xpolicylab_adapter/policy/Runwu_AtomWAM/  # Drop-in XPolicyLab full policy adapter
├── scripts/verify_pr.sh                      # Static & contract compliance checks
├── download_checkpoints.sh                   # Checkpoint & base-model download script
├── pyproject.toml
└── requirements.txt
```

## Installation

```bash
conda create -n runwu-atomwam python=3.11 -y
conda activate runwu-atomwam
pip install -r requirements.txt
pip install -e .
```

To integrate into an `XPolicyLab` checkout:

```bash
cp -r xpolicylab_adapter/policy/Runwu_AtomWAM /path/to/RoboDojo/XPolicyLab/policy/Runwu_AtomWAM
pip install -e /path/to/RoboDojo/XPolicyLab
```

## Checkpoints & Base Models

Download the released Runwu-AtomWAM checkpoints (ModelScope `saltyfiiiish/Runwu-AtomWAM` by default) and required public base models:

```bash
# Default: ModelScope (saltyfiiiish/Runwu-AtomWAM)
bash download_checkpoints.sh /path/to/RoboDojo/XPolicyLab/policy/Runwu_AtomWAM/weights

# Optional: Hugging Face (asaltyfish/Runwu-AtomWAM)
DOWNLOAD_SOURCE=huggingface bash download_checkpoints.sh /path/to/RoboDojo/XPolicyLab/policy/Runwu_AtomWAM/weights
```

Required public base models (fetched automatically by `download_checkpoints.sh`):
- `DAMO_Academy/RynnBrain1.1-9B` (ModelScope) / `Alibaba-DAMO-Academy/RynnBrain1.1-9B` (Hugging Face)
- `Qwen/Qwen3-VL-4B-Instruct`
- `black-forest-labs/FLUX.2-klein-base-4B` (`vae/` subfolder)

## Data Processing

Convert standard XPolicyLab / RoboDojo HDF5 trajectories (reading trajectory images exclusively via `XPolicyLab.utils.process_data.decode_image_bit`) into `dataset_stats.json` and `wam_index.pt`:

```bash
cd /path/to/RoboDojo/XPolicyLab/policy/Runwu_AtomWAM

# Convert a single task (reads from ${BENCH_ROOT}/final_data/RoboDojo/<task>/arx_x5/data/*.hdf5)
bash process_data.sh RoboDojo cover_blocks arx_x5 joint

# Convert all tasks under a custom raw data root
RUNWU_RAW_DATA_ROOT=/path/to/raw_data RUNWU_RAW_TASK_DIRS=all \
  bash process_data.sh RoboDojo multi_task arx_x5 joint
```

Trajectories containing only a global `instruction` (without subtask or 2D anchor metadata) are handled automatically as task-only samples.

## Post-Training

Run World-Action Model (WAM) post-training on single-GPU (BF16 compute with CPU-offloaded FP32 master/AdamW, ~26 GB VRAM at `local_batch=4`) or multi-GPU `torchrun` FSDP2 (~47 GB/GPU on 2×80 GB GPUs at `local_batch=4`), keeping the released Event-Memory planner frozen for evaluation:

```bash
cd /path/to/RoboDojo/XPolicyLab/policy/Runwu_AtomWAM

# Post-train WAM on 8 GPUs (warm-starting from weights/wam, writes checkpoints/RoboDojo-cover_blocks-arx_x5-joint-0/wam)
bash train.sh RoboDojo cover_blocks arx_x5 joint 0 0,1,2,3,4,5,6,7

# Post-train WAM on 4 GPUs
bash train.sh RoboDojo cover_blocks arx_x5 joint 0 0,1,2,3
```

Training exports an inference-ready WAM bundle directly under `checkpoints/<bench>-<ckpt>-<env>-<action>-<seed>/wam/` (with `SHA256SUMS`), which `eval.sh` resolves automatically alongside the released `weights/planner_adapter/`.

## Evaluation

Run offline debug closed-loop verification and RoboDojo simulation from `XPolicyLab/policy/Runwu_AtomWAM/`:

```bash
cd /path/to/RoboDojo/XPolicyLab/policy/Runwu_AtomWAM

# Offline debug check (plain and encoded RGB)
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo cover_blocks default arx_x5 joint 0 0 0 runwu-atomwam RoboDojo
DEBUG_OBS_ENCODED=1 EVAL_ENV_TYPE=debug bash eval.sh RoboDojo cover_blocks default arx_x5 joint 0 0 0 runwu-atomwam RoboDojo

# RoboDojo simulation (single >=64GB GPU)
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo cover_blocks default arx_x5 joint 0 0 0 runwu-atomwam RoboDojo

# RoboDojo simulation (dual 32GB GPUs)
VLM_GPU_ID=0 WAM_GPU_ID=1 EVAL_ENV_TYPE=sim bash eval.sh RoboDojo cover_blocks default arx_x5 joint 0 0,1 1 runwu-atomwam RoboDojo
```

## Verification

```bash
bash scripts/verify_pr.sh
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
