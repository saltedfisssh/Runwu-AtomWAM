# Runwu-AtomWAM

**Runwu-AtomWAM** is an end-to-end World-Action Model (WAM) for RoboDojo (`arx_x5`, 14-DoF joint control). This repository provides the standalone training and inference package (`runwu_atomwam`), the offline R2W2R data pipeline (`r2w2r`), and the [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) policy adapter (`xpolicylab_adapter/policy/Runwu_AtomWAM`).

Official benchmark results are tracked on the [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Repository Structure

```text
Runwu-AtomWAM/
├── runwu_atomwam/                            # Training and inference package
│   ├── history.py                            # Temporal history samplers and episode buffer
│   ├── codecs.py                             # Observation mosaics, normalizers, and prompt codecs
│   ├── visual_aug.py                         # Online tri-camera visual augmentation
│   ├── wam_backbone.py                       # Model backbone and checkpoint loader
│   ├── policy.py                             # Inference policy entrypoint
│   ├── data_processing.py                    # RoboDojo HDF5 data processor
│   └── train_wam.py                          # Distributed WAM training and export entrypoint
├── r2w2r/                                    # Config-driven offline R2W2R digital twin pipeline
│   ├── scene_config.py                       # Tabletop geometry, camera, and physics config
│   ├── urdf_prep.py                          # Robot URDF and mesh preprocessing
│   ├── background_extract.py                 # Median static background extractor CLI
│   ├── hybrid_composite.py                   # Foreground masking, color calibration, and compositing
│   ├── twin_env.py                           # Isaac Sim RTX digital twin wrapper
│   └── generate_r2w2r_trajectories.py        # Offline R2W2R synthesis and HDF5 export CLI
├── xpolicylab_adapter/policy/Runwu_AtomWAM/  # XPolicyLab policy adapter
├── scripts/                                  # Standalone data, training, and evaluation scripts
│   ├── process_data.sh                       # RoboDojo HDF5 data conversion entrypoint
│   ├── train.sh                              # Multi-node distributed WAM training launcher
│   └── eval.sh                               # Evaluation launcher via XPolicyLab adapter
├── download_checkpoints.sh                   # Checkpoint and base-model downloader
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

## Checkpoints

Download the released Runwu-AtomWAM checkpoint (ModelScope `saltyfiiiish/Runwu-AtomWAM` by default) and required public base models (`Qwen/Qwen3-VL-4B-Instruct`, `black-forest-labs/FLUX.2-klein-base-4B` VAE) with SHA-256 verification:

```bash
# ModelScope (default)
bash download_checkpoints.sh /path/to/RoboDojo/XPolicyLab/policy/Runwu_AtomWAM/weights

# Hugging Face (optional)
DOWNLOAD_SOURCE=huggingface bash download_checkpoints.sh /path/to/RoboDojo/XPolicyLab/policy/Runwu_AtomWAM/weights
```

## Data Processing

Convert standard XPolicyLab / RoboDojo HDF5 trajectories (decoding images exclusively via `XPolicyLab.utils.process_data.decode_image_bit`):

```bash
cd /path/to/RoboDojo/XPolicyLab/policy/Runwu_AtomWAM
bash process_data.sh RoboDojo cover_blocks arx_x5 joint
```

## Offline R2W2R Data Pipeline

Extract static backgrounds and synthesize physically verified RoboDojo HDF5 trajectories from a scene configuration JSON:

```bash
python -m r2w2r.background_extract --input-dir /path/to/demos --output-dir /path/to/scene_bg
python -m r2w2r.generate_r2w2r_trajectories --scene-config /path/to/scene.json --output-dir /path/to/r2w2r_out --num-episodes 100
```

## Training

- Default training configuration: 32× NVIDIA H100 (80 GB) GPUs (4 nodes × 8 GPUs via distributed FSDP2), 100,000 steps (`RUNWU_WAM_STEPS=100000`).

```bash
cd /path/to/RoboDojo/XPolicyLab/policy/Runwu_AtomWAM

# Multi-node distributed training (4 nodes x 8 GPUs, run on each node with RUNWU_NODE_RANK=0..3)
RUNWU_NNODES=4 RUNWU_NODE_RANK=0 RUNWU_MASTER_ADDR=<master_ip> RUNWU_MASTER_PORT=29500 \
  bash train.sh RoboDojo multi_task arx_x5 joint 0 0,1,2,3,4,5,6,7
```

## Evaluation

Inference and simulation run on a single **>= 32 GB GPU** (e.g., RTX 5090 / RTX PRO 6000 / H100):

```bash
cd /path/to/RoboDojo/XPolicyLab/policy/Runwu_AtomWAM

# Offline debug check (plain and encoded RGB)
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo cover_blocks default arx_x5 joint 0 0 0 runwu-atomwam RoboDojo
DEBUG_OBS_ENCODED=1 EVAL_ENV_TYPE=debug bash eval.sh RoboDojo cover_blocks default arx_x5 joint 0 0 0 runwu-atomwam RoboDojo

# RoboDojo simulation
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo cover_blocks default arx_x5 joint 0 0 0 runwu-atomwam RoboDojo
```

## Acknowledgments

Built upon open-source Apache-2.0 foundations:
- [Awomo-0.5](https://github.com/Awomo-WestlakeDI/Awomo-0.5)
- [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
- [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) VAE
- [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) and [RoboDojo](https://robodojo-benchmark.com/)

## License

Apache License 2.0. See [LICENSE](LICENSE).
