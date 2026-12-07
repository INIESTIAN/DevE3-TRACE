# DevE3-TRACE

Official implementation of **Grounding contrastive learning in the physics of nanoelectronic devices**.

TRACE (Transport-informed Representation Alignment via Contrastive Embeddings) is a physics-guided contrastive learning framework that aligns atomistic device representations according to their transport behaviour. DevE3 is a device-aware E(3)-equivariant encoder that combines local message passing with global self-attention to capture atomic geometry and the electrical environment.

## Overview

TRACE consists of three training stages:

1. **Physics-guided pretraining:** learn transport-aware representations from analytical physical priors without first-principles labels.
2. **Spectral calibration:** refine the learned representations using similarities between a small subset of DFT–NEGF transmission spectra.
3. **Supervised fine-tuning:** adapt the pretrained encoder to transmission prediction and other physical observables.

The framework also supports device-adapted CGCNN [1], MEGNet [2] and ALIGNN [3] encoders.

## Repository structure

```text
DevE3-TRACE/
├── 01_deve3_scratch/    # DevE3 trained from scratch
├── 02_deve3_TRACE/      # DevE3 with TRACE (Stages 1–3)
├── 03_cgcnn_TRACE/      # DeviceAdaptedCGCNN with TRACE
├── 04_megnet_TRACE/     # DeviceAdaptedMEGNet with TRACE
├── 05_alignn_TRACE/     # DeviceAdaptedALIGNN with TRACE
├── 06_physical_targets/ # DOS, potential and current density prediction
├── weights/             # Model checkpoints for the four encoders
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/INIESTIAN/DevE3-TRACE.git
cd DevE3-TRACE
pip install -r requirements.txt
```

The implementation is based on PyTorch (>=2.4) and e3nn. A CUDA-enabled GPU is recommended for training.

## Training

The main scripts for DevE3-TRACE are:

| Step | Script |
| --- | --- |
| Build physical priors | `02_deve3_TRACE/stage12/scripts/build_operator_prior.py` |
| Stage 1 | `02_deve3_TRACE/stage12/scripts/train_stage1_op_prior.py` |
| Select reference spectra | `02_deve3_TRACE/stage12/scripts/select_metric_anchors.py` |
| Stage 2 | `02_deve3_TRACE/stage12/scripts/train_stage2_exact_metric.py` |
| Stage 3 | `02_deve3_TRACE/stage3_resume/scripts/train_npz.py` |

For the available training arguments, run the corresponding script with `--help`, for example:

```bash
python 02_deve3_TRACE/stage12/scripts/train_stage1_op_prior.py --help
```

Training from scratch is provided in `01_deve3_scratch/scripts/train_npz.py`. For downstream predictions of density of states (DOS), effective potential, electrostatic difference potential and current density, see `06_physical_targets/scripts/train_other_targets.py`.

## Data availability

The DFT–NEGF dataset used in this study comprises 24,289 device states across nine channel materials. The dataset is maintained as an in-house research database and is not publicly available. For data access requests, please contact the corresponding author, Ruge Quhe (quheruge@bupt.edu.cn).

## Model weights

Model checkpoints for DevE3-TRACE, CGCNN-TRACE, MEGNet-TRACE and ALIGNN-TRACE are available in [`weights/`](weights/).

## Citation

If you use this code or the model weights, please cite:

> Xintian Liu, Yinge Niu, Weishen Li, Xinyue Zou, Xinying Sun and Ruge Quhe. *Grounding contrastive learning in the physics of nanoelectronic devices*.

## References

1. **CGCNN:** Xie, T. and Grossman, J. C. [Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties](https://doi.org/10.1103/PhysRevLett.120.145301). *Physical Review Letters* **120**, 145301 (2018).
2. **MEGNet:** Chen, C., Ye, W., Zuo, Y., Zheng, C. and Ong, S. P. [Graph Networks as a Universal Machine Learning Framework for Molecules and Crystals](https://doi.org/10.1021/acs.chemmater.9b01294). *Chemistry of Materials* **31**, 3564–3572 (2019).
3. **ALIGNN:** Choudhary, K. and DeCost, B. [Atomistic Line Graph Neural Network for Improved Materials Property Predictions](https://doi.org/10.1038/s41524-021-00650-1). *npj Computational Materials* **7**, 185 (2021).

## License and contact

The source code and model weights are released under the [MIT License](LICENSE).

For questions, please contact Ruge Quhe (quheruge@bupt.edu.cn).
