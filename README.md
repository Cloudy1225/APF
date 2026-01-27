# APF: Towards Anomaly-Aware Pre-Training and Fine-Tuning for Graph Anomaly Detection

This repository contains the official PyTorch implementation of:

> **Towards Anomaly-Aware Pre-Training and Fine-Tuning for Graph Anomaly Detection**  
> Yunhui Liu, Jiashun Cheng, Yiqing Lin, Qizhuo Xie, Jia Li, Fugee Tsung, Hongzhi Yin, Tao Zheng, Jianhua Zhao, Tieke He  
> NJU & HKUST & THU & UQ  
> *ICLR 2026*

---

## 🔍 Overview

**APF** addresses two critical challenges in Graph Anomaly Detection (GAD):

1. **Label Scarcity**: High annotation costs lead to extremely limited labeled data
2. **Homophily Disparity**: Local homophily variations at both node and class levels

### Key Contributions

- **Anomaly-Aware Pre-Training**: Leverages Rayleigh Quotient-guided subgraph sampling and dual spectral filters (low-pass & high-pass) to capture both semantic patterns and anomaly cues without supervision
- **Granularity-Adaptive Fine-Tuning**: Employs node- and dimension-wise gated fusion with anomaly-aware regularization to adaptively integrate pre-trained representations
- **Theoretical Guarantees**: Proves that APF tends to achieve linear separability under mild conditions
- **State-of-the-Art Performance**: Achieves significant improvements across 10 benchmark datasets (avg. +6.7% AUPRC, +3.8% AUROC, +6.2% Rec@K)

---

## 📂 Project Structure

```
APF/
├── train.py             # Main training script
├── evaluate.py          # Evaluation utilities
├── finetune.py          # Fine-tuning implementation
├── model.py             # APF architecture
├── dataloader.py        # Dataset loading & preprocessing
├── mrqsampler.py        # Rayleigh Quotient-guided sampler
├── utils.py             # Helper functions
├── train.conf.yaml      # Default hyperparameters
├── datasets/            # Dataset directory (to be created)
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

Install the required dependencies:

```bash
# Core dependencies
pip install torch==2.4.0
pip install dgl==2.4.0+cu124
pip install numpy==2.1.3
pip install scipy==1.14.1
pip install pyyaml scikit-learn
```

**Tested Environment:**
- Python 3.8+
- PyTorch 2.4.0
- DGL 2.4.0 with CUDA 12.4
- NVIDIA Tesla V100 (32GB)

### Dataset Preparation

1. **Download GADBench Datasets** (10 datasets)
   
   Download from [Google Drive](https://drive.google.com/file/d/1txzXrzwBBAOEATXmfKzMUUKaXh6PJeR1/view?usp=sharing) and extract to `./datasets/`:
   
   ```bash
   mkdir datasets
   cd datasets
   # Extract downloaded files here
   ```

2. **Additional Datasets** (Copyright-protected)
   
   - **DGraph-Fin**: Download from [DGraph Official Site](https://dgraph.xinye.com/introduction)
   - **Elliptic**: Download from [Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
   
   Preprocessing scripts available in [GADBench/preprocess.ipynb](https://github.com/squareRoot3/GADBench/blob/master/preprocess.ipynb)

**Supported Datasets:**
| Dataset | Domain | Nodes | Edges | Features | Anomaly % |
|---------|--------|-------|-------|----------|-----------|
| Reddit | Social Media | 10,984 | 168K | 64 | 3.3% |
| Weibo | Social Media | 8,405 | 408K | 400 | 10.3% |
| Amazon | E-commerce | 11,944 | 4.4M | 25 | 9.5% |
| YelpChi | E-commerce | 45,954 | 3.8M | 32 | 14.5% |
| T-Finance | Finance | 39,357 | 21.2M | 10 | 4.6% |
| Elliptic | Finance | 203,769 | 234K | 166 | 9.8% |
| Tolokers | Crowdsourcing | 11,758 | 519K | 10 | 21.8% |
| Questions | Q&A Platform | 48,921 | 154K | 301 | 3.0% |
| DGraph-Fin | Finance | 3.7M | 4.3M | 17 | 1.3% |
| T-Social | Social Network | 5.8M | 73.1M | 10 | 3.0% |

---

## 📊 Model Configuration

Hyperparameters are configured in `train.conf.yaml`. Key settings:

```yaml
default:
  pt_lr: 0.001
  pt_wd: 0.0
  pt_epoch: 200
  patience: 20
  pt_drop: 0.0
  hid_dim: 32
  conv_norm: none  # none, batch, layer
  feat_trans: no  # no, l1, l2, bt, row conv_normalized features
  K: 3 # polynomial filter order
  one_hop: True
  dual_disc: False  # True: two discriminators for low- and high- filters, respectively
  activation: PReLU  # ReLU, ELU, PReLU, Tanh, Identity, ...
  last_activate: True
  ft_lr: 0.01
  ft_wd: 0.0001
  ft_epoch: 500
  ft_drop: 0.0
  bias: rand
  target_p: [0.5, 0.5]  # [p_a, p_n]
```

---

## 🔧 Training and Evaluation

### Basic Usage

Train APF on a specific dataset:

```bash
python train.py --dataset reddit
```

### Training Pipeline

1. **Pre-training Phase**:
   - Extracts Rayleigh Quotient-guided subgraphs
   - Trains dual spectral filters (low-pass & high-pass)
   - Optimizes anomaly-aware contrastive objective

2. **Fine-tuning Phase**:
   - Freezes pre-trained encoders
   - Learns gated fusion coefficients
   - Optimizes with classification + regularization loss

### Evaluation Metrics

- **AUPRC**: Area Under Precision-Recall Curve (primary metric)
- **AUROC**: Area Under ROC Curve
- **Rec@K**: Recall at top-K predictions (K = # test anomalies)

**Note**: We prioritize AUPRC over F1-score to avoid threshold selection instability under label scarcity.

---

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{liu2026apf,
  title={Towards Anomaly-Aware Pre-Training and Fine-Tuning for Graph Anomaly Detection},
  author={Liu, Yunhui and Cheng, Jiashun and Lin, Yiqing and Xie, Qizhuo and Li, Jia and Tsung, Fugee and Yin, Hongzhi and Zheng, Tao and Zhao, Jianhua and He, Tieke},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=mAVEAimDwV}
}
```

---

## 🙏 Acknowledgements

This implementation builds upon:
- [GADBench](https://github.com/squareRoot3/GADBench) - Benchmark and dataset splits
- [UniGAD](https://github.com/lllyyq1121/UniGAD) - MRQSampler implementation
- [PolyGCL](https://github.com/ChenJY-Count/PolyGCL) - Spectral filter parameterization

