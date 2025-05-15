# Towards Anomaly-Aware Pre-Training and Fine-Tuning for Graph Anomaly Detection

Official Implementation of Towards Anomaly-Aware Pre-Training and Fine-Tuning for Graph Anomaly Detection.

- `model.py` implements low- and high-pass encoders, MLP, pre-training objectives.
- `finetune.py` implements different strategies for aggregating low- and high-pass node representations.
- `evaluate.py` implements performance metrics, fine-tuning epochs.
- `train.conf.yaml` saves specific hyperparameters for each dataset.



## Getting Started

### Setup Environment

To run the code, please install the following libraries: dgl==2.4.0+cu124, torch==2.4.0, numpy==2.1.3, scipy==1.14.1



### Preparing Datasets

We use [ten datasets](https://drive.google.com/file/d/1txzXrzwBBAOEATXmfKzMUUKaXh6PJeR1/view?usp=sharing) provided by [GADBench](https://github.com/squareRoot3/GADBench). After downloading, unzip all the files into the `datasets` folder. We provide an example dataset `reddit`, which does not require manual downloading.

Due to the Copyright of [DGraph-Fin](https://dgraph.xinye.com/introduction) and [Elliptic](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set), you need to download these datasets by yourself. The script to preprocess DGraph-Fin and Elliptic can be found in [GADBench/preprocess.ipynb](https://github.com/squareRoot3/GADBench/blob/master/preprocess.ipynb). You can also preprocess your own dataset according to the notebook.



### Model Configuration

Model configurations/hyperparameters are provided in the `train.conf.yaml`.



### Training and Evaluation

Train model from scratch:

```bash
python train.py --dataset reddit --load_check False
```

Evaluate our provided checkpoints:

```bash
python train.py --dataset reddit --load_check True
```

Ablation study using "Mean" aggregation method:

```bash
python train_ablation.py --dataset reddit --load_check True --finetune Mean
```

Fine-tune with 5 labeled abnormal nodes:

```bash
python train_num_anomalies.py --dataset reddit --load_check True --num_anomalies 5
```

Fine-tune with different values of $p_a$ and $p_n$:

```bash
python train_varying_p.py --dataset reddit --load_check True
```