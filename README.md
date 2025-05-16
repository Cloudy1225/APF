# Towards Anomaly-Aware Pre-Training and Fine-Tuning for Graph Anomaly Detection

Official Implementation of Towards Anomaly-Aware Pre-Training and Fine-Tuning for Graph Anomaly Detection.

- `model.py` implements low- and high-pass encoders, MLP, pre-training objectives.
- `finetune.py` implements different strategies for aggregating low- and high-pass node representations.
- `evaluate.py` implements performance metrics, fine-tuning epochs.
- `mrqsampler.py` implements Rayleigh Quotient-guided subgraph sampling.
- `train.conf.yaml` saves specific hyperparameters for each dataset.



## Getting Started

### Setup Environment

To run the code, please install the following libraries: dgl==2.4.0+cu124, torch==2.4.0, numpy==2.1.3, scipy==1.14.1



### Preparing Datasets

We use [ten datasets](https://drive.google.com/file/d/1txzXrzwBBAOEATXmfKzMUUKaXh6PJeR1/view?usp=sharing) provided by [GADBench](https://github.com/squareRoot3/GADBench). After downloading, unzip all the files into the `datasets` folder.

Due to the Copyright of [DGraph-Fin](https://dgraph.xinye.com/introduction) and [Elliptic](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set), you need to download these datasets by yourself. The script to preprocess DGraph-Fin and Elliptic can be found in [GADBench/preprocess.ipynb](https://github.com/squareRoot3/GADBench/blob/master/preprocess.ipynb). You can also preprocess your own dataset according to the notebook.



### Model Configuration

Model configurations/hyperparameters are provided in the `train.conf.yaml`.



### Training and Evaluation

```bash
python train.py --dataset reddit
```



## Acknowledgements

The code is implemented based on [GADBench](https://github.com/squareRoot3/GADBench), [UniGAD](https://github.com/lllyyq1121/UniGAD), and [PolyGCL](https://github.com/ChenJY-Count/PolyGCL).