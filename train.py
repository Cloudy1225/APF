import argparse

import numpy as np
import torch
from dataloader import load_data
from torch.optim import Adam

from utils import get_training_config, set_seed, get_logger
from model import ChebNetII, DualDGI
from evaluate import Evaluator4GAD
from mrqsampler import mrqsample

from finetune import (LowFineTune, HighFineTune, ConcatFineTune, MeanFineTune,
                      ScalarVectorFineTune, AttentionFineTune, NDAdaptiveFineTune)


parser = argparse.ArgumentParser(description='PyTorch DGL implementation')

parser.add_argument('--device', type=int, default=0)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--semi', type=bool, default=True)
parser.add_argument('--dataset', type=str, default='reddit',
                    choices=['reddit', 'weibo', 'amazon', 'yelp', 'tfinance',
                             'elliptic', 'tolokers', 'questions', 'dgraphfin', 'tsocial'])
parser.add_argument('--finetune', type=str, default='NDAdaptive',
                    choices=['Low', 'High', 'Mean', 'Concat', 'Scalar',
                             'Vector', 'Attention', 'WoReg', 'NDAdaptive'])
parser.add_argument('--load_check', type=bool, default=False)

args = parser.parse_args()

device = f'cuda:{args.device}' \
    if torch.cuda.is_available() else 'cpu'
conf = get_training_config(args.dataset, config_path='train.conf.yaml')
conf = dict(args.__dict__, **conf)

logger = get_logger(f'./logs/{args.dataset}.log')
logger.info(str(conf))


"""Load Dataset"""
set_seed(args.seed)
g, features, labels, masks = load_data(args.dataset, semi=args.semi, feat_trans=conf['feat_trans'])
g_mrq = mrqsample(args.dataset, g, features, one_hop=conf['one_hop'])
g_mrq = g_mrq.to(device)
g, features, labels = g.to(device), features.to(device), labels.to(device)

"""Create Model"""
in_dim = features.shape[1]
encoder = ChebNetII(in_dim, conf['hid_dim'], conf['K'],
                  conf['activation'], conf['conv_norm'], conf['last_activate'])
model = DualDGI(conf['hid_dim'], encoder, dual_disc=conf['dual_disc']).to(device)

optimizer = Adam(
    model.parameters(), lr=conf['pt_lr'], weight_decay=conf['pt_wd']
)


"""Pre-Train"""
if args.load_check:
    print("Load checkpoint...")
    model.load_state_dict(torch.load(f"check/{args.dataset}_snapshot.pkl", weights_only=False))
else:
    best_loss = 1e9
    best_epoch = 0
    for epoch in range(1, 1 + conf['pt_epoch']):
        model.train()
        loss_low = model(g, g_mrq, features, lowpass=True)
        optimizer.zero_grad()
        loss_low.backward()
        optimizer.step()

        a = loss_low.item()
        del loss_low

        loss_high = model(g, g_mrq, features, lowpass=False)
        optimizer.zero_grad()
        loss_high.backward()
        optimizer.step()

        b = loss_high.item()
        del loss_high

        loss = a + b
        if loss < best_loss:
            best_loss = loss
            best_epoch = epoch
            torch.save(model.state_dict(), f"best/{args.dataset}_snapshot.pkl")
        else:
            if epoch - best_epoch > conf['patience']:
                break
        if epoch % 10 == 0:
            print(
                f'Epoch {epoch:04d} Loss={loss:.4f}'
            )
    print("Loading {}th epoch".format(best_epoch))
    model.load_state_dict(torch.load(f"best/{args.dataset}_snapshot.pkl", weights_only=False))


"""Fine-Tune"""
set_seed(args.seed)
model.eval()
with torch.no_grad():
    emb_low = model.encoder(g, features, lowpass=True)
    emb_high = model.encoder(g, features, lowpass=False)

num_nodes = emb_low.shape[0]
emb_dim = emb_low.shape[-1]
num_classes = int(max(labels)) + 1

best_val_scores = {'AUROC': [], 'AUPRC': [], 'RecK': []}
best_test_scores = {'AUROC': [], 'AUPRC': [], 'RecK': []}
train_masks, val_masks, test_masks = masks
indices = torch.arange(features.shape[0])
for i in range(train_masks.shape[1]):
    split = {
        'train': indices[train_masks[:, i]],
        'valid': indices[val_masks[:, i]],
        'test': indices[test_masks[:, i]]
    }

    hid_dims = [emb_dim, num_classes]

    fine_tuner = args.finetune
    if fine_tuner == 'Low':
        classifier = LowFineTune(emb_dim=emb_dim,
                                 hid_dims=hid_dims,
                                 dropout=conf['ft_drop'],
                                 activation='ReLU',)
    elif fine_tuner == 'High':
        classifier = HighFineTune(emb_dim=emb_dim,
                                 hid_dims=hid_dims,
                                 dropout=conf['ft_drop'],
                                 activation='ReLU',)
    elif fine_tuner == 'Mean':
        classifier = MeanFineTune(emb_dim=emb_dim,
                                 hid_dims=hid_dims,
                                 dropout=conf['ft_drop'],
                                 activation='ReLU',)
    elif fine_tuner == 'Concat':
        classifier = ConcatFineTune(emb_dim=emb_dim,
                                 hid_dims=hid_dims,
                                 dropout=conf['ft_drop'],
                                 activation='ReLU',)
    elif fine_tuner == 'Scalar':
        classifier = ScalarVectorFineTune(emb_dim=emb_dim,
                                 hid_dims=hid_dims,
                                 dropout=conf['ft_drop'],
                                 activation='ReLU', scalar=True)
    elif fine_tuner == 'Vector':
        classifier = ScalarVectorFineTune(emb_dim=emb_dim,
                                 hid_dims=hid_dims,
                                 dropout=conf['ft_drop'],
                                 activation='ReLU', scalar=False)
    elif fine_tuner == 'Attention':
        classifier = AttentionFineTune(raw_dim=features.shape[1],
                                 emb_dim=emb_dim,
                                 hid_dims=hid_dims,
                                 dropout=conf['ft_drop'],
                                 activation='ReLU')
    elif fine_tuner == 'WoReg':
        classifier = NDAdaptiveFineTune(raw_dim=features.shape[1],
                                        emb_dim=emb_dim,
                                        hid_dims=hid_dims,
                                        dropout=conf['ft_drop'],
                                        activation='ReLU',
                                        bias=conf['bias'],)
    elif fine_tuner == 'NDAdaptive':
        classifier = NDAdaptiveFineTune(raw_dim=features.shape[1],
                                        emb_dim=emb_dim,
                                        hid_dims=hid_dims,
                                        dropout=conf['ft_drop'],
                                        activation='ReLU',
                                        bias=conf['bias'],
                                        target_p=conf['target_p'])
    else:
        classifier = NDAdaptiveFineTune(raw_dim=features.shape[1],
                                        emb_dim=emb_dim,
                                        hid_dims=hid_dims,
                                        dropout=conf['ft_drop'],
                                        activation='ReLU',
                                        bias=conf['bias'],
                                        target_p=conf['target_p'])

    best_val_score, best_test_score = (Evaluator4GAD(conf['ft_epoch'], conf['ft_lr'], conf['ft_wd'],
                                                    test_interval=5 if conf['ft_epoch'] <= 500 else 20)
                                       .evaluate(emb_low, emb_high, features, labels, split, classifier, device, fine_tuner))
    best_val_scores['AUROC'].append(best_val_score['AUROC'])
    best_val_scores['AUPRC'].append(best_val_score['AUPRC'])
    best_val_scores['RecK'].append(best_val_score['RecK'])
    best_test_scores['AUROC'].append(best_test_score['AUROC'])
    best_test_scores['AUPRC'].append(best_test_score['AUPRC'])
    best_test_scores['RecK'].append(best_test_score['RecK'])

logger.info(str(best_val_scores))
logger.info(str(best_test_scores))

val_s = (f"Valid| AUROC={np.mean(best_val_scores['AUROC']):.2f}+-{np.std(best_val_scores['AUROC']):.2f}, "
         f"AUROC={np.mean(best_val_scores['AUPRC']):.2f}+-{np.std(best_val_scores['AUPRC']):.2f}, "
         f"RecK={np.mean(best_val_scores['RecK']):.2f}+-{np.std(best_val_scores['RecK']):.2f}")
test_s = (f"Test| AUROC={np.mean(best_test_scores['AUROC']):.2f}+-{np.std(best_test_scores['AUROC']):.2f}, "
          f"AUPRC={np.mean(best_test_scores['AUPRC']):.2f}+-{np.std(best_test_scores['AUPRC']):.2f}, "
          f"RecK={np.mean(best_test_scores['RecK']):.2f}+-{np.std(best_test_scores['RecK']):.2f}")
s = val_s + '\n' + test_s
logger.info(s)

logger.info('')
