import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score


def metrics(labels, probs):
    score = {}
    with torch.no_grad():
        if torch.is_tensor(labels):
            labels = labels.cpu().numpy()
        if torch.is_tensor(probs):
            probs = probs.cpu().numpy()
        score['AUROC'] = float(roc_auc_score(labels, probs) * 100)
        score['AUPRC'] = float(average_precision_score(labels, probs) * 100)
        labels = np.array(labels)
        k = labels.sum()
    score['RecK'] = float(sum(labels[probs.argsort()[-k:]]) / sum(labels) * 100)
    return score


class Evaluator4GAD:
    def __init__(self, num_epochs: int = 5000, learning_rate: float = 0.01,
                 weight_decay: float = 0.0, test_interval: int = 20):
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.test_interval = test_interval

    def evaluate(self, emb_low, emb_high, feats, y: torch.LongTensor, split: dict, classifier, device, fine_tuner):
        for key in ['train', 'test', 'valid']:
            assert key in split
        train_mask, val_mask, test_mask = split['train'], split['valid'], split['test']
        y = y.to(device)
        classifier = classifier.to(device)
        optimizer = torch.optim.Adam(classifier.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        output_fn = torch.nn.LogSoftmax(dim=-1)
        criterion = torch.nn.NLLLoss()
        emb_low_train, emb_low_val, emb_low_test = emb_low[train_mask], emb_low[val_mask], emb_low[test_mask]
        emb_high_train, emb_high_val, emb_high_test = emb_high[train_mask], emb_high[val_mask], emb_high[test_mask]
        feats_train, feats_val, feats_test = feats[train_mask], feats[val_mask], feats[test_mask]
        y_train, y_val, y_test = y[train_mask], y[val_mask], y[test_mask]

        # if classifier.__class__.__name__ == 'NDAdaptiveFineTune':
        if fine_tuner == 'NDAdaptive':
            weight = (1 - y_train).sum().item() / y_train.sum().item()
            weights = torch.ones_like(y_train, device=device, dtype=torch.float32)
            weights[y_train == 1] = weight
            target_p = classifier.target_p
            d_train = y_train.clone().float()
            d_train[d_train == 1.] = target_p[0]
            d_train[d_train == 0.] = target_p[1]

        best_val_score = {'AUROC': 0, 'AUPRC': 0, 'RecK': 0}
        with tqdm(total=self.num_epochs,
                  bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]') as pbar:
            for epoch in range(self.num_epochs):

                classifier.train()
                optimizer.zero_grad()

                # if classifier.__class__.__name__ == 'NDAdaptiveFineTune':
                if fine_tuner == 'NDAdaptive':
                    logits, coefs = classifier(emb_low_train, emb_high_train, feats_train, return_coefs=True)
                    loss_ce = criterion(output_fn(logits), y_train)
                    loss_re = torch.nn.functional.binary_cross_entropy(coefs.mean(1), d_train, weight=weights)
                    loss_ft = loss_ce + loss_re
                else:
                    logits = classifier(emb_low_train, emb_high_train, feats_train)
                    loss_ft = criterion(output_fn(logits), y_train)

                loss_ft.backward()
                optimizer.step()

                if (epoch + 1) % self.test_interval == 0:
                    classifier.eval()
                    with torch.no_grad():
                        Y_val = classifier(emb_low_val, emb_high_val, feats_val).softmax(dim=1)[:, 1]
                        val_score = metrics(y_val, Y_val)
                        if val_score['AUROC'] > best_val_score['AUROC']:
                            best_val_score = val_score
                            torch.save(classifier.state_dict(), f"snapshot.pkl")

                        pbar.set_postfix({'AUROC': best_val_score['AUROC'],
                                          'AUPRC': best_val_score['AUPRC'],
                                          'RecK': best_val_score['RecK']})
                        pbar.update(self.test_interval)

        classifier.load_state_dict(torch.load(f"classifier_snapshot.pkl", weights_only=False))
        classifier.eval()
        with torch.no_grad():
            Y_pred = classifier(emb_low_test, emb_high_test, feats_test).softmax(dim=1)[:, 1]
            best_test_score = metrics(y_test, Y_pred)
            print(best_test_score)

        return best_val_score, best_test_score
