import dgl, torch
from dgl.data.utils import load_graphs


def standard_scale(x):
    m = x.mean(0, keepdim=True)
    s = x.std(0, unbiased=False, keepdim=True)
    x -= m
    x /= s
    return x


def load_data(dataset, semi=True, feat_trans='no'):
    """load and preprocess dataset"""
    g = load_graphs('。/datasets/' + dataset)[0][0]
    features = g.ndata.pop('feature')
    labels = g.ndata.pop('label')
    if semi:
        train_masks = g.ndata.pop('train_masks')[:, 10:].bool()
        val_masks = g.ndata.pop('val_masks')[:, 10:].bool()
        test_masks = g.ndata.pop('test_masks')[:, 10:].bool()
    else:
        train_masks = g.ndata.pop('train_masks')[:, :10].bool()
        val_masks = g.ndata.pop('val_masks')[:, :10].bool()
        test_masks = g.ndata.pop('test_masks')[:, :10].bool()
    masks = train_masks, val_masks, test_masks

    g = dgl.to_bidirected(g)
    g = dgl.remove_self_loop(g)
    g = dgl.add_self_loop(g)

    if feat_trans == 'l1':
        features = torch.nn.functional.normalize(features, dim=1, p=1)
    elif feat_trans == 'l2':
        features = torch.nn.functional.normalize(features, dim=1, p=2)
    elif feat_trans == 'bt':
        features = standard_scale(features)
    elif feat_trans == 'row':
        features = features.div_(features.sum(dim=-1, keepdim=True).clamp_(min=1.0))
    else:
        features = features

    return g, features, labels, masks
