import math
import torch
import torch.nn as nn
from model import MLP

class LowFineTune(nn.Module):
    """Z = Z_l"""
    def __init__(self, emb_dim, hid_dims, dropout, activation):
        super(LowFineTune, self).__init__()
        self.mlp = MLP(emb_dim, hid_dims, dropout, activation)

    def forward(self, Z_l, Z_h, X):
        return self.mlp(Z_l)


class HighFineTune(nn.Module):
    """Z = Z_h"""
    def __init__(self, emb_dim, hid_dims, dropout, activation):
        super(HighFineTune, self).__init__()
        self.mlp = MLP(emb_dim, hid_dims, dropout, activation)

    def forward(self, Z_l, Z_h, X):
        return self.mlp(Z_h)


class MeanFineTune(nn.Module):
    """Z = 0.5 * Z_l + 0.5 * Z_h"""
    def __init__(self, emb_dim, hid_dims, dropout, activation):
        super(MeanFineTune, self).__init__()
        self.mlp = MLP(emb_dim, hid_dims, dropout, activation)

    def forward(self, Z_l, Z_h, X):
        Z = 0.5 * (Z_l + Z_h)
        return self.mlp(Z)


class ConcatFineTune(nn.Module):
    """Z = [Z_l, Z_h]"""
    def __init__(self, emb_dim, hid_dims, dropout, activation):
        super(ConcatFineTune, self).__init__()
        self.mlp = MLP(2 * emb_dim, hid_dims, dropout, activation)

    def forward(self, Z_l, Z_h, X):
        Z = torch.concat((Z_l, Z_h), dim=1)
        return self.mlp(Z)


class ScalarVectorFineTune(nn.Module):
    """Z = c * Z_l + (1-c) * Z_h"""
    def __init__(self, emb_dim, hid_dims, dropout, activation, scalar=True):
        super(ScalarVectorFineTune, self).__init__()
        if scalar:
            self.c = nn.Parameter(torch.tensor(0.))
        else:
            self.c = nn.Parameter(torch.zeros(size=(1, emb_dim)))
        self.mlp = MLP(emb_dim, hid_dims, dropout, activation)

    def forward(self, Z_l, Z_h, X):
        c = torch.sigmoid(self.c)
        Z = c * Z_l + (1-c) * Z_h
        return self.mlp(Z)


class AttentionFineTune(nn.Module):
    """Z = C[:,0] * Z_l + C[:,1] * Z_h, C is attention scores
     Reference: Chai, Ziwei, et al. "Can abnormality be detected by graph neural networks?." IJCAI. 2022."""
    def __init__(self, raw_dim, emb_dim, hid_dims, dropout, activation):
        super(AttentionFineTune, self).__init__()
        self.W_f = nn.Sequential(nn.Linear(emb_dim, emb_dim),
                                 nn.Tanh(),
                                 )
        self.W_x = nn.Sequential(nn.Linear(raw_dim, emb_dim),
                                 nn.Tanh(),
                                 )

        self.mlp = MLP(emb_dim, hid_dims, dropout, activation)

    def forward(self, Z_l, Z_h, X):
        Z_proj = self.W_f(torch.stack((Z_l, Z_h), dim=1))
        X_proj = self.W_x(X).unsqueeze(-1)

        C = nn.functional.softmax(torch.bmm(Z_proj, X_proj), dim=1)
        Z = Z_l * C[:, 0] +Z_h * C[:, 1]
        return self.mlp(Z)


class NDAdaptiveFineTune(nn.Module):
    def __init__(self, raw_dim, emb_dim, hid_dims, dropout, activation, bias='rand',
                 target_p=(0., 1.)):
        super(NDAdaptiveFineTune, self).__init__()

        self.W = nn.Linear(raw_dim, emb_dim, bias=False)
        self.target_p = target_p

        if bias == 'rand':
            self.b = nn.Parameter(torch.empty(emb_dim))
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.W.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.b, -bound, bound)
        elif isinstance(bias, float):
            self.b = bias
        else:
            self.b = 0.

        self.mlp = MLP(emb_dim, hid_dims, dropout, activation)

    def get_coefs(self, X):
        return torch.sigmoid(self.W(X) + self.b)

    def forward(self, Z_l, Z_h, X, return_coefs=False):
        C = self.get_coefs(X)
        Z = Z_l * C + Z_h * (1 - C)
        if return_coefs:
            return self.mlp(Z), C
        return self.mlp(Z)
