import math
import torch
import torch.nn as nn
import dgl.ops as ops
import torch.nn.functional as F
from dgl import function as fn


# Refer to https://github.com/ChenJY-Count/PolyGCL/blob/master/ChebnetII_pro.py
def cheby(i, x):
    if i == 0:
        return 1.0
    elif i == 1:
        return x
    else:
        T0 = 1.0
        T1 = x
        for ii in range(2,i+1):
            T2 = 2 * x * T1-T0
            T0, T1 = T1, T2
        return T2


def presum_tensor(h, initial_val):
    length = len(h) + 1
    temp = torch.zeros(length, device=h.device, dtype=h.dtype)
    temp[0] = initial_val
    for idx in range(1, length):
        temp[idx] = temp[idx-1] + h[idx-1]
    return temp


def preminus_tensor(h, initial_val):
    length = len(h) + 1
    temp = torch.zeros(length, device=h.device, dtype=h.dtype)
    temp[0] = initial_val
    for idx in range(1, length):
        temp[idx] = temp[idx-1] - h[idx-1]
    return temp


def reverse_tensor(h):
    # Not used in this module, but provided for completeness
    temp = torch.zeros_like(h)
    length = len(temp)
    for idx in range(length):
        temp[idx] = h[length-1-idx]
    return temp



class ChebnetIIPropDGL(nn.Module):
    def __init__(self, K, conv_norm='none'):
        super().__init__()
        self.K = K
        self.conv_norm = conv_norm
        self.register_buffer('initial_val_low', torch.tensor(2.0))
        self.temp_low = nn.Parameter(torch.Tensor(self.K))
        self.temp_high = nn.Parameter(torch.Tensor(self.K))
        self.register_buffer('initial_val_high', torch.tensor(0.0))
        self.reset_parameters()
        self.lap_edge_weight = None

    def conv_normalize(self, x):
        if self.conv_norm != 'none':
            dim = 0 if self.conv_norm == 'batch' else 1
            x = (x - x.mean(dim, keepdim=True)) / x.std(dim, unbiased=False, keepdim=True)
        return x

    def reset_parameters(self):
        nn.init.constant_(self.temp_low, 2.0/self.K)
        nn.init.constant_(self.temp_high, 2.0/self.K)

    def compute_coeffs(self, lowpass):
        if lowpass:
            TEMP = F.relu(self.temp_low)
            coe_tmp = preminus_tensor(TEMP, self.initial_val_low)
        else:
            TEMP = F.relu(self.temp_high)
            coe_tmp = presum_tensor(TEMP, self.initial_val_high)

        coe = coe_tmp.clone()
        for i in range(self.K + 1):
            coe[i] = coe_tmp[0] * cheby(i, math.cos((self.K + 0.5) * math.pi / (self.K + 1)))
            for j in range(1, self.K + 1):
                x_j = math.cos((self.K - j + 0.5) * math.pi / (self.K + 1))
                coe[i] = coe[i] + coe_tmp[j] * cheby(i, x_j)
            coe[i] = 2 * coe[i] / (self.K + 1)
        return coe

    def forward(self, g, x, edge_weight=None, lowpass=True):
        with g.local_scope():
            if self.lap_edge_weight is None:
                # Add self loop if not present
                # g = dgl.remove_self_loop(g)
                # g = dgl.add_self_loop(g)

                # Compute symmetric normalized Laplacian L = I - D^{-0.5}AD^{-0.5}
                deg = g.in_degrees().float().clamp(min=1)
                norm = torch.pow(deg, -0.5)
                g.ndata['norm'] = norm

                def norm_edge_weight(edges):
                    return {'ew': edges.src['norm'] * edges.dst['norm']}

                g.apply_edges(norm_edge_weight)
                lap_edge_weight = -g.edata['ew']

                # lap_edge_weight[g.filter_edges(lambda edges: edges.src == edges.dst)] += 1.
                ## L_tilde = L - I
                # lap_edge_weight[g.filter_edges(lambda edges: edges.src == edges.dst)] -= 1.

                self.lap_edge_weight = lap_edge_weight

            g.edata['lap_edge_weight'] = self.lap_edge_weight

            coe = self.compute_coeffs(lowpass)
            Tx_0 = x
            # First propagation: L_tilde x
            Tx_1 = self.cheb_propagate(g, x)
            out = coe[0] / 2 * Tx_0 + coe[1] * Tx_1

            for i in range(2, self.K + 1):
                Tx_2 = self.cheb_propagate(g, Tx_1)
                Tx_2 = 2 * Tx_2 - Tx_0
                out = out + coe[i] * Tx_2
                Tx_0, Tx_1 = Tx_1, Tx_2
            return out

    def cheb_propagate(self, g, x):
        g = g.local_var()
        g.ndata['h'] = x
        # propagate using edge weights (lap_edge_weight)
        g.update_all(fn.u_mul_e('h', 'lap_edge_weight', 'm'), fn.sum('m', 'h'))
        h = self.conv_normalize(g.ndata['h'])
        return h

    def extra_repr(self):
        return f'K={self.K}, temp_low={self.temp_low}, temp_high={self.temp_high}'


class ChebNetII(torch.nn.Module):
    def __init__(self, in_dim, hid_dim=32, K=2, activation='ReLU', conv_norm='none', last_activate=True):
        super(ChebNetII, self).__init__()
        self.lin1 = nn.Linear(in_dim, hid_dim)

        self.prop = ChebnetIIPropDGL(K=K, conv_norm=conv_norm)
        self.activation = getattr(nn, activation)()

        self.last_activate = last_activate

        self.reset_parameters()

    def reset_parameters(self):
        self.prop.reset_parameters()
        self.lin1.reset_parameters()

    def forward(self, g, x, lowpass=True):
        x = self.prop(g, x, lowpass=lowpass)
        x = self.lin1(x)
        if self.last_activate:
            x = self.activation(x)
        return x


class Discriminator(nn.Module):
    def __init__(self, dim):
        super(Discriminator, self).__init__()
        self.weight = nn.Parameter(torch.Tensor(dim, dim))
        self.reset_parameters()

    def uniform(self, size, tensor):
        bound = 1.0 / math.sqrt(size)
        if tensor is not None:
            tensor.data.uniform_(-bound, bound)

    def reset_parameters(self):
        size = self.weight.size(0)
        self.uniform(size, self.weight)

    def forward(self, z, summary, sigmoid=True):
        if summary.size(0) != z.size(0):
            value = torch.matmul(z, torch.matmul(self.weight, summary))
        else:
            summary_transformed = torch.matmul(summary, self.weight)  # (n, dim)
            value = torch.sum(z * summary_transformed, dim=1)  # (n,)
        return torch.sigmoid(value) if sigmoid else value


class DualDGI(nn.Module):
    def __init__(self, dim, encoder, dual_disc=False):
        super(DualDGI, self).__init__()
        self.encoder = encoder
        self.discriminator_low = Discriminator(dim)
        self.discriminator_high = Discriminator(dim) if dual_disc else self.discriminator_low

        self.corruption = lambda x: x[torch.randperm(x.size(0))]
        self.summary = lambda z: z.mean(dim=0).sigmoid()

    def forward(self, g, g_mrq, x, lowpass=True):
        EPS = 1e-15
        discriminator = self.discriminator_low if lowpass else self.discriminator_high
        pos_z = self.encoder(g, x, lowpass=lowpass)
        if lowpass:
            summary = self.summary(pos_z)
        else:
            summary = ops.copy_u_mean(g_mrq, pos_z)
        # summary = self.summary(pos_z)
        neg_z = self.encoder(g, self.corruption(x), lowpass=lowpass)

        pos_loss = -torch.log(
            discriminator(pos_z, summary, sigmoid=True) + EPS).mean()
        neg_loss = -torch.log(1 -
                              discriminator(neg_z, summary, sigmoid=True) +
                              EPS).mean()
        return pos_loss + neg_loss


class MLP(nn.Module):
    def __init__(
            self,
            in_dim,
            hid_dims,
            dropout,
            activation,
            norm_type='none',
            last_activate=False,
    ):
        super(MLP, self).__init__()
        self.norm_type = norm_type
        self.last_activate = last_activate

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)
        self.activation = getattr(nn, activation)()

        hid_dims = [in_dim] + hid_dims
        for i in range(len(hid_dims) - 1):
            self.layers.append(nn.Linear(hid_dims[i], hid_dims[i + 1]))

        for i in range(len(hid_dims) - 2):
            if self.norm_type == 'batch':
                self.norms.append(nn.BatchNorm1d(hid_dims[i + 1]))
            elif self.norm_type == 'layer':
                self.norms.append(nn.LayerNorm(hid_dims[i + 1]))

    def forward(self, feats):
        h = feats
        for l, layer in enumerate(self.layers):
            h = self.dropout(h)
            h = layer(h)
            if l != len(self.layers) - 1:
                if self.norm_type != 'none':
                    h = self.norms[l](h)
                h = self.activation(h)
        if self.last_activate:
            h = self.activation(h)
        return h
