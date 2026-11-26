"""Training branches adapted from the original SpikeViMFormer SNN.py."""

import torch
from torch import nn

from .neurons import NormalizedIntegerSpike


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)
    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        nn.init.constant_(m.bias, 0.0)


class LayerNorm1D(nn.Module):
    """LayerNorm for channels of 1D tensor(B C L)"""

    def __init__(self, num_channels, eps=1e-05, affine=True):
        super(LayerNorm1D, self).__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x_normalized = (x - mean) / torch.sqrt(var + self.eps)
        if self.affine:
            x_normalized = x_normalized * self.weight + self.bias
        return x_normalized


class ConvLayer2D(nn.Module):

    def __init__(self, in_dim, out_dim, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, norm=nn.BatchNorm2d, bn_weight_init=1):
        super(ConvLayer2D, self).__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=(kernel_size, kernel_size), stride=(stride, stride), padding=(padding, padding), dilation=(dilation, dilation), groups=groups, bias=False)
        self.norm = norm(num_features=out_dim) if norm else None
        if self.norm:
            torch.nn.init.constant_(self.norm.weight, bn_weight_init)
            torch.nn.init.constant_(self.norm.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        return x


class ConvLayer1D(nn.Module):

    def __init__(self, in_dim, out_dim, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, norm=nn.BatchNorm1d, bn_weight_init=1):
        super(ConvLayer1D, self).__init__()
        self.conv = nn.Conv1d(in_dim, out_dim, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=False)
        self.norm = norm(num_features=out_dim) if norm else None
        if self.norm:
            torch.nn.init.constant_(self.norm.weight, bn_weight_init)
            torch.nn.init.constant_(self.norm.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        return x


class FFN(nn.Module):

    def __init__(self, in_dim, dim):
        super().__init__()
        self.fc1 = ConvLayer2D(in_dim, dim, 1)
        self.fc2 = ConvLayer2D(dim, in_dim, 1, bn_weight_init=0)
        self.spike = NormalizedIntegerSpike()

    def forward(self, x):
        x = self.spike(x)
        x = self.fc2(self.fc1(x))
        return x


class HSMSSD(nn.Module):

    def __init__(self, d_model, ssd_expand=1, A_init_range=(1, 16), state_dim=64):
        super().__init__()
        self.ssd_expand = ssd_expand
        self.d_inner = int(self.ssd_expand * d_model)
        self.state_dim = state_dim
        self.BCdt_proj = ConvLayer1D(d_model, 3 * state_dim, 1, norm=None)
        conv_dim = self.state_dim * 3
        self.dw = ConvLayer2D(conv_dim, conv_dim, 3, 1, 1, groups=conv_dim, norm=None, bn_weight_init=0)
        self.hz_proj = ConvLayer1D(d_model, 2 * self.d_inner, 1, norm=None)
        self.out_proj = ConvLayer1D(self.d_inner, d_model, 1, norm=None, bn_weight_init=0)
        A = torch.empty(self.state_dim, dtype=torch.float32).uniform_(*A_init_range)
        self.A = torch.nn.Parameter(A)
        self.D = nn.Parameter(torch.ones(1))
        self.D._no_weight_decay = True
        self.spike = NormalizedIntegerSpike()
        self.spike1 = NormalizedIntegerSpike()

    def forward(self, x, height, width):
        batch = x.shape[0]
        x = self.spike(x)
        BCdt = self.dw(self.BCdt_proj(x).reshape(batch, -1, height, width)).flatten(2)
        B, C, dt = torch.split(BCdt, [self.state_dim, self.state_dim, self.state_dim], dim=1)
        A = (dt + self.A.view(1, -1, 1)).softmax(-1)
        AB = A * B
        h = x @ AB.transpose(-2, -1)
        h, z = torch.split(self.hz_proj(h), [self.d_inner, self.d_inner], dim=1)
        h = self.out_proj(h * self.spike1(z) + h * self.D)
        y = h @ C
        y = y.reshape(batch, -1, height, width).contiguous()
        return y


class EfficientViMBlock(nn.Module):
    """SHS branch with a learned input/output blend for each stage."""

    def __init__(self, dim, mlp_ratio=4.0, ssd_expand=1, state_dim=64):
        super().__init__()
        self.dim = dim
        self.mlp_ratio = mlp_ratio
        self.mixer = HSMSSD(d_model=dim, ssd_expand=ssd_expand, state_dim=state_dim)
        self.norm = LayerNorm1D(dim)
        self.dwconv1 = ConvLayer2D(dim, dim, 3, padding=1, groups=dim, bn_weight_init=0)
        self.dwconv2 = ConvLayer2D(dim, dim, 3, padding=1, groups=dim, bn_weight_init=0)
        self.ffn = FFN(in_dim=dim, dim=int(dim * mlp_ratio))
        self.alpha = nn.Parameter(0.0001 * torch.ones(4, dim), requires_grad=True)
        self.spike = NormalizedIntegerSpike()
        self.spike1 = NormalizedIntegerSpike()
        self.spike2 = NormalizedIntegerSpike()

    def forward(self, x):
        alpha = torch.sigmoid(self.alpha).view(4, -1, 1, 1)
        x = (1 - alpha[0]) * x + alpha[0] * self.dwconv1(self.spike(x))
        x_prev = x
        height, width = x.shape[-2:]
        x = self.mixer(self.norm(x.flatten(2)), height, width)
        x = (1 - alpha[1]) * x_prev + alpha[1] * x
        x = (1 - alpha[2]) * x + alpha[2] * self.dwconv2(self.spike1(x))
        x = (1 - alpha[3]) * x + alpha[3] * self.ffn(x)
        return x


class MlpSNN(nn.Module):

    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.0, reduction=4):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv1d(in_features, hidden_features, kernel_size=1, stride=1, bias=False)
        self.spike1 = NormalizedIntegerSpike()
        self.spike2 = NormalizedIntegerSpike()
        self.spike3 = NormalizedIntegerSpike()
        self.fc2 = nn.Conv1d(hidden_features, out_features, kernel_size=1, stride=1, bias=False)
        self.se_fc1 = nn.Conv1d(out_features, out_features // reduction, kernel_size=1, stride=1, bias=False)
        self.se_fc2 = nn.Conv1d(out_features // reduction, out_features, kernel_size=1, stride=1, bias=False)
        self.bn1 = nn.BatchNorm1d(hidden_features)
        self.bn2 = nn.BatchNorm1d(out_features)
        self.bn_se = nn.BatchNorm1d(out_features)
        self.se_spike = NormalizedIntegerSpike()
        self.se_sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.spike1(x)
        x = self.fc1(x.permute(0, 2, 1))
        x = self.bn1(x)
        x = self.spike2(x)
        x = self.fc2(x)
        x = self.bn2(x)
        se = x.permute(0, 2, 1).mean(dim=1, keepdim=True)
        se = self.se_spike(se)
        se = self.se_fc1(se.permute(0, 2, 1))
        se = self.se_fc2(se)
        se = self.se_sigmoid(se)
        return x * se


class MambaLayerSNN(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.ssm = nn.Linear(dim, dim)
        self.gate_spike = NormalizedIntegerSpike()
        self.norm = nn.LayerNorm(dim)
        self.spike = NormalizedIntegerSpike()

    def forward(self, x):
        x = self.spike(x)
        local_x = self.conv(x)
        global_x = self.ssm(x.permute(0, 2, 1))
        gate = self.gate_spike(global_x)
        x = local_x.permute(0, 2, 1) * gate
        x = self.norm(x)
        return x


class MLLABlockSNN(nn.Module):
    """SSA branch operating on spatial tokens from the shared backbone."""

    def __init__(self, dim, mlp_ratio=4.0, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.cpe1 = nn.Conv1d(dim, dim, 3, padding=1, groups=dim)
        self.norm1 = norm_layer(dim)
        self.in_proj = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.act_proj = nn.Linear(dim, dim)
        self.dwc = nn.Conv1d(dim, dim, 3, padding=1, groups=dim)
        self.spike = NormalizedIntegerSpike()
        self.spike1 = NormalizedIntegerSpike()
        self.spike2 = NormalizedIntegerSpike()
        self.spike3 = NormalizedIntegerSpike()
        self.spike4 = NormalizedIntegerSpike()
        self.mamba = MambaLayerSNN(dim)
        self.out_proj = nn.Linear(dim, dim)
        self.cpe2 = nn.Conv1d(dim, dim, 3, padding=1, groups=dim)
        self.norm2 = norm_layer(dim)
        self.mlp = MlpSNN(in_features=dim, hidden_features=int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.cpe1(x)
        shortcut = x
        x = self.norm1(x.permute(0, 2, 1))
        act_res = self.spike1(self.act_proj(x))
        x = self.in_proj(x.permute(0, 2, 1))
        x = self.spike2(self.dwc(x))
        x = self.mamba(x)
        x0 = x
        x = self.spike3(x)
        x = self.out_proj(x * act_res + x0)
        x = shortcut + x.permute(0, 2, 1)
        x = x + self.cpe2(x)
        x = x + self.mlp(self.norm2(x.permute(0, 2, 1)))
        return x


class ClassBlock(nn.Module):

    def __init__(self, input_dim, class_num, droprate, relu=False, bnorm=True, num_bottleneck=512, linear=True, return_f=False):
        super(ClassBlock, self).__init__()
        self.return_f = return_f
        add_block = []
        if linear:
            add_block += [nn.Linear(input_dim, num_bottleneck)]
        else:
            num_bottleneck = input_dim
        if bnorm:
            add_block += [nn.BatchNorm1d(num_bottleneck)]
        if relu:
            add_block += [nn.LeakyReLU(0.1)]
        if droprate > 0:
            add_block += [nn.Dropout(p=droprate)]
        add_block = nn.Sequential(*add_block)
        add_block.apply(weights_init_kaiming)
        classifier = []
        classifier += [nn.Linear(num_bottleneck, class_num)]
        classifier = nn.Sequential(*classifier)
        classifier.apply(weights_init_classifier)
        self.spike = NormalizedIntegerSpike()
        self.add_block = add_block
        self.classifier = classifier

    def forward(self, x):
        x = self.spike(x)
        x = self.add_block(x)
        if self.training:
            if self.return_f:
                f = x
                x = self.classifier(x)
                return (x, f)
            else:
                x = self.classifier(x)
                return x
        else:
            return x
