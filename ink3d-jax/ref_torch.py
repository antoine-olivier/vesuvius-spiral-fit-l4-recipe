"""Self-contained PyTorch reference of the network ink_paris4_3d_4.8um_gambiarra.

Faithful transcription (without the `vesuvius` package, which requires Python 3.14) of villa, branch
ink-paris4-3d-gambiarra: models/build/{resblocks,simple_conv_blocks,encoder,decoder}.py, with the
config of student.py (CONFIG). The parameter names are those of model.safetensors, so
`load_state_dict(strict=True)` proves that shapes and keys match.
Known gap to close: this is not the villa class itself (see MAP.md, result 7).
"""
import torch
from torch import nn
import torch.nn.functional as F

FEATURES = [32, 64, 128, 256, 320]
BLOCKS = [1, 2, 2, 2, 2]
STRIDES = [1, 2, 2, 2, 2]


class CNR(nn.Module):
    """ConvDropoutNormReLU : conv -> InstanceNorm(affine) -> [LeakyReLU 0.01]. Cles : conv.*, norm.*"""

    def __init__(self, cin, cout, k, stride, bias, act):
        super().__init__()
        self.conv = nn.Conv3d(cin, cout, k, stride, padding=(k - 1) // 2, bias=bias)
        self.norm = nn.InstanceNorm3d(cout, eps=1e-5, affine=True)
        self.act = act

    def forward(self, x):
        x = self.norm(self.conv(x))
        return F.leaky_relu(x, 0.01) if self.act else x


class BasicBlockD(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = CNR(cin, cout, 3, stride, True, True)
        self.conv2 = CNR(cout, cout, 3, 1, True, False)
        ops = []
        if stride != 1:
            ops.append(nn.AvgPool3d(stride, stride))
        if cin != cout:
            ops.append(CNR(cin, cout, 1, 1, False, False))
        self.skip = nn.Sequential(*ops) if ops else nn.Identity()

    def forward(self, x):
        r = self.skip(x)
        out = self.conv2(self.conv1(x))
        return F.leaky_relu(out + r, 0.01)


class EncStage(nn.Module):
    def __init__(self, cin, cout, stride, nblocks):
        super().__init__()
        self.blocks = nn.Sequential(*[BasicBlockD(cin if i == 0 else cout, cout, stride if i == 0 else 1)
                                      for i in range(nblocks)])

    def forward(self, x):
        return self.blocks(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        cin = 1
        stages = []
        for f, n, s in zip(FEATURES, BLOCKS, STRIDES):
            stages.append(EncStage(cin, f, s, n))
            cin = f
        self.stages = nn.ModuleList(stages)

    def forward(self, x):
        skips = []
        for s in self.stages:
            x = s(x)
            skips.append(x)
        return skips


class DecStage(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.convs = nn.ModuleList([CNR(cin, cout, 3, 1, True, True)])

    def forward(self, x):
        return self.convs[0](x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.transpconvs = nn.ModuleList()
        self.stages = nn.ModuleList()
        for s in range(1, len(FEATURES)):
            below, skip = FEATURES[-s], FEATURES[-(s + 1)]
            self.transpconvs.append(nn.ConvTranspose3d(below, skip, 2, 2, bias=True))
            self.stages.append(DecStage(2 * skip, skip))

    def forward(self, skips):
        x = skips[-1]
        for s in range(len(self.stages)):
            x = self.transpconvs[s](x)
            x = torch.cat((x, skips[-(s + 2)]), 1)
            x = self.stages[s](x)
        return x


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_encoder = Encoder()
        self.shared_decoder = Decoder()
        self.task_heads = nn.ModuleDict({"ink": nn.Conv3d(FEATURES[0], 1, 1, bias=True)})

    def forward(self, x):
        return self.task_heads["ink"](self.shared_decoder(self.shared_encoder(x)))


def load(path):
    from safetensors.torch import load_file
    net = Net()
    net.load_state_dict(load_file(str(path)), strict=True)
    return net.eval()
