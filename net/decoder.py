import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, input_dim=48):
        super().__init__()
        num_groups = min(8, input_dim)
        while input_dim % num_groups != 0 and num_groups > 1:
            num_groups -= 1

        self.block = nn.Sequential(
            nn.Conv2d(input_dim, input_dim, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups, input_dim),
            nn.GELU(),
            nn.Conv2d(input_dim, input_dim, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups, input_dim),
        )
        self.act = nn.GELU()

    def forward(self, x):
        residual = x
        out = self.block(x)
        return self.act(residual + out)


def _find_groups(channels):
    ng = min(8, channels)
    while channels % ng != 0 and ng > 1:
        ng -= 1
    return ng


class Decoder(nn.Module):

    def __init__(self, input_dim=48):
        super().__init__()
        dims = [input_dim, input_dim // 2, input_dim // 4]  # [48, 24, 12]

        # 主干降维路径：ResBlock → Down → ResBlock → Down → ResBlock
        self.trunk_blocks = nn.ModuleList([ResidualBlock(dims[0])])
        self.trunk_downsamples = nn.ModuleList()
        for i in range(len(dims) - 1):
            self.trunk_downsamples.append(nn.Sequential(
                nn.Conv2d(dims[i], dims[i + 1], 3, padding=1, bias=False),
                nn.GroupNorm(_find_groups(dims[i + 1]), dims[i + 1]),
                nn.GELU(),
            ))
            self.trunk_blocks.append(ResidualBlock(dims[i + 1]))

        self.high_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(input_dim, dims[i], 1, bias=False),
                nn.GroupNorm(_find_groups(dims[i]), dims[i]),
            )
            for i in range(len(dims))
        ])
        self.high_gate = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dims[i] * 2, dims[i], 3, padding=1, bias=False),
                nn.GroupNorm(_find_groups(dims[i]), dims[i]),
                nn.GELU(),
                nn.Conv2d(dims[i], 1, 3, padding=1, bias=True),
                nn.Sigmoid(),
            )
            for i in range(len(dims))
        ])

        self.low_proj = nn.Conv2d(input_dim, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.low_proj.weight)
        nn.init.zeros_(self.low_proj.bias)

        self.base_proj = nn.Conv2d(input_dim, 1, kernel_size=1, bias=True)

        self.out_conv = nn.Sequential(
            nn.Conv2d(dims[-1], dims[-1] // 2, 3, padding=1, bias=False),
            nn.GroupNorm(_find_groups(dims[-1] // 2), dims[-1] // 2),
            nn.GELU(),
            nn.Conv2d(dims[-1] // 2, 1, 3, padding=1, bias=True),
        )
        # 残差末层零初始化：训练初期残差为 0，输出等于平滑锚点
        nn.init.zeros_(self.out_conv[-1].weight)
        nn.init.zeros_(self.out_conv[-1].bias)

        # 低频残差注入强度（直接作为乘数，不再过 sigmoid）
        self.residual_scale_logit = nn.Parameter(torch.tensor(0.25))

    def forward(self, high_fuse, low_fuse, base_low_freq):
        trunk = base_low_freq

        for level in range(len(self.high_proj)):
            if level > 0:
                trunk = self.trunk_downsamples[level - 1](trunk)
            trunk = self.trunk_blocks[level](trunk)

            high_feat = self.high_proj[level](high_fuse)
            gate = self.high_gate[level](torch.cat([trunk, high_feat], dim=1))
            trunk = trunk + gate * high_feat

        # 三项合并为 logit 后统一 sigmoid：软饱和、梯度处处非零
        base = self.base_proj(base_low_freq)
        out = torch.sigmoid(base + self.out_conv(trunk) + self.low_proj(low_fuse) * self.residual_scale_logit)
        return out
