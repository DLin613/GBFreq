import time

import torch

from torch import nn

from granular_ball import GranularBall
from components import HaarDWT, LSKblock
from net.decoder import Decoder
from net.encoder import Encoder


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.dwt = HaarDWT()
        self.gb = GranularBall()
        self.encoder = Encoder()
        self.decoder = Decoder()

        self.weight = nn.Sequential(
            nn.Conv2d(1, 8, 1, bias=False),
            nn.GELU(),
            LSKblock(input_dim=8),
            nn.Conv2d(8, 1, 1, bias=False),
            nn.GELU()
        )

    def forward(self, ir, vis):

        ir_high_freq, ir_low_freq = self.dwt(ir)
        vis_high_freq, vis_low_freq = self.dwt(vis)

        b, _, _, _ = ir_low_freq.shape

        ir_low_freq_nodes = []
        ir_low_freq_edge = []
        ir_region_labels = []

        vis_low_freq_nodes = []
        vis_low_freq_edge = []
        vis_region_labels = []

        for i in range(b):
            with torch.no_grad():
                x = ir_low_freq[i:i + 1].detach()
                x_w = self.weight(x)
                fea_x = x_w * x
                ir_granular_ball = self.gb.build_adaptive_granular_ball_graph(x, fea_x)
            ir_low_freq_nodes.append(ir_granular_ball["data"].x)
            ir_low_freq_edge.append(ir_granular_ball["data"].edge_index)
            ir_region_labels.append(ir_granular_ball["labels"])

            with torch.no_grad():
                y = vis_low_freq[i:i + 1].detach()
                y_w = self.weight(y)
                fea_y = y_w * y
                vis_granular_ball = self.gb.build_adaptive_granular_ball_graph(y, fea_y)
            vis_low_freq_nodes.append(vis_granular_ball["data"].x)
            vis_low_freq_edge.append(vis_granular_ball["data"].edge_index)
            vis_region_labels.append(vis_granular_ball["labels"])

        ir_data = {
            "high_freq": ir_high_freq,
            "low_freq": ir_low_freq_nodes,
            "low_freq_edge": ir_low_freq_edge,
            "region_labels": ir_region_labels,
        }

        vis_data = {
            "high_freq": vis_high_freq,
            "low_freq": vis_low_freq_nodes,
            "low_freq_edge": vis_low_freq_edge,
            "region_labels": vis_region_labels,
        }

        high_fuse, low_fuse, base_low_freq = self.encoder(ir_data, vis_data)
        out = self.decoder(high_fuse, low_fuse, base_low_freq)
        return out


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(device)

    model = Network().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params / 1e6:.3f} M")

    b, c, h, w = 2, 1, 256, 256
    ir = torch.rand(b, c, h, w, device=device)
    vis = torch.rand(b, c, h, w, device=device)

    print(ir)
    start = time.time()
    with torch.no_grad():
        out = model(ir, vis)
    end = time.time()

    print(f"花费时间:{end - start}")
    print(f"output      : {tuple(out.shape)}")
