import torch
from torch import nn
from torch.functional import F
from torch_geometric.nn import GCNConv, LayerNorm

from components import FreqCrossRepresentationInteraction as FCRIM


class FeatureProjection(nn.Module):
    def __init__(self, input_dim=96, output_dim=48):
        super().__init__()

        self.shortcut = nn.Conv2d(input_dim, output_dim, kernel_size=1, bias=False)

        self.project = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(output_dim, output_dim, kernel_size=3, padding=1, groups=output_dim, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )

    def forward(self, feature):
        x = self.shortcut(feature)
        out = self.project(feature)
        return x + out


class HighFreqFusion(nn.Module):
    def __init__(self, input_dim=48):
        super().__init__()
        hidden_dim = input_dim // 2

        self.weight_predictor = nn.Sequential(
            nn.Conv2d(input_dim * 4, input_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(input_dim, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(4, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 2, kernel_size=1, bias=True),
        )

        self.confidence_predictor = nn.Sequential(
            nn.Conv2d(input_dim * 3, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.refine = nn.Sequential(
            nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
        )

    def forward(self, ir_high, vis_high):
        difference = torch.abs(ir_high - vis_high)
        product = ir_high * vis_high

        weight_input = torch.cat([ir_high, vis_high, difference, product], dim=1)

        weights = torch.sigmoid(self.weight_predictor(weight_input))
        weight_ir = weights[:, 0:1]
        weight_vis = weights[:, 1:2]

        similarity = F.cosine_similarity(ir_high, vis_high, dim=1, eps=1e-6).unsqueeze(1)

        similarity = (similarity + 1.0) / 2

        confidence_input = torch.cat([ir_high, vis_high, difference], dim=1)
        learned_confidence = self.confidence_predictor(confidence_input)

        confidence = (learned_confidence + similarity) / 2

        fused = confidence * (weight_ir * ir_high + weight_vis * vis_high)

        fused = fused + self.refine(fused)

        auxiliary = {
            "high_weight_ir": weight_ir,
            "high_weight_vis": weight_vis,
            "high_confidence": confidence,
            "high_similarity": similarity,
        }
        return fused, auxiliary


class LowFreqFusion(nn.Module):
    def __init__(self, input_dim=48):
        super().__init__()

        hidden_dim = input_dim // 2

        self.weight = nn.Sequential(
            nn.Conv2d(input_dim * 4, input_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(input_dim, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(4, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 2, kernel_size=1, bias=True),
        )

        self.refine = nn.Sequential(
            nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
        )

    def forward(self, ir_low, vis_low):
        difference = torch.abs(ir_low - vis_low)
        product = ir_low * vis_low

        weight_input = torch.cat([ir_low, vis_low, difference, product], dim=1)

        weights = torch.softmax(self.weight(weight_input), dim=1)

        weight_ir = weights[:, 0:1]
        weight_vis = weights[:, 1:2]

        fused = weight_ir * ir_low + weight_vis * vis_low

        fused = fused + self.refine(fused)

        auxiliary = {
            "low_weight_ir": weight_ir,
            "low_weight_vis": weight_vis,
        }
        return fused, auxiliary


class BasicCNN(nn.Module):
    def __init__(self, input_dim, output_dim, kernel_size, dilation):
        super().__init__()
        branch_dim = output_dim // 2
        common_padding = kernel_size // 2
        context_padding = dilation * (kernel_size // 2)

        self.short_cut = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.GELU()
        )

        self.common_conv = nn.Sequential(
            nn.Conv2d(input_dim, branch_dim, kernel_size=kernel_size, stride=1, padding=common_padding, bias=False),
            nn.BatchNorm2d(branch_dim),
            nn.GELU()
        )

        self.context_conv = nn.Sequential(
            nn.Conv2d(input_dim, branch_dim, kernel_size=kernel_size, stride=1, padding=context_padding, bias=False,
                      dilation=dilation),
            nn.BatchNorm2d(branch_dim),
            nn.GELU()
        )

        self.activate = nn.PReLU()

    def forward(self, x):
        residual = self.short_cut(x)
        common_feat = self.common_conv(x)
        context_feat = self.context_conv(x)
        feat = self.activate(torch.concat([common_feat, context_feat], dim=1))
        return residual + feat


class BasicGCN(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.2):
        super().__init__()
        self.short_cut = nn.Sequential(
            nn.Linear(input_dim, output_dim, bias=False),
            LayerNorm(output_dim),
            nn.Mish(),
        )
        self.GConv = GCNConv(input_dim, output_dim)
        self.ln = LayerNorm(output_dim)
        self.at = nn.Mish()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        residual = self.short_cut(x)
        feat = self.GConv(x, edge_index)
        feat = self.ln(feat)
        feat = self.at(feat)
        out = self.dropout(feat)
        return residual + out


class BaseEncoder(nn.Module):
    def __init__(self, cnn_input_dim=3, gcn_input_dim=6, output_dim=96):
        super().__init__()
        self.stage1_output_dim = output_dim // 8
        self.stage2_output_dim = output_dim // 4
        self.stage3_output_dim = output_dim // 2

        self.high_stage1 = BasicCNN(cnn_input_dim, self.stage1_output_dim, 3, 2)
        self.high_stage2 = BasicCNN(self.stage1_output_dim, self.stage2_output_dim, 3, 3)
        self.high_stage3 = BasicCNN(self.stage2_output_dim, self.stage3_output_dim, 3, 5)

        self.freq_it_1 = FCRIM(input_dim=self.stage1_output_dim)
        self.freq_it_2 = FCRIM(input_dim=self.stage2_output_dim)
        self.freq_it_3 = FCRIM(input_dim=self.stage3_output_dim)

        self.low_stage1 = BasicGCN(gcn_input_dim, self.stage1_output_dim)
        self.low_stage2 = BasicGCN(self.stage1_output_dim, self.stage2_output_dim)
        self.low_stage3 = BasicGCN(self.stage2_output_dim, self.stage3_output_dim)

        self.high_enhance_1_to_2 = nn.Conv2d(self.stage1_output_dim, self.stage2_output_dim, 1)
        self.low_enhance_1_to_2 = nn.Conv2d(self.stage1_output_dim, self.stage2_output_dim, 1)
        self.high_enhance_2_to_3 = nn.Conv2d(self.stage2_output_dim, self.stage3_output_dim, 1)
        self.low_enhance_2_to_3 = nn.Conv2d(self.stage2_output_dim, self.stage3_output_dim, 1)

        self.high_stage1_proj = nn.Conv2d(self.stage1_output_dim, output_dim, 1)
        self.high_stage2_proj = nn.Conv2d(self.stage2_output_dim, output_dim, 1)
        self.high_stage3_proj = nn.Conv2d(self.stage3_output_dim, output_dim, 1)

        self.low_stage1_proj = nn.Conv2d(self.stage1_output_dim, output_dim, 1)
        self.low_stage2_proj = nn.Conv2d(self.stage2_output_dim, output_dim, 1)
        self.low_stage3_proj = nn.Conv2d(self.stage3_output_dim, output_dim, 1)

    @staticmethod
    def _unpool_(nodes, labels_list, channels, height, width):
        images = []
        for node_features, label_idx in zip(nodes, labels_list):
            pixel_features = node_features[label_idx]
            image = pixel_features.t().reshape(channels, height, width)
            images.append(image)
        return torch.stack(images, dim=0)

    @staticmethod
    def _gcn_(nodes, edges, layer):
        outputs = []
        for node_features, edge_index in zip(nodes, edges):
            outputs.append(layer(node_features, edge_index))
        return outputs

    # @staticmethod
    # def _image_to_nodes_(image, maps):
    #     b, c, h, w = image.shape
    #     pixel_features = image.permute(0, 2, 3, 1).reshape(b, h * w, c)
    #
    #     outputs = []
    #     for index, region_pixel_map in enumerate(maps):
    #         outputs.append(region_pixel_map @ pixel_features[index])
    #     return outputs

    def forward(self, data):
        high_freq = data["high_freq"]
        low_freq = data["low_freq"]
        low_freq_edge = data["low_freq_edge"]
        region_labels = data["region_labels"]
        _, _, h, w = high_freq.shape

        high_freq_1 = self.high_stage1(high_freq)
        low_nodes_1 = self._gcn_(low_freq, low_freq_edge, self.low_stage1)
        low_freq_1 = self._unpool_(low_nodes_1, region_labels,self.stage1_output_dim, h, w)
        enhance_high_req_1, enhance_low_req_1 = self.freq_it_1(high_freq_1, low_freq_1)

        high_freq_2 = self.high_stage2(high_freq_1)
        low_nodes_2 = self._gcn_(low_nodes_1, low_freq_edge, self.low_stage2)
        low_freq_2 = self._unpool_(low_nodes_2, region_labels,self.stage2_output_dim, h, w)
        enhance_high_req_2, enhance_low_req_2 = self.freq_it_2(
            high_freq_2 + self.high_enhance_1_to_2(enhance_high_req_1),
            low_freq_2 + self.low_enhance_1_to_2(enhance_low_req_1)
        )

        high_freq_3 = self.high_stage3(high_freq_2)
        low_nodes_3 = self._gcn_(low_nodes_2, low_freq_edge, self.low_stage3)
        low_freq_3 = self._unpool_(low_nodes_3, region_labels,self.stage3_output_dim, h, w)
        enhance_high_req_3, enhance_low_req_3 = self.freq_it_3(
            high_freq_3 + self.high_enhance_2_to_3(enhance_high_req_2),
            low_freq_3 + self.low_enhance_2_to_3(enhance_low_req_2),
        )

        high_freq_stage1 = self.high_stage1_proj(high_freq_1)
        high_freq_stage2 = self.high_stage2_proj(high_freq_2)
        high_freq_stage3 = self.high_stage3_proj(high_freq_3)

        final_high_freq = high_freq_stage1 + high_freq_stage2 + high_freq_stage3

        low_freq_stage1 = self.low_stage1_proj(low_freq_1)
        low_freq_stage2 = self.low_stage2_proj(low_freq_2)
        low_freq_stage3 = self.low_stage3_proj(low_freq_3)

        final_low_freq = low_freq_stage1 + low_freq_stage2 + low_freq_stage3

        return final_high_freq, final_low_freq, enhance_high_req_3, enhance_low_req_3


class Encoder(nn.Module):
    def __init__(self, input_dim=48):
        super().__init__()
        self.ir_encoder = BaseEncoder()
        self.vis_encoder = BaseEncoder()

        self.high_freq_fusion = HighFreqFusion()
        self.low_freq_fusion = LowFreqFusion()

        raw_dim = input_dim * 2
        self.base_weight = nn.Sequential(
            nn.Conv2d(raw_dim * 2, raw_dim // 2, 1, bias=False),
            nn.GroupNorm(8, raw_dim // 2),
            nn.GELU(),
            nn.Conv2d(raw_dim // 2, 2, 1, bias=True),
        )
        self.base_proj = nn.Conv2d(raw_dim, input_dim, 1, bias=False)

        self.high_fusion_proj = FeatureProjection(144, 48)
        self.low_fusion_proj = FeatureProjection(144, 48)

    def forward(self, ir_data, vis_data):
        ir_high_freq, ir_low_freq, ir_enhance_high_freq, ir_enhance_low_freq = self.ir_encoder(ir_data)
        vis_high_freq, vis_low_freq, vis_enhance_high_freq, vis_enhance_low_freq = self.vis_encoder(vis_data)

        ir_high = self.high_fusion_proj(torch.cat([ir_high_freq, ir_enhance_high_freq], dim=1))
        vis_high = self.high_fusion_proj(torch.cat([vis_high_freq, vis_enhance_high_freq], dim=1))
        ir_low = self.low_fusion_proj(torch.cat([ir_low_freq, ir_enhance_low_freq], dim=1))
        vis_low = self.low_fusion_proj(torch.cat([vis_low_freq, vis_enhance_low_freq], dim=1))

        high_freq_fuse, _ = self.high_freq_fusion(ir_high, vis_high)
        low_freq_fuse, _ = self.low_freq_fusion(ir_low, vis_low)

        base_weights = torch.softmax(self.base_weight(torch.cat([ir_low_freq, vis_low_freq], dim=1)), dim=1)
        base_low_freq = self.base_proj(base_weights[:, 0:1] * ir_low_freq + base_weights[:, 1:2] * vis_low_freq)

        return high_freq_fuse, low_freq_fuse, base_low_freq
