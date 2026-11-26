import torch
from pytorch_msssim import SSIM
from torch import nn
import torch.nn.functional as F

from components import HaarDWT
from utils.utils import sobel


class Loss_Intensity(nn.Module):
    def __init__(self, lambda_select=0.05, margin=0.05):
        super(Loss_Intensity, self).__init__()
        self.l1 = nn.L1Loss()
        self.lambda_select = lambda_select
        self.margin = margin

    def forward(self, fused, ir, vis):
        intensity_max = torch.max(ir, vis)
        intensity_min = torch.min(ir, vis)
        boundary_loss = (torch.relu(fused - intensity_max - self.margin) +
                         torch.relu(intensity_min - self.margin - fused)).mean()
        selection_loss = self.l1(fused, intensity_max)
        return boundary_loss + self.lambda_select * selection_loss


class Loss_Gradient(nn.Module):
    def __init__(self):
        super(Loss_Gradient, self).__init__()
        self.l1 = nn.L1Loss()

    def forward(self, fused, ir, vis):
        f_grad = sobel(fused)
        i_grad = sobel(ir)
        v_grad = sobel(vis)
        loss_grad = self.l1(f_grad, torch.max(i_grad, v_grad))
        return loss_grad


class Loss_Contrast(nn.Module):
    def __init__(self):
        super(Loss_Contrast, self).__init__()
        self.l1 = nn.L1Loss()

    def forward(self, fused, ir, vis):
        fused_std = fused.std()
        target_std = torch.max(ir.std(), vis.std())
        loss_contrast = self.l1(fused_std, target_std)

        fused_max = fused.amax(dim=[2, 3])
        fused_min = fused.amin(dim=[2, 3])
        target_max = torch.max(ir.amax(dim=[2, 3]), vis.amax(dim=[2, 3]))
        target_min = torch.min(ir.amin(dim=[2, 3]), vis.amin(dim=[2, 3]))

        range_loss = (self.l1(fused_max, target_max) + self.l1(fused_min, target_min)) / 2

        return loss_contrast + range_loss


class Loss_SSIM(nn.Module):
    def __init__(self):
        super(Loss_SSIM, self).__init__()
        self.ssim = SSIM(data_range=1.0, size_average=True, channel=1)

    def forward(self, fused, ir, vis):
        loss_ssim = 1 - self.ssim(fused, ir) + 1 - self.ssim(fused, vis)
        return loss_ssim


class Loss_Frequency(nn.Module):
    def __init__(self, lambda_high=0.6, lambda_low=0.4, temperature=0.15):
        super().__init__()
        self.dwt = HaarDWT()
        self.l1 = nn.L1Loss()
        self.lambda_high = lambda_high
        self.lambda_low = lambda_low
        self.temperature = temperature

    def activity(self, high, low):
        detail = high.reshape(high.shape[0], 3, high.shape[2], high.shape[3])
        energy = F.avg_pool2d(detail.abs().mean(dim=1, keepdim=True), 5, 1, 2)
        contrast = F.avg_pool2d(low.abs(), 5, 1, 2)
        return energy + 0.25 * contrast

    def forward(self, fused, ir, vis):
        fused_high, fused_low = self.dwt(fused)
        ir_high, ir_low = self.dwt(ir)
        vis_high, vis_low = self.dwt(vis)

        ir_activity = self.activity(ir_high, ir_low)
        vis_activity = self.activity(vis_high, vis_low)

        preference = torch.sigmoid((ir_activity - vis_activity) / self.temperature).detach()
        target_high = preference * ir_high + (1.0 - preference) * vis_high
        loss_high = self.l1(fused_high, target_high)

        target_low = preference * ir_low + (1.0 - preference) * vis_low
        loss_low = self.l1(fused_low, target_low)

        return self.lambda_high * loss_high + self.lambda_low * loss_low
