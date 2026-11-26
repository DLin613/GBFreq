import os

from torch import nn

from loss.loss import Loss_Gradient, Loss_Intensity, Loss_SSIM, Loss_Contrast, Loss_Frequency


class FusionLoss(nn.Module):
    def __init__(self, logs=True, batch_size=1, epochs=100):
        super(FusionLoss, self).__init__()
        self.alpha = 0
        self.beta = 0
        self.gamma = 0
        self.delta = 0
        self.epsilon = 0

        self.logs = logs
        self.batch_size = batch_size
        self.epochs = epochs

        self.loss_ssim = Loss_SSIM()
        self.loss_grad = Loss_Gradient()
        self.loss_intensity = Loss_Intensity()
        self.loss_freq = Loss_Frequency()
        self.loss_contrast = Loss_Contrast()

    def set_weights(self, weights):
        self.alpha = weights['alpha']
        self.beta = weights['beta']
        self.gamma = weights['gamma']
        self.delta = weights['delta']
        self.epsilon = weights['epsilon']

    def forward(self, fused, ir, vis):
        ir_y = ir[:, 0:1]
        vis_y = vis[:, 0:1]

        loss_grad = self.loss_grad(fused, ir_y, vis_y)
        loss_ssim = self.loss_ssim(fused, ir_y, vis_y)
        loss_intensity = self.loss_intensity(fused, ir_y, vis_y)
        loss_freq = self.loss_freq(fused, ir_y, vis_y)
        loss_contrast = self.loss_contrast(fused, ir_y, vis_y)
        total_loss = (self.alpha * loss_grad +
                      self.beta * loss_ssim +
                      self.gamma * loss_intensity +
                      self.delta * loss_freq +
                      self.epsilon * loss_contrast
                      )

        loss_detail = {
            "grad": loss_grad,
            "ssim": loss_ssim,
            "intensity": loss_intensity,
            "freq": loss_freq,
            "contrast": loss_contrast
        }
        #
        # loss_detail.items()

        return total_loss, loss_detail
