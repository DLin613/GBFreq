import json

import torch
import numpy as np
import torch.nn.functional as F
from PIL import Image
from matplotlib import pyplot as plt
from skimage.segmentation import slic, mark_boundaries
from torch_geometric.data import Data
from config.config import DEVICE


def sobel(image):
    # Sobel filters for x and y gradients
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(
        image.device)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(
        image.device)
    grad_x = F.conv2d(image, sobel_x, padding=1)
    grad_y = F.conv2d(image, sobel_y, padding=1)
    gradient_magnitude = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
    return gradient_magnitude

def hwc(x):
    return x.detach().float().cpu().squeeze(0).permute(1, 2, 0).numpy()


def getImage(image_path, convert="L"):
    image = Image.open(image_path).convert(convert)
    return image


def load_config(config_path='./config.json'):
    with open(config_path, 'r', encoding='utf-8') as f:
        configs = json.load(f)
    return configs
