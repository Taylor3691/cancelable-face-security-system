

"""Custom datasets for CelebA and CelebA-HQ."""

import numpy as np
import os
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
from PIL import Image
import random


class CelebA(data.Dataset):
    def __init__(self, data_path, mode, max_samples=None):
        super(CelebA, self).__init__()
        self.image_path = data_path
        exts = ('.png', '.jpg', '.jpeg')
        images = sorted([
            f for f in os.listdir(self.image_path)
            if f.lower().endswith(exts)
        ])
        if not images:
            images = sorted([
                os.path.relpath(os.path.join(root, f), self.image_path)
                for root, _, files in os.walk(self.image_path)
                for f in files if f.lower().endswith(exts)
            ])

        if mode == 'train':
            self.images = images[:180000]
        elif mode == 'valid':
            self.images = images[182000:185000] if len(images) > 182000 else images[-min(len(images), 3000):]
        elif mode == 'test':
            self.images = images[182637:] if len(images) > 182637 else images
        else:
            self.images = images

        if max_samples is not None and max_samples > 0:
            self.images = self.images[:max_samples]

        self.tf = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

        self.length = len(self.images)

    def __getitem__(self, index):
        img = self.tf(Image.open(os.path.join(self.image_path, self.images[index])).convert('RGB'))
        return img

    def __len__(self):
        return self.length




