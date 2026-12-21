"""Reads a split that preprocess.py prepared: memory-mapped pixel arrays and their labels."""

import json

import numpy as np
import torch


class PreparedImages(torch.utils.data.Dataset):
    def __init__(self, directory):
        with open(f"{directory}/shape.json") as f:
            shape = json.load(f)
        self.pixels = np.memmap(f"{directory}/pixels.f32", dtype=np.float32, mode="r",
                                shape=(shape["count"], 3, shape["height"], shape["width"]))
        self.labels = np.load(f"{directory}/labels.npy")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"pixel_values": torch.from_numpy(np.array(self.pixels[i])), "labels": torch.tensor(self.labels[i])}
