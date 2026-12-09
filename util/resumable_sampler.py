import torch
from torch.utils.data import Sampler


class ResumableRandomSampler(Sampler):
    """Deterministic per-epoch random sampler."""

    def __init__(self, data_source, seed=42):
        self.data_source = data_source
        self.seed = seed
        self.epoch = 0
        self.start_index = 0

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.start_index = 0

    def set_start_index(self, start_index):
        if not 0 <= start_index <= len(self.data_source):
            raise ValueError("Invalid start_index")
        self.start_index = start_index

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        indices = torch.randperm(
            len(self.data_source),
            generator=generator
        ).tolist()

        return iter(indices[self.start_index:])

    def __len__(self):
        return len(self.data_source) - self.start_index
