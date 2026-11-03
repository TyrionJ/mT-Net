import os
import torch


class dummy_context(object):
    def __enter__(self):
        pass

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


def empty_cache(device: torch.device):
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    else:
        pass


def say_hi(logger):
    logger("\n#######################################################################\n"
           "Please cite the following paper when using mT-Net:\n\n"
           "#######################################################################\n")
