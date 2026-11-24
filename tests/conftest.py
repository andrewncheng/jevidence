import torch

torch.set_num_threads(4)          # the tiny models and fits are faster with few threads, especially on shared machines
