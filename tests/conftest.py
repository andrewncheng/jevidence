import torch

# The tiny models and fits are faster with few threads, especially on shared machines.
torch.set_num_threads(4)
