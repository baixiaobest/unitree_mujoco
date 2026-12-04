"""Transfer small model outputs together before CPU control processing."""
import torch


def outputs_to_cpu(action, linear=None, angular=None):
    values = [action, linear, angular]
    present = [value.detach().reshape(-1) for value in values if value is not None]
    packed = torch.cat(present).to('cpu')
    result = []
    start = 0
    for value in values:
        if value is None:
            result.append(None)
        else:
            count = value.numel()
            result.append(packed[start:start + count].view(value.shape))
            start += count
    return tuple(result)
