import math

import torch
from torch import nn
from tqdm import tqdm


@torch.no_grad()
def perplexity(model, samples):
    """Token-weighted next-token perplexity over all sample tokens."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction='sum')
    total_nll = 0.0
    total_tokens = 0
    for sample in tqdm(samples, desc='Computing perplexity'):
        if hasattr(model, '_hf_hook'):
            device = model._hf_hook.execution_device
        else:
            device = next(model.parameters()).device
        inputs = {key: value.to(device) for key, value in sample.items()}
        logits = model(**inputs).logits
        labels = inputs['input_ids'][:, 1:].reshape(-1)
        predictions = logits[:, :-1, :].reshape(-1, logits.shape[-1])
        total_nll += loss_fn(predictions, labels).item()
        total_tokens += labels.numel()
    if total_tokens == 0:
        raise ValueError('Perplexity evaluation requires at least two tokens.')
    return math.exp(total_nll / total_tokens)
