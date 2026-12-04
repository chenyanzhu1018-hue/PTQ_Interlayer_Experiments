import random

from datasets import load_dataset
import torch
from tqdm import tqdm


def load_wikitext2(tokenizer, split, samples, sequence_length, seed):
    """Create deterministic fixed-length WikiText-2 sequences."""
    dataset = load_dataset('wikitext', 'wikitext-2-raw-v1', split=split)
    tokens = tokenizer('\n\n'.join(dataset['text']), return_tensors='pt').input_ids
    if tokens.shape[1] <= sequence_length:
        raise ValueError('Dataset token stream is shorter than sequence_length.')

    if split == 'train':
        generator = random.Random(seed)
        starts = [generator.randint(0, tokens.shape[1] - sequence_length - 1)
                  for _ in range(samples)]
    else:
        starts = list(range(0, tokens.shape[1] - sequence_length, sequence_length))

    output = []
    for start in tqdm(starts, desc=f'Loading WikiText-2 {split}'):
        input_ids = tokens[:, start:start + sequence_length]
        output.append({
            'input_ids': input_ids,
            'attention_mask': torch.ones_like(input_ids),
        })
    return output
