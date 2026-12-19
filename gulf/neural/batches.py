import math
from array import array
from itertools import batched

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler

from ..features import INTENTS, LEADS
from .spans import TAGS, encode_row


class Encoded(Dataset):
    def __init__(self, rows, max_length):
        packed = array("h")
        offsets = array("q", [0])
        labels = array("h")
        frequencies = [[0] * len(INTENTS), [0] * len(LEADS), [0] * len(TAGS)]
        for i, row in enumerate(rows):
            try:
                ids, targets = encode_row(row, max_length)
                intent = INTENTS.index(row["intent"])
                lead = LEADS.index(row["lead"])
            except ValueError as exc:
                raise ValueError(f"Invalid sequence or spans at partition index {i}") from exc
            labels.extend((intent, lead))
            frequencies[0][intent] += 1
            frequencies[1][lead] += 1
            for fields, target in zip(ids, targets, strict=True):
                packed.extend(fields)
                packed.append(target)
                if target != -100:
                    frequencies[2][target] += 1
            offsets.append(offsets[-1] + len(ids))
        if not labels:
            raise ValueError("Empty partition")
        self.data = torch.frombuffer(packed, dtype=torch.int16).view(-1, 8)
        self.offsets = torch.frombuffer(offsets, dtype=torch.int64)
        self.labels = torch.frombuffer(labels, dtype=torch.int16).view(-1, 2)
        self.counts = [torch.tensor(f, dtype=torch.float32) for f in frequencies]
        self.lengths = self.offsets.diff()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if i < 0 or i >= len(self):
            raise IndexError(i)
        lo, hi = self.offsets[i : i + 2].tolist()
        block = self.data[lo:hi]
        intent, lead = self.labels[i].tolist()
        return block[:, :7], block[:, 7], intent, lead

    def class_weights(self):
        return [
            (c.sum() / len(c) / c.clamp_min(1)).sqrt().clamp(0.35, 4.0) for c in self.counts
        ]


def collate(batch):
    words, tags, intent, lead = zip(*batch, strict=True)
    return (
        pad_sequence(words, batch_first=True).long(),
        pad_sequence(tags, batch_first=True, padding_value=-100).long(),
        torch.tensor(intent),
        torch.tensor(lead),
    )


class LengthBatches(Sampler):
    def __init__(self, lengths, batch_size, seed, pool_size=24):
        if batch_size <= 0 or pool_size < 1 or not len(lengths):
            raise ValueError("Invalid batching settings")
        self.size = batch_size
        self.pool = batch_size * pool_size
        self.seed = seed
        self.lengths = lengths

    def __len__(self):
        return math.ceil(len(self.lengths) / self.size)

    def __iter__(self):
        gen = torch.Generator().manual_seed(self.seed)
        order = torch.randperm(len(self.lengths), generator=gen)
        for pool in order.split(self.pool):
            by_length = self.lengths[pool].argsort(stable=True)
            groups = pool[by_length].split(self.size)
            for i in torch.randperm(len(groups), generator=gen).tolist():
                yield groups[i].tolist()


def accumulation_groups(loader, size, scales):
    for group in batched(loader, size):
        counts = [torch.zeros_like(s, device="cpu") for s in scales]
        examples = tokens = allocated = 0
        for words, tags, intent, lead in group:
            examples += len(intent)
            tokens += int(words[:, :, 0].count_nonzero())
            allocated += words[:, :, 0].numel()
            for total, labels in zip(counts, (intent, lead, tags[tags != -100]), strict=True):
                total.add_(torch.bincount(labels, minlength=len(total)))
        denominators = []
        for count, scale in zip(counts, scales, strict=True):
            total = count.to(scale.device).dot(scale)
            denominators.append(total.clamp_min(1e-8))
        yield group, denominators, examples, tokens, allocated
