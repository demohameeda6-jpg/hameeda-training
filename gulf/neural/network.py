import torch
from torch import nn
from torch.nn import functional as F

from ..features import INTENTS, LEADS
from .spans import GRAM_SPACE, TAGS, WORD_SPACE


class QueryEncoder(nn.Module):
    def __init__(self, dim, heads, layers, max_length, dropout):
        super().__init__()
        self.word = nn.Embedding(WORD_SPACE, dim, padding_idx=0)
        self.sub = nn.Embedding(GRAM_SPACE, dim, padding_idx=0)
        self.position = nn.Embedding(max_length, dim)
        self.segment = nn.Embedding(2, dim)
        self.hint = nn.Embedding(14, dim)
        self.optout = nn.Embedding(2, dim, padding_idx=0)
        self.input = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout))
        block = nn.TransformerEncoderLayer(
            dim,
            heads,
            dim * 3,
            dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            block, layers, norm=nn.LayerNorm(dim), enable_nested_tensor=False
        )
        self.lead = nn.Linear(dim * 2, len(LEADS))
        self.intent = nn.Linear(dim * 2, len(INTENTS))
        self.entities = nn.Linear(dim, len(TAGS))
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
        with torch.no_grad():
            self.hint.weight.normal_(0, 0.1)
        for emb in (self.word, self.sub, self.optout):
            with torch.no_grad():
                emb.weight.normal_(0, 0.1)
                emb.weight[0].zero_()

    def forward(self, tokens):
        core = tokens[:, :, 0]
        mask = core == 0
        new_turn = (core == 3).long().cumsum(1).clamp_max(1)
        pos = torch.arange(tokens.size(1), device=tokens.device)
        raw = (
            self.word(core)
            + self.sub(tokens[:, :, 1:5]).mean(2)
            + self.position(pos)
            + self.segment(new_turn)
        )
        raw = raw + 1.8 * self.hint(tokens[:, :, 5]) + 1.8 * self.optout(tokens[:, :, 6])
        out = self.encoder(self.input(raw), src_key_padding_mask=mask)
        active = ((new_turn == 1) & (core >= 4)).unsqueeze(-1)
        latest = (out * active).sum(1) / active.sum(1).clamp_min(1)
        pooled = torch.cat([out[:, 0], latest], 1)
        return self.intent(pooled), self.lead(pooled), self.entities(out)


def losses(outputs, batch, scales, ratio, smoothing, denominators):
    _, tags, intent, lead = batch
    a, b, c = outputs
    l1 = F.cross_entropy(
        a.float(), intent, weight=scales[0], label_smoothing=smoothing, reduction="sum"
    )
    l2 = F.cross_entropy(
        b.float(), lead, weight=scales[1], label_smoothing=smoothing, reduction="sum"
    )
    l3 = F.cross_entropy(
        c.float().transpose(1, 2), tags, weight=scales[2], ignore_index=-100, reduction="sum"
    )
    return sum(
        w * loss / denom
        for w, loss, denom in zip(ratio, (l1, l2, l3), denominators, strict=True)
    )
