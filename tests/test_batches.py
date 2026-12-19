from unittest import TestCase

import torch
from torch.utils.data import DataLoader

from gulf.features import INTENTS, LEADS
from gulf.neural.batches import Encoded, LengthBatches, accumulation_groups, collate
from gulf.neural.network import QueryEncoder, losses
from gulf.neural.spans import TAGS, encode_row
from tests.support import cases


class BatchingTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.rows = list(cases(11))
        self.rows[1]["turns"].insert(0, "can you help me")
        for row in self.rows[4:8]:
            row.pop("spans")
        self.dataset = Encoded(self.rows, 64)

    def test_compact_storage_and_mask_integrity(self):
        self.assertEqual(self.dataset.data.element_size(), 2)
        self.assertEqual(self.dataset.counts[0].sum(), len(self.rows))
        total = 0
        for i, row in enumerate(self.rows):
            ids, labels = encode_row(row, 64)
            x, y, intent, lead = self.dataset[i]
            self.assertEqual(x.tolist(), [list(v) for v in ids])
            self.assertEqual(y.tolist(), labels)
            self.assertEqual(INTENTS[intent], row["intent"])
            self.assertEqual(LEADS[lead], row["lead"])
            total += sum(value != -100 for value in labels)
        self.assertEqual(self.dataset.counts[2].sum(), total)
        self.assertEqual(len(self.dataset.counts[2]), len(TAGS))

    def test_bucket_coverage_and_epoch_seeds(self):
        lengths = torch.arange(1, 124)
        first = list(LengthBatches(lengths, 8, 21))
        self.assertEqual(first, list(LengthBatches(lengths, 8, 21)))
        self.assertNotEqual(first, list(LengthBatches(lengths, 8, 22)))
        self.assertEqual(sorted(i for batch in first for i in batch), list(range(123)))
        self.assertTrue(all(0 < len(batch) <= 8 for batch in first))
        self.assertTrue(all(max(batch) - min(batch) <= 7 for batch in first))

    def test_partial_and_unannotated_batches_match_full_gradient(self):
        torch.manual_seed(104)
        model = QueryEncoder(16, 2, 1, 64, 0.0)
        model.train()
        scales = self.dataset.class_weights()

        def accumulated(batch):
            loader = DataLoader(self.dataset, batch_size=batch, collate_fn=collate)
            model.zero_grad()
            for group, normalizers, n, tokens, capacity in accumulation_groups(
                loader, 20, scales
            ):
                self.assertEqual(n, 11)
                self.assertLessEqual(tokens, capacity)
                for micro in group:
                    loss = losses(
                        model(micro[0]), micro, scales, [0.7, 1.2, 1.0], 0.03, normalizers
                    )
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
            return {name: p.grad.clone() for name, p in model.named_parameters()}

        full = accumulated(11)
        partial = accumulated(4)
        for name in full:
            torch.testing.assert_close(partial[name], full[name], atol=3e-6, rtol=2e-5)

    def test_unlabelled_entities_do_not_contribute(self):
        data = Encoded(self.rows[4:8], 64)
        scales = data.class_weights()
        loader = DataLoader(data, batch_size=4, collate_fn=collate)
        group, normalizers, *_ = next(accumulation_groups(loader, 1, scales))
        model = QueryEncoder(16, 2, 1, 64, 0.0)
        b = group[0]
        loss = losses(model(b[0]), b, scales, [1, 1, 1], 0.0, normalizers)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertEqual(model.entities.weight.grad.abs().sum(), 0.0)
