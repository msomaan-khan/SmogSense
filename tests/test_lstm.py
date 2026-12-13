import unittest

import torch

from src.smogsense.lstm import SmogLSTM, masked_mse


class LSTMTests(unittest.TestCase):
    def test_notebook_architecture(self):
        model = SmogLSTM(6, 64, 2, 0.1)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 51907)
        self.assertEqual(tuple(model(torch.zeros(2, 72, 6)).shape), (2, 3))

    def test_masked_gradient(self):
        p = torch.tensor([[2., 99., 4.]], requires_grad=True)
        loss = masked_mse(p, torch.zeros_like(p), torch.tensor([[1., 0., 1.]]))
        self.assertEqual(loss.item(), 10.)
        loss.backward()
        torch.testing.assert_close(p.grad, torch.tensor([[2., 0., 4.]]))
