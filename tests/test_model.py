"""Offline tests. No pretrained data or GPU required."""
import unittest
import importlib.util


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
class Model(unittest.TestCase):
    def test_lora_grad_and_stages(self):
        import torch
        from torch import nn
        from kdg import KDG, attach, LowRank, objective
        from clip.model import VisualTransformer
        from modules.Visual_Prompt import Temporal
        torch.set_num_threads(2)
        net = KDG.__new__(KDG)
        nn.Module.__init__(net)
        net.visual = VisualTransformer(16, 16, 768, 12, 12, 512)
        net.adapter_size = attach(net.visual, 16)
        net.temporal = Temporal(frames=2)
        net.text = nn.Linear(512, 512)
        net.log_scale = nn.Parameter(torch.tensor(1.))
        net.chunk = 2
        net.stage("align")
        self.assertTrue(all(not p.requires_grad for p in net.visual.parameters()))
        self.assertTrue(all(p.requires_grad for p in net.temporal.parameters()))
        self.assertEqual(len(net.temporal.blocks.layers), 4)
        x = torch.randn(2, 2, 3, 16, 16)
        with torch.no_grad():
            v0 = net(x)
        net.stage("adapt")
        self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad), 2359296)
        v = net(x)
        torch.testing.assert_close(v, v0, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(v.norm(dim=1), torch.ones(2))
        loss = objective(v, torch.randn_like(v), net.log_scale, torch.arange(2))
        loss.backward()
        adapters = [m for m in net.modules() if isinstance(m, LowRank)]
        self.assertEqual(len(adapters), 48)
        self.assertTrue(all(m.B.grad is not None for m in adapters))
        self.assertTrue(all(p.grad is None for p in net.text.parameters()))
        net.stage("joint")
        self.assertTrue(net.text.weight.requires_grad)

    def test_eot(self):
        import clip
        for n in (77, 256):
            ids = clip.tokenize("move " * 600, context_length=n)
            self.assertEqual(ids.shape, (1, n))
            self.assertEqual(ids[0, -1].item(), 49407)
