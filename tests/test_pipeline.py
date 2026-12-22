import unittest
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from rasper import Pipeline
from samples.cifar10_cpu.model import ACTIVATION_SHAPE, SPLIT, build_blocks


def assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


def compare_to_reference(rank, rendezvous, microbatches):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        blocks = build_blocks()
        reference = nn.Sequential(*deepcopy(blocks))
        optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        pipeline = Pipeline(
            blocks, split=SPLIT, activation_shape=ACTIVATION_SHAPE,
            batch_size=8, microbatches=microbatches,
            make_optimizer=lambda params: torch.optim.AdamW(params, lr=1e-3),
            loss_fn=criterion,
        )
        reference_blocks = reference[:SPLIT] if rank == 0 else reference[SPLIT:]
        batches = torch.Generator().manual_seed(7)
        for training, size in ((True, 8), (True, 8), (True, 5), (False, 3)):
            inputs = torch.rand(size, 3, 32, 32, generator=batches)
            targets = torch.randint(0, 10, (size,), generator=batches)
            reference.train(training)
            with torch.set_grad_enabled(training):
                logits = reference(inputs)
                loss = criterion(logits, targets)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()

            args = (inputs, targets) if rank == 0 else ()
            result = pipeline.step(*args, training=training, batch_size=size if size != 8 else None)
            if rank == 1:
                assert_close(result.logits, logits.detach())
                assert_close(result.targets, targets)
                assert_close(torch.tensor(result.loss), loss.detach())

            for actual, expected in zip(
                pipeline.stage.parameters(), reference_blocks.parameters(), strict=True
            ):
                assert_close(actual, expected)
                if training:
                    assert_close(actual.grad, expected.grad)
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    assert_close(pipeline.optimizer.state[actual][key], optimizer.state[expected][key])
    finally:
        dist.destroy_process_group()


class PipelineTest(unittest.TestCase):
    def test_matches_single_process_cnn(self):
        for microbatches in (1, 4):
            with self.subTest(microbatches=microbatches), TemporaryDirectory() as directory:
                rendezvous = (Path(directory) / "gloo").as_uri()
                mp.spawn(compare_to_reference, args=(rendezvous, microbatches), nprocs=2)
