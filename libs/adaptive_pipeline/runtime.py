from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor, nn


@dataclass(frozen=True)
class BatchResult:
    logits: Tensor
    targets: Tensor
    loss: float


class Pipeline:
    """Two CPU stages over an initialized two-rank Gloo process group.

    All ranks call step in the same order. Only rank 0 supplies the input
    batch and int64 class labels. Only rank 1 returns a BatchResult.
    Stage-boundary activations have a fixed per-sample shape and float32 dtype. The
    loss function must return an equally weighted mean over a microbatch.
    """

    def __init__(
        self,
        blocks,
        *,
        split,
        activation_shape,
        batch_size,
        microbatches,
        make_optimizer,
        loss_fn,
    ):
        if not dist.is_initialized() or dist.get_world_size() != 2 or dist.get_backend() != "gloo":
            raise ValueError("Pipeline requires a two-rank Gloo process group")
        if not 0 < split < len(blocks):
            raise ValueError("Split must leave at least one block on each rank")
        if microbatches < 1 or batch_size < 1 or batch_size % microbatches:
            raise ValueError("Batch size must be divisible by a positive microbatch count")

        self.rank = dist.get_rank()
        self.stage = nn.Sequential(*(blocks[:split] if self.rank == 0 else blocks[split:]))
        self.optimizer = make_optimizer(self.stage.parameters())
        self.loss_fn = loss_fn
        self.batch_size = batch_size
        self.microbatches = microbatches
        self.microbatch_size = batch_size // microbatches
        self.wire_shape = (self.microbatch_size, *activation_shape)

    def step(
        self, inputs: Tensor | None = None, targets: Tensor | None = None, *,
        training: bool = True, batch_size: int | None = None,
    ) -> BatchResult | None:
        """Both ranks pass the same batch size for a final partial batch."""
        batch_size = self.batch_size if batch_size is None else batch_size
        if not 1 <= batch_size <= self.batch_size:
            raise ValueError("Step batch size must be within the configured batch size")
        chunks = min(self.microbatches, batch_size)
        size, remainder = divmod(batch_size, chunks)
        sizes = [size + int(index < remainder) for index in range(chunks)]
        self.stage.train(training)
        if training:
            self.optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            if self.rank == 0:
                self._first_stage(inputs, targets, training, batch_size, sizes)
                result = None
            else:
                result = self._last_stage(training, batch_size, sizes)
        if training:
            self.optimizer.step()
        return result

    def _first_stage(self, inputs, targets, training, batch_size, sizes):
        if (
            inputs is None
            or targets is None
            or inputs.ndim == 0
            or inputs.shape[0] != batch_size
            or targets.shape != (batch_size,)
            or targets.dtype != torch.long
            or inputs.device.type != "cpu"
            or targets.device.type != "cpu"
        ):
            raise ValueError("Rank 0 needs a CPU batch of the agreed size with one int64 class label per sample")

        activations = []
        for images, labels in zip(
            inputs.split(sizes), targets.split(sizes), strict=True
        ):
            activation = self.stage(images)
            if activation.shape != (labels.numel(), *self.wire_shape[1:]) or activation.dtype != torch.float32:
                raise ValueError("Stage boundary must match the configured shape and use float32")
            dist.send(activation.detach().contiguous(), dst=1)
            dist.send(labels.contiguous(), dst=1)
            if training:
                activations.append(activation)

        # Drain the pipeline in reverse microbatch order on both ranks.
        for activation in reversed(activations):
            gradient = torch.empty_like(activation)
            dist.recv(gradient, src=1)
            activation.backward(gradient)

    def _last_stage(self, training, batch_size, sizes):
        backward = []
        loss_total = torch.zeros(())
        outputs = []
        targets = []
        for size in sizes:
            activation = torch.empty((size, *self.wire_shape[1:]), dtype=torch.float32)
            labels = torch.empty(size, dtype=torch.long)
            dist.recv(activation, src=0)
            dist.recv(labels, src=0)
            activation.requires_grad_(training)
            logits = self.stage(activation)
            loss = self.loss_fn(logits, labels) * (size / batch_size)
            if training:
                backward.append((activation, loss))
            loss_total += loss.detach()
            outputs.append(logits.detach())
            targets.append(labels)

        for activation, loss in reversed(backward):
            loss.backward()
            dist.send(activation.grad.contiguous(), dst=0)

        return BatchResult(torch.cat(outputs), torch.cat(targets), loss_total.item())
