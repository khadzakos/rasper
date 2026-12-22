import argparse
import json
from datetime import timedelta
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from traceback import format_exc

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from rasper import Pipeline
from apps.rasper.progress import StageProgress
from samples.cifar10_cpu.checkpoint import load_checkpoint, save_checkpoint
from samples.cifar10_cpu.model import ACTIVATION_SHAPE, SPLIT, build_blocks


def batch_counts(train_loader, eval_loader, args):
    counts = torch.zeros((2, 2), dtype=torch.long)
    if train_loader is not None:
        for index, (loader, limit) in enumerate(
            ((train_loader, args.train_steps), (eval_loader, args.eval_steps))
        ):
            steps = min(len(loader), limit or len(loader))
            last_size = args.batch_size
            if steps and steps == len(loader):
                last_size = len(loader.dataset) - (steps - 1) * args.batch_size
            counts[index] = torch.tensor([steps, last_size])
    dist.broadcast(counts, src=0)
    return counts.tolist()


def record_metrics(path, phase, step, loss, accuracy):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({
            "phase": phase, "step": step, "loss": loss if isfinite(loss) else None,
            "accuracy": accuracy,
        }) + "\n")


def run_epoch(pipeline, loader, *, training, steps, last_size, progress=None, metrics=None, offset=0, stride=1):
    batches = iter(loader) if loader is not None else None
    phase = "Обучение" if training else "Оценка"
    loss = correct = examples = 0
    for step in range(1, steps + 1):
        args = next(batches) if batches is not None else ()
        batch_size = last_size if step == steps else None
        result = pipeline.step(*args, training=training, batch_size=batch_size)
        if result is not None:
            count = result.targets.numel()
            loss += result.loss * count
            hits = (result.logits.argmax(dim=1) == result.targets).sum().item()
            correct += hits
            examples += count
            index = offset + step
            if metrics is not None and training and (step in (1, steps) or index % stride == 0):
                record_metrics(metrics, "train", index, result.loss, hits / count)
        if progress is not None:
            message = f"{phase} · батч {step}/{steps}"
            if result is not None:
                message += f" · потери {result.loss:.4f}"
            progress.report(message, advance=True)
    if examples and metrics is not None and not training:
        record_metrics(metrics, "eval", offset, loss / examples, correct / examples)
    if examples and progress is not None:
        return f"потери {loss / examples:.4f} · точность {correct / examples:.2%} · примеров {examples}"
    if examples:
        return f"loss={loss / examples:.4f} accuracy={correct / examples:.2%} examples={examples}"


def worker(rank, rendezvous, args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    progress = StageProgress(args.progress_dir, rank) if args.progress_dir else None
    if progress is not None:
        progress.report("Запуск процесса Gloo")
    try:
        dist.init_process_group(
            "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90)
        )
        pipeline = Pipeline(
            build_blocks(),
            split=SPLIT,
            activation_shape=ACTIVATION_SHAPE,
            batch_size=args.batch_size,
            microbatches=args.microbatches,
            make_optimizer=lambda params: torch.optim.AdamW(params, lr=1e-3),
            loss_fn=nn.CrossEntropyLoss(),
        )
        generator = torch.Generator().manual_seed(args.seed)
        train_loader = eval_loader = None
        if rank == 0:
            transform = transforms.ToTensor()
            train_loader = DataLoader(
                datasets.CIFAR10(args.data_dir, train=True, transform=transform),
                batch_size=args.batch_size,
                shuffle=True,
                generator=generator,
            )
            eval_loader = DataLoader(
                datasets.CIFAR10(args.data_dir, train=False, transform=transform),
                batch_size=args.batch_size,
            )

        (train_steps, train_last), (eval_steps, eval_last) = batch_counts(train_loader, eval_loader, args)
        config = {"batch_size": args.batch_size, "microbatches": args.microbatches, "split": SPLIT}
        first_epoch = load_checkpoint(args.resume, pipeline, generator, config=config) if args.resume else 0
        checkpoint = args.checkpoint
        if checkpoint is None and args.progress_dir:
            checkpoint = args.progress_dir / "checkpoint.pt"
        if progress is not None:
            progress.total = args.epochs * (train_steps + eval_steps)
        metrics = args.progress_dir / "metrics.jsonl" if rank == 1 and progress else None
        stride = max(1, ceil(args.epochs * train_steps / 200))
        for epoch in range(1, args.epochs + 1):
            model_epoch = first_epoch + epoch
            if progress is not None:
                progress.report(f"Эпоха {model_epoch}/{first_epoch + args.epochs}")
            train = run_epoch(
                pipeline, train_loader, training=True, steps=train_steps, last_size=train_last, progress=progress,
                metrics=metrics, offset=(epoch - 1) * train_steps, stride=stride,
            )
            evaluation = run_epoch(
                pipeline, eval_loader, training=False, steps=eval_steps, last_size=eval_last, progress=progress,
                metrics=metrics, offset=epoch * train_steps,
            )
            if checkpoint is not None:
                save_checkpoint(checkpoint, pipeline, generator, epoch=model_epoch, config=config)
            if rank == 1:
                if progress is not None:
                    print(f"Эпоха {model_epoch} · обучение: {train} · оценка: {evaluation}", flush=True)
                else:
                    print(f"epoch={model_epoch} train {train} | test {evaluation}", flush=True)
        if progress is not None:
            progress.report("Стадия завершена", state="success")
    except Exception:
        if progress is not None:
            progress.report("Ошибка стадии\n" + format_exc(), state="failed")
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Train a CIFAR-10 CNN on two local CPU processes")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true", help="Download CIFAR-10 if needed")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--microbatches", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads per process")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-steps", type=int, help="Limit training batches per epoch")
    parser.add_argument("--eval-steps", type=int, help="Limit evaluation batches per epoch")
    parser.add_argument("--checkpoint", type=Path, help="Save a resumable checkpoint after each epoch")
    parser.add_argument("--resume", type=Path, help="Continue from a CIFAR-10 checkpoint")
    parser.add_argument("--progress-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (
        args.microbatches < 1
        or not 1 <= args.batch_size <= 10_000
        or args.batch_size % args.microbatches
    ):
        parser.error(
            "batch size must be in [1, 10000] and divisible by a positive microbatch count"
        )
    run_limits = (args.epochs, args.threads, args.train_steps, args.eval_steps)
    if any(value is not None and value < 1 for value in run_limits):
        parser.error("epochs, threads, and step limits must be positive")

    if args.progress_dir:
        args.progress_dir.mkdir(parents=True, exist_ok=True)

    # Check the data before starting the process group. Only the launcher downloads it.
    for training in (True, False):
        datasets.CIFAR10(args.data_dir, train=training, download=args.download)
    with TemporaryDirectory() as directory:
        rendezvous = (Path(directory) / "gloo").as_uri()
        mp.spawn(worker, args=(rendezvous, args), nprocs=2)


if __name__ == "__main__":
    main()
