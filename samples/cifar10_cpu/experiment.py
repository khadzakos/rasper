import sys

from apps.rasper.experiment import Experiment, Link, Stage
from samples.cifar10_cpu.model import SPLIT


def configure(args):
    return Experiment(
        title="CIFAR-10 · свёрточная сеть · 2 процесса на ЦП",
        description="Обучение одной сети в двух стадиях на ЦП с фиксированной границей разбиения.",
        summary=f"{args.train_steps} / {args.eval_steps} батчей · обучение / оценка",
        stages=(
            Stage("Свёртки", f"Блоки 1–{SPLIT}", "ЦП · ранг 0"),
            Stage("Классификация", f"Блок {SPLIT + 1} и классификатор", "ЦП · ранг 1"),
        ),
        links=(Link("активации", "градиенты"),),
        command=(
            sys.executable, "-m", "samples.cifar10_cpu.train",
            "--data-dir", str(args.data_dir),
        ),
        quick_args=(
            "--train-steps", str(args.train_steps),
            "--eval-steps", str(args.eval_steps),
        ),
    )
