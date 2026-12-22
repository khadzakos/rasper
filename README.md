# rasper

## What is Rasper (orig: Распер)?
This project explores adaptive scheduling for distributed machine learning across heterogeneous computing resources, from personal computers to compute clusters. It aims to make better use of available hardware and reduce reliance on costly dedicated infrastructure.

Users submit a model and a training configuration, while the platform coordinates training across available nodes. The scheduler accounts for differences in computing capacity, network performance, and availability, adapting workload allocation as nodes join, disconnect, fail, or become unresponsive. Training data comes from a designated data provider rather than datasets owned by participating nodes.

The research focuses on how adaptive scheduling affects training time, resource utilization, and resilience compared with static workload allocation. The prototype will be evaluated using virtual machines with different resource configurations and simulated changes in node availability.

## Основной интерфейс

Из корня репозитория запустите:

```sh
uv run --locked --group examples python -m apps.rasper
```

Откройте [распер.](http://127.0.0.1:8765/) и перейдите к
[списку примеров](http://127.0.0.1:8765/samples). На странице примера можно
запустить эксперимент, открыть граф в отдельном окне и посмотреть прогресс
и логи стадий. Первый сценарий — обучение CNN на CIFAR-10 в двух локальных
процессах. Подготовка данных описана в
[инструкции примера](samples/cifar10_cpu/README.md).

Интерфейс расположен в `apps/rasper/`. Эксперимент задаёт команду запуска,
стадии и связи между ними. Исполнитель принимает `--progress-dir` и пишет
туда состояние каждой стадии через `StageProgress`. Сценарий CIFAR-10
задаётся в `samples/cifar10_cpu/experiment.py` и запускается также из CLI.

## Development setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) from the
repository root.

```sh
uv sync --locked --python 3.12 --group examples
uv run --locked --group examples python -m unittest discover -s tests -v
```

The `examples` dependency group adds torchvision for the CIFAR-10 sample.

```python
from rasper import Pipeline
```
