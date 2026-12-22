from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    title: str
    description: str
    worker: str


@dataclass(frozen=True)
class Link:
    forward: str
    backward: str


@dataclass(frozen=True)
class Experiment:
    title: str
    description: str
    summary: str
    stages: tuple[Stage, ...]
    links: tuple[Link, ...]
    command: tuple[str, ...]
    quick_args: tuple[str, ...]

    def __post_init__(self):
        if not self.stages or len(self.links) != len(self.stages) - 1:
            raise ValueError("A pipeline needs a stage and one link between each neighboring pair")
