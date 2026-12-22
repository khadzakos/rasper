import torch
import torch.distributed as dist


def save_checkpoint(path, pipeline, generator, *, epoch, config):
    state = {
        "model": pipeline.stage.state_dict(),
        "optimizer": pipeline.optimizer.state_dict(),
        "rng": torch.get_rng_state(),
    }
    states = [None] * dist.get_world_size() if pipeline.rank == 0 else None
    dist.gather_object(state, states, dst=0)
    if pipeline.rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_name(path.name + ".tmp")
        torch.save({
            "format": "rasper-cifar10-v1", "epoch": epoch, "config": config,
            "stages": states, "sampler": generator.get_state(),
        }, pending)
        pending.replace(path)


def load_checkpoint(path, pipeline, generator, *, config):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("format") != "rasper-cifar10-v1"
        or checkpoint.get("config") != config
        or type(checkpoint.get("epoch")) is not int
        or checkpoint["epoch"] < 1
        or len(checkpoint.get("stages", [])) != dist.get_world_size()
    ):
        raise ValueError("Файл сохранения несовместим с текущим экспериментом")

    state = checkpoint["stages"][pipeline.rank]
    pipeline.stage.load_state_dict(state["model"])
    pipeline.optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    if pipeline.rank == 0:
        generator.set_state(checkpoint["sampler"])
    return checkpoint["epoch"]
