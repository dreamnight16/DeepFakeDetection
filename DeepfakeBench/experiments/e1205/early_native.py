"""Isolated replay of the first B00 epoch. Use the unchanged native entry point."""
from pathlib import Path
import runpy

import torch

import e1119_record
from e1201_protocol import SEED, read
from g21.io import atomic_json, file_digest

HERE = Path(__file__).resolve().parent
STEPS = tuple(read(HERE/"protocol.json")["early_steps"])
native_start = e1119_record.train_started


class EpochRecorded(Exception):
    """The native trainer called epoch_finished after the requested last update."""


def observe_updates(config, model, loader, optimizer):
    if config["e1205_arm"] != "B00" or config["manualSeed"] != SEED or len(loader) != STEPS[-1]:
        raise ValueError("Expected a 575-update seed-1024 B00 replay")
    native_start(config, model, loader, optimizer)
    folder = Path(config["e1119_record_dir"])
    tracked = {name:p for name,p in model.named_parameters() if p.requires_grad}
    if sum(p.numel() for p in tracked.values()) != 788482:
        raise ValueError("Unexpected trainable parameters in B00 replay")
    step = 0

    def record(optimizer, args, kwargs):
        nonlocal step
        step += 1
        if step not in STEPS:
            return
        target = folder/f"step_{step}.pt"
        temp = target.with_suffix(".tmp")
        torch.save({name:p.detach().cpu().clone() for name,p in tracked.items()},temp)
        temp.replace(target)

    optimizer.register_step_post_hook(record)


def finish(config, model, epoch, seconds, steps):
    folder = Path(config["e1119_record_dir"])
    if epoch != 0 or steps != STEPS[-1]:
        raise ValueError("Unexpected replay epoch")
    hashes = {str(n):file_digest(folder/f"step_{n}.pt") for n in STEPS}
    atomic_json(folder/"snapshots.json", {"sha256":hashes,"seconds":seconds})
    raise EpochRecorded


if __name__ == "__main__":
    # This subprocess has its own config, optimizer and output root. No hooks are
    # installed in the original B00 process, and no inference runs between updates.
    e1119_record.train_started = observe_updates
    e1119_record.epoch_finished = finish
    try:
        runpy.run_path(str(HERE/"method_native.py"),run_name="__main__")
    except EpochRecorded:
        pass
    else:
        raise RuntimeError("The isolated trainer did not finish its first epoch")
