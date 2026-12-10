#!/usr/bin/env python3
"""Exercise the installed HiRAD trainer, real DDP and checkpoint restoration."""

import argparse
from contextlib import ExitStack
from datetime import timedelta
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import uuid

import torch
import torch.distributed as distributed
from torch.nn.parallel import DistributedDataParallel
from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

from hirad.distributed import DistributedManager
from hirad.training import train

from distributed_data import create_fixture, training_config


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def state_digest(value):
    """Hash tensor contents, shapes and dtypes without depending on GPU placement."""
    digest = hashlib.sha256()

    def update(item):
        if isinstance(item, torch.Tensor):
            digest.update(json.dumps([str(item.dtype), list(item.shape)]).encode())
            # A byte view also supports dtypes that NumPy cannot represent directly.
            array = item.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            digest.update(memoryview(array))
        elif isinstance(item, dict):
            digest.update(b"{")
            for key in sorted(item, key=str):
                update(key)
                update(item[key])
            digest.update(b"}")
        elif isinstance(item, (list, tuple)):
            digest.update(b"[")
            for entry in item:
                update(entry)
            digest.update(b"]")
        else:
            digest.update(json.dumps(item, allow_nan=False).encode() + b"\0")

    update(value)
    return digest.hexdigest()


def gather(value):
    values = [None] * distributed.get_world_size()
    distributed.all_gather_object(values, value)
    return values


def wrap_call(stack, owner, name, observer):
    """Observe an operation without replacing its implementation or return value."""
    original = getattr(owner, name)

    @wraps(original)
    def wrapped(*args, **kwargs):
        return observer(original, *args, **kwargs)

    setattr(owner, name, wrapped)
    stack.callback(setattr, owner, name, original)


def check_layout(args, manager):
    require(manager.cuda and manager.device.type == "cuda", "CUDA is required")
    require(manager.world_size == args.expected_world_size, "Unexpected distributed world size")
    require(distributed.get_backend() == "nccl", "The test requires the NCCL backend")
    if args.expected_nodes > 1:
        require(os.environ.get("NCCL_NET") == "AWS Libfabric", "Multi-node test requires the OFI plugin")
        require(os.environ.get("FI_PROVIDER") == "cxi", "Multi-node test requires the CXI provider")
    peers = gather({
        "rank": manager.rank,
        "host": socket.gethostname(),
        "gpu": str(torch.cuda.get_device_properties(manager.device).uuid),
    })
    require(sorted(peer["rank"] for peer in peers) == list(range(manager.world_size)), "Invalid rank mapping")
    hosts = {peer["host"] for peer in peers}
    require(len(hosts) == args.expected_nodes, f"Expected {args.expected_nodes} hosts, got {sorted(hosts)}")
    require(len({(peer["host"], peer["gpu"]) for peer in peers}) == manager.world_size, "Ranks share a GPU")
    require(all(sum(peer["host"] == host for peer in peers) == manager.world_size // args.expected_nodes
                for host in hosts), "Ranks are not balanced across nodes")
    if manager.rank == 0:
        print(f"Distributed layout: {json.dumps(peers, sort_keys=True)}", flush=True)


def check_shared_directory(args, manager):
    """A local /tmp directory must not masquerade as shared checkpoint storage."""
    token_path = args.work_dir / ".shared-token"
    notice = [None, None]
    if manager.rank == 0:
        try:
            if args.stage == "regression" and args.resume_from_steps == 0:
                require(not args.work_dir.exists() or not any(args.work_dir.iterdir()),
                        f"Refusing to overwrite a previous test: {args.work_dir}")
                args.work_dir.mkdir(parents=True, exist_ok=True)
                token_path.write_text(uuid.uuid4().hex + "\n")
            notice[0] = token_path.read_text()
        except (OSError, RuntimeError) as error:
            notice[1] = str(error)
    distributed.broadcast_object_list(notice, src=0)
    require(notice[1] is None, f"Checkpoint directory setup failed: {notice[1]}")
    try:
        error = None if token_path.read_text() == notice[0] else "shared token differs"
    except OSError as failure:
        error = str(failure)
    errors = gather(error)
    require(all(error is None for error in errors), f"Checkpoint directory is not shared: {errors}")


class TrainingObserver:
    """Check real values before HiRAD's gradient sanitization can conceal a failure."""

    def __init__(self, args, manager, checkpoint_dir):
        self.args = args
        self.manager = manager
        self.checkpoint_dir = checkpoint_dir
        self.model = None
        self.bucket_sizes = []
        self.loaded_images = None
        self.restored_model = False
        self.restored_optimizer = False
        self.optimizer = None
        self.initial_digest = None
        self.first_batch = None
        self.steps = 0
        self.losses = 0
        self.gradient_checks = 0
        self.expected_model = None
        self.expected_optimizer = None
        expected_images = args.resume_from_steps * manager.world_size
        if expected_images:
            model_type = "UNet" if args.stage == "regression" else "EDMPrecondSuperResolution"
            weights = torch.load(checkpoint_dir / f"{model_type}.0.{expected_images}.pt",
                                 map_location="cpu", weights_only=True)
            checkpoint = torch.load(checkpoint_dir / f"checkpoint.0.{expected_images}.pt",
                                    map_location="cpu", weights_only=True)
            require(checkpoint["epoch"] == expected_images, "Incorrect saved training progress")
            self.expected_model = state_digest(weights)
            self.expected_optimizer = state_digest(checkpoint["optimizer_state_dict"])
        else:
            require(not any(checkpoint_dir.glob("*.pt")), "Fresh phase found old checkpoints")

    def create_model(self, original, *args, **kwargs):
        result = original(*args, **kwargs)
        if self.model is None:
            self.model = result[0]
        return result

    def load_checkpoint(self, original, *args, **kwargs):
        epoch = original(*args, **kwargs)
        optimizer = kwargs.get("optimizer")
        if optimizer is not None:
            self.loaded_images = epoch
            # Record these checks here; raising inside the trainer's broad except
            # would be swallowed and could silently turn a resume into a fresh run.
            self.restored_model = self.expected_model is None or state_digest(kwargs["model"].state_dict()) == self.expected_model
            self.restored_optimizer = self.expected_optimizer is None or state_digest(optimizer.state_dict()) == self.expected_optimizer
        return epoch

    def load_batch(self, original, *args, **kwargs):
        batch = original(*args, **kwargs)
        if self.first_batch is None:
            self.first_batch = state_digest(batch[1])
        return batch

    def loss(self, original, *args, **kwargs):
        value = original(*args, **kwargs)
        require(value.is_cuda and torch.isfinite(value).all().item(), "Loss is not finite on CUDA")
        self.losses += 1
        return value

    def gradients(self, original, model, *args, **kwargs):
        require(isinstance(model, DistributedDataParallel), "Trainer did not use real DDP")
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        require(all(parameter.grad is not None for parameter in parameters),
                "A trainable parameter did not receive a gradient")
        gradients = [parameter.grad for parameter in parameters]
        require(bool(gradients), "Training produced no parameter gradients")
        norm = torch.nn.utils.get_total_norm(gradients, error_if_nonfinite=True)
        require(norm.item() > 0, "Training produced only zero gradients")
        require(sum(value.numel() * value.element_size() for value in gradients) > model.bucket_bytes_cap,
                "Model is too small to exercise multiple production DDP buckets")
        # Gradient views expose live buckets; DDP's logging can lag a short resume.
        require(model.gradient_as_bucket_view, "Bucket observation requires DDP gradient views")
        buckets = {}
        for gradient in gradients:
            storage = gradient.untyped_storage()
            buckets[storage.data_ptr()] = storage.nbytes()
        self.bucket_sizes = sorted(buckets.values())
        self.gradient_checks += 1
        return original(model, *args, **kwargs)

    def before_step(self, optimizer, args, kwargs):
        self.optimizer = optimizer
        require(self.loaded_images == self.args.resume_from_steps * self.manager.world_size,
                "Trainer failed to restore progress or silently restarted")
        require(self.restored_model and self.restored_optimizer, "Model or optimizer was not restored exactly")
        if self.initial_digest is None:
            self.initial_digest = state_digest(self.model.state_dict())
            require(len(set(gather(self.first_batch))) == self.manager.world_size,
                    "Ranks did not receive distinct training samples")

    @torch.no_grad()
    def after_step(self, optimizer, args, kwargs):
        self.steps += 1
        parameters = list(self.model.parameters())
        torch.nn.utils.get_total_norm(parameters, error_if_nonfinite=True)
        fingerprints = gather(state_digest(self.model.state_dict()))
        require(len(set(fingerprints)) == 1, "Model states diverged across ranks after an optimizer step")
        print(f"rank={self.manager.rank} stage={self.args.stage} optimizer_step={self.args.resume_from_steps + self.steps}: synchronized",
              flush=True)

    def finish(self):
        expected = self.args.steps - self.args.resume_from_steps
        require(self.steps == self.losses == self.gradient_checks == expected,
                f"Expected {expected} real optimizer/loss/gradient steps, got {self.steps}/{self.losses}/{self.gradient_checks}")
        final_digest = state_digest(self.model.state_dict())
        require(final_digest != self.initial_digest, "Optimizer did not update model weights")
        steps = torch.stack([value["step"] for value in self.optimizer.state.values()]).cpu().tolist()
        require(set(steps) == {self.args.steps}, f"Optimizer step counters were not restored: {set(steps)}")
        bucket_sizes = self.bucket_sizes
        require(len(bucket_sizes) > 1, "DDP did not create multiple gradient buckets")
        images = self.args.steps * self.manager.world_size
        model_path = self.checkpoint_dir / f"{type(self.model).__name__}.0.{images}.pt"
        checkpoint = torch.load(self.checkpoint_dir / f"checkpoint.0.{images}.pt",
                                map_location="cpu", weights_only=True)
        require(checkpoint["epoch"] == images, "Checkpoint progress did not advance")
        require(state_digest(torch.load(model_path, map_location="cpu", weights_only=True)) == final_digest,
                "Saved model does not match the trained model")
        require(state_digest(checkpoint["optimizer_state_dict"]) == state_digest(self.optimizer.state_dict()),
                "Saved optimizer does not match the trained optimizer")
        if self.manager.rank == 0:
            print(f"PASS: {self.args.stage} resume_from={self.args.resume_from_steps} steps={self.args.steps} "
                  f"images={images} DDP_buckets={bucket_sizes}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("regression", "diffusion"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--resume-from-steps", type=int, default=0)
    parser.add_argument("--expected-nodes", type=int, default=2)
    parser.add_argument("--expected-world-size", type=int, default=8)
    args = parser.parse_args()
    require(0 <= args.resume_from_steps < args.steps, "Invalid fresh/resume step range")
    require(args.expected_nodes > 0 and args.expected_world_size >= 2
            and args.expected_world_size % args.expected_nodes == 0, "Invalid distributed layout")
    args.work_dir = args.work_dir.resolve()
    success = False
    try:
        with ExitStack() as stack:
            # Keep HiRAD's real initialization, with a bounded collective timeout.
            def initialize_group(original, *values, **options):
                options.setdefault("timeout", timedelta(seconds=120))
                return original(*values, **options)

            wrap_call(stack, distributed, "init_process_group", initialize_group)
            DistributedManager.initialize()
            manager = DistributedManager()
            check_layout(args, manager)
            check_shared_directory(args, manager)
            with TemporaryDirectory(prefix=f"hirad-rank{manager.rank}-") as temporary:
                fixture = Path(temporary)
                create_fixture(fixture)
                config = training_config(args.work_dir, fixture, args.stage,
                                         args.steps * manager.world_size, manager.world_size)
                checkpoint_dir = args.work_dir / args.stage / f"checkpoints_{args.stage}"
                observer = TrainingObserver(args, manager, checkpoint_dir)
                wrap_call(stack, train.TrainingManagerCorrDiff, "create_model", observer.create_model)
                wrap_call(stack, train.TrainingManagerCorrDiff, "load_and_preprocess_batch", observer.load_batch)
                wrap_call(stack, train, "load_checkpoint", observer.load_checkpoint)
                wrap_call(stack, train, "handle_and_clip_gradients", observer.gradients)
                loss_type = train.RegressionLoss if args.stage == "regression" else train.ResidualLoss
                wrap_call(stack, loss_type, "__call__", observer.loss)
                stack.callback(register_optimizer_step_pre_hook(observer.before_step).remove)
                stack.callback(register_optimizer_step_post_hook(observer.after_step).remove)
                # Passing a DictConfig to Hydra's wrapper runs the same task body.
                train.main(config)
                observer.finish()
                distributed.barrier()
            success = True
    finally:
        if success:
            DistributedManager.cleanup()
        else:
            # The normal cleanup includes a barrier, unsafe after a rank has failed.
            if distributed.is_initialized():
                distributed.destroy_process_group()
            DistributedManager._shared_state.clear()


if __name__ == "__main__":
    main()
