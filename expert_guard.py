"""Stop before optimization if the wrong component is trainable."""

import json
from pathlib import Path

import torch
from transformers import TrainerCallback


class ExpertGuard(TrainerCallback):
    def on_train_begin(
        self, args, state, control, model=None, optimizer=None, **kwargs
    ):
        if args.world_size != 1 or torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one GPU")
        params = dict(model.named_parameters())
        trainable = {name: p for name, p in params.items() if p.requires_grad}
        expert_ids = {id(p) for p in model.expert.parameters()}
        optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
        active = {id(p) for p in trainable.values()}
        if (
            model.training_stage != "expert"
            or not active
            or active != optimized
            or not active.issubset(expert_ids)
            or any(p.requires_grad for p in model.vlm.parameters())
        ):
            raise RuntimeError(
                "Expected a frozen VLM and only expert parameters in the optimizer"
            )
        self.info = {
            "stage": model.training_stage,
            "gpu": torch.cuda.get_device_name(0),
            "total_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
            "trainable": sum(p.numel() for p in trainable.values()),
            "total": sum(p.numel() for p in params.values()),
            "vlm_frozen": True,
            "effective_batch": args.gradient_accumulation_steps,
            "max_steps": state.max_steps,
        }
        print(json.dumps(self.info, indent=2), flush=True)
        self.checked = False

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        if self.checked:
            return
        grads = [p.grad for p in model.expert.parameters() if p.grad is not None]
        if not grads or any(p.grad is not None for p in model.vlm.parameters()):
            raise RuntimeError("Expected gradients only in the expert")
        norm = torch.stack([g.detach().float().norm() for g in grads]).norm().item()
        if not 0 < norm < float("inf"):
            raise RuntimeError(f"Invalid first expert gradient norm {norm}")
        self.info["first_clipped_gradient_norm"] = norm
        self.checked = True

    def on_train_end(self, args, state, control, **kwargs):
        if not self.checked or not state.global_step:
            raise RuntimeError("No verified expert optimization step")
        self.info.update(
            steps=state.global_step,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        path = Path(args.output_dir) / "expert_run.json"
        path.write_text(json.dumps(self.info, indent=2))
        print(path.read_text(), flush=True)
