"""Training loop for the coupled monoblock PINN.

DeepXDE evaluates the residuals. This module keeps the latest training
strategy: curriculum stages, attention weights, PDE minibatches, validation
feedback, cosine annealing, SWA, and the automatic Adam to L-BFGS switch.
"""

import os
import time

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel

import deepxde as dde

import config as cfg
from network import SoftAttentionWeights, save_checkpoint
from physics import validation_residual_loss
from problem import build_problem, geometry_time


class InterfaceNormalizer:
    def __init__(self):
        self.steps = 0
        self.running = {"L1": 1.0, "L2": 1.0, "L3": 1.0, "L4": 1.0}
        self.latest = {"L1": 0.0, "L2": 0.0, "L3": 0.0, "L4": 0.0}

    def observe(self, key, value):
        self.latest[key] = value

    def step(self):
        self.steps += 1
        if self.steps > cfg.INTERFACE_NORM_WARMUP:
            for key, value in self.latest.items():
                self.running[key] = 0.99 * self.running[key] + 0.01 * value

    def scale(self, key):
        if self.steps < cfg.INTERFACE_NORM_WARMUP:
            return 1.0
        return 1.0 / (self.running[key] + cfg.INTERFACE_NORM_EPSILON)


class TrainingState:
    def __init__(self, attention, groups, start_stage=1):
        self.attention = attention
        self.groups = groups
        self.stage = start_stage
        self.component = {}
        self.recording = False
        self.normalizer = InterfaceNormalizer()
        self.history = {key: [] for key in [
            "total", "ic", "thermal_bc", "elastic_bc", "thermal_pde",
            "elastic_pde", "interface", "L1", "L2", "L3", "L4",
            "validation", "ratio", "lr",
        ]}
        self.cached_val = 0.0
        self.cached_ratio = 0.0
        self.val_weight = 0.0
        self.include_val = False
        self.net = None
        self.val_points = None
        self.stage2_count = 0
        self.switch_to_lbfgs = False
        self.lbfgs_count = 0
        self.stop_reason = None


def _mse(y_true, y_pred):
    return torch.mean((y_pred - y_true) ** 2)


def build_losses(state, n_losses):
    index_to_group = {}
    for name, indices in state.groups.items():
        if name in ("L1", "L2", "L3", "L4"):
            continue
        for index in indices:
            index_to_group[index] = name

    losses = []
    for index in range(n_losses):
        group = index_to_group[index]
        interface_key = None
        n_interfaces = 1
        for key in ("L1", "L2", "L3", "L4"):
            if index in state.groups[key]:
                interface_key = key
                n_interfaces = len(state.groups[key])
                break

        def make_loss(group_name, key, denom):
            def loss_fn(y_true, y_pred):
                mse = _mse(y_true, y_pred)
                if state.recording:
                    state.component[group_name] = state.component.get(group_name, 0.0) + float(mse.detach())
                    if key is not None:
                        state.component[key] = state.component.get(key, 0.0) + float(mse.detach()) / denom
                        state.normalizer.observe(key, state.component[key])
                weight = state.attention.weight(group_name)
                # Average the five interface contributions, matching the
                # original interface loss, then apply the running-mean scale.
                scale = state.normalizer.scale(key) / denom if key is not None else 1.0
                loss = weight * scale * mse
                # On validation epochs the latest trainer adds a weighted
                # PDE residual from the held-out cloud to the Adam loss.
                if (
                    state.include_val
                    and state.recording
                    and group_name == "thermal_pde"
                    and state.net is not None
                ):
                    val = validation_residual_loss(state.net, state.val_points)
                    loss = loss + state.val_weight * val
                return loss

            return loss_fn

        losses.append(make_loss(group, interface_key, n_interfaces))
    return losses


def enable_grad_clip(model):
    optimizer = model.opt

    def clipped_step(closure=None):
        loss = closure() if closure is not None else None
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        torch.nn.utils.clip_grad_norm_(parameters, cfg.GRAD_CLIP_NORM)
        torch.optim.Adam.step(optimizer)
        return loss

    optimizer.step = clipped_step


def _settings(overrides):
    settings = {
        "N_EPOCHS_ADAM": cfg.N_EPOCHS_ADAM,
        "N_EPOCHS_LBFGS": cfg.N_EPOCHS_LBFGS,
        "SWA_START": cfg.SWA_START,
        "SAVE_EVERY": cfg.SAVE_EVERY,
        "VAL_EVAL_EVERY": cfg.VAL_EVAL_EVERY,
        "PDE_BATCH_SIZE": cfg.PDE_BATCH_SIZE,
    }
    if overrides:
        settings.update({k: overrides[k] for k in settings if k in overrides})
    return settings


class TrainingCallback(dde.callbacks.Callback):
    def __init__(self, state, samples, settings, swa_model):
        super().__init__()
        self.state = state
        self.samples = samples
        self.settings = settings
        self.swa_model = swa_model
        self.full_pde = samples["pde"]

    def on_epoch_begin(self):
        self.state.component = {}
        active = cfg.CURRICULUM_STAGES[self.state.stage]["losses"]
        # Stage 3 in the trainer is the L-BFGS stage and uses every loss.
        if self.state.stage >= 3:
            active = cfg.CURRICULUM_STAGES[4]["losses"]
        elif self.state.stage == 2:
            active = cfg.CURRICULUM_STAGES[2]["losses"]
        self.state.attention.set_active(active)
        self._refresh_pde_batch()
        epoch = self.model.train_state.iteration + 1
        self.state.include_val = (epoch % self.settings["VAL_EVAL_EVERY"] == 0)
        self.state.net = self.model.net
        self.state.val_points = self.samples["validation"]

    def on_batch_begin(self):
        self.state.recording = True

    def on_batch_end(self):
        self.state.recording = False

    def on_epoch_end(self):
        epoch = self.model.train_state.iteration
        self.state.normalizer.step()
        train_loss = float(sum(
            loss for i, loss in enumerate(self.model.train_state.loss_train)
        ))
        # The recorded total uses the original unweighted grouped losses when
        # available; fall back to the DeepXDE sum.
        component = self.state.component
        grouped = (
            component.get("ic", 0.0)
            + component.get("thermal_bc", 0.0)
            + component.get("elastic_bc", 0.0)
            + component.get("thermal_pde", 0.0)
            + component.get("elastic_pde", 0.0)
            + component.get("interface", 0.0)
        )
        if grouped > 0:
            train_loss = grouped

        if epoch % self.settings["VAL_EVAL_EVERY"] == 0:
            self.model.net.eval()
            val = float(validation_residual_loss(self.model.net, self.samples["validation"]).detach())
            self.model.net.train()
            self.state.cached_val = val
            self.state.cached_ratio = val / (train_loss + 1e-12)
            if self.state.cached_ratio > 10:
                self.state.val_weight = 0.35
            elif self.state.cached_ratio > 5:
                self.state.val_weight = 0.2
            else:
                self.state.val_weight = 0.1

        history = self.state.history
        history["total"].append(train_loss)
        history["validation"].append(self.state.cached_val)
        history["ratio"].append(self.state.cached_ratio)
        history["lr"].append(self.model.opt.param_groups[0]["lr"])
        for key in ("ic", "thermal_bc", "elastic_bc", "thermal_pde", "elastic_pde", "interface", "L1", "L2", "L3", "L4"):
            history[key].append(component.get(key, 0.0))

        self._update_swa(epoch)
        self._maybe_advance(epoch, train_loss)

        if epoch % self.settings["SAVE_EVERY"] == 0:
            os.makedirs(cfg.CKPT_DIR, exist_ok=True)
            save_checkpoint(
                os.path.join(cfg.CKPT_DIR, f"pinn_epoch_{epoch:05d}.pt"),
                self.model.net,
                extra={
                    "epoch": epoch,
                    "history": history,
                    "current_stage": self.state.stage,
                    "stage2_converged_count": self.state.stage2_count,
                },
            )

        if epoch % 50 == 0 or epoch == 1:
            ratio = self.state.cached_ratio
            flag = "  OVERFIT!" if ratio > 10 else ""
            print(
                f"{epoch:>7d} | {self.state.stage:>5d} | {train_loss:>10.3e} | "
                f"{self.state.cached_val:>10.3e} | {ratio:>7.1f}x | "
                f"{history['lr'][-1]:>8.2e}{flag}"
            )

    def _refresh_pde_batch(self):
        batch = self.settings["PDE_BATCH_SIZE"]
        if len(self.full_pde) <= batch:
            chosen = self.full_pde
        else:
            idx = np.random.choice(len(self.full_pde), batch, replace=False)
            chosen = self.full_pde[idx]
        self.model.data.replace_with_anchors(chosen)

    def _update_swa(self, epoch):
        swa_start = self.settings["SWA_START"]
        n_adam = self.settings["N_EPOCHS_ADAM"]
        if epoch == swa_start:
            print(f"  [Epoch {epoch}] Starting SWA")
        if swa_start < epoch < n_adam - cfg.N_ADAM_AFTER_SWA and epoch % cfg.SWA_FREQ == 0:
            self.swa_model.update_parameters(self.model.net)

    def _maybe_advance(self, epoch, train_loss):
        state = self.state
        if state.stage == 1 and train_loss < cfg.STAGE1_LOSS_THRESHOLD:
            state.stage = 2
            state.attention.reset()
            print(f"\n  [Stage 1 Done] Epoch {epoch}: loss={train_loss:.3e} -> Stage 2\n")
        elif state.stage == 2:
            if train_loss < cfg.STAGE2_LOSS_THRESHOLD and state.cached_ratio < cfg.STAGE2_RATIO_THRESHOLD:
                state.stage2_count += 1
                if state.stage2_count >= cfg.STAGE2_CONVERGE_EPOCHS:
                    print(f"\n  SWITCHING TO L-BFGS at epoch {epoch}\n")
                    state.switch_to_lbfgs = True
                    self.model.stop_training = True
            else:
                state.stage2_count = 0


def train_model(net, samples, overrides=None, start_epoch=1, start_stage=1, start_stage2_count=0):
    settings = _settings(overrides)
    attention = SoftAttentionWeights()
    data, groups = build_problem(samples, geometry_time(), net)
    state = TrainingState(attention, groups, start_stage=start_stage)
    state.stage2_count = start_stage2_count

    model = dde.Model(data, net)
    losses = build_losses(state, n_losses=3 + len(data.bcs))
    model.compile(
        "adam",
        lr=cfg.LR_ADAM,
        loss=losses,
        decay=("cosine", settings["N_EPOCHS_ADAM"], cfg.LR_ADAM_MIN),
        external_trainable_variables=[attention.log_weights],
    )
    # Weight decay is part of the latest Adam setup.
    for group in model.opt.param_groups:
        group["weight_decay"] = cfg.WEIGHT_DECAY
    enable_grad_clip(model)

    swa_model = AveragedModel(net)
    callback = TrainingCallback(state, samples, settings, swa_model)
    model.train_state.iteration = start_epoch - 1
    model.train_state.step = start_epoch - 1

    print("=" * 80)
    print("  PINN TRAINING — single network (DeepXDE)")
    print("=" * 80)
    print(f"{'Ep':>7} | {'Stage':>5} | {'Total':>10} | {'Val':>10} | {'Ratio':>7} | {'LR':>8}")

    remaining = max(settings["N_EPOCHS_ADAM"] - start_epoch + 1, 0)
    if remaining:
        model.train(iterations=remaining, display_every=50, callbacks=[callback])

    if state.switch_to_lbfgs and settings["N_EPOCHS_LBFGS"] > 0:
        state.stage = 3
        state.attention.set_active(cfg.CURRICULUM_STAGES[4]["losses"])
        model.stop_training = False
        dde.optimizers.set_LBFGS_options(maxiter=settings["N_EPOCHS_LBFGS"])
        model.compile(
            "L-BFGS",
            loss=losses,
            external_trainable_variables=[attention.log_weights],
        )
        model.train(display_every=10, callbacks=[callback])

    os.makedirs(cfg.CKPT_DIR, exist_ok=True)
    final_path = os.path.join(cfg.CKPT_DIR, "pinn_final.pt")
    save_checkpoint(final_path, net, extra={"history": state.history, "epoch": model.train_state.iteration})
    print(f"Training complete. Saved {final_path}")
    return net, state.history
