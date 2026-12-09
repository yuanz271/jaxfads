"""Epoch-level training callbacks and checkpointing handlers."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

import equinox as eqx
from gearax.modules import save_model
from jax import lax
from jax import random as jr
from omegaconf import OmegaConf

from .trainer import _copy_pytree, batch_loss

__all__ = ["EpochHandler"]


class EpochHandler:
    """Self-contained ``on_epoch_end`` handler.

    Owns all epoch-level policy so the training loop stays a pure mechanism:
    validation, best-model tracking, periodic checkpointing, metrics
    persistence, and optional early stopping. Construct it yourself and pass it
    as ``on_epoch_end`` to :func:`train`; read :attr:`best_model` afterwards.

    Validation is fully owned here: given ``valid_data``, the handler builds its
    own jitted evaluation from :func:`batch_loss` (``beta=1``, no regularizer),
    so JAX concerns stay out of user code.

    All behavior is opt-in:

    - validation and best-model tracking are enabled whenever ``valid_data`` is
      given (best tracking is automatic; there is no separate flag)
    - ``checkpoint_path is None`` disables checkpoint/metric writing
    - ``patience is None`` disables early stopping

    Parameters
    ----------
    valid_data : tuple or None
        Validation ``(t, y, u, c)`` evaluated as a single batch each epoch.
        When given, the best-by-validation model is tracked automatically in
        :attr:`best_model`.
    checkpoint_path : str or Path or None
        Directory for checkpoints/metrics/config. Created if missing.
    checkpoint_every : int or None
        Save the current model every ``checkpoint_every`` epochs.
    patience : int or None
        Epochs without validation improvement before requesting a stop.
    save_fn : Callable or None
        ``save_fn(model, path)`` persisting a model; defaults to ``save_model``.
    config : Any or None
        Optional resolved config dumped to ``checkpoint_path/config.yaml``.
    data_sharding, model_sharding : Any or None
        Optional sharding for the validation step; defaults to replicated.
    seed : int
        Seed for the validation PRNG key.
    """

    def __init__(
        self,
        *,
        valid_data=None,
        checkpoint_path=None,
        checkpoint_every=None,
        patience=None,
        save_fn: Callable | None = None,
        config=None,
        data_sharding=None,
        model_sharding=None,
        seed: int = 0,
    ) -> None:
        self.valid_data = valid_data
        self.checkpoint_path = (
            Path(checkpoint_path).expanduser().resolve() if checkpoint_path else None
        )
        self.checkpoint_every = checkpoint_every
        self.patience = patience
        self.save_fn = (
            save_fn if save_fn is not None else (lambda m, p: save_model(p, m))
        )
        self.data_sharding = data_sharding
        self.model_sharding = model_sharding
        self.key = jr.key(seed)

        self.has_valid = valid_data is not None
        self.best_loss = float("inf")
        self.best_model = None
        self.patience_left = patience
        self.valid_losses: list = []

        if self.has_valid:
            self._evaluate = self._build_evaluate()
            if self.data_sharding is not None:
                self.valid_data = eqx.filter_shard(self.valid_data, self.data_sharding)

        if self.checkpoint_path is not None:
            self.checkpoint_path.mkdir(parents=True, exist_ok=True)
            if config is not None:
                OmegaConf.save(config, self.checkpoint_path / "config.yaml")

    def _build_evaluate(self) -> Callable:
        model_sharding = self.model_sharding
        data_sharding = self.data_sharding

        @eqx.filter_jit
        def _evaluate(model, batch, key):
            model = eqx.nn.inference_mode(model)
            if model_sharding is not None:
                model = eqx.filter_shard(model, model_sharding)
            if data_sharding is not None:
                batch = eqx.filter_shard(batch, data_sharding)
            # Validation uses the true ELBO (beta = 1), no regularizer.
            return lax.stop_gradient(batch_loss(model, batch, key, beta=1.0))

        return _evaluate

    def __call__(self, model, info) -> bool:
        epoch = info["epoch"]

        valid_loss = None
        if self.has_valid:
            eval_key = jr.fold_in(self.key, epoch)
            valid_loss = float(self._evaluate(model, self.valid_data, eval_key))
            self.valid_losses.append(valid_loss)

        improved = False
        if valid_loss is not None and math.isfinite(valid_loss):
            # Seed best_model on the first finite validation loss, then track
            # subsequent improvements. A never-finite run leaves best_model None
            # to signal a failed/diverged training.
            if self.best_model is None or valid_loss < self.best_loss:
                self.best_loss = valid_loss
                self.best_model = _copy_pytree(model)
                self.patience_left = self.patience
                improved = True
            elif self.patience_left is not None:
                self.patience_left -= 1

        if self.checkpoint_path is not None:
            if self.checkpoint_every and (epoch + 1) % self.checkpoint_every == 0:
                self.save_fn(
                    model, self.checkpoint_path / f"checkpoint_epoch{epoch:04d}.zip"
                )
            if improved:
                self.save_fn(model, self.checkpoint_path / "best.zip")
            self._write_metrics(info)

        if self.patience is not None and self.patience_left is not None:
            return self.patience_left <= 0
        return False

    def _write_metrics(self, info) -> None:
        assert self.checkpoint_path is not None
        metrics = {
            "train_losses": info["train_losses"],
            "valid_losses": self.valid_losses,
        }
        (self.checkpoint_path / "metrics.json").write_text(
            json.dumps(metrics, indent=2)
        )
