import json

import numpy as np
from conftest import device_batch_size, make_model_conf, make_sample_data
from jax import numpy as jnp
from jax import random as jr
from omegaconf import OmegaConf

from jaxfads.smoother import XFADS
from jaxfads.training import EpochHandler, train, train_test_split


def _assert_loadable_checkpoint(path, batch):
    loaded = XFADS.load(path)
    assert loaded.noise is not None
    free_energy, post_moments, prior_moments = loaded(*batch, key=jr.key(123))
    assert jnp.isfinite(free_energy).all()
    assert jnp.isfinite(post_moments).all()
    assert jnp.isfinite(prior_moments).all()


def test_epoch_handler_without_validation_and_patience(tmp_path):
    """EpochHandler persists train metrics/checkpoints directly and honors patience."""
    model = XFADS(make_model_conf(observation_dim=6, state_dim=2), jr.key(0))
    handler = EpochHandler(
        valid_data=None, checkpoint_path=str(tmp_path), checkpoint_every=2
    )
    for epoch, loss in enumerate((2.0, 1.5, 1.2)):
        stop = handler(
            model,
            {
                "epoch": epoch,
                "step": epoch + 1,
                "train_loss": loss,
                "train_losses": [2.0, 1.5, 1.2][: epoch + 1],
            },
        )
        assert not stop

    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["train_losses"] == [2.0, 1.5, 1.2]
    assert metrics["valid_losses"] == []
    assert handler.best_model is None
    assert [p.name for p in sorted(tmp_path.glob("checkpoint_epoch*.zip"))] == [
        "checkpoint_epoch0001.zip"
    ]
    assert not (tmp_path / "best.zip").exists()


def test_train_with_epoch_handler_writes_loadable_artifacts(tmp_path):
    batch_size = device_batch_size(4)
    data = make_sample_data(n_trials=2 * batch_size + 4, n_steps=6, observation_dim=6)
    train_data, valid_data = train_test_split(
        data, rng=np.random.default_rng(0), test_size=4
    )
    model = XFADS(make_model_conf(observation_dim=6, state_dim=2), jr.key(0))
    conf = OmegaConf.create({
        "max_epoch": 2,
        "batch_size": batch_size,
        "learning_rate": 1e-3,
        "seed": 0,
    })

    handler = EpochHandler(
        valid_data=valid_data,
        checkpoint_path=str(tmp_path),
        checkpoint_every=1,
        config=conf,
    )
    trained = train(model, train_data, conf=conf, on_epoch_end=handler)

    assert trained is not None
    assert (tmp_path / "config.yaml").exists()
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "best.zip").exists()
    checkpoints = sorted(tmp_path.glob("checkpoint_epoch*.zip"))
    assert len(checkpoints) == 2

    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert len(metrics["train_losses"]) == 2
    assert len(metrics["valid_losses"]) == 2
    assert handler.best_model is not None

    batch = tuple(x[:2] for x in train_data)
    _assert_loadable_checkpoint(tmp_path / "best.zip", batch)
    _assert_loadable_checkpoint(checkpoints[-1], batch)


def test_train_on_epoch_end_info_and_early_stop():
    batch_size = device_batch_size(4)
    train_data = make_sample_data(n_trials=batch_size, n_steps=6, observation_dim=6)
    model = XFADS(make_model_conf(observation_dim=6, state_dim=2), jr.key(0))

    seen = []

    def on_epoch_end(_m, info):
        seen.append(info)
        return info["epoch"] >= 1  # stop after epoch 1 of 10

    trained = train(
        model,
        train_data,
        conf={
            "max_epoch": 10,
            "batch_size": batch_size,
            "learning_rate": 1e-3,
            "seed": 0,
            "model_transformations": [],
        },
        on_epoch_end=on_epoch_end,
    )

    assert trained is not None
    assert [d["epoch"] for d in seen] == [0, 1]
    for d in seen:
        assert isinstance(d["train_loss"], float)
        assert set(d.keys()) == {"epoch", "step", "train_loss", "train_losses"}
