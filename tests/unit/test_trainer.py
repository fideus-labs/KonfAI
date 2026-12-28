# Copyright (c) 2025-2026 Valentin Boussot
# Copyright (c) 2026 Fideus Labs LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for konfai.trainer: checkpoint save/bootstrap, early stopping, EMA, and RESUME
learning-rate/checkpoint handling."""

import shutil
import threading
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import konfai.trainer as trainer_module
import pytest
import torch
from konfai.metric.schedulers import PolyLRScheduler
from konfai.network.network import Network
from konfai.trainer import EarlyStopping, Trainer, _Trainer
from konfai.utils.errors import ConfigError, TrainerError
from konfai.utils.live_control import parse_answer
from konfai.utils.runtime import NullSummaryWriter, State
from torch import nn
from torch.optim.swa_utils import AveragedModel

# ---- Checkpoints ----


class _DummyModelModule:
    @staticmethod
    def network_states() -> dict[str, torch.Tensor]:
        return {"weight": torch.tensor([1.0])}

    @staticmethod
    def get_networks() -> dict[str, object]:
        return {}


class _DummyModel:
    def __init__(self) -> None:
        self.module = _DummyModelModule()


def _date_sequence(values: list[str]) -> Iterator[str]:
    yield from values
    while True:
        yield values[-1]


def _build_trainer(
    tmp_path: Path,
    monkeypatch,
    date_values: list[str],
    early_stopping=None,
    model: Any = None,
    it_validation: int = 1,
    dataloader_validation: Any = None,
    resume_state: dict[str, Any] | None = None,
    global_rank: int = 0,
) -> _Trainer:
    checkpoints_dir = tmp_path / "Checkpoints"
    statistics_dir = tmp_path / "Statistics"
    date_iter = _date_sequence(date_values)
    (tmp_path / "Config.yml").write_text(f"Trainer:\n  it_validation: {it_validation}\n", encoding="utf-8")

    monkeypatch.setattr(trainer_module, "checkpoints_directory", lambda: checkpoints_dir)
    monkeypatch.setattr(trainer_module, "statistics_directory", lambda: statistics_dir)
    monkeypatch.setattr(trainer_module, "summary_writer", lambda *_: NullSummaryWriter())
    monkeypatch.setattr(trainer_module, "current_date", lambda: next(date_iter))

    return _Trainer(
        world_size=1 + global_rank,
        global_rank=global_rank,
        local_rank=0,
        size=1,
        train_name="RUN",
        early_stopping=early_stopping,
        data_log=None,
        save_checkpoint_mode="BEST",
        epochs=1,
        epoch=0,
        autocast=False,
        it_validation=it_validation,
        it_lr_update=1,
        it=0,
        model=cast(Any, _DummyModel() if model is None else model),
        model_ema=None,
        config_snapshot=tmp_path / "Config.yml",
        dataloader_training=[object()],
        dataloader_validation=dataloader_validation,
        resume_state=resume_state,
    )


def _save(trainer: _Trainer, loss: float | None) -> None:
    """A save and its landing on disk: what the loop guarantees before the next save and at exit."""
    trainer.checkpoint_save(loss)
    trainer._checkpoint_writer.join()


def test_best_checkpoint_save_keeps_only_best_without_rescanning(tmp_path: Path, monkeypatch) -> None:
    trainer = _build_trainer(tmp_path, monkeypatch, ["ckpt_a", "ckpt_b", "ckpt_c"])
    original_load = torch.load

    def fail_if_reloaded(*args, **kwargs):
        raise AssertionError("BEST checkpoint save unexpectedly rescanned saved checkpoints")

    monkeypatch.setattr(trainer_module.torch, "load", fail_if_reloaded)

    _save(trainer, 2.0)
    _save(trainer, 1.0)
    _save(trainer, 3.0)

    checkpoints = sorted((tmp_path / "Checkpoints" / "RUN").glob("*.pt"))
    assert [path.name for path in checkpoints] == ["ckpt_b.pt"]
    assert original_load(checkpoints[0], map_location="cpu", weights_only=False)["loss"] == 1.0


def test_best_checkpoint_keeps_highest_score_when_mode_is_max(tmp_path: Path, monkeypatch) -> None:
    # With a maximize-metric monitor (e.g. Dice), BEST retention must keep the HIGHEST score, not the
    # lowest: retention hardcoding "lower is better" keeps the worst model.
    trainer = _build_trainer(
        tmp_path,
        monkeypatch,
        ["ckpt_a", "ckpt_b", "ckpt_c"],
        early_stopping=EarlyStopping(mode="max"),
    )

    _save(trainer, 0.60)
    _save(trainer, 0.85)  # best (highest)
    _save(trainer, 0.70)

    checkpoints = sorted((tmp_path / "Checkpoints" / "RUN").glob("*.pt"))
    assert [path.name for path in checkpoints] == ["ckpt_b.pt"]
    assert torch.load(checkpoints[0], map_location="cpu", weights_only=False)["loss"] == 0.85


def test_best_checkpoint_bootstrap_scans_existing_files_once_and_prunes_stale_ones(
    tmp_path: Path,
    monkeypatch,
) -> None:
    checkpoint_dir = tmp_path / "Checkpoints" / "RUN"
    checkpoint_dir.mkdir(parents=True)
    torch.save({"loss": 5.0}, checkpoint_dir / "old_a.pt")
    torch.save({"loss": 3.0}, checkpoint_dir / "old_b.pt")

    original_load = trainer_module.torch.load
    load_calls: list[Path] = []

    def counted_load(path, *args, **kwargs):
        load_calls.append(Path(path))
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(trainer_module.torch, "load", counted_load)

    trainer = _build_trainer(tmp_path, monkeypatch, ["ckpt_new_worse", "ckpt_new_best"])

    assert [path.name for path in sorted(checkpoint_dir.glob("*.pt"))] == ["old_b.pt"]
    assert [path.name for path in load_calls] == ["old_a.pt", "old_b.pt"]

    _save(trainer, 4.0)
    _save(trainer, 2.0)

    assert [path.name for path in load_calls] == ["old_a.pt", "old_b.pt"]
    checkpoints = sorted(checkpoint_dir.glob("*.pt"))
    assert [path.name for path in checkpoints] == ["ckpt_new_best.pt"]
    assert original_load(checkpoints[0], map_location="cpu", weights_only=False)["loss"] == 2.0


def test_best_checkpoint_survives_same_second_collision(tmp_path: Path, monkeypatch) -> None:
    trainer = _build_trainer(tmp_path, monkeypatch, ["same_stamp", "same_stamp"])

    _save(trainer, 1.0)  # best
    _save(trainer, 2.0)  # worse, produced within the same timestamp

    checkpoints = sorted((tmp_path / "Checkpoints" / "RUN").glob("*.pt"))
    assert len(checkpoints) == 1
    assert torch.load(checkpoints[0], map_location="cpu", weights_only=False)["loss"] == 1.0


def test_exit_checkpoint_loss_does_not_poison_best(tmp_path: Path, monkeypatch) -> None:
    trainer = _build_trainer(tmp_path, monkeypatch, ["exit_stamp"])

    _save(trainer, None)  # the save emitted on context exit

    saved = torch.load(
        tmp_path / "Checkpoints" / "RUN" / "exit_stamp.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert saved["loss"] == float("inf")


def test_bootstrap_prefers_real_best_over_exit_checkpoint(tmp_path: Path, monkeypatch) -> None:
    checkpoint_dir = tmp_path / "Checkpoints" / "RUN"
    checkpoint_dir.mkdir(parents=True)
    torch.save({"loss": 3.0}, checkpoint_dir / "real_best.pt")
    torch.save({"loss": float("inf")}, checkpoint_dir / "exit.pt")

    trainer = _build_trainer(tmp_path, monkeypatch, ["new_stamp"])

    assert [path.name for path in sorted(checkpoint_dir.glob("*.pt"))] == ["real_best.pt"]
    assert trainer._best_checkpoint_loss == 3.0


def test_checkpoint_persists_ema_n_averaged(tmp_path: Path, monkeypatch) -> None:
    # checkpoint_save reads the EMA module through the Network contract (network_states).
    class _Base(nn.Linear):
        def network_states(self) -> dict[str, dict[str, torch.Tensor]]:
            return {"Base": self.state_dict()}

    base = _Base(2, 2)
    ema = AveragedModel(base)
    ema.update_parameters(base)
    ema.update_parameters(base)

    trainer = _build_trainer(tmp_path, monkeypatch, ["ema_stamp"])
    trainer.model_ema = cast(Any, ema)

    _save(trainer, 1.0)

    saved = torch.load(
        tmp_path / "Checkpoints" / "RUN" / "ema_stamp.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert "Model_EMA" in saved
    assert saved["Model_EMA_n_averaged"] == int(ema.n_averaged) == 2


def test_checkpoint_save_returns_before_the_file_lands_and_the_file_equals_the_live_state(
    tmp_path: Path, monkeypatch
) -> None:
    # The training thread pays the host copy only; the serialisation and the publish run on the
    # writer's thread. What lands is what torch.save of the live states writes.
    net = nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(net.parameters())
    net(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    network = SimpleNamespace(
        optimizer=optimizer, _it=4, _nb_lr_update=2, measure=None, schedule_states=lambda: {"schedulers": {}}
    )
    module = SimpleNamespace(network_states=net.state_dict, get_networks=lambda: {"Net": network})
    trainer = _build_trainer(tmp_path, monkeypatch, ["stamp"], model=SimpleNamespace(module=module))

    gate = threading.Event()
    real_save = torch.save

    def gated_save(*args, **kwargs):
        gate.wait(5)
        real_save(*args, **kwargs)

    monkeypatch.setattr(trainer_module.torch, "save", gated_save)
    trainer.checkpoint_save(0.5)
    assert not list((tmp_path / "Checkpoints" / "RUN").glob("*.pt")), "returned before the write"
    gate.set()
    trainer._checkpoint_writer.join()

    reference = tmp_path / "reference.pt"
    real_save(
        {
            "epoch": 0,
            "it": 0,
            "loss": 0.5,
            "Model": net.state_dict(),
            "resume": trainer._resume_cursor,
            "Net_optimizer_state_dict": optimizer.state_dict(),
            "Net_it": 4,
            "Net_nb_lr_update": 2,
            "Interventions": "[]",
        },
        reference,
    )
    saved = torch.load(tmp_path / "Checkpoints" / "RUN" / "stamp.pt", map_location="cpu", weights_only=False)
    expected = torch.load(reference, map_location="cpu", weights_only=False)

    def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
        if isinstance(value, dict):
            return {k: v for key, item in value.items() for k, v in flatten(item, f"{prefix}{key}.").items()}
        if isinstance(value, list | tuple):
            return {k: v for i, item in enumerate(value) for k, v in flatten(item, f"{prefix}{i}.").items()}
        return {prefix: value}

    flat_saved, flat_expected = flatten(saved), flatten(expected)
    assert flat_saved.keys() == flat_expected.keys()
    for key, value in flat_expected.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(flat_saved[key], value), key
        else:
            assert flat_saved[key] == value, key


def test_a_failed_checkpoint_write_is_raised_at_the_next_save(tmp_path: Path, monkeypatch) -> None:
    trainer = _build_trainer(tmp_path, monkeypatch, ["one", "two"])

    def failing_save(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(trainer_module.torch, "save", failing_save)
    trainer.checkpoint_save(1.0)  # returns: the failure sits on the writer's thread
    with pytest.raises(OSError, match="disk full"):
        trainer.checkpoint_save(2.0)  # joins the failed write before choosing a name
    trainer._checkpoint_writer.join()  # nothing in flight: the second save never got submitted
    assert not list((tmp_path / "Checkpoints" / "RUN").glob("*.pt"))


def test_broadcast_stop_returns_local_value_without_distributed(tmp_path: Path, monkeypatch) -> None:
    trainer = _build_trainer(tmp_path, monkeypatch, ["stamp"])

    assert trainer._broadcast_from_master(True) is True
    assert trainer._broadcast_from_master(False) is False


class _FakeGroup:
    """A process group of one broadcast: rank 0's payload lands on the caller, whatever it offered."""

    def __init__(self, monkeypatch, rank0_value: Any) -> None:
        self.calls = 0
        self.rank0_value = rank0_value
        monkeypatch.setattr(trainer_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(trainer_module.torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(trainer_module.dist, "broadcast_object_list", self.broadcast)

    def broadcast(self, payload: list, src: int = 0) -> None:
        assert src == 0
        self.calls += 1
        payload[0] = self.rank0_value


def test_broadcast_stop_adopts_rank_zero_decision(tmp_path: Path, monkeypatch) -> None:
    trainer = _build_trainer(tmp_path, monkeypatch, ["stamp"])
    trainer.global_rank = 1

    _FakeGroup(monkeypatch, True)
    assert trainer._broadcast_from_master(False) is True  # a non-zero rank still stops when rank 0 does

    _FakeGroup(monkeypatch, False)
    assert trainer._broadcast_from_master(True) is False  # a non-zero rank keeps going when rank 0 does


def test_validation_request_and_live_tunables_ride_one_broadcast(tmp_path: Path, monkeypatch) -> None:
    # Rank 0 polls its SIGUSR1 flag and the control file once per cadence; every rank receives the
    # pair in one broadcast instead of two all_gathers, and acts on it at the same iteration.
    trainer = _build_trainer(tmp_path, monkeypatch, ["stamp"])
    trainer.world_size = 2
    trainer.it = trainer._LIVE_POLL_INTERVAL
    trainer._validate_now = True
    monkeypatch.setattr(trainer._live_control, "take", lambda: {"lr": 0.5})
    group = _FakeGroup(monkeypatch, (True, {"lr": 0.5}))

    assert trainer._poll_live_requests() == (True, {"lr": 0.5})
    assert group.calls == 1
    assert trainer._validate_now is False  # consumed

    trainer.global_rank = 1
    trainer._validate_now = False
    monkeypatch.setattr(trainer._live_control, "take", lambda: pytest.fail("only rank 0 reads the control file"))
    assert trainer._poll_live_requests() == (True, {"lr": 0.5})  # rank 0's pair, not its own
    assert group.calls == 2

    trainer.it += 1
    assert trainer._poll_live_requests() == (False, None)  # off the cadence: no collective
    assert group.calls == 2


# ---- Epoch wall-clock account ----


def test_epoch_report_closes_on_the_wall_clock_with_the_criteria_apart_from_the_forward() -> None:
    from konfai.utils.clock import SweepClock

    clock = SweepClock()
    clock._spent = {
        "epoch": 10.0,
        "wait(data)": 1.0,
        "forward": 5.0,  # the graph walk and, inside it, the criteria
        "criteria": 1.0,
        "backward+step": 2.0,
        "telemetry": 0.5,
        "validation": 0.5,
        "checkpoint": 0.5,
    }
    assert _Trainer._epoch_report(clock) == (
        "[KonfAI] epoch 10.0 s = wait(data) 1.0 + forward 4.0 + criteria 1.0 + backward+step 2.0 + ema 0.0"
        " + telemetry 0.5 + validation 0.5 + checkpoint 0.5 + other 0.5"
    )
    clock._spent = {"epoch": 0.4}
    assert _Trainer._epoch_report(clock) is None  # an epoch this short has nothing to account for


# ---- OOM shrink rendezvous agreement ----


def test_agreed_patch_takes_the_per_axis_min_of_the_proposals() -> None:
    # Ranks at their floor propose None and abstain; the survivors agree on the per-axis MIN so
    # every rank trains the same grid.
    assert trainer_module._agreed_patch([None, [1, 16, 16], [1, 12, 24]], [0, 0, 0]) == [1, 12, 16]
    assert trainer_module._agreed_patch([[8, 16]], []) == [8, 16]  # an empty patch_size: the case's axes


def test_agreed_patch_is_none_when_every_rank_is_at_the_floor() -> None:
    assert trainer_module._agreed_patch([None, None], [0, 0, 0]) is None


def test_agreed_patch_diagnoses_a_crossed_collective_instead_of_a_type_error() -> None:
    # An asymmetric OOM pairs this rendezvous with a still-training rank's own collective: the
    # gathered payload is then not a candidate list. That must fail as a diagnosis, not as an
    # opaque TypeError from min() or ValueError from zip().
    with pytest.raises(TrainerError, match="not a patch candidate"):
        trainer_module._agreed_patch([{"loss": 0.5}, [1, 16, 16]], [0, 0, 0])
    with pytest.raises(TrainerError, match="not a patch candidate"):
        trainer_module._agreed_patch([[1, 16], [1, 16, 16]], [0, 0, 0])  # wrong length = same diagnosis


# ---- EarlyStopping ----


def test_early_stopping_inherits_stop_from_base() -> None:
    stopper = EarlyStopping(monitor=[], patience=10)

    assert stopper.is_stopped() is False

    stopper.stop()

    assert stopper.is_stopped() is True


def test_early_stopping_triggers_after_patience_without_improvement() -> None:
    stopper = EarlyStopping(monitor=[], patience=2, mode="min")

    assert stopper(1.0) is False  # first score sets the baseline
    assert stopper(1.0) is False  # no improvement (counter = 1)
    assert stopper(1.0) is True  # no improvement (counter = 2 >= patience)
    assert stopper.is_stopped() is True


# ---- EMA ----


def test_ema_runs_torchs_fused_rule_and_matches_the_per_tensor_one() -> None:
    # multi_avg_fn is the EMA formula as one _foreach_lerp_ per device and dtype.
    net = nn.Linear(4, 4)
    fused = AveragedModel(net, multi_avg_fn=partial(trainer_module._ema_rule, 0.9))
    per_tensor = AveragedModel(net, avg_fn=lambda averaged, current, _n: 0.9 * averaged + 0.1 * current)
    for _ in range(3):
        with torch.no_grad():
            for param in net.parameters():
                param.add_(torch.randn_like(param))
        fused.update_parameters(net)
        per_tensor.update_parameters(net)
    for a, b in zip(fused.parameters(), per_tensor.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    assert int(fused.n_averaged) == int(per_tensor.n_averaged) == 3


def test_the_ema_copy_is_restored_in_the_checkpoint_phase_and_evaluates(tmp_path: Path, monkeypatch) -> None:
    """The EMA copy is restored from the same checkpoint as the model, and the startup line
    accounts for it there: reported under ``setup`` it would read as the loaders' cost. The copy never trains: its
    dropout and its batch statistics are the ones of an evaluation, from the first image logged."""
    import time

    from konfai.utils.clock import restart_startup_clock

    class _SlowCopy(nn.Linear):
        def load(self, state_dict: dict, *, ema: bool = False, **kwargs) -> None:
            del state_dict, kwargs
            time.sleep(0.05 if ema else 0)

    monkeypatch.setattr(trainer_module, "checkpoints_directory", lambda: tmp_path / "Checkpoints")
    monkeypatch.setattr(trainer_module, "statistics_directory", lambda: tmp_path / "Statistics")
    monkeypatch.setattr(trainer_module, "konfai_state", lambda: "TRAIN")
    (tmp_path / "Statistics").mkdir()
    config_path = tmp_path / "Config.yml"
    config_path.write_text("Trainer:\n", encoding="utf-8")

    trainer = cast(Any, Trainer.__new__(Trainer))
    trainer.name = "RUN"
    trainer.size = 1
    trainer.it = 0
    trainer.drawn_seed = 0
    trainer.ema_decay = 0.999
    trainer.model_ema = None
    trainer.override_lr = None
    trainer.model = _SlowCopy(1, 1)
    trainer.dataset = cast(Any, SimpleNamespace(get_data=lambda world_size: ([], [], [])))
    trainer.config_path_src = config_path
    trainer.config_namefile = tmp_path / "Statistics" / "RUN" / "Config_0.yml"

    clock = restart_startup_clock()
    with clock.phase("setup"):
        trainer.setup(1)

    assert trainer.model.training and not trainer.model_ema.module.training
    # A sleep can return a hair short of what it asked for (0.04977 on a Windows runner), so the
    # bound is the sleep less the platform's timer granularity. Charged to setup it would be 0.
    assert clock.spent("checkpoint") >= 0.04


@pytest.mark.parametrize(
    ("checkpoint_ranks", "processes", "size", "refused"),
    [(1, 2, 1, True), (2, 2, 1, False), (1, 2, 2, False)],
    ids=["other-rank-count", "same-rank-count", "two-gpus-per-replica"],
)
def test_resume_refuses_another_rank_count_before_writing_its_statistics(
    tmp_path: Path, monkeypatch, checkpoint_ranks: int, processes: int, size: int, refused: bool
) -> None:
    """A checkpoint's rank generators and batches belong to the ranks that wrote it: RESUME on another
    count is refused on the launcher, the statistics directory as the last run left it."""
    monkeypatch.setattr(trainer_module, "checkpoints_directory", lambda: tmp_path / "Checkpoints")
    monkeypatch.setattr(trainer_module, "statistics_directory", lambda: tmp_path / "Statistics")
    monkeypatch.setattr(trainer_module, "konfai_state", lambda: "RESUME")
    statistics = tmp_path / "Statistics" / "RUN"
    statistics.mkdir(parents=True)
    (statistics / "Config.yml").write_text("Trainer: {epochs: 1}\n", encoding="utf-8")
    config_path = tmp_path / "Config.yml"
    config_path.write_text("Trainer: {epochs: 2}\n", encoding="utf-8")

    trainer = cast(Any, Trainer.__new__(Trainer))
    trainer.name = "RUN"
    trainer.size = size
    trainer.it = 4
    trainer.drawn_seed = 0
    trainer.ema_decay = 0
    trainer.model_ema = None
    trainer.override_lr = None
    trainer.model = cast(Any, SimpleNamespace(load=lambda *args, **kwargs: None))
    trainer.dataset = cast(Any, SimpleNamespace(get_data=lambda world_size: ([], [], [])))
    trainer.config_path_src = config_path
    trainer.config_namefile = statistics / "Config.yml"

    def load() -> dict:
        trainer._resume_state = {"world_size": checkpoint_ranks}
        return {}

    trainer._load = load
    trainer.path_to_model = "resume_latest.pt"

    if refused:
        with pytest.raises(TrainerError, match="written by 1, this run has 2"):
            trainer.setup(processes)
        assert [path.name for path in statistics.iterdir()] == ["Config.yml"]
        assert (statistics / "Config.yml").read_text(encoding="utf-8") == "Trainer: {epochs: 1}\n"
    else:
        trainer.setup(processes)
        assert (statistics / "Train_4.txt").is_file()


@pytest.mark.parametrize("entry", ["Model", "Weights"], ids=["another-architecture", "no-weights-entry"])
def test_a_resume_refuses_the_checkpoint_a_prediction_refuses(tmp_path: Path, monkeypatch, entry: str) -> None:
    """Weights of another architecture ended on a bare RuntimeError, and a file without a ``Model`` entry trained from
    new weights without a word."""
    from konfai.data.reduction import Mean
    from konfai.predictor import ModelComposite
    from konfai.utils.errors import PredictorError

    class _Net(Network):
        def __init__(self, layer: str) -> None:
            super().__init__(in_channels=1, dim=2)
            self.add_module(layer, nn.Conv2d(1, 1, 1))
            self._config_block = "Net"  # a YAML model's file

    monkeypatch.setattr(trainer_module, "checkpoints_directory", lambda: tmp_path / "Checkpoints")
    monkeypatch.setattr(trainer_module, "konfai_state", lambda: "RESUME")
    checkpoint = tmp_path / "old.pt"
    torch.save({entry: _Net("Old").network_states()}, checkpoint)

    trainer = cast(Any, Trainer.__new__(Trainer))
    trainer.name = "RUN"
    trainer.override_lr = None
    trainer.model = _Net("New")
    trainer.set_model(checkpoint)
    composite = ModelComposite(_Net("New"), Mean())

    with pytest.raises(TrainerError) as resumed:
        trainer.setup(1)
    with pytest.raises(PredictorError) as predicted:
        composite.load([checkpoint])
    message = str(resumed.value)
    named = ('"New.weight"', '"Old.weight"', "Trainer.Model.Net ") if entry == "Model" else ("['Weights']", "'_Net'")
    assert all(name in message for name in ("old.pt", *named))
    assert message == str(predicted.value).replace("Predictor", "Trainer")


# ---- RESUME LR override ----

# Resume/fine-tune learning-rate override semantics for ``Network.load``.
#
# Without ``override_lr`` a resume must keep the checkpoint (decayed) learning rate and
# let the scheduler continue from ``_nb_lr_update``. With ``override_lr`` the learning
# rate must restart from the requested value and the scheduler must decay from there.

_CONFIG_LR = 0.1
_GAMMA = 0.5
_NB_LR_UPDATE = 3


class _LeafNet(Network):
    """Minimal concrete network with no sub-networks, driving ``Network.load`` directly."""

    def __init__(self) -> None:
        super().__init__()


def _fresh_optimizer() -> torch.optim.Optimizer:
    param = torch.nn.Parameter(torch.zeros(1))
    return torch.optim.SGD([param], lr=_CONFIG_LR)


def _decayed_optimizer_state() -> tuple[dict, float]:
    """Optimizer state as saved by a checkpoint after ``_NB_LR_UPDATE`` StepLR decays."""
    optimizer = _fresh_optimizer()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=_GAMMA)
    for _ in range(_NB_LR_UPDATE):
        scheduler.step()
    return optimizer.state_dict(), optimizer.param_groups[0]["lr"]


def _make_net(scheduler_factory) -> tuple[_LeafNet, torch.optim.lr_scheduler.LRScheduler, dict]:
    net = _LeafNet()
    optimizer = _fresh_optimizer()
    scheduler = scheduler_factory(optimizer)
    net.optimizer = optimizer
    net.schedulers = {scheduler: 0}
    net._it = 0
    net._nb_lr_update = 0
    optimizer_state, decayed_lr = _decayed_optimizer_state()
    state_dict = {
        f"{net.get_name()}_optimizer_state_dict": optimizer_state,
        f"{net.get_name()}_nb_lr_update": _NB_LR_UPDATE,
    }
    return net, scheduler, {"state_dict": state_dict, "decayed_lr": decayed_lr}


def test_resume_without_override_keeps_decayed_lr_and_restores_scheduler() -> None:
    net, scheduler, ctx = _make_net(lambda opt: torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=_GAMMA))

    net.load(ctx["state_dict"], init=False, ema=False)

    # The decayed learning rate from the checkpoint is preserved (not reset to the config LR).
    assert net.optimizer.param_groups[0]["lr"] == ctx["decayed_lr"]
    assert net.optimizer.param_groups[0]["lr"] != _CONFIG_LR
    # The scheduler continues from where it left off instead of restarting at 0.
    assert scheduler.last_epoch == _NB_LR_UPDATE


def test_a_checkpoint_of_a_training_says_its_optimizer_is_missing_and_weights_alone_do_not(caplog) -> None:
    net, _, ctx = _make_net(lambda opt: torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=_GAMMA))
    del ctx["state_dict"][f"{net.get_name()}_optimizer_state_dict"]

    net.load({}, init=False)
    assert "optimizer" not in caplog.text

    net.load({**ctx["state_dict"], f"{net.get_name()}_it": 4}, init=False)
    assert "holds no optimizer state" in caplog.text


def test_resume_with_override_restarts_lr_and_scheduler() -> None:
    override = 0.02
    net, scheduler, ctx = _make_net(lambda opt: torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=_GAMMA))

    net.load(ctx["state_dict"], init=False, ema=False, override_lr=override)

    # The learning rate is forced to the override, and the schedule restarts from it.
    assert net.optimizer.param_groups[0]["lr"] == override
    assert net.optimizer.param_groups[0]["initial_lr"] == override
    assert scheduler.base_lrs == [override]
    assert scheduler.last_epoch == 0

    # Decaying from the override reproduces a fresh schedule anchored at ``override``.
    scheduler.step()
    assert net.optimizer.param_groups[0]["lr"] == override * _GAMMA


def test_rebase_lr_makes_a_live_change_stick_past_the_scheduler() -> None:
    # The live-tuning LR knob must survive the next scheduler.step(), unlike a naive param_groups write that a
    # base_lrs scheduler would clobber back to the old anchor.
    new_lr = 0.03
    net, scheduler, _ = _make_net(lambda opt: torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=_GAMMA))

    net.rebase_lr(new_lr)

    assert net.optimizer.param_groups[0]["lr"] == new_lr
    assert scheduler.base_lrs == [new_lr]
    scheduler.step()
    assert net.optimizer.param_groups[0]["lr"] == new_lr * _GAMMA


def test_rebase_lr_starts_the_decay_of_a_scheduler_that_began_past_zero() -> None:
    # `current_step` places the first step in the decay; a rebased rate is the start of a decay of its own.
    net, scheduler, _ = _make_net(lambda opt: PolyLRScheduler(opt, 0.01, max_steps=100, current_step=40))

    net.rebase_lr(0.05)
    scheduler.step()

    assert net.optimizer.param_groups[0]["lr"] == pytest.approx(0.05 * 0.99**0.9)


def test_apply_tunables_changes_it_validation_and_audits(tmp_path: Path, monkeypatch) -> None:
    trainer = _build_trainer(tmp_path, monkeypatch, ["run"])
    trainer.it = 40

    applied = trainer._apply_tunables({"it_validation": 5})

    assert trainer.it_validation == 5
    assert applied == [{"it": 40, "key": "Trainer.it_validation", "from": 1, "to": 5, "revision": 0}]


def test_trainer_bounds_each_criterions_history_to_the_widest_window_it_reads(tmp_path: Path, monkeypatch) -> None:
    from konfai.network.network import Measure

    record = Measure.Loss("l", "out", "tgt", 0, is_loss=True, accumulation=False)
    measure = Measure.__new__(Measure)
    measure._loss = {0: {"l": record}}
    measure.outputs_criterions = {}
    network = SimpleNamespace(measure=measure, optimizer=None)
    model = SimpleNamespace(module=SimpleNamespace(get_networks=lambda: {"Net": network}))

    trainer = _build_trainer(
        tmp_path, monkeypatch, ["stamp"], model=model, it_validation=7, dataloader_validation=[object()] * 3
    )
    assert record._values.maxlen == 7  # max(it_validation, validation batches)

    trainer._apply_tunables({"it_validation": 12})
    assert record._values.maxlen == 12


def test_the_zero_learning_rate_stop_waits_for_the_optimizer_of_every_network(tmp_path: Path, monkeypatch) -> None:
    """A composite's root owns no optimizer, and a network may keep one of its own beside the root's: the stop fires
    once every learning rate is at zero, never while one network still trains."""
    networks: dict[str, SimpleNamespace] = {}
    model = SimpleNamespace(module=SimpleNamespace(get_networks=lambda: networks))
    trainer = _build_trainer(tmp_path, monkeypatch, ["run"], model=model)

    def spent(**rates: float | None) -> bool:
        networks.clear()
        for name, lr in rates.items():
            optimizer = None if lr is None else torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=lr)
            networks[name] = SimpleNamespace(optimizer=optimizer, measure=None)
        return trainer._learning_rates_spent()

    assert spent(Gan=None, Generator=0.0, Discriminator=0.0)  # a composite: its root owns no optimizer
    assert not spent(Gan=None, Generator=0.0, Discriminator=0.1)
    assert not spent(Root=0.0, Nested=0.1)  # the root at zero, a nested network still training


def test_a_live_request_is_answered_in_the_log_applied_refused_or_unchanged(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    trainer = _build_trainer(tmp_path, monkeypatch, ["run"])
    trainer.it = 40

    trainer._live_control.revision = 1
    sent = ["studio-panel", "2026-12-06T16:21:27+01:00"]
    trainer._apply_live_tunables({"it_validation": 5, "source": sent})
    # A value that cannot be one (the loop's modulo check would divide by it) changes nothing.
    trainer._live_control.revision = 2
    trainer._apply_live_tunables({"it_validation": 0})
    trainer._live_control.revision = 3
    trainer._apply_live_tunables({"stop_after_epoch": True})  # the only epoch is already the last

    told = [parse_answer(line) for line in capsys.readouterr().out.splitlines()]
    assert [(t["revision"], t["source"], t["sent"], t["changes"], t["refused"]) for t in told] == [
        (1, *sent, [{"key": "Trainer.it_validation", "from": 1, "to": 5}], None),
        (2, None, None, [], "[Config] 'Trainer.it_validation' must be positive, not 0."),
        (3, None, None, [], None),  # nothing to change
    ]
    assert trainer.it_validation == 5
    # The record names the request that caused the change and who sent it.
    assert trainer._config["Interventions"] == [
        {"it": 40, "key": "Trainer.it_validation", "from": 1, "to": 5, "revision": 1, "source": sent}
    ]


def test_a_live_stop_ends_the_run_at_the_end_of_the_epoch_under_way(tmp_path: Path, monkeypatch) -> None:
    trainer = _build_trainer(tmp_path, monkeypatch, ["run"])
    dataset = SimpleNamespace(load=lambda *_: None, reset_augmentation=lambda *_: None)
    trainer.dataloader_training = cast(Any, SimpleNamespace(dataset=dataset))
    trainer.epochs = 5
    epochs: list[int] = []

    def train() -> None:
        epochs.append(trainer.epoch)
        if trainer.epoch == 1:
            trainer._apply_live_tunables({"stop_after_epoch": True})
        trainer._epoch_complete = True

    monkeypatch.setattr(trainer, "train", train)
    monkeypatch.setattr(trainer, "_save_epoch_boundary", lambda: epochs.append(-1))

    trainer.run()

    assert epochs == [0, -1, 1, -1]  # the epoch it was asked in ends on its own boundary save
    assert not trainer.early_stopping.is_stopped()  # a RESUME goes on from there
    assert trainer._config["Interventions"] == [{"it": 0, "key": "epochs", "from": 5, "to": 2, "revision": 0}]


def test_the_validation_before_a_fine_tuning_runs_under_autocast(tmp_path: Path, monkeypatch) -> None:
    trainer = _build_trainer(tmp_path, monkeypatch, ["run"])
    dataset = SimpleNamespace(load=lambda *_: None)
    trainer.dataloader_training = trainer.dataloader_validation = cast(Any, SimpleNamespace(dataset=dataset))
    trainer.epochs, trainer.autocast = 0, True
    monkeypatch.setattr(trainer_module, "konfai_state", lambda: "RESUME")
    monkeypatch.setattr(torch.cuda.amp.common, "amp_definitely_not_available", lambda: False)
    seen: list[bool] = []
    monkeypatch.setattr(trainer, "_validate", lambda: seen.append(torch.is_autocast_enabled("cuda")))

    trainer.run()

    assert seen == [True]


def test_the_training_bar_shows_the_training_loss_at_a_validation(tmp_path: Path, monkeypatch) -> None:
    network = mock.MagicMock()
    network.module.get_networks.return_value = {}
    trainer = _build_trainer(tmp_path, monkeypatch, ["run"], model=network, dataloader_validation=[object()])
    trainer.it = trainer._LIVE_POLL_INTERVAL - 1
    last = ["training"]  # what the network's measure recorded last
    monkeypatch.setattr(trainer_module, "description", lambda *_: last[-1])
    monkeypatch.setattr(trainer, "_validate", lambda: last.append("validation") or {})
    monkeypatch.setattr(trainer, "_log", lambda *_: {})
    monkeypatch.setattr(trainer, "checkpoint_save", lambda _: None)
    shown: list[str] = []
    monkeypatch.setattr(trainer_module.ProgressBar, "set_description", lambda _, text, **__: shown.append(text))

    trainer.train()

    assert last[-1] == "validation"
    assert shown == ["Training : training"]


def test_resume_with_override_restarts_polylr_from_value() -> None:
    override = 0.05
    max_steps = 100
    exponent = 0.9
    net, scheduler, ctx = _make_net(
        lambda opt: PolyLRScheduler(opt, initial_lr=_CONFIG_LR, max_steps=max_steps, exponent=exponent)
    )

    net.load(ctx["state_dict"], init=False, ema=False, override_lr=override)

    assert net.optimizer.param_groups[0]["lr"] == override
    assert scheduler.initial_lr == override
    assert scheduler.last_epoch == 0

    for epoch in (1, 2):
        scheduler.step()
        assert net.optimizer.param_groups[0]["lr"] == override * (1 - epoch / max_steps) ** exponent


@pytest.mark.parametrize("first", [None, 40])
def test_a_new_training_follows_polylr_from_its_second_epoch(first: int | None) -> None:
    net, _, _ = _make_net(lambda opt: PolyLRScheduler(opt, initial_lr=0.1, max_steps=100, current_step=first))

    net.load({}, init=False)  # what TRAIN calls

    for epoch in range(4):
        assert net.optimizer.param_groups[0]["lr"] == 0.1 * (1 - ((first or 0) + epoch) / 100) ** 0.9
        net.update_lr()


# ---- RESUME checkpoint URL ----


def test_build_train_keeps_https_checkpoint_url(monkeypatch) -> None:
    # build_train must not wrap an https:// URL in Path(): that collapses '//' into 'https:/…',
    # which then fails both the startswith('https://') check and Path.exists() at load time.
    recorded: dict[str, object] = {}

    class _DummyTrainer:
        def set_model(self, path_to_model) -> None:
            recorded["model"] = path_to_model

        def set_lr(self, lr) -> None:
            recorded["lr"] = lr

    monkeypatch.setattr(trainer_module, "configure_workflow_environment", lambda **kwargs: None)
    monkeypatch.setattr(
        trainer_module,
        "apply_config",
        lambda *args, **kwargs: lambda cls: lambda: _DummyTrainer(),
    )

    url = "https://example.com/weights/ckpt.pt"
    trainer_module.build_train(command=State.RESUME, model=url)

    assert recorded["model"] == url


def test_early_stopping_refuses_a_mode_that_is_not_a_direction() -> None:
    # `is_better` and `worst_score` read it as "max" or everything-else, so a typo silently retains
    # and deletes checkpoints by the wrong direction unless refused here.
    with pytest.raises(ConfigError) as error:
        EarlyStopping(monitor=None, mode="mxa")
    assert "'min' or 'max'" in str(error.value)


@pytest.mark.parametrize("mode", ["min", "max"])
def test_a_saved_checkpoint_with_no_score_loses_to_one_with_a_score(tmp_path: Path, monkeypatch, mode: str) -> None:
    # A no-score epoch storing `inf` only loses where lower is better: under 'max' it beats every
    # finite score, so BEST freezes on the last unscored epoch and no later one can take it.
    early_stopping = EarlyStopping(monitor=None, mode=mode)
    trainer = _build_trainer(tmp_path, monkeypatch, ["ckpt_a", "ckpt_b"], early_stopping=early_stopping)
    _save(trainer, None)
    saved = sorted((tmp_path / "RUN" / "Checkpoints").glob("*.pt")) if (tmp_path / "RUN").exists() else []
    if not saved:
        saved = sorted(tmp_path.rglob("*.pt"))
    assert saved, "checkpoint_save wrote nothing"
    stored = float(torch.load(saved[-1], map_location="cpu", weights_only=False)["loss"])
    assert not early_stopping.is_better(stored, 0.5)


@pytest.mark.parametrize("mode", ["min", "max"])
def test_a_score_that_is_not_finite_is_no_score(mode: str) -> None:
    # What an older run wrote for a no-score epoch, whichever direction reads it back.
    import math

    early_stopping = EarlyStopping(monitor=None, mode=mode)
    legacy = float("inf")
    read_back = early_stopping.worst_score if not math.isfinite(legacy) else legacy
    assert not early_stopping.is_better(read_back, 0.5)


# ---- RESUME: the schedulers' and the scaler's own state ----


def _plateau_net() -> tuple[_LeafNet, torch.optim.lr_scheduler.ReduceLROnPlateau]:
    net = _LeafNet()
    net.optimizer = _fresh_optimizer()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(net.optimizer, factor=0.1, patience=1)
    net.schedulers = {scheduler: 0}
    net._it = 0
    net._nb_lr_update = 0
    return net, scheduler


def test_resume_restores_a_plateau_schedulers_history() -> None:
    """A plateau scheduler's decision rests on its history (best value, bad epochs), which no
    update count reconstructs: uninterrupted and resumed runs must decide the same step."""
    uninterrupted, scheduler = _plateau_net()
    scheduler.step(1.0)
    scheduler.step(2.0)
    saved = {
        f"{uninterrupted.get_name()}_optimizer_state_dict": uninterrupted.optimizer.state_dict(),
        f"{uninterrupted.get_name()}_nb_lr_update": 2,
        f"{uninterrupted.get_name()}_schedulers_state_dict": uninterrupted.schedule_states(),
    }
    scheduler.step(3.0)  # the second bad epoch: the plateau reduces
    assert uninterrupted.optimizer.param_groups[0]["lr"] == pytest.approx(_CONFIG_LR * 0.1)

    resumed, resumed_scheduler = _plateau_net()
    resumed.load(saved, init=False, ema=False)
    assert resumed_scheduler.best == 1.0 and resumed_scheduler.num_bad_epochs == 1
    resumed_scheduler.step(3.0)
    assert resumed.optimizer.param_groups[0]["lr"] == pytest.approx(_CONFIG_LR * 0.1)


@pytest.mark.parametrize("nested", [False, True])
def test_repeated_scheduler_states_survive_a_serialized_checkpoint(tmp_path: Path, nested: bool) -> None:
    def make():
        leaf = _LeafNet()
        leaf.optimizer = _fresh_optimizer()
        first = torch.optim.lr_scheduler.StepLR(leaf.optimizer, step_size=2, gamma=0.5)
        second = torch.optim.lr_scheduler.StepLR(leaf.optimizer, step_size=7, gamma=0.8)
        leaf.schedulers = {first: 3, second: 5}
        root = Network() if nested else leaf
        if nested:
            root.add_module("Inner", leaf)
        return root, leaf, (first, second)

    source, leaf, schedulers = make()
    for index in range(4):
        leaf.optimizer.step()
        schedulers[0].step()
        if index % 2:
            schedulers[1].step()
    checkpoint = {}
    for name, network in source.get_networks().items():
        if network.optimizer is not None:
            checkpoint[f"{name}_optimizer_state_dict"] = network.optimizer.state_dict()
            checkpoint[f"{name}_schedulers_state_dict"] = network.schedule_states()
    path = tmp_path / "checkpoint.pt"
    torch.save(checkpoint, path)

    resumed, resumed_leaf, resumed_schedulers = make()
    resumed.load(torch.load(path, weights_only=True), init=False)
    assert [scheduler.state_dict() for scheduler in resumed_schedulers] == [
        scheduler.state_dict() for scheduler in schedulers
    ]
    for network, chain in [(leaf, schedulers), (resumed_leaf, resumed_schedulers)]:
        network.optimizer.step()
        for scheduler in chain:
            scheduler.step()
    assert resumed_leaf.optimizer.param_groups[0]["lr"] == leaf.optimizer.param_groups[0]["lr"]


def test_a_checkpoint_without_scheduler_state_falls_back_to_the_update_count(caplog) -> None:
    net, scheduler, ctx = _make_net(lambda opt: torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=_GAMMA))
    with caplog.at_level("WARNING"):
        net.load(ctx["state_dict"], init=False, ema=False)
    assert scheduler.last_epoch == _NB_LR_UPDATE
    assert not caplog.records  # a checkpoint with no scheduler entry at all: nothing to warn about

    partial = dict(ctx["state_dict"])
    partial[f"{net.get_name()}_schedulers_state_dict"] = {"schedulers": {}}
    with caplog.at_level("WARNING"):
        net.load(partial, init=False, ema=False)
    assert any("StepLR" in record.getMessage() for record in caplog.records)


def test_an_override_lr_wins_over_the_restored_scheduler() -> None:
    net, scheduler, ctx = _make_net(lambda opt: torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=_GAMMA))
    scheduler.step()
    scheduler.step()
    state = dict(ctx["state_dict"])
    state[f"{net.get_name()}_schedulers_state_dict"] = net.schedule_states()

    net.load(state, init=False, ema=False, override_lr=0.02)
    assert scheduler.last_epoch == 0
    assert net.optimizer.param_groups[0]["lr"] == 0.02


def test_the_amp_scaler_state_rides_the_checkpoint() -> None:
    net, _scheduler, ctx = _make_net(lambda opt: torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=_GAMMA))
    net.scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=4096.0)
    states = net.schedule_states()
    assert states["scaler"]["scale"] == 4096.0

    resumed, _s, _c = _make_net(lambda opt: torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=_GAMMA))
    resumed.scaler = torch.amp.GradScaler("cpu", enabled=True)
    resumed.load({**ctx["state_dict"], f"{resumed.get_name()}_schedulers_state_dict": states}, init=False)
    assert resumed.scaler.get_scale() == 4096.0

    # A run resumed with autocast off keeps a disabled scaler: nothing to restore, nothing raised.
    plain, _s, _c = _make_net(lambda opt: torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=_GAMMA))
    plain.scaler = torch.amp.GradScaler("cuda", enabled=False)
    plain.load({**ctx["state_dict"], f"{plain.get_name()}_schedulers_state_dict": states}, init=False)
    assert "scaler" not in plain.schedule_states()


# ---- the recorded split seed ----


def test_resume_reuses_the_recorded_split_seed(tmp_path: Path, monkeypatch) -> None:
    """RESUME rebuilds the split the checkpoint trained on from the seed the TRAIN run recorded
    (``Statistics/<run>/Seed.txt``, spelled as ``setup`` writes it); ``manual_seed`` wins over it,
    and without a record the draw is fresh."""
    monkeypatch.setattr(trainer_module, "statistics_directory", lambda: tmp_path)

    class _Seeded:
        name = "RUN"
        _resolve_seed = Trainer._resolve_seed
        _recorded_seed = Trainer._recorded_seed

        def __init__(self, manual_seed: int | None) -> None:
            self.manual_seed = manual_seed

    unseeded = _Seeded(None)
    assert unseeded._recorded_seed() is None
    (tmp_path / "RUN").mkdir()
    (tmp_path / "RUN" / "Seed.txt").write_text("1234\n")

    assert unseeded._resolve_seed(State.RESUME) == 1234
    assert _Seeded(7)._resolve_seed(State.RESUME) == 7
    assert unseeded._resolve_seed(State.TRAIN) != 1234  # a TRAIN never reads a record
    (tmp_path / "RUN" / "Seed.txt").write_text("not a seed\n")
    assert unseeded._recorded_seed() is None


_EMBEDDING_NET = """
import torch
from konfai.network import network


class Head(network.ModuleArgsDict):
    def __init__(self):
        super().__init__()
        self.add_module("Tanh", torch.nn.Tanh())


class Scaled(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        # Drawn at construction; the load(init=True) of a TRAIN redraws Conv, Linear and BatchNorm only.
        self.table = torch.nn.Embedding(3, 2)

    def forward(self, x):
        return x * self.weight


class EmbeddingNet(network.Network):
    def __init__(
        self,
        optimizer: network.OptimizerLoader = network.OptimizerLoader(),
        schedulers: dict[str, network.LRSchedulersLoader] = {"default|ConstantLR": network.LRSchedulersLoader(0)},
        outputs_criterions: dict[str, network.TargetCriterionsLoader] = {"Head:Tanh": network.TargetCriterionsLoader()},
    ) -> None:
        super().__init__(
            in_channels=1, optimizer=optimizer, schedulers=schedulers, outputs_criterions=outputs_criterions, dim=2
        )
        self.add_module("Projection", Scaled())
        self.add_module("Head", Head())
"""


def _embedding_train_config(dataset: Path) -> dict:
    group = {"transforms": "None", "patch_transforms": "None"}
    mae = {
        "is_loss": True,
        "schedulers": {"Constant": {"nb_step": 0, "value": 1}},
        "group": 0,
        "start": 0,
        "stop": "None",
        "accumulation": False,
        "reduction": "mean",
    }
    return {
        "Trainer": {
            "Model": {
                "classpath": "EmbeddingSeedNet:EmbeddingNet",
                "EmbeddingNet": {
                    "outputs_criterions": {
                        "Head:Tanh": {"targets_criterions": {"CT": {"criterions_loader": {"MAE": mae}}}}
                    },
                    "optimizer": {"name": "AdamW", "lr": 0.01, "weight_decay": 0.0},
                    "schedulers": {"ConstantLR": {"factor": 1.0, "total_iters": 1, "nb_step": 0}},
                },
            },
            "Dataset": {
                "groups_src": {
                    "MR": {"groups_dest": {"MR": {**group, "is_input": True}}},
                    "CT": {"groups_dest": {"CT": {**group, "is_input": False}}},
                },
                "augmentations": "None",
                "Patch": {"patch_size": [1, 8, 8], "overlap": "None", "pad_value": 0, "extend_slice": 0},
                "subset": "None",
                "shuffle": False,
                "dataset_filenames": [f"{dataset}:a:mha"],
                "inline_augmentations": False,
                "batch_size": 2,
                "validation": "None",
            },
            "train_name": "EMBEDDING",
            "manual_seed": 0,
            "epochs": 1,
            "it_validation": "None",
            "autocast": False,
            "gradient_checkpoints": "None",
            "gpu_checkpoints": "None",
            "ema_decay": 0,
            "data_log": "None",
            "save_checkpoint_mode": "BEST",
            "EarlyStopping": "None",
        }
    }


def test_a_seeded_train_starts_from_the_same_weights_whatever_the_process_state(tmp_path: Path, monkeypatch) -> None:
    """``manual_seed`` covers the weights a TRAIN does not redraw at load (an Embedding, an attention
    projection): they are drawn when the model is built, which must come after the seed, not from the
    state the process started in (a fresh interpreter seeds torch at random)."""
    import numpy as np
    from konfai import api
    from konfai.utils.runtime.distributed import preserved_rng, seed_all

    sitk = pytest.importorskip("SimpleITK")
    (tmp_path / "EmbeddingSeedNet.py").write_text(_EMBEDDING_NET, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    dataset = tmp_path / "Dataset"
    ramp = np.linspace(0.0, 1.0, 2 * 8 * 8, dtype=np.float32).reshape(2, 8, 8)
    for case in ("P000", "P001"):
        (dataset / case).mkdir(parents=True)
        sitk.WriteImage(sitk.GetImageFromArray(ramp), str(dataset / case / "MR.mha"))
        sitk.WriteImage(sitk.GetImageFromArray(ramp * 0.5), str(dataset / case / "CT.mha"))

    tables = []
    for start in (1, 2):
        with preserved_rng():
            seed_all(start)  # two processes, two generator states
            workspace = api.train(
                _embedding_train_config(dataset),
                cpu=1,
                quiet=True,
                overwrite=True,
                checkpoints_dir=tmp_path / f"Checkpoints_{start}",
                statistics_dir=tmp_path / f"Statistics_{start}",
            )
        state = torch.load(workspace / "resume_latest.pt", map_location="cpu", weights_only=False)["Model"]
        tables.append(next(value for key, value in state["EmbeddingNet"].items() if key.endswith("table.weight")))
    assert torch.equal(tables[0], tables[1])


def test_a_model_split_over_more_devices_than_the_run_has_is_refused(tmp_path: Path, monkeypatch) -> None:
    from konfai import api

    sitk = pytest.importorskip("SimpleITK")
    (tmp_path / "EmbeddingSeedNet.py").write_text(_EMBEDDING_NET, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    dataset = tmp_path / "Dataset"
    (dataset / "P000").mkdir(parents=True)
    for group in ("MR", "CT"):
        sitk.WriteImage(sitk.Image([8, 8, 2], sitk.sitkFloat32), str(dataset / "P000" / f"{group}.mha"))
    config = _embedding_train_config(dataset)
    config["Trainer"]["gpu_checkpoints"] = ["Head"]
    with pytest.raises(ConfigError, match="more parts than this run has devices"):
        api.train(config, cpu=1, quiet=True, checkpoints_dir=tmp_path / "C", statistics_dir=tmp_path / "S")


def test_a_seeded_train_draws_the_same_order_whatever_the_worker_regime(tmp_path: Path, monkeypatch) -> None:
    """A persistent worker pool draws the loader's base seed once, a fresh iterator (no workers, or
    workers that do not persist, or a RESUME) draws it every epoch. Drawn from the global generator,
    that count moved the shuffle of every epoch after the first, so the weights depended on the regime."""
    import numpy as np
    from konfai import api

    sitk = pytest.importorskip("SimpleITK")
    (tmp_path / "EmbeddingSeedNet.py").write_text(_EMBEDDING_NET, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    dataset = tmp_path / "Dataset"
    ramp = np.linspace(0.0, 1.0, 2 * 8 * 8, dtype=np.float32).reshape(2, 8, 8)
    for index in range(4):
        (dataset / f"P{index:03d}").mkdir(parents=True)
        sitk.WriteImage(sitk.GetImageFromArray(ramp * (index + 1)), str(dataset / f"P{index:03d}" / "MR.mha"))
        sitk.WriteImage(sitk.GetImageFromArray(ramp * 0.5), str(dataset / f"P{index:03d}" / "CT.mha"))

    def weights(run: str, num_workers: int, epochs: int = 3, resume: Path | None = None) -> dict[str, torch.Tensor]:
        config = _embedding_train_config(dataset)
        config["Trainer"]["epochs"] = epochs
        config["Trainer"]["Dataset"].update(
            shuffle=True, batch_size=1, num_workers=num_workers, persistent_workers=num_workers > 0
        )
        workspace = api.train(
            config,
            resume=resume is not None,
            model=resume,
            cpu=1,
            quiet=True,
            overwrite=True,
            checkpoints_dir=tmp_path / f"Checkpoints_{run}",
            statistics_dir=tmp_path / f"Statistics_{run}",
        )
        return torch.load(workspace / "resume_latest.pt", map_location="cpu", weights_only=False)["Model"][
            "EmbeddingNet"
        ]

    single = weights("single", 0)
    persistent = weights("persistent", 2)
    again = weights("again", 2)
    weights("resumed", 2, epochs=1)
    resumed = weights("resumed", 2, resume=tmp_path / "Checkpoints_resumed" / "EMBEDDING" / "resume_latest.pt")
    for key, value in single.items():
        assert torch.equal(value, persistent[key]), key
        assert torch.equal(persistent[key], again[key]), key
        assert torch.equal(persistent[key], resumed[key]), key


def _split_cohort(tmp_path: Path, monkeypatch) -> tuple[Callable[[str], None], Callable[..., str]]:
    """Eight cases split 3:1 by ``manual_seed``: a way to add a case, and a run over the cohort that
    returns what the run's log gained."""
    import numpy as np
    from konfai import api

    sitk = pytest.importorskip("SimpleITK")
    (tmp_path / "EmbeddingSeedNet.py").write_text(_EMBEDDING_NET, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    dataset = tmp_path / "Dataset"
    ramp = np.linspace(0.0, 1.0, 2 * 8 * 8, dtype=np.float32).reshape(2, 8, 8)

    def add_case(name: str) -> None:
        (dataset / name).mkdir(parents=True)
        sitk.WriteImage(sitk.GetImageFromArray(ramp), str(dataset / name / "MR.mha"))
        sitk.WriteImage(sitk.GetImageFromArray(ramp * 0.5), str(dataset / name / "CT.mha"))

    for index in range(8):
        add_case(f"P{index:03d}")
    log = tmp_path / "Statistics" / "EMBEDDING" / "log_0.txt"

    def run(resume: Path | None = None) -> str:
        config = _embedding_train_config(dataset)
        config["Trainer"]["Dataset"].update(shuffle=True, validation=0.25)
        before = log.read_text() if log.exists() else ""
        api.train(
            config,
            resume=resume is not None,
            model=resume,
            cpu=1,
            quiet=True,
            overwrite=True,
            checkpoints_dir=tmp_path / "Checkpoints",
            statistics_dir=tmp_path / "Statistics",
        )
        return log.read_text()[len(before) :]

    return add_case, run


def _recorded_split(tmp_path: Path, it: int) -> tuple[set[str], set[str]]:
    statistics = tmp_path / "Statistics" / "EMBEDDING"
    return set((statistics / f"Train_{it}.txt").read_text().split()), set(
        (statistics / f"Validation_{it}.txt").read_text().split()
    )


def test_a_resume_names_the_cases_a_changed_cohort_moved_between_training_and_validation(
    tmp_path: Path, monkeypatch
) -> None:
    """RESUME redraws the split from the seed on the cases found today: one case replaced since TRAIN
    moves others between training and validation, and validation then scores cases the checkpoint
    trained on. The run goes on with that split, and says which cases moved. (Replaced, not added: a
    RESUME from an epoch cursor refuses a cohort whose batch count per epoch changed.)"""
    add_case, run = _split_cohort(tmp_path, monkeypatch)
    run()
    checkpoint = tmp_path / "Checkpoints" / "EMBEDDING" / "resume_latest.pt"
    it = torch.load(checkpoint, map_location="cpu", weights_only=False)["it"]
    add_case("P008")
    shutil.rmtree(tmp_path / "Dataset" / "P000")

    log = run(resume=checkpoint)

    trained, validated = _recorded_split(tmp_path, 0)
    now_trained, now_validated = _recorded_split(tmp_path, it)
    moved = sorted((trained & now_validated) | (validated & now_trained))
    assert moved, "the added case moved no other one: this cohort does not show the redraw"
    warning = log[log.index("redrew the train/validation split") :]
    for name in [*moved, "P008", "P000"]:
        assert name in warning
    assert "give 'validation' by case names" in warning


def test_a_resume_without_a_checkpoint_or_with_one_that_is_not_there_is_refused(tmp_path: Path, monkeypatch) -> None:
    """The CLI requires --model for RESUME and the API did not: without one the run died on an
    AttributeError, and with a mistyped path on a bare ValueError."""
    from konfai import api

    _add_case, run = _split_cohort(tmp_path, monkeypatch)

    with pytest.raises(TrainerError, match="checkpoint"):
        api.train(
            _embedding_train_config(tmp_path / "Dataset"),
            resume=True,
            cpu=1,
            quiet=True,
            checkpoints_dir=tmp_path / "Checkpoints",
            statistics_dir=tmp_path / "Statistics",
        )
    with pytest.raises(TrainerError, match=r"nope\.pt"):
        run(resume=tmp_path / "nope.pt")


def _read_for_resume(path: Path) -> Trainer:
    trainer = Trainer.__new__(Trainer)
    trainer.path_to_model = str(path)
    trainer.epoch = 0
    trainer.it = 0
    trainer._load()
    return trainer


def test_epoch_cursor_is_explicit_and_old_epoch_integers_keep_their_meaning(tmp_path: Path, monkeypatch) -> None:
    trainer = _build_trainer(tmp_path, monkeypatch, ["epoch"])
    trainer.save_checkpoint_mode = "ALL"
    trainer.epoch = 3
    trainer.it = 12
    trainer._save_epoch_boundary()
    trainer._checkpoint_writer.join()
    path = tmp_path / "Checkpoints/RUN/epoch.pt"
    resumed = _read_for_resume(path)
    assert (resumed.epoch, resumed.it) == (4, 12)
    assert resumed._resume_state["kind"] == "epoch_boundary"
    checkpoint = torch.load(path, weights_only=True)
    del checkpoint["resume"]
    legacy = tmp_path / "legacy.pt"
    torch.save(checkpoint, legacy)
    old = _read_for_resume(legacy)
    assert (old.epoch, old.it) == (3, 12)
    assert old._resume_state is None


@pytest.mark.parametrize("crash", [False, True])
def test_intermediate_and_crash_checkpoints_refuse_an_ambiguous_resume(tmp_path: Path, monkeypatch, crash) -> None:
    trainer = _build_trainer(tmp_path, monkeypatch, ["partial"])
    trainer.checkpoint_save(1.0, crash=crash)
    trainer._checkpoint_writer.join()
    path = next((tmp_path / "Checkpoints/RUN").glob("*.pt"))
    with pytest.raises(TrainerError, match="epoch has not completed"):
        _read_for_resume(path)
    assert "Model" in torch.load(path, weights_only=True)


def test_rng_checkpoint_restores_python_numpy_and_torch_without_unsafe_pickle(tmp_path: Path, monkeypatch) -> None:
    import random

    import numpy as np
    from konfai.utils.runtime import preserved_rng

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with preserved_rng():
        state = trainer_module._checkpoint_rng()
        path = tmp_path / "rng.pt"
        torch.save(state, path)
        expected = (random.random(), np.random.rand(4), torch.rand(4))
        trainer_module._restore_checkpoint_rng(torch.load(path, weights_only=True))
        actual = (random.random(), np.random.rand(4), torch.rand(4))
        assert expected[0] == actual[0]
        np.testing.assert_array_equal(expected[1], actual[1])
        torch.testing.assert_close(expected[2], actual[2], rtol=0, atol=0)


def test_pending_accumulation_keeps_prior_best_resume_and_never_steps_or_clears_gradients(
    tmp_path, monkeypatch
) -> None:
    network = _LeafNet()
    network.optimizer = _fresh_optimizer()
    network.nb_batch_per_step = 2
    trainer = _build_trainer(
        tmp_path, monkeypatch, ["clean", "pending", "later"], model=SimpleNamespace(module=network)
    )
    parameter = network.optimizer.param_groups[0]["params"][0]
    network._it = 2
    trainer.it = 2
    trainer._deferred_score = 1.0
    trainer._save_epoch_boundary()
    trainer._checkpoint_writer.join()
    latest = tmp_path / "Checkpoints/RUN/resume_latest.pt"
    assert _read_for_resume(latest).it == 2

    network._it = 3
    trainer.it = 3
    parameter.grad = torch.tensor([7.0])
    with pytest.warns(RuntimeWarning, match="No extra optimizer step"):
        trainer._save_epoch_boundary()
    trainer._checkpoint_writer.join()
    assert _read_for_resume(latest).it == 2
    torch.testing.assert_close(parameter.grad, torch.tensor([7.0]), rtol=0, atol=0)
    torch.testing.assert_close(parameter, torch.zeros(1), rtol=0, atol=0)
    assert network._it == 3

    network.optimizer.step()  # the next ordinary batch completes the accumulation window
    network.optimizer.zero_grad(set_to_none=True)
    network._it = 4
    trainer.it = 4
    trainer._save_epoch_boundary()
    trainer._checkpoint_writer.join()
    assert _read_for_resume(latest).it == 4
    # The best scored weights remain old, while resume_latest holds the latest eligible state.
    scored = [p for p in latest.parent.glob("*.pt") if p.name != latest.name]
    assert len(scored) == 1
    assert torch.load(scored[0], weights_only=True)["it"] == 2


@pytest.mark.parametrize(
    ("how", "patience", "stopped"),
    [
        ("patience", 50, False),  # a larger patience trains on
        ("patience", 1, True),  # the same patience stops again
        ("elsewhere", 50, True),  # the learning rate at zero, no finite loss: the stop stands
        ("running", 1, False),  # a run that had not stopped is not stopped by a smaller patience
    ],
)
def test_resume_decides_a_patience_stop_again_under_the_configured_patience(
    tmp_path, monkeypatch, how: str, patience: int, stopped: bool
) -> None:
    stopper = EarlyStopping(patience=1 if how == "patience" else 5, min_delta=1.0)
    trainer = _build_trainer(tmp_path, monkeypatch, ["epoch"], early_stopping=stopper)
    # The training loop's calls at the epoch's last validation.
    assert stopper(0.5) is False
    stop = stopper(0.4)  # no improvement beyond min_delta: counter 1
    if how == "elsewhere":
        stopper.stop()
        stop = True
    if stop:
        stopper.stop()  # every rank adopts rank 0's decision
    trainer._deferred_score = 0.4
    trainer._save_epoch_boundary()
    trainer._checkpoint_writer.join()
    cursor = _read_for_resume(tmp_path / "Checkpoints/RUN/resume_latest.pt")._resume_state

    resumed = _build_trainer(
        tmp_path,
        monkeypatch,
        ["unused"],
        early_stopping=EarlyStopping(patience=patience, min_delta=1.0),
        resume_state=cursor,
    ).early_stopping
    assert resumed.is_stopped() is stopped
    assert (resumed.counter, resumed.best_score) == (1, 0.5)


def test_best_bootstrap_keeps_the_independent_latest_resume_file(tmp_path, monkeypatch) -> None:
    trainer = _build_trainer(tmp_path, monkeypatch, ["best", "later"])
    trainer._deferred_score = 1.0
    trainer.it = 1
    trainer._save_epoch_boundary()
    trainer.it = 2
    trainer._deferred_score = 2.0
    trainer._save_epoch_boundary()
    trainer._checkpoint_writer.join()
    latest = tmp_path / "Checkpoints/RUN/resume_latest.pt"
    assert latest.is_file()
    resumed = _build_trainer(tmp_path, monkeypatch, ["unused"])
    assert resumed._best_checkpoint_path.name == "best.pt"
    assert latest.is_file()
    assert _read_for_resume(latest).it == 2


@pytest.mark.parametrize("copy_fails", [False, True])
def test_latest_resume_copy_fallback_is_atomic_and_never_truncates_a_prior_link(tmp_path, monkeypatch, copy_fails):
    trainer = _build_trainer(tmp_path, monkeypatch, ["old", "new"])
    trainer.it = 1
    trainer._deferred_score = 1.0
    trainer._save_epoch_boundary()
    trainer._checkpoint_writer.join()
    latest = tmp_path / "Checkpoints/RUN/resume_latest.pt"
    old = latest.parent / "old.pt"
    stale = latest.parent / f"resume_latest.pt.{trainer_module.os.getpid()}.tmp"
    trainer_module.os.link(old, stale)
    original = old.read_bytes()

    def unavailable_link(*args):
        raise OSError("hard links unavailable")

    monkeypatch.setattr(trainer_module.os, "link", unavailable_link)
    if copy_fails:

        def broken_copy(source, destination):
            Path(destination).write_bytes(b"partial write")
            raise OSError("copy interrupted")

        monkeypatch.setattr(trainer_module.shutil, "copyfile", broken_copy)
    trainer.it = 2
    trainer._deferred_score = 2.0
    trainer._save_epoch_boundary()
    if copy_fails:
        with pytest.raises(OSError, match="copy interrupted"):
            trainer._checkpoint_writer.join()
    else:
        trainer._checkpoint_writer.join()
    assert old.read_bytes() == stale.read_bytes() == original
    assert _read_for_resume(latest).it == (1 if copy_fails else 2)
    assert not list(latest.parent.glob(".resume-*"))


def test_default_selection_scores_what_the_losses_minimized(tmp_path: Path, monkeypatch) -> None:
    # A Dice loss reports the coefficient on the boards and minimizes one minus it. The default
    # selection sums the minimized values: summing the reported ones reads a cross entropy of 0.2 plus
    # a Dice of 0.9 as worse than 0.7 plus 0.3.
    from types import SimpleNamespace

    from konfai.network.network import CriterionsAttr
    from konfai.utils.runtime import DistributedObject

    criteria = {"CE": CriterionsAttr(), "Dice": CriterionsAttr(), "MAE": CriterionsAttr(is_loss=False)}
    for name, attr in criteria.items():
        attr.name = name
    measure = SimpleNamespace(
        set_window=lambda n: None, criteria=lambda: enumerate(criteria.values()), filling=lambda n, it: set()
    )

    class _Module(_DummyModelModule):
        @staticmethod
        def get_networks() -> dict[str, object]:
            return {"Net": SimpleNamespace(measure=measure, optimizer=None, _it=1)}

    model = _DummyModel()
    model.module = _Module()
    trainer = _build_trainer(tmp_path, monkeypatch, ["2026_01_01_00_00_00"], model=model)
    trainer.tb = SimpleNamespace(add_scalars=lambda *args, **kwargs: None)
    monkeypatch.setattr(
        DistributedObject,
        "get_measure",
        staticmethod(
            lambda *args, **kwargs: {
                "Net": ({"CE": (1.0, 0.2, 0.2), "Dice": (1.0, 0.9, 0.1)}, {"MAE": (1.0, 5.0, 5.0)})
            }
        ),
    )

    reported = trainer._log("Training", {})

    assert reported == {"CE": 0.2, "Dice": 0.9, "MAE": 5.0}  # what the boards and the description show
    assert trainer._loss_score == {"CE": 0.2, "Dice": pytest.approx(0.1)}  # what selects the checkpoint
    assert trainer._score(reported) == pytest.approx(0.3)
    trainer._loss_score["Dice"] = float("nan")  # as over windows of background alone: later scores have to beat it
    assert trainer._score(reported) is None


def test_the_data_log_draws_the_groups_once_and_the_layers_of_every_model(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from konfai.utils.runtime import DataLog, DistributedObject

    asked = []

    def model(value: float) -> SimpleNamespace:
        def get_layers(inputs, names):
            asked.append(([tuple(tensor.shape) for tensor in inputs], names))
            yield names[0], torch.full((3, 1, 2, 2), value), None

        return SimpleNamespace(get_networks=dict, get_layers=get_layers)

    trainer = _build_trainer(tmp_path, monkeypatch, ["2026_01_01_00_00_00"])
    trainer.model.module, trainer.model_ema, trainer.it = model(1.0), object(), 7
    monkeypatch.setattr(trainer_module, "_ema_network", lambda ema: model(2.0))
    monkeypatch.setattr(DistributedObject, "get_measure", staticmethod(lambda *args, **kwargs: {}))
    trainer.data_log = DataLog.parse(["CT/IMAGES/2", "Head:Conv/IMAGES/1"])
    drawn = []
    trainer.tb = SimpleNamespace(add_images=lambda name, images, it: drawn.append((name, len(images), it)))
    batch = {
        "CT": SimpleNamespace(tensor=torch.rand(3, 1, 2, 2), is_input=True),
        "SEG": SimpleNamespace(tensor=torch.rand(3, 1, 4, 4), is_input=False),
    }

    assert trainer._log("Training", batch) == {}

    assert drawn == [("Training/CT", 2, 7), ("Training/Head.Conv", 1, 7), ("Training/Head.Conv_EMA", 1, 7)]
    assert asked == [([(3, 1, 2, 2)], ["Head.Conv"])] * 2


def test_a_resume_model_that_is_no_checkpoint_is_refused_by_name(tmp_path: Path) -> None:
    run = tmp_path / "Checkpoints" / "RUN"
    run.mkdir(parents=True)
    (run / "resume_latest.pt").touch()
    trainer = Trainer.__new__(Trainer)

    trainer.set_model(tmp_path / "NOPE.pt")
    with pytest.raises(TrainerError, match=r"NOPE\.pt' does not exist"):
        trainer._load()

    trainer.set_model(run)
    with pytest.raises(TrainerError, match="is a directory") as refused:
        trainer._load()
    assert "resume_latest.pt" in str(refused.value)


def test_the_trainer_docstring_names_every_config_key() -> None:
    import inspect

    documented = inspect.getdoc(Trainer) or ""
    keys = [name for name in inspect.signature(Trainer.__init__).parameters if name != "self"]
    assert [key for key in keys if f"{key} (" not in documented] == []
