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

"""The config of a training changed while it runs: losses added, removed and weighted, learning rate, validation
interval. Each test trains a small network through the public API and compares the weights it ends on."""

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from konfai import api
from konfai.metric.measure import MAE
from konfai.trainer import Trainer, TrainerError
from konfai.utils.live_control import LiveControl, merged, parse_answer, settings
from ruamel.yaml import YAML

_NET = """
from pathlib import Path

import torch
from konfai.metric.measure import MSE
from konfai.network import network
from konfai.utils.config import config


class OneRankLoss(MSE):
    def __init__(self) -> None:
        super().__init__()
        if torch.distributed.get_rank() == 1:
            raise MemoryError("the second card is full")


class UnrecordedLoss(MSE):
    # the run's folder takes no file once it is built
    def __init__(self) -> None:
        super().__init__()
        Path(__file__).with_name("Statistics").joinpath("ADDED").chmod(0o555)


class FullLoss(MSE):
    # the card is full at its first batch
    def forward(self, output, *targets):
        if not hasattr(self, "met"):
            self.met = True
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
        return super().forward(output, *targets)


class Negative(MSE):
    def forward(self, output, *targets):
        loss, value = super().forward(output, *targets)
        return loss - 10, value


class ModuleLoss(MSE):
    accepts_init = True
    rewired = None

    def init(self, model, output_group, target_group):
        return output_group


class LiveNet(network.Network):
    def __init__(
        self,
        optimizer: network.OptimizerLoader = network.OptimizerLoader(),
        schedulers: dict[str, network.LRSchedulersLoader] = {"default|ConstantLR": network.LRSchedulersLoader(0)},
        outputs_criterions: dict[str, network.TargetCriterionsLoader] = {"Out": network.TargetCriterionsLoader()},
    ) -> None:
        super().__init__(
            in_channels=1, optimizer=optimizer, schedulers=schedulers, outputs_criterions=outputs_criterions, dim=2
        )
        self.add_module("Conv", torch.nn.Conv2d(1, 4, 3, padding=1))
        self.add_module("Out", torch.nn.Conv2d(4, 1, 1))


@config()
class Body(LiveNet):
    pass


@config()
class Frozen(LiveNet):
    pass


class Pair(network.Network):
    def __init__(self, frozen: Frozen = None, body: Body = None) -> None:
        super().__init__()
        self.add_module("Frozen", frozen, out_branch=[-1])
        self.add_module("Body", body)
"""

_CRITERIA = "Trainer.Model.LiveNet.outputs_criterions.Out.targets_criterions.CT.criterions_loader"
_MAE = {"schedulers": {"Constant": {"nb_step": 0, "value": 1}}}

#: Trains a run named after its first argument: the live requests by iteration, the checkpoint to resume from, the
#: config file to take in place of the test's own, an edit of that one. Returns its weights and what its trainer answered.
Run = Callable[..., tuple[dict[str, torch.Tensor], list[dict[str, Any]]]]


@pytest.fixture
def run(tmp_path: Path, monkeypatch) -> Run:
    sitk = pytest.importorskip("SimpleITK")
    (tmp_path / "LiveNet.py").write_text(_NET, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    draws = np.random.default_rng(0)
    for case in range(4):
        (tmp_path / "Dataset" / f"P{case}").mkdir(parents=True)
        for group in ("MR", "CT"):
            image = sitk.GetImageFromArray(draws.random((2, 8, 8), dtype=np.float32))
            sitk.WriteImage(image, str(tmp_path / "Dataset" / f"P{case}" / f"{group}.mha"))

    def train(
        name: str,
        live: dict[int, dict] | None = None,
        resume: Path | None = None,
        cpu: int = 1,
        source: Path | None = None,
        **edits: Any,
    ):
        group = {"transforms": "None", "patch_transforms": "None"}
        config: dict[str, Any] = {
            "Model": {
                "classpath": "LiveNet:LiveNet",
                "LiveNet": {
                    "outputs_criterions": {
                        "Out": {
                            "targets_criterions": {
                                "CT": {"criterions_loader": edits.pop("criteria", None) or {"MAE": _MAE}}
                            }
                        }
                    },
                    "optimizer": {"name": "AdamW", "lr": 0.01},
                },
            },
            "Dataset": {
                "groups_src": {
                    "MR": {"groups_dest": {"MR": {**group, "is_input": True}}},
                    "CT": {"groups_dest": {"CT": {**group, "is_input": False}}},
                },
                "augmentations": "None",
                "Patch": {"patch_size": [1, 8, 8]},
                "shuffle": False,
                "dataset_filenames": [f"{tmp_path / 'Dataset'}:a:mha"],
                "batch_size": 2,
                "validation": "None",
            },
            "train_name": name,
            "manual_seed": 0,
            "epochs": 2,
            "save_checkpoint_mode": "ALL",
            **edits,
        }
        asked = iter(sorted((live or {}).items()))
        due = [next(asked, None)]
        its = iter(range(1 if resume is None else torch.load(resume, weights_only=False)["it"] + 1, 1000))

        def take(self: LiveControl) -> dict[str, Any] | None:
            if due[0] is None or next(its) != due[0][0]:
                return None
            request, due[0] = due[0][1], next(asked, None)
            self.revision += 1
            return request

        if live:
            monkeypatch.setattr(LiveControl, "take", take)
        log = tmp_path / "Statistics" / name / "log_0.txt"
        before = len(log.read_text()) if log.exists() else 0
        api.train(
            source or {"Trainer": config},
            resume=resume is not None,
            model=resume,
            cpu=cpu,
            quiet=True,
            overwrite=True,
            checkpoints_dir=tmp_path / "Checkpoints",
            statistics_dir=tmp_path / "Statistics",
        )
        latest = torch.load(tmp_path / "Checkpoints" / name / "resume_latest.pt", weights_only=False)
        lines = log.read_text()[before:].splitlines()
        weights = {
            f"{kind}.{network}.{key}": value
            for kind in ("Model", "Model_EMA")
            for network, held in latest.get(kind, {}).items()
            for key, value in held.items()
        }
        return weights, [answer for line in lines if (answer := parse_answer(line)) is not None]

    return train


def _record(tmp_path: Path, name: str) -> dict[str, Any]:
    (record,) = (tmp_path / "Statistics" / name).glob("*.yml")
    return YAML(typ="safe").load(record.read_text(encoding="utf-8"))


def _same(ours: dict[str, torch.Tensor], theirs: dict[str, torch.Tensor]) -> bool:
    return all(torch.equal(ours[name], theirs[name]) for name in theirs)


def _set(**values: Any) -> dict[str, Any]:
    return {"set_parameters": {f"{_CRITERIA}.{name.replace('__', '.')}": value for name, value in values.items()}}


def test_a_loss_added_live_trains_as_one_the_config_starts_there(run: Run, tmp_path: Path) -> None:
    declared, _ = run("DECLARED", criteria={"MAE": _MAE, "MSE": {"start": 3}})
    added, (answer,) = run("ADDED", {3: _set(MSE={})})
    alone, _ = run("ALONE")

    assert answer["refused"] is None and [change["key"] for change in answer["changes"]] == [f"{_CRITERIA}.MSE"]
    assert _same(added, declared) and not _same(added, alone)
    # The record holds the loss as bound, defaults included, and the event that added it.
    record = _record(tmp_path, "ADDED")
    assert record["Interventions"] == [{"it": 3, "key": f"{_CRITERIA}.MSE", "from": None, "to": {}, "revision": 1}]
    block = record["Trainer"]["Model"]["LiveNet"]["outputs_criterions"]["Out"]["targets_criterions"]["CT"]
    assert block["criterions_loader"]["MSE"]["schedulers"]["Constant"]["value"] == 1


def test_a_loss_removed_or_weighed_live_trains_as_one_the_config_stops_or_weighs_there(run: Run) -> None:
    both = {"MAE": _MAE, "MSE": {}}
    stopped, _ = run("STOPPED", criteria={"MAE": _MAE, "MSE": {"stop": 2}})
    removed, _ = run("REMOVED", {3: _set(MSE=None)}, criteria=both)
    silenced, _ = run("SILENCED", {3: _set(MSE__schedulers__Constant__value=0)}, criteria=both)

    assert _same(removed, stopped)
    assert _same(silenced, stopped)


def _checkpoints(tmp_path: Path, name: str) -> dict[int, dict[str, Any]]:
    """The dated checkpoints of a run, by iteration."""
    states = [torch.load(path, weights_only=False) for path in (tmp_path / "Checkpoints" / name).glob("2*.pt")]
    return {state["it"]: state for state in states}


@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize("ema_decay", [0, 0.5])
def test_a_resume_trains_under_the_changes_its_checkpoint_was_trained_under(
    run: Run, tmp_path: Path, ema_decay: float, record: bool
) -> None:
    """The changes up to the checkpoint are made again; those after it, on the branch left behind, are not, or are
    undone in the run's own record."""
    live = {
        2: _set(MSE={"start": 1}, MAE__schedulers__Constant__value=0.25) | {"lr": 0.05},
        3: {"it_validation": 3},
    }
    later = {7: _set(MSE__schedulers__Constant__value=50), 8: _set(MAE=None)}
    continuous, _ = run("RUN", live, epochs=3, ema_decay=ema_decay)
    run("RUN", live | later, epochs=2, ema_decay=ema_decay)
    saves = {torch.load(p, weights_only=False)["it"]: p for p in (tmp_path / "Checkpoints" / "RUN").glob("2*.pt")}

    source = None
    if record:
        (source,) = (tmp_path / "Statistics" / "RUN").glob("*.yml")
        source.write_text(source.read_text().replace("epochs: 2", "epochs: 3"))
    resumed, _ = run("RUN", resume=saves[4], source=source, epochs=3, ema_decay=ema_decay)

    assert _same(resumed, continuous)
    recorded = _record(tmp_path, "RUN")
    assert [event["it"] for event in recorded["Interventions"]] == [2, 2, 2, 3]
    assert recorded["Trainer"]["it_validation"] == 3
    assert recorded["Trainer"]["Model"]["LiveNet"]["optimizer"]["lr"] == 0.05


def test_a_resume_that_fails_leaves_its_run_as_it_was(run: Run, tmp_path: Path) -> None:
    """A config whose losses the changes do not fit is refused; the first one resumes the run after it."""
    both, live = {"MAE": _MAE, "MSE": {}}, {2: _set(MSE__schedulers__Constant__value=5)}
    continuous, _ = run("RUN", live, criteria=both, epochs=3)
    run("RUN", live, criteria=both)
    checkpoint = tmp_path / "Checkpoints" / "RUN" / "resume_latest.pt"
    before = _record(tmp_path, "RUN")

    with pytest.raises(Exception, match="no block"):
        run("RUN", resume=checkpoint, epochs=3)
    assert _record(tmp_path, "RUN") == before
    assert _same(run("RUN", resume=checkpoint, criteria=both, epochs=3)[0], continuous)


def test_a_run_started_from_the_record_of_another_keeps_its_own_values(run: Run, tmp_path: Path) -> None:
    run("OLD", {2: _set(MSE={"schedulers": {"Constant": {"value": 50}}})})
    (record,) = (tmp_path / "Statistics" / "OLD").glob("*.yml")
    text = record.read_text().replace("OLD", "NEW").replace("value: 50", "value: 1", 1)
    source = tmp_path / "Mine.yml"
    source.write_text(text.replace("epochs: 2", "epochs: 3"))
    continuous, _ = run("NEW", source=source)
    source.write_text(text)
    run("NEW", source=source)
    source.write_text(text.replace("epochs: 2", "epochs: 3"))

    resumed, _ = run("NEW", resume=tmp_path / "Checkpoints" / "NEW" / "resume_latest.pt", source=source)

    assert _same(resumed, continuous)


@pytest.mark.slow
@pytest.mark.skipif(os.name == "nt", reason="several ranks need a process group")
@pytest.mark.parametrize(
    ("loss", "declared", "refused"),
    [
        ("MSE", {"MSE": {"start": 20}}, ""),
        ("LiveNet:OneRankLoss", {}, "the second card is full"),
        ("LiveNet:UnrecordedLoss", {}, "Permission denied"),
    ],
)
def test_every_rank_takes_a_loss_or_none_does(
    run: Run, tmp_path: Path, loss: str, declared: dict, refused: str
) -> None:
    """Rank 0 reads the request and every rank builds the loss, or none trains on it: the ranks end on the weights of
    the run that declared it."""
    expected, _ = run("DECLARED", criteria={"MAE": _MAE, **declared}, epochs=12, cpu=2)
    run("ADDED", epochs=1, cpu=2)
    request = {"revision": 1, "set_parameters": {f"{_CRITERIA}.{loss}": {}}}
    (tmp_path / "Statistics" / "ADDED" / "control.json").write_text(json.dumps(request), encoding="utf-8")
    checkpoint = tmp_path / "Checkpoints" / "ADDED" / "resume_latest.pt"

    try:
        added, (answer,) = run("ADDED", resume=checkpoint, epochs=12, cpu=2)
    finally:
        (tmp_path / "Statistics" / "ADDED").chmod(0o755)

    assert answer["it"] == 20
    assert refused in (answer["refused"] or "") and bool(answer["changes"]) != bool(refused)
    assert _same(added, expected)


@pytest.mark.parametrize(
    ("request_", "why"),
    [
        (_set(MSE={"strat": 3}), "strat"),
        (_set(NoSuchLoss={}), "NoSuchLoss"),
        (_set(MSE=None), "nothing to remove"),
        (_set(MAE=None), "no training loss"),
        (_set(MAE__is_loss=False), "no training loss"),
        ({"set_parameters": {"Trainer.Dataset.batch_size": 4}}, "not a live setting"),
        ({"set_parameters": {"Trainer.Model.Other.optimizer.lr": 0.1}}, "not a live setting"),
        (_set(MSE={}) | {"lr": 0}, "must be positive"),
        ({"set_parameters": {"Trainer.Model.LiveNet.optimizer.lr": None}}, "must be positive, not None"),
        ({"lr": float("inf")}, "must be positive, not inf"),
        ({"set_parameters": {_CRITERIA.replace("CT", "SEG"): {"MSE": {}}}}, "no block"),
        ({"set_parameters": {_CRITERIA.replace(".CT.criterions_loader", ".SEG"): {"criterions_loader": {}}}}, "SEG"),
    ],
)
def test_a_request_that_cannot_be_met_changes_nothing_and_says_why(
    run: Run, tmp_path: Path, request_: dict, why: str
) -> None:
    untouched, _ = run("UNTOUCHED")
    refused, (answer,) = run("REFUSED", {2: request_})

    assert why in answer["refused"] and answer["changes"] == []
    assert _same(refused, untouched)
    expected = _record(tmp_path, "UNTOUCHED")
    expected["Trainer"]["train_name"] = "REFUSED"
    assert _record(tmp_path, "REFUSED") == expected


def test_a_refused_role_leaves_the_loss_training(run: Run) -> None:
    """SSIM computes a gradient by its role alone: refused, the change must not reach the loss under way."""
    untouched, _ = run("UNTOUCHED", criteria={"SSIM": {"is_loss": True}})
    refused, (answer,) = run("REFUSED", {2: _set(SSIM__is_loss=False)}, criteria={"SSIM": {"is_loss": True}})

    assert "no training loss" in answer["refused"] and _same(refused, untouched)


def test_a_network_without_criteria_leaves_the_others_theirs(run: Run) -> None:
    out = {"Body:Out": {"targets_criterions": {"CT": {"criterions_loader": {"MAE": _MAE}}}}}
    none = {"optimizer": "None", "schedulers": "None", "outputs_criterions": "None"}
    model = {"classpath": "LiveNet:Pair", "Pair": {"Body": {"outputs_criterions": out}, "Frozen": none}}
    key = "Trainer.Model.Pair.Body.outputs_criterions.Body:Out.targets_criterions.CT.criterions_loader.MSE"

    _, (answer,) = run("RUN", {2: {"set_parameters": {key: {}}}}, Model=model)

    assert answer["refused"] is None and answer["changes"][0]["key"] == key


def test_a_monitored_metric_cannot_be_removed(run: Run) -> None:
    # the second one would take the name of the first
    metric = {"MAE": _MAE, "MSE": {"is_loss": False}, "MSE#2": {"is_loss": False, "reduction": "sum"}}
    stopping = {"monitor": ["Out:CT:MSE"], "patience": 5}
    _, answers = run(
        "RUN", {2: _set(MSE=None), 3: _set(MAE={"reduction": "sum"})}, criteria=metric, EarlyStopping=stopping
    )

    assert "monitors ['Out:CT:MSE']" in answers[0]["refused"]
    assert answers[1]["refused"] is None


def test_a_criterion_that_adds_a_module_stays_as_the_run_started_with_it(run: Run) -> None:
    changes = [{"LiveNet:ModuleLoss": None}, {"LiveNet:ModuleLoss__reduction": "sum"}, {"MAE": None}]
    _, answers = run(
        "RUN",
        {2 + n: _set(**change) for n, change in enumerate(changes)},
        criteria={"MAE": _MAE, "LiveNet:ModuleLoss": {"is_loss": True}},
    )

    assert ["adds a module" in str(answer["refused"]) for answer in answers] == [True, True, False]
    assert answers[2]["changes"]


def test_a_criterion_is_built_again_only_when_its_own_arguments_change(run: Run, monkeypatch) -> None:
    built = []
    build = MAE.__init__
    monkeypatch.setattr(
        MAE, "__init__", lambda self, *args, **kwargs: (built.append(1), build(self, *args, **kwargs))[0]
    )

    run("WEIGHED", {2: _set(MAE__schedulers__Constant__value=3, MSE={})})
    assert len(built) == 1
    run("REDUCED", {2: _set(MAE__reduction="sum")})
    assert len(built) == 3


_LATE, _ENDED = {"MAE": _MAE, "MSE": {"start": 6}}, {"MAE": _MAE, "MSE": {"stop": 5}}


@pytest.mark.parametrize(
    ("live", "criteria", "it_validation"),
    [
        ({5: _set(MSE={}) | {"lr": 1e-4}}, None, 4),
        ({5: _set(MAE={"reduction": "sum"})}, None, 1),
        ({}, _LATE, 1),
        ({}, _ENDED, 4),
    ],
)
def test_the_best_checkpoint_is_looked_for_again_when_the_losses_change(
    run: Run, tmp_path: Path, monkeypatch, live: dict, criteria: dict | None, it_validation: int
) -> None:
    """Scores of other losses do not compare: the best before the change stays, beside the best after it. The change
    comes while the checkpoint before it is written, and in the middle of a window."""
    save = torch.save
    monkeypatch.setattr(torch, "save", lambda *args, **kwargs: (time.sleep(0.1), save(*args, **kwargs)))
    for mode in ("ALL", "BEST"):
        run(mode, live, epochs=5, save_checkpoint_mode=mode, it_validation=it_validation, criteria=criteria)

    best: dict[str, tuple[float, int]] = {}
    for it, state in _checkpoints(tmp_path, "ALL").items():
        scored = json.dumps(state["scored"])
        best[scored] = min(best.get(scored, (np.inf, it)), (state["loss"], it))
    assert len(best) == 2 and all(np.isfinite(loss) for loss, _ in best.values())
    assert sorted(_checkpoints(tmp_path, "BEST")) == sorted(it for _, it in best.values())


def test_a_window_a_loss_has_not_filled_is_not_scored(run: Run, tmp_path: Path) -> None:
    run("RUN", {5: _set(MSE={"start": 7})}, epochs=3, it_validation=4)

    assert [np.isfinite(state["loss"]) for _, state in sorted(_checkpoints(tmp_path, "RUN").items())] == [1, 0, 1]


@pytest.mark.parametrize(
    ("criteria", "live", "monitor"),
    [
        ({"MAE": _MAE}, {5: _set(MSE={})}, None),
        ({"MAE": _MAE | {"start": 3}}, {}, None),
        (_LATE, {}, None),
        (_LATE, {}, ["Out:CT:MAE", "Out:CT:MSE"]),
        # it lowers the score: without it, no score would be a better one
        ({"MAE": _MAE, "LiveNet:Negative": {"stop": 5}}, {}, None),
    ],
)
def test_early_stopping_and_the_plateau_start_over_when_a_loss_starts_or_ends(
    run: Run, tmp_path: Path, criteria: dict, live: dict, monitor: list[str] | None
) -> None:
    """The sum of the losses jumps there: neither takes the jump for a training that stopped improving."""
    out = {"Out": {"targets_criterions": {"CT": {"criterions_loader": criteria}}}}
    plateau = {"ReduceLROnPlateau": {"nb_step": 0, "patience": 14}}
    net = {"outputs_criterions": out, "optimizer": {"name": "AdamW", "lr": 0.001}, "schedulers": plateau}
    run(
        "RUN",
        live,
        Model={"classpath": "LiveNet:LiveNet", "LiveNet": net},
        epochs=5,
        it_lr_update=1,
        it_validation=1,
        EarlyStopping={"patience": 6, "monitor": monitor},
    )

    last = _checkpoints(tmp_path, "RUN")[20]
    assert last["LiveNet_optimizer_state_dict"]["param_groups"][0]["lr"] == 0.001


def test_a_monitored_name_nothing_measures_is_refused_before_the_training(run: Run, tmp_path: Path) -> None:
    with pytest.raises(TrainerError, match=r"Out:CT:Dice[^\n]*\n.*Out:CT:MAE"):
        run("RUN", EarlyStopping={"monitor": ["Out:CT:MAE", "Out:CT:Dice"]})
    assert not list((tmp_path / "Checkpoints").rglob("*.pt"))


def test_a_card_a_new_loss_fills_restarts_the_run_where_it_was(run: Run, tmp_path: Path, monkeypatch) -> None:
    """A free patch axis is planned again on the smaller patch, and the run goes on from its epoch with the loss."""
    process = Trainer.run_process

    def free_axis(self: Trainer, *args: Any) -> None:
        self._vram_patch_template = [1, 8, 8]
        process(self, *args)

    monkeypatch.setattr(Trainer, "run_process", free_axis)
    monkeypatch.setattr(Trainer, "_presize_free_axes", lambda self: False)
    monkeypatch.setattr(Trainer, "_shrunken_patch", lambda self, *_: [1, 8, 8])
    monkeypatch.setattr(Trainer, "_adopt_patch_candidate", lambda self, *_: None)

    run("RUN", {6: _set(**{"LiveNet:FullLoss": {}})}, epochs=3)

    # out of memory in the second of its epochs, which starts again: four iterations each
    assert max(_checkpoints(tmp_path, "RUN")) == 6 + 2 * 4
    assert [event["it"] for event in _record(tmp_path, "RUN")["Interventions"]] == [6]


def test_a_request_not_answered_yet_travels_on_in_the_next() -> None:
    rate, loss = "Trainer.Model.UNet.optimizer.lr", "Trainer.Model.UNet.outputs_criterions.Out"
    older = {"revision": 3, "source": ["me", "now"], "stop_after_epoch": True, "set_parameters": {rate: 0.1, loss: {}}}

    assert merged(older, {"lr": 0.5}) == {"stop_after_epoch": True, "lr": 0.5, "set_parameters": {loss: {}}}
    assert merged({"lr": 0.5}, {"set_parameters": {rate: 0.1}}) == {"lr": 0.5, "set_parameters": {rate: 0.1}}
    assert merged({"set_parameters": {rate: 0.1}}, {"lr": 0.5}) == {"lr": 0.5}
    # a block set again comes without what was set in the one it replaces
    inside = {"set_parameters": {loss: {}, f"{loss}.start": 1}}
    assert merged(inside, {"set_parameters": {loss: {"start": 2}}}) == {"set_parameters": {loss: {"start": 2}}}
    # a key set again comes last, after what the older request made around it
    again = merged(older, {"set_parameters": {rate: 0.2}})["set_parameters"]
    assert list(again.items()) == [(loss, {}), (rate, 0.2)]


def test_the_settings_of_a_config_are_the_paths_a_request_takes() -> None:
    criterion = {"schedulers": {"Constant": {"value": 1}}}
    loader = {"targets_criterions": {"SEG": {"criterions_loader": {"Dice": criterion, "regression.MSE": {}}}}}
    network = {"optimizer": {"name": "AdamW", "lr": 0.1}, "outputs_criterions": {"Head:Softmax": loader}}
    config = {"Trainer": {"it_validation": 5, "epochs": 3, "Model": {"classpath": "Gan", "Gan": {"G": network}}}}

    criteria = "Trainer.Model.Gan.G.outputs_criterions.Head:Softmax.targets_criterions.SEG.criterions_loader"
    assert dict(settings(config)) == {
        "Trainer.it_validation": 5,
        "Trainer.Model.Gan.G.optimizer.lr": 0.1,
        f"{criteria}.Dice": criterion,
        f"{criteria}.regression%2EMSE": {},
    }
