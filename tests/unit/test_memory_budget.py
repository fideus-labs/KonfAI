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

"""Tests for the memory-budget chooser: it derives ``use_cache`` from a declared RAM budget,
estimates the dataset size from headers alone, and (for ``"auto"``) reads the cgroup limit rather
than the host so a container/SLURM job is not OOM-killed."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from konfai.data.augmentation import DataAugmentationsList
from konfai.data.data_manager import (
    DataMetric,
    DataPrediction,
    DataTrain,
    GroupMetric,
    GroupTransformMetric,
)
from konfai.data.patching import CASE_ELEMENT_BYTES
from konfai.utils import budget, runtime
from konfai.utils.budget import (
    AUTO_MEMORY_SAFETY_FRACTION,
    BUDGET_SHARES,
    parse_memory_budget_bytes,
    set_per_rank_budget,
)
from konfai.utils.dataset import Dataset
from konfai.utils.errors import ConfigError, KonfAIWarning

# --------------------------------------------------------------------------------------
# Budget parsing: a bare number is GiB, a string carries its own unit
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (24, 24 * 2**30),  # bare number => GiB
        (24.0, 24 * 2**30),
        ("24GB", 24 * 10**9),  # decimal
        ("32GiB", 32 * 2**30),  # binary
        ("512mb", 512 * 10**6),  # case-insensitive
        ("32 GiB", 32 * 2**30),  # optional space
        ("4096b", 4096),  # explicit bytes
        ("24", 24 * 2**30),  # unitless string (YAML face of a bare number) is GiB
    ],
)
def testparse_memory_budget_bytes(value: str | float, expected: int) -> None:
    assert parse_memory_budget_bytes(value) == expected


@pytest.mark.parametrize("value", ["twelve", "24 gigabytes", "GB", ""])
def test_parse_memory_budget_bytes_rejects_garbage(value: str) -> None:
    with pytest.raises(ConfigError):
        parse_memory_budget_bytes(value)


@pytest.mark.parametrize("value", [8_000_000_000, 8e9, "8000000000", " 8000000000 ", 2**20 + 1])
def test_a_bare_number_above_one_pib_is_refused(value: str | float) -> None:
    """A bare number is GiB, so a byte count written without its unit would bind a multi-PiB budget."""
    with pytest.raises(ConfigError, match="bare number is in GiB") as refusal:
        parse_memory_budget_bytes(value)
    spelling = f"{int(float(value))}b"
    assert f"'{spelling}'" in str(refusal.value)
    assert parse_memory_budget_bytes(spelling) == int(float(value))


# --------------------------------------------------------------------------------------
# THE CGROUP TRAP: "auto" must see the cgroup ceiling, not the host's RAM
# --------------------------------------------------------------------------------------


def _fake_cgroup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, own: str, *, v1: bool = False) -> Path:
    """A cgroup tree under tmp_path whose /proc/self/cgroup names ``own``; returns the process's cgroup dir."""
    root = tmp_path / "cgroup"
    proc = tmp_path / "proc_self_cgroup"
    if v1:
        proc.write_text(f"3:memory:{own}\n1:cpu:{own}\n")
        base = root / "memory"
    else:
        proc.write_text(f"0::{own}\n")
        base = root
    leaf = base / own.lstrip("/")
    leaf.mkdir(parents=True)
    monkeypatch.setattr(budget, "_CGROUP_ROOT", str(root))
    monkeypatch.setattr(budget, "_PROC_SELF_CGROUP", str(proc))
    for key in ("SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        monkeypatch.delenv(key, raising=False)
    return leaf


def _fake_host_available(monkeypatch: pytest.MonkeyPatch, num_bytes: int) -> None:
    monkeypatch.setattr(budget.psutil, "virtual_memory", lambda: SimpleNamespace(available=num_bytes))


def test_auto_respects_cgroup_limit_not_host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # The headline: cgroup grants 8 GB while psutil sees a 512 GB host (docker run: the process
    # sits at the mount root).
    leaf = _fake_cgroup(monkeypatch, tmp_path, "/")
    (leaf / "memory.max").write_text("8000000000")
    _fake_host_available(monkeypatch, 512 * 2**30)

    assert budget.available_memory_bytes() == (8_000_000_000, "cgroup limit")


def test_the_cgroup_is_the_process_s_own_not_the_mount_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Outside `docker run` the process lives deep in the hierarchy (a SLURM step, a user slice)
    and the mount root has no memory.max at all: the bound is the tightest ancestor's, minus what
    the process's own cgroup already holds."""
    leaf = _fake_cgroup(monkeypatch, tmp_path, "/system.slice/slurmstepd.scope/job_42/step_0/user/task_0")
    job = leaf.parents[2]  # job_42
    (job / "memory.max").write_text("32000000000\n")  # --mem=32G
    (leaf.parent / "memory.max").write_text("max\n")
    (leaf / "memory.max").write_text("max\n")
    (leaf / "memory.stat").write_text("anon 1500000000\nfile 0\nkernel 500000000\n")  # already resident
    _fake_host_available(monkeypatch, 512 * 2**30)

    assert budget.available_memory_bytes() == (30_000_000_000, "cgroup limit")


def test_the_page_cache_is_not_held_memory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A step that has streamed a cohort has a memory.current near its ceiling, almost all of it
    page cache the kernel drops under pressure: the budget subtracts anon + kernel, not current."""
    leaf = _fake_cgroup(monkeypatch, tmp_path, "/docker/abc")
    (leaf / "memory.max").write_text("50000000000\n")
    (leaf / "memory.current").write_text("49000000000\n")
    (leaf / "memory.stat").write_text("anon 9000000000\nfile 39000000000\nkernel 1000000000\nshmem 0\n")
    _fake_host_available(monkeypatch, 512 * 2**30)

    assert budget.available_memory_bytes() == (40_000_000_000, "cgroup limit")


def test_a_kernel_that_does_not_count_its_own_memory_still_says_what_is_held(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Linux before 5.18 writes no ``kernel`` line in memory.stat."""
    leaf = _fake_cgroup(monkeypatch, tmp_path, "/docker/abc")
    (leaf / "memory.max").write_text("50000000000\n")
    (leaf / "memory.stat").write_text("anon 9000000000\nfile 39000000000\nshmem 0\n")
    _fake_host_available(monkeypatch, 512 * 2**30)

    assert budget.available_memory_bytes() == (41_000_000_000, "cgroup limit")


def test_cgroup_v1_holds_rss_not_the_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    leaf = _fake_cgroup(monkeypatch, tmp_path, "/docker/abc", v1=True)
    (leaf / "memory.limit_in_bytes").write_text("8000000000\n")
    (leaf / "memory.usage_in_bytes").write_text("7900000000\n")
    (leaf / "memory.stat").write_text("cache 6900000000\nrss 1000000000\nmapped_file 0\n")
    _fake_host_available(monkeypatch, 512 * 2**30)

    assert budget.available_memory_bytes() == (7_000_000_000, "cgroup limit")


def test_cgroup_v2_max_falls_back_to_host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    leaf = _fake_cgroup(monkeypatch, tmp_path, "/user.slice/app.scope")
    (leaf / "memory.max").write_text("max\n")
    _fake_host_available(monkeypatch, 64 * 2**30)

    assert budget.available_memory_bytes() == (64 * 2**30, "host available RAM")


def test_cgroup_v1_limit_is_read_when_v2_absent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    leaf = _fake_cgroup(monkeypatch, tmp_path, "/docker/abc", v1=True)
    (leaf / "memory.limit_in_bytes").write_text("8000000000\n")
    _fake_host_available(monkeypatch, 512 * 2**30)

    assert budget.available_memory_bytes() == (8_000_000_000, "cgroup limit")


def test_cgroup_v1_sentinel_reads_as_unlimited(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    leaf = _fake_cgroup(monkeypatch, tmp_path, "/", v1=True)
    (leaf / "memory.limit_in_bytes").write_text(str(2**63))  # the near-INT64_MAX "no limit" sentinel
    _fake_host_available(monkeypatch, 64 * 2**30)

    assert budget.available_memory_bytes() == (64 * 2**30, "host available RAM")


def test_no_cgroup_falls_back_to_host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(budget, "_PROC_SELF_CGROUP", str(tmp_path / "nonexistent"))
    for key in ("SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU"):
        monkeypatch.delenv(key, raising=False)
    _fake_host_available(monkeypatch, 42 * 2**30)

    assert budget.available_memory_bytes() == (42 * 2**30, "host available RAM")


def test_a_slurm_grant_bounds_the_budget_when_no_cgroup_enforces_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(budget, "_PROC_SELF_CGROUP", str(tmp_path / "nonexistent"))
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "32000")  # MB
    monkeypatch.delenv("SLURM_MEM_PER_CPU", raising=False)
    _fake_host_available(monkeypatch, 512 * 2**30)
    monkeypatch.setattr(budget, "held_bytes", lambda: 2**30)  # the grant is a total: what is held comes off

    assert budget.available_memory_bytes() == (32000 * 2**20 - 2**30, "SLURM memory grant")


def test_a_slurm_grant_of_zero_means_the_whole_node(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(budget, "_PROC_SELF_CGROUP", str(tmp_path / "nonexistent"))
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "0")  # --mem=0
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "0")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    _fake_host_available(monkeypatch, 512 * 2**30)

    assert budget.available_memory_bytes() == (512 * 2**30, "host available RAM")


def test_a_slurm_per_cpu_grant_is_multiplied_by_the_task_cpus(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(budget, "_PROC_SELF_CGROUP", str(tmp_path / "nonexistent"))
    monkeypatch.delenv("SLURM_MEM_PER_NODE", raising=False)
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "4000")  # MB
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "64")  # the task's cpus win over the node's
    _fake_host_available(monkeypatch, 512 * 2**30)
    monkeypatch.setattr(budget, "held_bytes", lambda: 0)

    assert budget.available_memory_bytes() == (4000 * 8 * 2**20, "SLURM memory grant")


# --------------------------------------------------------------------------------------
# The chooser: derive use_cache from the budget vs the estimated dataset size
# --------------------------------------------------------------------------------------

# Two source groups, four cases each, a [1, 8, 8, 8] volume per case:
#   8 volumes x 512 elements x 4 bytes = 16384 bytes.
_GROUP_SHAPE = [1, 8, 8, 8]
_CASES = ["case_a", "case_b", "case_c", "case_d"]
_DATASET_BYTES = 2 * len(_CASES) * 512 * CASE_ELEMENT_BYTES


def _make_train(memory_budget: str | float | None) -> DataTrain:
    """A DataTrain with an injected, header-free prepared dataset (no disk, no config file)."""
    data = DataTrain(augmentations=None, memory_budget=memory_budget)
    managers = {
        group: [
            SimpleNamespace(
                base_shape=list(_GROUP_SHAPE), landed_channels=_GROUP_SHAPE[0], spatial_shape=list(_GROUP_SHAPE[1:])
            )
            for _ in _CASES
        ]
        for group in ("CT", "SEG")
    }
    data._managers = managers  # type: ignore[assignment]
    data._validation_managers = {}
    data.case_names = list(_CASES)
    data._validation_names = []
    return data


def test_estimate_matches_known_fixture() -> None:
    assert _make_train(None)._estimate_bytes()[1] == _DATASET_BYTES


def test_estimate_counts_one_copy_per_augmentation_draw() -> None:
    """A cached case holds its base tensor plus one per draw, so the estimate must multiply by them.

    Counting the base tensor alone under-reports the cache by the augmentation count: the budget
    then picks CACHE for a dataset several times too big for it and the run is OOM-killed anyway.
    """
    data = DataTrain(
        augmentations={"Aug_0": DataAugmentationsList(nb=4, data_augmentations={})},
        memory_budget=None,
        validation=None,
    )
    managers = {
        group: [
            SimpleNamespace(
                base_shape=list(_GROUP_SHAPE), landed_channels=_GROUP_SHAPE[0], spatial_shape=list(_GROUP_SHAPE[1:])
            )
            for _ in _CASES
        ]
        for group in ("CT", "SEG")
    }
    data._managers = managers  # type: ignore[assignment]
    data._validation_managers = {}
    data.case_names = list(_CASES)
    data._validation_names = []

    # 1 base copy + 4 draws.
    assert data._estimate_bytes()[1] == 5 * _DATASET_BYTES


def test_budget_larger_than_dataset_caches() -> None:
    data = _make_train(f"{_DATASET_BYTES + 1}b")
    data._resolve_cache_regime(world_size=1)
    assert data.use_cache is True
    assert data.resolved_num_workers == 0  # caching preloads up front, so no loader workers


def test_budget_smaller_than_dataset_does_not_cache() -> None:
    data = _make_train(f"{_DATASET_BYTES - 1}b")
    data._resolve_cache_regime(world_size=1)
    assert data.use_cache is False
    assert data.resolved_num_workers > 0  # the streaming/buffer path spins workers up


def test_none_budget_means_auto_for_training(monkeypatch: pytest.MonkeyPatch) -> None:
    # No key declared -> "auto": the tiny dataset fits the detected memory, so training caches; on
    # a node too small for it, the same absent key streams instead of blowing past the RAM.
    roomy = _make_train(None)
    monkeypatch.setattr(budget, "available_memory_bytes", lambda held=None: (_DATASET_BYTES * 10, "host"))
    roomy._resolve_cache_regime(world_size=1)
    assert roomy.use_cache is True

    tight = _make_train(None)
    monkeypatch.setattr(
        budget,
        "available_memory_bytes",
        lambda held=None: (int(_DATASET_BYTES / AUTO_MEMORY_SAFETY_FRACTION) - 1, "cgroup limit"),
    )
    tight._resolve_cache_regime(world_size=1)
    assert tight.use_cache is False


def test_one_pass_workflows_never_cache_whatever_the_budget() -> None:
    # Prediction AND evaluation read each case exactly once: a cache is never re-read, so even a
    # budget the dataset comfortably fits keeps them on the stream/buffer path.
    for data in (
        DataPrediction(augmentations=None, memory_budget=f"{_DATASET_BYTES * 100}b"),
        DataMetric(memory_budget=f"{_DATASET_BYTES * 100}b"),
    ):
        data._managers = {"CT": [SimpleNamespace(base_shape=[1, 2, 2, 2], landed_channels=1, spatial_shape=[2, 2, 2])]}  # type: ignore[assignment]
        data._validation_managers = {}
        data.case_names = ["case_a"]
        data._validation_names = []
        data._resolve_cache_regime(world_size=1)
        assert data.use_cache is False, type(data).__name__


def test_budget_is_per_rank_so_world_size_flips_the_decision() -> None:
    # A budget of half the dataset: it never fits on one rank, but does once sharded across four.
    half = f"{_DATASET_BYTES // 2}b"

    single = _make_train(half)
    single._resolve_cache_regime(world_size=1)
    assert single.use_cache is False

    sharded = _make_train(half)
    sharded._resolve_cache_regime(world_size=4)
    assert sharded.use_cache is True


def test_an_auto_budget_is_split_across_one_node_not_the_whole_cluster(monkeypatch: pytest.MonkeyPatch) -> None:
    """Four nodes of four GPUs each: a rank shares its RAM with three others, not fifteen.

    Dividing the node by the global world size makes every rank believe it has a sixteenth of one
    node, and the chooser then declines a cache that fits four times over.
    """
    # A node that offers half the dataset: a rank's sixteenth fits its quarter of that four times
    # over, while a sixteenth of it would be half of what the rank has to hold.
    node = _DATASET_BYTES / (2 * AUTO_MEMORY_SAFETY_FRACTION)
    monkeypatch.setattr(budget, "available_memory_bytes", lambda held=None: (node, "host"))
    monkeypatch.setenv("KONFAI_LOCAL_RANKS", "4")

    data = _make_train(None)
    data._resolve_cache_regime(world_size=16)

    assert data.use_cache is True


# --------------------------------------------------------------------------------------
# The evaluation auto-patch: an AUTO budget is a NODE budget, split across the local ranks
# --------------------------------------------------------------------------------------


def _metric_sizing_budget(
    monkeypatch: pytest.MonkeyPatch, memory_budget: str | float | None, local_ranks: str | None
) -> float:
    """Drive DataMetric._maybe_auto_patch over a fake one-case dataset and capture the budget it
    actually hands to resolve_patch."""
    data = DataMetric(memory_budget=memory_budget)
    data.datasets = {
        "f": SimpleNamespace(get_infos=lambda group, name: ([1, 64, 64, 64], None)),
    }
    monkeypatch.setattr(budget, "available_memory_bytes", lambda held=None: (100 * 2**30, "host"))
    captured: dict[str, float] = {}

    def capture(template, shape, channels, element_bytes, budget, **kwargs):
        captured["budget"] = budget
        return list(shape)  # "fits whole": the sizing exits without installing a patch

    monkeypatch.setattr("konfai.data.data_manager.sources.resolve_patch", capture)
    if local_ranks is None:
        monkeypatch.delenv("KONFAI_LOCAL_RANKS", raising=False)
    else:
        monkeypatch.setenv("KONFAI_LOCAL_RANKS", local_ranks)
    data._maybe_auto_patch(["case"], {"CT": {"f": ["case"]}})
    return captured["budget"]


def _metric_sizing(shape: list[int], budget_bytes: int, halo: int) -> DataMetric:
    """Drive DataMetric._maybe_auto_patch over a fake two-group case of ``shape`` with a real
    sizing, the metrics' widest halo declared."""
    data = DataMetric(memory_budget=f"{budget_bytes}b")
    data.datasets = {root: SimpleNamespace(get_infos=lambda group, name: (shape, None)) for root in ("f", "again")}
    data.patch_halo = halo
    data._maybe_auto_patch(["case"], {"CT": {"f": ["case"], "again": ["case"]}, "sCT": {"f": ["case"]}})
    return data


def test_eval_sizing_counts_a_case_two_roots_hold_once() -> None:
    # Two groups of 64^3 float32 with their intermediates are 6 MiB, and three would be 9.
    assert _metric_sizing([1, 64, 64, 64], 8 * 2**20, 0).patch is None


def test_eval_sizing_reads_the_cases_evaluated_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, image_attributes
) -> None:
    """A reference no prediction joins is not in the run: its header is not read, and it cuts no other case."""
    pytest.importorskip("SimpleITK")
    store = Dataset(tmp_path / "D", "mha")
    for group, case, side in (("CT", "SMALL", 8), ("sCT", "SMALL", 8), ("CT", "LARGE", 32)):
        store.write(group, case, np.zeros((1, side, side, side), np.float32), image_attributes([0.0] * 3, [1.0] * 3))
    read, get_infos = set(), Dataset.get_infos
    monkeypatch.setattr(
        Dataset, "get_infos", lambda self, group, name: (read.add(name), get_infos(self, group, name))[1]
    )
    data = DataMetric(
        [f"{tmp_path / 'D'}:mha"],
        {group: GroupMetric({group: GroupTransformMetric()}) for group in ("CT", "sCT")},
        memory_budget="100000b",
    )
    with pytest.warns(KonfAIWarning, match="left out"):
        data.prepare()
    assert data.case_names == ["SMALL"] and data.patch is None and read == {"SMALL"}


def test_eval_sizing_reserves_the_metrics_halo_on_each_face() -> None:
    # Two float32 groups of 64^3 at 24 B/voxel sized (resident + 2x intermediates): the READ is
    # what fits, and the slot is the read less a halo on each face, so every patch a metric is
    # handed, halo included, stays within the sizing.
    budget_bytes = 2 * 2**20
    plain = _metric_sizing([1, 64, 64, 64], budget_bytes, 0)
    haloed = _metric_sizing([1, 64, 64, 64], budget_bytes, 3)

    assert plain.patch is not None and haloed.patch is not None
    assert plain.patch.halo == 0 and haloed.patch.halo == 3
    assert haloed.patch.patch_size == [size - 6 for size in plain.patch.patch_size]
    read = [size + 6 for size in haloed.patch.patch_size]
    assert 3 * 2 * 4 * read[0] * read[1] * read[2] <= budget_bytes * 0.8


def test_eval_sizing_spans_an_axis_too_thin_for_its_halo() -> None:
    # An isotropic cut leaves a 7-deep axis 5 or 6 deep: thinner than two halos of 3, so it is
    # read whole and the other axes pay for it instead.
    data = _metric_sizing([1, 7, 256, 256], 512 * 2**10, 3)

    assert data.patch is not None
    assert data.patch.patch_size[0] == 7
    assert all(1 <= size < 256 - 6 for size in data.patch.patch_size[1:])


def test_eval_sizing_refuses_a_budget_no_halo_patch_fits() -> None:
    # Its remedy is "raise memory_budget", so the refusal names the budget it broke, not only the
    # case it could not hold: without the figure the reader has to go and find what it was.
    from konfai.utils.errors import DatasetManagerError

    with pytest.raises(DatasetManagerError, match=r"budget \(4\.00 KiB\).+halo"):
        _metric_sizing([1, 64, 64, 64], 4096, 3)


def test_eval_auto_budget_is_divided_by_the_local_ranks(monkeypatch: pytest.MonkeyPatch) -> None:
    # 4 ranks evaluating on one node share its RAM: each sizes its patch from a quarter of the
    # auto budget, or together they over-commit the host 4-fold.
    node_auto = 100 * 2**30 * AUTO_MEMORY_SAFETY_FRACTION
    assert _metric_sizing_budget(monkeypatch, None, "4") == node_auto // 4
    # Without the launcher's hint (direct API use), today's undivided behaviour is preserved.
    assert _metric_sizing_budget(monkeypatch, None, None) == node_auto


def test_eval_explicit_budget_is_per_rank_and_never_divided(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _metric_sizing_budget(monkeypatch, "1GiB", "4") == float(2**30)


def test_a_garbled_local_ranks_variable_keeps_the_undivided_default(monkeypatch: pytest.MonkeyPatch) -> None:
    # A user-exported junk value must not crash the build: any unparsable content falls back to 1.
    node_auto = 100 * 2**30 * AUTO_MEMORY_SAFETY_FRACTION
    assert _metric_sizing_budget(monkeypatch, None, "two") == node_auto


def test_run_distributed_app_exports_and_restores_local_ranks(monkeypatch: pytest.MonkeyPatch) -> None:
    # The wrapper leaves the per-node rank count in the environment while the workflow is built
    # (the KeyboardInterrupt escapes the factory before any spawn), and restores it after: a
    # leak would silently shrink a later in-process run's patches.
    captured: list[str] = []

    @runtime.run_distributed_app
    def factory(config=None, gpu: list[int] = [], cpu: int = 1):
        captured.append(os.environ["KONFAI_LOCAL_RANKS"])
        raise KeyboardInterrupt

    monkeypatch.delenv("KONFAI_LOCAL_RANKS", raising=False)
    for kwargs in ({"gpu": [0, 1]}, {"gpu": [], "cpu": 3}):
        with pytest.raises(KeyboardInterrupt):
            factory(**kwargs)
    assert captured == ["2", "3"]
    assert "KONFAI_LOCAL_RANKS" not in os.environ
    monkeypatch.setenv("KONFAI_LOCAL_RANKS", "7")
    with pytest.raises(KeyboardInterrupt):
        factory(gpu=[0])
    assert captured[-1] == "1" and os.environ["KONFAI_LOCAL_RANKS"] == "7"

    # A genuine factory failure (not the KeyboardInterrupt) must restore the variable too: # the restore lives in a finally, not in the interrupt handler.
    monkeypatch.delenv("KONFAI_LOCAL_RANKS", raising=False)

    @runtime.run_distributed_app
    def broken(config=None, gpu: list[int] = [], cpu: int = 1):
        raise ValueError("factory died")

    with pytest.raises(ValueError, match="factory died"):
        broken(gpu=[0, 1])
    assert "KONFAI_LOCAL_RANKS" not in os.environ


def test_auto_budget_uses_detected_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_available(held: int | None = None) -> tuple[int, str]:
        return budget_source

    monkeypatch.setattr(budget, "available_memory_bytes", fake_available)

    # A cgroup so small that 80% of it cannot hold the dataset -> do not cache.
    budget_source = (int(_DATASET_BYTES / AUTO_MEMORY_SAFETY_FRACTION) - 1, "cgroup limit")
    tight = _make_train("auto")
    tight._resolve_cache_regime(world_size=1)
    assert tight.use_cache is False

    # A roomy node -> cache.
    budget_source = (_DATASET_BYTES * 10, "host available RAM")
    roomy = _make_train("auto")
    roomy._resolve_cache_regime(world_size=1)
    assert roomy.use_cache is True


# --------------------------------------------------------------------------------------
# The decoded-chunk cache is part of what the budget bounds, in every workflow
# --------------------------------------------------------------------------------------


@pytest.fixture
def _chunk_cache_restored():
    from konfai.utils import ome_zarr

    yield
    set_per_rank_budget(None)
    ome_zarr.bound_chunk_cache()


@pytest.mark.parametrize(
    "declared",
    [
        64 << 20,  # well under the floor: the share is what it gets, and the floor does not raise it
        512 << 20,  # still under the floor
        3 << 30,
    ],
)
def test_the_chunk_cache_takes_its_share_of_a_declared_budget_and_no_floor_raises_it(
    declared: int, _chunk_cache_restored: None
) -> None:
    """The cache is part of what the process holds, so a budget it exceeded would be exceeded before
    a region was read; and a floor raising it to the whole budget priced a 128 MiB run at 2x its
    budget, the sweep going on sizing its regions against the same 128 MiB.

    Its share is read from the one table that divides a declaration
    (:data:`~konfai.utils.budget.BUDGET_SHARES`), not written here: a test that repeats the fraction
    is a second place to change it, and the reason those fractions summed to 1.33 declarations was
    that each of them lived in its own file.
    """
    from konfai.utils import ome_zarr

    expected = int(declared * BUDGET_SHARES["cache"])
    set_per_rank_budget(declared)
    assert ome_zarr.bound_chunk_cache() == expected
    assert ome_zarr._chunk_cache().capacity == expected


def test_an_undeclared_budget_leaves_the_chunk_cache_its_share_of_free_ram(
    monkeypatch: pytest.MonkeyPatch, _chunk_cache_restored: None
) -> None:
    from konfai.utils import ome_zarr

    monkeypatch.setattr(budget, "available_memory_bytes", lambda held=None: (100 * 2**30, "host"))
    set_per_rank_budget(None)
    assert ome_zarr.bound_chunk_cache() == 5 * 2**30


_WORKFLOW_ENV = (
    "KONFAI_config_file",
    "KONFAI_ROOT",
    "KONFAI_STATE",
    "KONFAI_CONFIG_MODE",
    "KONFAI_PREDICTIONS_DIRECTORY",
    "KONFAI_EVALUATIONS_DIRECTORY",
)
_ASSETS = Path(__file__).resolve().parents[1] / "assets" / "Workflows"


def _tiny_cohort(root: Path) -> None:
    """Two cases of MR and CT and a prediction of each, the shape the TinySynth asset works on."""
    import numpy as np
    from konfai.utils.dataset import Attribute, Dataset

    attributes = Attribute()
    attributes["Origin"] = np.asarray([0.0, 0.0, 0.0])
    attributes["Spacing"] = np.asarray([1.0, 1.0, 1.0])
    attributes["Direction"] = np.eye(3, dtype=np.float64).reshape(-1)
    rng = np.random.default_rng(0)
    for name in ("CASE_000", "CASE_001"):
        for group in ("MR", "CT"):
            Dataset(root / "Dataset", "mha").write(
                group, name, rng.random((1, 3, 16, 16)).astype(np.float32), attributes
            )
        Dataset(root / "Predictions", "mha").write(
            "sCT", name, rng.random((1, 3, 16, 16)).astype(np.float32), attributes
        )


def _workflow_config(root: Path, asset: str, replacements: dict[str, str], batch_line: str) -> Path:
    """The asset's config with the cohort's paths and a declared budget under ``Dataset:``."""
    text = (_ASSETS / asset).read_text(encoding="utf-8")
    for placeholder, value in replacements.items():
        text = text.replace(placeholder, value)
    assert batch_line in text
    path = root / asset
    path.write_text(text.replace(batch_line, f"{batch_line}    memory_budget: 64MiB\n"), encoding="utf-8")
    return path


def _build_evaluator(root: Path, monkeypatch: pytest.MonkeyPatch):
    from konfai.evaluator import Evaluator
    from konfai.utils.config import apply_config, strict_config
    from konfai.utils.runtime import State, configure_workflow_environment

    replacements = {
        "__DATASET_DIR__": str(root / "Dataset"),
        "__PREDICTIONS_DATASET_DIR__": str(root / "Predictions"),
        "__TRAIN_NAME__": "CACHE_01",
    }
    config = _workflow_config(root, "Evaluation.yml", replacements, "    batch_size: 4\n")
    configure_workflow_environment(
        config_path=config,
        root="Evaluator",
        state=State.EVALUATION,
        path_env={"KONFAI_EVALUATIONS_DIRECTORY": root / "Evaluations"},
    )
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    with strict_config("Evaluator", refuse=False):
        return apply_config()(Evaluator)()


def _build_predictor(root: Path, monkeypatch: pytest.MonkeyPatch):
    import shutil

    from konfai.predictor import Predictor
    from konfai.utils.config import apply_config, strict_config
    from konfai.utils.runtime import State, configure_workflow_environment

    shutil.copy2(_ASSETS / "TinySynth.py", root / "TinySynth.py")
    monkeypatch.syspath_prepend(str(root))
    replacements = {"__DATASET_DIR__": str(root / "Dataset"), "__TRAIN_NAME__": "CACHE_01"}
    config = _workflow_config(root, "Prediction.yml", replacements, "    batch_size: 16\n")
    configure_workflow_environment(
        config_path=config,
        root="Predictor",
        state=State.PREDICTION,
        path_env={"KONFAI_PREDICTIONS_DIRECTORY": root / "PredictionsOut"},
    )
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    with strict_config("Predictor", refuse=False):
        return apply_config()(Predictor)()


_HALO_EVALUATION = """Evaluator:
  metrics:
    sCT:
      targets_criterions:
        CT:
          criterions_loader:
            MAE:
              reduction: mean
            SSIM:
              dynamic_range: 2.0
  Dataset:
    groups_src:
      CT:
        groups_dest:
          CT:
            transforms: None
            patch_transforms: None
            is_input: true
      sCT:
        groups_dest:
          sCT:
            transforms: None
            patch_transforms: None
            is_input: true
    subset: None
    validation: None
    memory_budget: 40000b
    dataset_filenames:
      - __DATASET_DIR__:a:mha
      - __PREDICTIONS_DATASET_DIR__:i:mha
  train_name: HALO_01
"""


def test_a_halo_metric_evaluates_patched_under_a_budget_the_case_exceeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SSIM beside MAE under a budget the case exceeds: the run takes the patched path, reading
    each slot with SSIM's halo."""
    pytest.importorskip("SimpleITK")
    import numpy as np
    from konfai.evaluator import Evaluator
    from konfai.utils.config import apply_config, strict_config
    from konfai.utils.dataset import Attribute, Dataset
    from konfai.utils.runtime import State, configure_workflow_environment

    for key in _WORKFLOW_ENV:
        monkeypatch.setenv(key, "sentinel")
        monkeypatch.delenv(key)
    attributes = Attribute()
    attributes["Origin"] = np.asarray([0.0, 0.0, 0.0])
    attributes["Spacing"] = np.asarray([1.0, 1.0, 1.0])
    attributes["Direction"] = np.eye(3, dtype=np.float64).reshape(-1)
    volume = np.random.default_rng(0).random((1, 12, 16, 16)).astype(np.float32)
    Dataset(tmp_path / "Dataset", "mha").write("CT", "CASE_000", volume, attributes)
    Dataset(tmp_path / "Predictions", "mha").write("sCT", "CASE_000", volume, attributes)
    config = tmp_path / "Evaluation.yml"
    config.write_text(
        _HALO_EVALUATION.replace("__DATASET_DIR__", str(tmp_path / "Dataset")).replace(
            "__PREDICTIONS_DATASET_DIR__", str(tmp_path / "Predictions")
        ),
        encoding="utf-8",
    )
    configure_workflow_environment(
        config_path=config,
        root="Evaluator",
        state=State.EVALUATION,
        path_env={"KONFAI_EVALUATIONS_DIRECTORY": tmp_path / "Evaluations"},
    )
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    with strict_config("Evaluator", refuse=False):
        evaluator = apply_config()(Evaluator)()

    assert evaluator.dataset.auto_patch_allowed
    assert evaluator._streamed and evaluator._halo == 3
    assert evaluator.dataset.patch is not None and evaluator.dataset.patch.halo == 3
    # 2 groups x 12x16x16 float32 at 24 B/voxel against 32000 B: cut on every axis, the halo reserved.
    assert all(
        1 <= size < extent for size, extent in zip(evaluator.dataset.patch.patch_size, [12, 16, 16], strict=True)
    )


def test_a_declared_budget_bounds_the_chunk_cache_in_prediction_and_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _chunk_cache_restored: None
) -> None:
    """The same per-rank budget every workflow resolves bounds the same cache: a store read under
    PREDICTION or EVALUATION is read through it as under TRANSFORM (whose plan pins it in
    test_transformer_workflow)."""
    pytest.importorskip("SimpleITK")
    from konfai.utils import ome_zarr

    for key in _WORKFLOW_ENV:
        monkeypatch.setenv(key, "sentinel")
        monkeypatch.delenv(key)
    _tiny_cohort(tmp_path)

    set_per_rank_budget(None)
    ome_zarr.bound_chunk_cache()
    assert ome_zarr._chunk_cache().capacity >= ome_zarr.CHUNK_CACHE_FLOOR
    _build_evaluator(tmp_path, monkeypatch)
    assert ome_zarr._chunk_cache().capacity == int((64 << 20) * BUDGET_SHARES["cache"])

    set_per_rank_budget(None)
    ome_zarr.bound_chunk_cache()
    _build_predictor(tmp_path, monkeypatch)
    assert ome_zarr._chunk_cache().capacity == int((64 << 20) * BUDGET_SHARES["cache"])


def test_the_device_cap_does_not_move_as_the_process_reserves_vram() -> None:
    """The card's share of the budget is a property of the card, not of when it was asked for.

    ``device_capped_budget`` sized the regions from the FREE device memory, which shrinks as the
    run allocates: the same fold on the same idle card sized itself at 47 rows under 4.99 GiB in
    one run and 65 rows under 11.58 GiB in another. Region height decides the whole read plan, so
    that made a run's cost depend on how much its own allocator happened to be holding when the
    fit ran.
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device to cap against")
    from konfai.data.patching import device_capped_budget

    device = torch.device("cuda:0")
    before = device_capped_budget(None, device)
    # A real slice of THIS card, as a fold's first regions take: a fixed 256 MiB is a rounding
    # error on a large card and the old rule passed under it.
    free, _total = torch.cuda.mem_get_info(device)
    ballast = torch.empty(int(free * 0.25), dtype=torch.uint8, device=device)
    after = device_capped_budget(None, device)
    del ballast
    assert before is not None and after is not None
    # The allocator's own reserve is memory the next allocation reuses, so it is still this
    # process's to spend: the cap counts it and does not fall by what was just taken.
    assert abs(after - before) < 0.05 * before, f"the cap moved from {before} to {after}"


# ---------------------------------------------------------------- what the process already holds


def test_a_machine_budget_pays_for_the_process_and_a_declared_one_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An `auto` budget is the MACHINE's figure and the interpreter is resident out of it before the
    first voxel; a declared one is what the caller says the WORK may take, so nothing comes off it.

    Getting this backwards kills a small machine (647 MiB is 22% of what a 4 GiB one offers) or
    zeroes every budget a test declares in kilobytes."""
    monkeypatch.setattr(budget, "held_bytes", lambda: 600 << 20)

    measured = budget.MemoryBudget(4 << 30, "auto: 4 GiB", shared_across_ranks=True)
    assert measured.work_bytes(1) == (4 << 30) - (600 << 20)

    declared = budget.MemoryBudget(4 << 30, "'4G'", shared_across_ranks=False)
    assert declared.work_bytes(1) == 4 << 30


def test_a_machine_budget_is_charged_what_its_process_took_since_the_measure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The measure is of what was free: the bytes the process held then are already off it (under a
    cgroup, a second charge left a 4 GiB machine with no budget once a workflow had run in the process)."""
    monkeypatch.setattr(budget, "available_memory_bytes", lambda held=None: (4 << 30, "cgroup limit"))
    monkeypatch.setattr(budget, "held_bytes", lambda: 3 << 30)
    measured = budget.resolve_memory_budget("auto")
    whole = (4 << 30) * budget.AUTO_MEMORY_SAFETY_FRACTION
    assert measured.work_bytes(1) == whole
    monkeypatch.setattr(budget, "held_bytes", lambda: (3 << 30) + (200 << 20))
    assert measured.work_bytes(1) == whole - (200 << 20)
    # A rank spawned after the measure holds none of what was counted then.
    monkeypatch.setattr(budget.os, "getpid", lambda: -1)
    assert measured.work_bytes(1) == max(0.0, whole - (3 << 30) - (200 << 20))


def test_an_auto_budget_reads_what_the_process_holds_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """What a SLURM grant leaves the process and what its work is charged from are one reading of what it holds:
    two, taken apart, charged the growth between them twice or not at all."""
    monkeypatch.setattr(budget, "_PROC_SELF_CGROUP", str(tmp_path / "nonexistent"))
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "32000")  # MB
    monkeypatch.delenv("SLURM_MEM_PER_CPU", raising=False)
    _fake_host_available(monkeypatch, 512 * 2**30)
    readings = iter(range(1 << 30, 100 << 30, 1 << 30))  # the process grows between two readings
    taken = []
    monkeypatch.setattr(budget, "held_bytes", lambda: taken.append(next(readings)) or taken[-1])
    measured = budget.resolve_memory_budget("auto")
    assert taken == [1 << 30] and measured.measured_in == (os.getpid(), 1 << 30)
    assert measured.total_bytes == (32000 * 2**20 - (1 << 30)) * budget.AUTO_MEMORY_SAFETY_FRACTION


def test_spawned_ranks_share_the_node_s_auto_budget_with_what_each_holds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two ranks on a node of an 8 GiB SLURM grant, each holding 2.5 GiB: a rank that measured the node itself left
    out what the other holds, and the two took 9.4 GiB. What each may take for its work and what each holds stay
    within the share of the grant an auto budget offers."""
    from konfai.utils.runtime.distributed import DistributedObject

    monkeypatch.setattr(budget, "_PROC_SELF_CGROUP", str(tmp_path / "nonexistent"))
    monkeypatch.setenv("SLURM_MEM_PER_NODE", str(8 * 1024))  # MB
    monkeypatch.delenv("SLURM_MEM_PER_CPU", raising=False)
    monkeypatch.delenv("KONFAI_LOCAL_RANKS", raising=False)
    monkeypatch.setattr("konfai.utils.ome_zarr.bound_chunk_cache", lambda *args, **kwargs: None)
    _fake_host_available(monkeypatch, 512 * 2**30)
    monkeypatch.setattr(budget, "held_bytes", lambda: 2**29)  # the launcher
    grant, held, works = 8 * 2**30, int(2.5 * 2**30), []

    def spawn(run_rank, args, nprocs) -> None:
        workflow = args[0]
        for rank in range(nprocs):  # each rank its own process, holding its own
            monkeypatch.setattr(budget.os, "getpid", lambda rank=rank: -1 - rank)
            monkeypatch.setattr(budget, "held_bytes", lambda: held)
            workflow._bound_chunk_cache(nprocs)
            works.append(budget.per_rank_budget_bytes())

    class Workflow(DistributedObject):
        def __init__(self) -> None:
            super().__init__("ranks")
            self.dataset = SimpleNamespace(resolved_budget=lambda: budget.resolve_memory_budget("auto"))

        def setup(self, world_size: int) -> None:
            pass

        def run_process(self, world_size, global_rank, local_rank, dataloaders) -> None:
            pass

    monkeypatch.setattr("konfai.utils.runtime.distributed.mp.spawn", spawn)
    Workflow().launch_ranks(2)
    assert len(works) == 2 and sum(works) + 2 * held <= AUTO_MEMORY_SAFETY_FRACTION * grant


def test_a_machine_budget_the_process_has_already_spent_leaves_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Never negative: the refusals speak for a budget already gone, rather than arithmetic
    handing the sizing a figure below zero to divide by."""
    monkeypatch.setattr(budget, "held_bytes", lambda: 8 << 30)
    assert budget.MemoryBudget(1 << 30, "auto", shared_across_ranks=True).work_bytes(1) == 0.0


def test_the_allocator_is_told_a_gap_only_where_there_is_one() -> None:
    """The threshold has to sit above what a step allocates and below a volume. A workflow whose every
    step reads a volume has no room for one, and saying so is what keeps the loop from paying for a
    pinning that buys nothing."""
    from konfai.data.patching import DatasetPatch
    from konfai.utils.runtime import bound_allocator_growth

    def _pins(scales: tuple[int, int]) -> bool:
        volume, loop = scales
        return volume > 2 * max(2 * loop, 8 * 2**20)

    big = [1, 256, 256, 256]  # 64 MiB a case
    data = DataTrain(augmentations={}, memory_budget=None, validation=None, batch_size=2)
    data.patch = DatasetPatch([1, 64, 64])
    data._managers = {  # type: ignore[assignment]
        "CT": [
            SimpleNamespace(base_shape=list(big), landed_channels=big[0], spatial_shape=list(big[1:])) for _ in _CASES
        ]
    }
    data._validation_managers = {}
    data.case_names = list(_CASES)
    data._validation_names = []
    assert _pins(data.allocation_scales()), "a batch of small patches against a big case is the gap"

    # The same source whose patch is the case itself: every step reads a volume, so there is no gap.
    data.patch = DatasetPatch(list(big[1:]))
    assert not _pins(data.allocation_scales())
    assert bound_allocator_growth(*data.allocation_scales()) is False


def test_the_estimate_counts_the_shape_the_chain_lands_on() -> None:
    """A cache holds the chain's OUTPUT, so that is what it is charged, whether the chain shrinks the
    case or grows it. Measured per case on a 3 mm resample of a 1 mm case, held for the life of the
    run: 2.4 MiB against the 2.5 the landed shape counts."""
    for landed, expected in (([extent // 2 for extent in _GROUP_SHAPE[1:]], 64), ([16, 16, 16], 4096)):
        data = DataTrain(augmentations={}, memory_budget=None, validation=None)
        data._managers = {  # type: ignore[assignment]
            "CT": [
                SimpleNamespace(
                    base_shape=list(_GROUP_SHAPE), landed_channels=_GROUP_SHAPE[0], spatial_shape=list(landed)
                )
                for _ in _CASES
            ]
        }
        data._validation_managers = {}
        data.case_names = list(_CASES)
        data._validation_names = []
        assert data._estimate_bytes()[1] == len(_CASES) * expected * CASE_ELEMENT_BYTES
