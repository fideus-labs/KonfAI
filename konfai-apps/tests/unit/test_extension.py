# SPDX-License-Identifier: Apache-2.0
"""An app's extension of KonfAI Edge is compared with the Python class it stands for."""

import sys
from pathlib import Path

import pytest
from konfai_apps.bundle import _run_by_konfai_edge
from konfai_apps.errors import AppMetadataError
from konfai_apps.extension import check_extension

#: What the modules below read and write their volume by, one channel of it whole: `$box` keeps the words of the box
#: over the grid, after two that name the volume or its values, and counts its pixels in `$pixels`.
_BOX = """
  (import "konfai-edge" "read" (func $read (param i32 i32 i32 i32) (result i32)))
  (import "konfai-edge" "write" (func $write (param i32 i32 i32 i32) (result i32)))
  (memory (export "memory") 1)
  (global $top (mut i32) (i32.const 1024))
  (global $pixels (mut i32) (i32.const 0))
  (func $buffer (export "ext_buffer") (param $len i32) (result i32)
    (local $at i32)
    (local.set $at (global.get $top))
    (global.set $top (i32.add (global.get $top) (i32.mul (local.get $len) (i32.const 4))))
    (local.get $at))
  (func $box (param $grid i32) (param $rank i32) (result i32)
    (local $words i32) (local $axis i32) (local $extent i32)
    (local.set $words (call $buffer (i32.const 8)))
    (global.set $pixels (i32.const 1))
    (loop $next
      (local.set $extent (i32.trunc_f64_u
        (f64.load (i32.add (local.get $grid) (i32.mul (local.get $axis) (i32.const 8))))))
      (global.set $pixels (i32.mul (global.get $pixels) (local.get $extent)))
      (i32.store offset=20
        (i32.add (local.get $words) (i32.mul (local.get $axis) (i32.const 4))) (local.get $extent))
      (br_if $next (i32.lt_u (local.tee $axis (i32.add (local.get $axis) (i32.const 1))) (local.get $rank))))
    (local.get $words))
"""

_ABI = '(func (export "ext_abi") (result i32) (i32.const 1))'

#: An extension holding one transform, whatever its name: each value doubled, and halved back.
DOUBLE = f"""
(module{_BOX}
  (data (i32.const 0) "{{}}")
  {_ABI}
  (func (export "ext_open") (param $kind i32) (param i32 i32 i32 i32) (result i32)
    (select (i32.const 0) (i32.const 2) (i32.eq (local.get $kind) (i32.const 1))))
  (func (export "ext_output") (param $channels i32) (param i32) (result i32) (local.get $channels))
  (func (export "ext_locality") (param i32 i32 i32) (result i32) (i32.const 0))
  (func (export "ext_describe") (param i32 i32 i32 i32) (result i32) (i32.const 2))
  (func (export "ext_described") (result i32) (i32.const 0))
  (func (export "ext_output_grid") (param i32 i32 i32 i32 i32))
  (func (export "ext_notes_len") (result i32) (i32.const 0))
  (func (export "ext_apply_regions")
    (param $grid i32) (param $rank i32) (param i32 i32 i32 i32) (param $noted i32) (param $inverse i32) (result i32)
    (local $box i32) (local $at i32) (local $bytes i32) (local $i i32)
    (local.set $box (call $box (local.get $grid) (local.get $rank)))
    (local.set $at (call $buffer (global.get $pixels)))
    (local.set $bytes (i32.mul (global.get $pixels) (i32.const 4)))
    (drop (call $read (local.get $box) (i32.const 8) (local.get $at) (local.get $bytes)))
    (loop $next
      (f32.store (i32.add (local.get $at) (local.get $i))
        (f32.mul (f32.load (i32.add (local.get $at) (local.get $i)))
                 (select (f32.const 0.5) (f32.const 2) (local.get $inverse))))
      (br_if $next (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 4))) (local.get $bytes))))
    (i32.store offset=4 (local.get $box) (local.get $at))
    (drop (call $write (local.get $box) (i32.const 8) (i32.const 0) (i32.const 0)))
    (i32.const 1)))
"""

OWN = """
from konfai.data.transform import LocalityKind, PatchLocality, TransformInverse


class Scale(TransformInverse):
    def __init__(self, scale: float = 2.0, inverse: bool = True) -> None:
        super().__init__(inverse)
        self.scale = scale

    def patch_locality(self, cache_attribute):
        return PatchLocality(LocalityKind.POINTWISE)

    def __call__(self, name, tensor, cache_attribute):
        return tensor * self.scale

    def inverse(self, name, tensor, cache_attribute):
        return tensor / self.scale
"""


def test_an_extension_is_compared_with_the_class_it_stands_for(tmp_path: Path, monkeypatch) -> None:
    wasmtime = pytest.importorskip("wasmtime")
    (tmp_path / "OwnScale.py").write_text(OWN)
    monkeypatch.syspath_prepend(str(tmp_path))
    extension = tmp_path / "own.wasm"
    extension.write_bytes(wasmtime.wat2wasm(DOUBLE))
    config = tmp_path / "Prediction.yml"
    chain = "Predictor:\n  Model:\n    classpath: OwnScale:Net\n  Dataset:\n    transforms:\n      OwnScale:Scale: {scale: %s}\n"

    # The model is no class an extension implements, and a class that does as the extension does passes.
    config.write_text(chain % 2.0)
    assert check_extension(extension, [config]) == ["OwnScale:Scale"]
    config.write_text(chain % 3.0)
    with pytest.raises(AppMetadataError, match="'OwnScale:Scale' does not transform a volume as the Python class does"):
        check_extension(extension, [config])
    # A chain another file holds is checked as one written in place, and its config is one the bundle has checked.
    (tmp_path / "chain.yml").write_text("OwnScale:Scale: {scale: 3.0}\n")
    config.write_text("Predictor:\n  Dataset:\n    transforms: !include chain.yml\n")
    assert _run_by_konfai_edge(config)
    with pytest.raises(AppMetadataError, match="'OwnScale:Scale' does not transform a volume as the Python class does"):
        check_extension(extension, [config])
    # A class the extension lacks is refused.
    (tmp_path / "missing.wasm").write_bytes(
        wasmtime.wat2wasm(DOUBLE.replace("(i32.const 0) (i32.const 2)", "(i32.const 1) (i32.const 1)"))
    )
    with pytest.raises(AppMetadataError, match="implements no such class"):
        check_extension(tmp_path / "missing.wasm", [config])


#: An extension holding one patch combine, whatever its name: the patch replaces what is held, from the first one on,
#: or from the second one on with ``(global $from (mut i32) (i32.const 1))``.
LAST = """
(module
  (memory (export "memory") 1)
  (global $top (mut i32) (i32.const 1024))
  (global $from (mut i32) (i32.const 0))
  (func (export "ext_abi") (result i32) (i32.const 1))
  (func (export "ext_buffer") (param $len i32) (result i32)
    (local $at i32)
    (local.set $at (global.get $top))
    (global.set $top (i32.add (global.get $top) (i32.mul (local.get $len) (i32.const 4))))
    (local.get $at))
  (func (export "ext_open") (param $kind i32) (param i32 i32 i32 i32) (result i32)
    (select (i32.const 0) (i32.const 2) (i32.eqz (local.get $kind))))
  (func (export "ext_output") (param $channels i32) (param i32) (result i32) (local.get $channels))
  (func $copy (param $from i32) (param $to i32) (param $bytes i32)
    (local $i i32)
    (block $done
      (loop $next
        (br_if $done (i32.ge_u (local.get $i) (local.get $bytes)))
        (f32.store (i32.add (local.get $to) (local.get $i)) (f32.load (i32.add (local.get $from) (local.get $i))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $next))))
  (func (export "ext_fold")
    (param $held i32) (param i32) (param $patch i32) (param i32) (param $channels i32) (param i32) (param i32)
    (param $pixels i32)
    (if (global.get $from)
      (then (global.set $from (i32.sub (global.get $from) (i32.const 1))) (return)))
    (call $copy (local.get $patch) (local.get $held)
      (i32.mul (i32.mul (local.get $channels) (local.get $pixels)) (i32.const 4))))
  (func (export "ext_leave")
    (param $held i32) (param i32) (param $out i32) (param i32) (param $channels i32) (param $pixels i32)
    (call $copy (local.get $held) (local.get $out)
      (i32.mul (i32.mul (local.get $channels) (local.get $pixels)) (i32.const 4)))))
"""


def _app(tmp_path: Path, monkeypatch, module: str, source: str, wat: str, config: str) -> tuple[Path, Path]:
    """The app's own module, ``OWN`` and ``source``, its extension built from ``wat``, and its prediction config."""
    wasmtime = pytest.importorskip("wasmtime")
    (tmp_path / f"{module}.py").write_text(OWN + source)
    monkeypatch.syspath_prepend(str(tmp_path))
    extension = tmp_path / f"{module}.wasm"
    extension.write_bytes(wasmtime.wat2wasm(wat))
    (tmp_path / "Prediction.yml").write_text(config)
    return extension, tmp_path / "Prediction.yml"


def _transform(module: str, name: str) -> str:
    return (
        f"Predictor:\n  Model:\n    classpath: {module}:Net\n  Dataset:\n    transforms:\n      {module}:{name}: {{}}\n"
    )


def test_a_class_taking_keywords_it_forwards_is_built_as_konfai_builds_it(tmp_path: Path, monkeypatch) -> None:
    # Its `**options` is no parameter: none is passed to it, and none is handed to the extension.
    from konfai.data.transform import Transform
    from konfai_apps.extension import _built

    forwarded = """

class Forwarded(Scale):
    def __init__(self, scale: float = 2.0, **options) -> None:
        super().__init__(scale, **options)
"""
    module = "OwnForwarded"
    extension, config = _app(tmp_path, monkeypatch, module, forwarded, DOUBLE, _transform(module, "Forwarded"))

    built = _built(f"{module}:Forwarded", {"scale": 2.0}, (Transform,))
    assert built is not None and built[0].scale == 2.0 and built[1] == {"scale": 2.0}
    assert check_extension(extension, [config]) == [f"{module}:Forwarded"]


def test_a_pointwise_class_is_compared_on_the_case_it_planned(tmp_path: Path, monkeypatch) -> None:
    # What the class settles at plan time (transform_shape) is on the attribute its call and its inverse read.
    planned = """

class Planned(Scale):
    def transform_shape(self, group_src, name, shape, cache_attribute):
        cache_attribute["Factor"] = 2.0
        return shape

    def __call__(self, name, tensor, cache_attribute):
        return tensor * float(cache_attribute["Factor"])

    def inverse(self, name, tensor, cache_attribute):
        return tensor / float(cache_attribute["Factor"])
"""
    module = "OwnPlanned"
    extension, config = _app(tmp_path, monkeypatch, module, planned, DOUBLE, _transform(module, "Planned"))

    assert check_extension(extension, [config]) == [f"{module}:Planned"]


def test_a_class_taking_labels_only_is_compared_on_labels(tmp_path: Path, monkeypatch) -> None:
    # Past an Argmax a class is handed int64 labels, the only dtype it takes: it is compared on them.
    labels = """

import torch


class Labels(Scale):
    def __call__(self, name, tensor, cache_attribute):
        if tensor.dtype != torch.int64:
            raise TypeError(f"labels, not {tensor.dtype}")
        return tensor * 2

    def inverse(self, name, tensor, cache_attribute):
        return tensor // 2
"""
    module = "OwnLabels"
    extension, config = _app(tmp_path, monkeypatch, module, labels, DOUBLE, _transform(module, "Labels"))

    assert check_extension(extension, [config]) == [f"{module}:Labels"]


def test_a_patch_combine_is_compared_on_one_patch_as_on_several(tmp_path: Path, monkeypatch) -> None:
    # One that leaves the first patch out returns the last of three as the class does, and nothing of a lone one.
    last = """

from konfai.data.patching import Fold


class Last(Fold):
    def fold(self, held, patch):
        return patch
"""
    config = "Predictor:\n  outputs_dataset:\n    H:\n      OutputDataset:\n        patch_combine: OwnLast:Last\n"
    extension, config_file = _app(tmp_path, monkeypatch, "OwnLast", last, LAST, config)

    assert check_extension(extension, [config_file]) == ["OwnLast:Last"]
    late = tmp_path / "late.wasm"
    late.write_bytes(
        pytest.importorskip("wasmtime").wat2wasm(
            LAST.replace("$from (mut i32) (i32.const 0)", "$from (mut i32) (i32.const 1)")
        )
    )
    with pytest.raises(AppMetadataError, match="'OwnLast:Last' does not combine one patch"):
        check_extension(late, [config_file])


@pytest.mark.parametrize(
    ("module", "refused"),
    [
        (b"\0asm, and no module", "is no WebAssembly module"),
        (DOUBLE.replace(_ABI, _ABI.replace("(i32.const 1)", "(i32.const 2)")), "interface 2"),
        (
            DOUBLE.replace("(module", '(module (import "konfai-edge" "missing" (func))', 1),
            "(?s)does not start.*lends a module read, write, tensor, graph_outputs",
        ),
        (
            DOUBLE.replace(_ABI, _ABI.replace("(result i32) (i32.const 1)", "(result f32) (f32.const 2.5)")),
            "interface none",
        ),
    ],
    ids=["no module", "another interface", "an import nothing gives", "an interface no integer names"],
)
def test_the_module_is_checked_when_the_configs_name_no_class_of_the_app(tmp_path: Path, module, refused) -> None:
    wasmtime = pytest.importorskip("wasmtime")
    extension = tmp_path / "own.wasm"
    extension.write_bytes(module if isinstance(module, bytes) else wasmtime.wat2wasm(module))
    config = tmp_path / "Prediction.yml"
    config.write_text("Predictor:\n  Dataset:\n    transforms:\n      Normalize: {}\n")

    with pytest.raises(AppMetadataError, match=refused):
        check_extension(extension, [config])
    extension.write_bytes(wasmtime.wat2wasm(DOUBLE))
    assert check_extension(extension, [config]) == []


#: A module holding a forward, whatever its name, that calls its sub-networks, reads the case's interactions and
#: releases tensors through what KonfAI Edge lends it.
FORWARD = DOUBLE.replace(
    "(module",
    """(module
  (import "konfai-edge" "graph_outputs" (func (param i32 i32 i32 i32) (result i32)))
  (import "konfai-edge" "interactions" (func (param i32 i32 i32 i32) (result i32)))
  (import "konfai-edge" "release" (func (param i32 i32 i32 i32) (result i32)))""",
    1,
).replace("(i32.eq (local.get $kind) (i32.const 1))", "(i32.eq (local.get $kind) (i32.const 4))")


def test_a_forward_of_the_app_s_own_is_opened_as_one(tmp_path: Path, monkeypatch) -> None:
    # A model naming its sub-networks (Model.graphs) runs its forward from the extension: the module starts with what
    # a forward imports, and opens the class as a forward with the arguments the check hands it (defaults included,
    # training's left out, the model not built); one holding the class as another kind is refused.
    import konfai_apps.extension as extension_module

    wasmtime = pytest.importorskip("wasmtime")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "Forwarded.py").write_text(
        "class Net:\n"
        "    def __init__(self, threshold=0.0, depth=2, outputs_criterions=None):\n"
        "        raise AssertionError('the check builds no model')\n"
    )
    config = tmp_path / "Prediction.yml"
    config.write_text(
        "Predictor:\n  Model:\n    classpath: Forwarded:Net\n    graphs: [Session:unet]\n    Net: {threshold: 0.5}\n"
        "  Dataset:\n    Patch: {patch_size: [0, 0, 0]}\n"
    )
    extension = tmp_path / "own.wasm"
    extension.write_bytes(wasmtime.wat2wasm(FORWARD))
    opened = []
    real = extension_module._Opened
    monkeypatch.setattr(extension_module, "_Opened", lambda *args: (opened.append(args[1:]), real(*args))[1])

    assert check_extension(extension, [config]) == ["Forwarded:Net"]
    assert (4, "Forwarded:Net", {"threshold": 0.5, "depth": 2, "seed": 0}) in opened
    extension.write_bytes(wasmtime.wat2wasm(DOUBLE))
    with pytest.raises(AppMetadataError, match="implements it as another kind: 'Forwarded:Net'"):
        check_extension(extension, [config])


#: An extension holding one transform, whatever its name, that says ``{reads}`` of what it reads around the pixel and
#: states ``{description}`` of it.
DESCRIBED = """
(module
  (memory (export "memory") 1)
  (data (i32.const 0) "{description}")
  (global $top (mut i32) (i32.const 1024))
  (func (export "ext_abi") (result i32) (i32.const 1))
  (func (export "ext_buffer") (param $len i32) (result i32)
    (local $at i32)
    (local.set $at (global.get $top))
    (global.set $top (i32.add (global.get $top) (i32.mul (local.get $len) (i32.const 4))))
    (local.get $at))
  (func (export "ext_open") (param $kind i32) (param i32 i32 i32 i32) (result i32)
    (select (i32.const 0) (i32.const 2) (i32.eq (local.get $kind) (i32.const 1))))
  (func (export "ext_locality") (param $grid i32) (param $rank i32) (param $placed i32) (result i32) {reads})
  (func (export "ext_describe") (param i32 i32 i32 i32) (result i32) (i32.const {length}))
  (func (export "ext_described") (result i32) (i32.const 0)))
"""


@pytest.mark.parametrize(
    ("reads", "description", "refused"),
    [
        ("(i32.const -1)", "{}", "reads the whole volume, the Python class a halo of 1"),
        ("(i32.const 0)", "{}", "reads the pixel alone, the Python class a halo of 1"),
        ("(i32.const 3)", "{}", "reads a halo of 2, the Python class a halo of 1"),
        (
            "(select (i32.const 2) (i32.const 1) (i32.and (local.get $placed) (i32.const 1)))",
            "{}",
            "reads a halo of 0 of a case that states no geometry, the Python class a halo of 1",
        ),
        (
            "(i32.const 2)",
            '{"dtype":"uint8"}',
            r"reads the groups \[\] beside the volume, the Python class \['Mask'\]",
        ),
        ("(i32.const 2)", '{"groups":["Mask"]}', "writes float32, the Python class uint8"),
    ],
)
def test_a_transform_is_refused_when_its_extension_describes_it_otherwise(
    tmp_path: Path, monkeypatch, reads: str, description: str, refused: str
) -> None:
    # KonfAI Edge plans the case by what the extension states: how far the class reads, the groups it reads beside the
    # volume and the dtype it writes must be the Python class's, or the bundle is refused, naming the class.
    smooth = """

import torch
from konfai.data.transform import Transform


class Smooth(Transform):
    held = None

    def patch_locality(self, cache_attribute):
        return PatchLocality(LocalityKind.HALO, (1, 1, 1))

    def __call__(self, name, tensor, cache_attribute):
        if self.held is None:  # kept from one call to the next
            self.held = self.read_companion("Mask", name)
        if tensor.shape[0] == 1:  # refused after a read of its own: a group of that try, not of the class
            self.read_companion("Lone", name)
            raise ValueError("two channels at least")
        return tensor.to(torch.uint8)
"""
    module = "OwnSmooth"
    wat = DESCRIBED.format(reads=reads, description=description.replace('"', '\\"'), length=len(description))
    extension, config = _app(tmp_path, monkeypatch, module, smooth, wat, _transform(module, "Smooth"))

    with pytest.raises(AppMetadataError, match=f"The extension's '{module}:Smooth' {refused}"):
        check_extension(extension, [config])


#: An extension holding one transform of the whole volume, whatever its name: the volume less its maximum, which it
#: measures, plus the group `Mask`, and back by the maximum alone.
MEASURED = f"""
(module{_BOX}
  (data (i32.const 0) "{{\\22groups\\22:[\\22Mask\\22]}}")
  (global $most (mut f32) (f32.const 0))
  {_ABI}
  (func (export "ext_open") (param $kind i32) (param i32 i32 i32 i32) (result i32)
    (select (i32.const 0) (i32.const 2) (i32.eq (local.get $kind) (i32.const 1))))
  (func (export "ext_output") (param $channels i32) (param i32) (result i32) (local.get $channels))
  (func (export "ext_locality") (param i32 i32 i32) (result i32) (i32.const -1))
  (func (export "ext_describe") (param i32 i32 i32 i32) (result i32) (i32.const 19))
  (func (export "ext_described") (result i32) (i32.const 0))
  (func (export "ext_output_grid") (param i32 i32 i32 i32 i32))
  (func (export "ext_notes_len") (result i32) (i32.const 1))
  (func (export "ext_notes") (param $at i32) (f64.store (local.get $at) (f64.promote_f32 (global.get $most))))
  (func (export "ext_apply_regions")
    (param $grid i32) (param $rank i32) (param i32 i32 i32) (param $notes i32) (param i32) (param $inverse i32)
    (result i32)
    (local $box i32) (local $at i32) (local $mask i32) (local $bytes i32) (local $i i32) (local $added f32)
    (local.set $box (call $box (local.get $grid) (local.get $rank)))
    (local.set $at (call $buffer (global.get $pixels)))
    (local.set $mask (call $buffer (global.get $pixels)))
    (local.set $bytes (i32.mul (global.get $pixels) (i32.const 4)))
    (drop (call $read (local.get $box) (i32.const 8) (local.get $at) (local.get $bytes)))
    (if (i32.eqz (local.get $inverse)) (then
      (loop $next
        (global.set $most (f32.max (global.get $most) (f32.load (i32.add (local.get $at) (local.get $i)))))
        (br_if $next (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 4))) (local.get $bytes))))
      (i32.store (local.get $box) (i32.const 1))
      (drop (call $read (local.get $box) (i32.const 8) (local.get $mask) (local.get $bytes)))
      (i32.store (local.get $box) (i32.const 0))))
    (local.set $i (i32.const 0))
    (loop $next
      (local.set $added (if (result f32) (local.get $inverse)
        (then (f32.demote_f64 (f64.load (local.get $notes))))
        (else (f32.sub (f32.load (i32.add (local.get $mask) (local.get $i))) (global.get $most)))))
      (f32.store (i32.add (local.get $at) (local.get $i))
        (f32.add (f32.load (i32.add (local.get $at) (local.get $i))) (local.get $added)))
      (br_if $next (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 4))) (local.get $bytes))))
    (i32.store offset=4 (local.get $box) (local.get $at))
    (drop (call $write (local.get $box) (i32.const 8) (i32.const 0) (i32.const 0)))
    (i32.const 1)))
"""


def test_a_class_of_the_whole_volume_is_compared_with_its_groups_and_what_it_measures(
    tmp_path: Path, monkeypatch
) -> None:
    whole = """

import torch
from konfai.data.transform import Transform


class Whole(TransformInverse):
    def __init__(self, inverse: bool = True) -> None:
        super().__init__(inverse)

    def __call__(self, name, tensor, cache_attribute):
        cache_attribute["Most"] = float(tensor.max())
        return tensor - tensor.max() + torch.from_numpy(self.read_companion("Mask", name))

    def inverse(self, name, tensor, cache_attribute):
        return tensor + float(cache_attribute.pop("Most"))
"""
    module = "OwnWhole"
    extension, config = _app(tmp_path, monkeypatch, module, whole, MEASURED, _transform(module, "Whole"))

    assert check_extension(extension, [config]) == [f"{module}:Whole"]
    extension.write_bytes(pytest.importorskip("wasmtime").wat2wasm(MEASURED.replace("f32.max", "f32.min")))
    with pytest.raises(AppMetadataError, match="does not transform a volume as the Python class does"):
        check_extension(extension, [config])


#: `Scale` as the class `Own`, and what differs from it: its values, how the case is read, or where it lands.
PLAIN = """

class Own(Scale):
    pass
"""
TRIPLED = """

class Own(Scale):
    def __call__(self, name, tensor, cache_attribute):
        return tensor * 3
"""
HALO = """

class Own(Scale):
    def patch_locality(self, cache_attribute):
        return PatchLocality(LocalityKind.HALO, (1, 0, 1))
"""
MOVED = """

class Own(Scale):
    def __call__(self, name, tensor, cache_attribute):
        cache_attribute["Origin"] = "[0. 0. 0.]"
        return super().__call__(name, tensor, cache_attribute)
"""
COARSER = """

class Own(Scale):
    def patch_locality(self, cache_attribute):
        fine = "Spacing" not in cache_attribute or min(cache_attribute.get_np_array("Spacing")) < 1
        return PatchLocality(LocalityKind.WHOLE_VOLUME if fine else LocalityKind.POINTWISE)

    def __call__(self, name, tensor, cache_attribute):
        cache_attribute["Spacing"] = "[1. 1. 1.]"
        return super().__call__(name, tensor, cache_attribute)
"""
_LOCALITY = '(func (export "ext_locality") (param i32 i32 i32) (result i32) (i32.const 0))'
_NOTES = '(func (export "ext_notes_len") (result i32) (i32.const 0))'
_GRID = '(func (export "ext_output_grid") (param i32 i32 i32 i32 i32))'


def _stating(first: int, value: int) -> str:
    """``_GRID`` stating ``value`` along each axis for the spacing (from byte 24) or the origin (from byte 48)."""
    stores = "".join(f"(f64.store offset={first + at} (local.get $at) (f64.const {value}))" for at in (0, 8, 16))
    return _GRID.replace("param i32", "param $at i32) (param", 1)[:-1] + stores + ")"


_VOLUME = "(local $bytes i32) (local $i i32)"


def _own(tmp_path: Path, monkeypatch, source: str, changes: dict[str, str]) -> tuple[Path, Path]:
    """The extension ``DOUBLE`` with ``changes``, and the config of the class ``source`` it stands for."""
    wat = DOUBLE
    for before, after in changes.items():
        assert wat.count(before) == 1, before
        wat = wat.replace(before, after)
    monkeypatch.delitem(sys.modules, "OwnCase", raising=False)
    return _app(tmp_path, monkeypatch, "OwnCase", source, wat, _transform("OwnCase", "Own"))


@pytest.mark.parametrize(
    ("source", "changes", "told"),
    [
        (HALO, {_LOCALITY: _LOCALITY.replace("(i32.const 0)", "(i32.const 2)")}, ""),
        (COARSER, {_LOCALITY: _LOCALITY.replace("(i32.const 0)", "(i32.const -1)"), _GRID: _stating(24, 1)}, ""),
        (
            PLAIN,
            {
                _NOTES: _NOTES.replace("0", "1") + '(func (export "ext_notes") (param i32))',
                _VOLUME: _VOLUME + "(if (local.get $noted) (then (unreachable)))",
            },
            "",
        ),
        (
            TRIPLED,
            {
                "(module": '(module (import "konfai-edge" "release" (func $release (param i32 i32 i32 i32) (result i32)))',
                _VOLUME: _VOLUME + "(drop (call $release (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0)))",
            },
            "'OwnCase:Own' calls konfai-edge.release",
        ),
        (
            TRIPLED,
            {'"{}"': '"{\\22plans\\22:[\\22Mask\\22]}"', "(result i32) (i32.const 2))": "(result i32) (i32.const 18))"},
            "'OwnCase:Own' plans on groups of the case",
        ),
    ],
    ids=[
        "a halo",
        "a grid it reads otherwise",
        "a measure its inverse is not handed",
        "a lent function",
        "a planned group",
    ],
)
def test_a_class_is_compared_unless_it_computes_with_what_konfai_edge_alone_lends(
    tmp_path: Path, monkeypatch, capsys, source: str, changes: dict[str, str], told: str
) -> None:
    extension, config = _own(tmp_path, monkeypatch, source, changes)

    assert check_extension(extension, [config]) == ["OwnCase:Own"]
    printed = capsys.readouterr().out
    assert ("Opened, not compared" in printed and told in printed) if told else not printed


@pytest.mark.parametrize(
    ("source", "changes", "refused"),
    [
        (
            PLAIN,
            {"(param i32) (result i32) (local.get $channels))": "(param i32) (result i32) (i32.const 7))"},
            "'OwnCase:Own' writes 7 channels of 1, the Python class 1",
        ),
        (
            MOVED,
            {_GRID: _stating(48, 0)},
            "'OwnCase:Own' reads the pixel alone or a halo and writes another grid",
        ),
        (
            PLAIN,
            {
                '"{}"': '"{\\22records\\22:[\\22Mean\\22]}"',
                "(result i32) (i32.const 2))": "(result i32) (i32.const 20))",
            },
            r"'OwnCase:Own' declares that it records \['Mean'\] on the case, the Python class's patch_locality declares \[\]",
        ),
        (PLAIN, {_NOTES: ""}, "exports no ext_notes_len: build it again"),
        (
            PLAIN,
            {
                "(i32.store offset=4 (local.get $box) (local.get $at))": "(i32.store offset=4 (local.get $box) (i32.const -4))"
            },
            "does not transform a volume as the Python class does",
        ),
    ],
    ids=["channels", "another grid", "a key it does not record", "a missing function", "values past its memory"],
)
def test_a_class_is_refused_where_konfai_edge_would_refuse_it(
    tmp_path: Path, monkeypatch, source: str, changes: dict[str, str], refused: str
) -> None:
    extension, config = _own(tmp_path, monkeypatch, source, changes)

    with pytest.raises(AppMetadataError, match=refused):
        check_extension(extension, [config])
