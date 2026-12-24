# SPDX-License-Identifier: Apache-2.0
"""Check an app's extension of KonfAI Edge against the Python classes it stands for.

An app's own classes run from its ``.py`` files under konfai and from its extension, a WebAssembly module, under
KonfAI Edge, each under the classpath the app's configs name it by. :func:`check_extension` runs both on the same
random pixels and refuses an extension that returns something else. It needs ``wasmtime`` (the ``extension``
extra).
"""

from __future__ import annotations

import functools
import inspect
import json
import math
from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from typing import Any

from konfai.export import _clean
from konfai.network.network import ModelLoader

from .errors import AppMetadataError

#: The kinds an extension opens a class as, numbered as the extension numbers them.
PATCH_COMBINE, TRANSFORM, REDUCTION, CRITERION, FORWARD = range(5)
#: The dtypes a grid's code names, in the order of their codes, as KonfAI Edge lists them.
_DTYPES = "bool uint8 int8 uint16 int16 uint32 int32 uint64 int64 float16 float32 float64".split()
#: The flags of a grid handed to a module: its geometry follows its extents, then the code of a dtype.
_PLACED, _TYPED = 1, 2
#: The interface KonfAI Edge calls a module by (konfai-edge-ext's ``ABI``): a module built against another is
#: refused there, so here, before a bundle carries it.
_ABI = 1
#: What KonfAI Edge lends a module (konfai-edge-ext's imports), each called with four i32: the words of its arguments,
#: their count, where its answer is written and the bytes there are; it returns the count of what it answers, -1 where it
#: refuses. Past ``read`` and ``write`` (a sub-network's run, the tensors a class computes with, what it reads and
#: records on the case), nothing here lends them: a class that calls one is opened and not compared.
_LENT = (
    "read",
    "write",
    "tensor",
    "graph_outputs",
    "op",
    "values",
    "release",
    "interactions",
    "prompts_on",
    "geometry",
    "attribute_of",
    "set_attribute",
    "generator",
    "largest_buffer",
)
#: The spatial extents of the volumes compared, the last ones for a case of fewer axes.
_EXTENTS = (3, 4, 5)
#: The instructions one opened class may run on those volumes, its module's start included: a class that never
#: returns is refused instead of holding the bundle command.
_FUEL = 10**10
#: The arguments of konfai's ``Network`` that training reads, the ones the export leaves out of its manifest: no part
#: of what an extension's forward is built with.
_TRAINING_ARGUMENTS = {
    *inspect.signature(ModelLoader.get_model).parameters["konfai_without"].default,
    "outputs_criterions",
}


class _NotLent(AppMetadataError):
    """The class computes with what KonfAI Edge alone lends it (:data:`_LENT`): there is nothing to compare here."""


def _mapping(value: Any) -> dict[str, Any]:
    """``value`` when it is a mapping, else ``{}``."""
    return value if isinstance(value, dict) else {}


def _own_class(classpath: str) -> bool:
    """Whether a classpath names a class of the caller's own, in a module outside konfai: what an app's extension
    of KonfAI Edge implements under the same name."""
    module = classpath.split("#", 1)[0].rpartition(":")[0]
    return bool(module) and module.replace(":", ".").split(".")[0] not in ("konfai", "konfai_apps")


def _model_block(config: dict[str, Any], root: str) -> tuple[str, dict[str, Any]]:
    """The model's classpath and its block as ``config`` binds it, without what training alone reads."""
    from konfai.utils.config import _unescape_key_component

    model = _mapping(_mapping(config.get(root)).get("Model"))
    classpath = str(model.get("classpath", ""))
    block = model
    for key in ModelLoader(classpath).block_name().split("."):  # a dotted key names nested blocks, as konfai binds it
        block = _mapping(block.get(_unescape_key_component(key)))
    return classpath, {key: _clean(value) for key, value in block.items() if key not in _TRAINING_ARGUMENTS}


class _Opened:
    """One class of an extension, opened in an instance of its own: the calls of the extension's interface."""

    def __init__(
        self, extension: Path, kind: int | None = None, name: str = "", params: dict[str, Any] | None = None
    ) -> None:
        """Without ``kind``, the module alone: it loads, starts and calls the interface KonfAI Edge calls."""
        import wasmtime

        config = wasmtime.Config()
        config.consume_fuel = True
        engine = wasmtime.Engine(config)
        self.store = wasmtime.Store(engine)
        self.store.set_fuel(_FUEL)
        try:
            module = wasmtime.Module.from_file(engine, str(extension))
        except wasmtime.WasmtimeError as error:
            raise AppMetadataError(f"The extension {extension.name} is no WebAssembly module: {error}") from error
        # The volumes `read` and `write` serve a transform's call.
        self.lent: tuple[list[Any], Any] | None = None
        linker = wasmtime.Linker(engine)
        word = wasmtime.ValType.i32()
        lending: dict[str, Callable[..., int]] = {"read": self._read, "write": self._write}
        for lent in _LENT:
            answers = lending.get(lent, functools.partial(self._not_lent, lent))
            linker.define_func("konfai-edge", lent, wasmtime.FuncType([word] * 4, [word]), answers, access_caller=True)
        self.name = name
        try:
            self.exports: Any = linker.instantiate(self.store, module).exports(self.store)
        except (wasmtime.Trap, wasmtime.WasmtimeError) as trap:  # its start traps, or it imports what nothing gives
            known = ", ".join(_LENT)
            raise AppMetadataError(
                f"The extension {extension.name} does not start: {trap}",
                f"KonfAI Edge lends a module {known}, all of konfai-edge.",
            ) from trap
        # The interface is an `() -> i32` it answers: no other function's value read as one.
        abi = self.exports.get("ext_abi")
        signature = abi.type(self.store) if isinstance(abi, wasmtime.Func) else None
        named = signature is not None and not signature.params and signature.results == [wasmtime.ValType.i32()]
        built = self.call("ext_abi") if named else None
        if built != _ABI:
            raise AppMetadataError(
                f"The extension {extension.name} is built against interface {built or 'none'} of konfai-edge-ext,"
                f" and KonfAI Edge calls interface {_ABI}: build it again against that konfai-edge-ext."
            )
        if kind is None:
            return
        refused = self.call("ext_open", kind, *self._text(name), *self._text(json.dumps(params)))
        if refused:
            reason = "implements no such class" if refused == 1 else "implements it as another kind"
            raise AppMetadataError(f"The extension {extension.name} {reason}: '{name}'.")

    def call(self, name: str, *arguments: int) -> int:
        import wasmtime

        if self.exports.get(name) is None:
            raise AppMetadataError(f"The extension exports no {name}: build it again against today's konfai-edge-ext.")
        try:
            return int(self.exports[name](self.store, *arguments) or 0)
        except wasmtime.Trap as trap:
            raise AppMetadataError(f"The extension's '{self.name}' refuses: {self._told() or trap}") from trap

    def _told(self) -> str | None:
        """The message the class panicked with, which its module keeps where it is read after the trap
        (konfai-edge-ext's panic hook); none for a module built before it."""
        if self.exports.get("ext_panicked_len") is None:
            return None
        length = int(self.exports["ext_panicked_len"](self.store) or 0)
        at = int(self.exports["ext_panicked"](self.store) or 0) & 0xFFFFFFFF
        told = bytes(self.exports["memory"].read(self.store, at, at + length)).decode(errors="replace")
        return told or None

    def _not_lent(self, lent: str, *_: Any) -> int:
        raise _NotLent(f"The extension's '{self.name}' calls konfai-edge.{lent}, which KonfAI Edge alone lends it.")

    def _asked(self, caller: Any, at: int, count: int) -> tuple[int, int, tuple[slice, ...]]:
        """The `count` words at `at` of the caller's memory: two numbers, then the start of a box and its extents."""
        import numpy as np

        at &= 0xFFFFFFFF
        words = np.frombuffer(bytes(caller.get("memory").read(caller, at, at + 4 * count)), np.uint32)
        first, second, *placed = (int(word) for word in words)
        rank = len(placed) // 2
        starts, extents = placed[:rank], placed[rank:]
        box = tuple(slice(start, start + extent) for start, extent in zip(starts, extents, strict=True))
        return first, second, box

    def _read(self, caller: Any, at: int, count: int, out: int, capacity: int) -> int:
        """Channel `channel` of a box of volume `source`, written at `out`."""
        import numpy as np

        sources = self.lent[0] if self.lent else []
        source, channel, box = self._asked(caller, at, count)
        if source >= len(sources) or channel >= sources[source].shape[0]:
            return -1
        values = np.ascontiguousarray(sources[source][(channel, *box)], np.float32)
        if values.shape != tuple(part.stop - part.start for part in box) or values.nbytes > capacity:
            return -1
        caller.get("memory").write(caller, values.tobytes(), out & 0xFFFFFFFF)
        return 1

    def _write(self, caller: Any, at: int, count: int, *_: int) -> int:
        """The values at `values` of the caller's memory, written over a box of channel `channel` of the output."""
        import numpy as np

        output = self.lent[1] if self.lent else None
        channel, values, box = self._asked(caller, at, count)
        shape = tuple(part.stop - part.start for part in box)
        if output is None or channel >= output.shape[0] or output[(channel, *box)].shape != shape:
            return -1
        read = bytes(caller.get("memory").read(caller, values, values + 4 * math.prod(shape)))
        if len(read) != 4 * math.prod(shape):  # past the module's memory, where the read is cut short
            return -1
        output[(channel, *box)] = np.frombuffer(read, np.float32).reshape(shape)
        return 1

    def buffer(self, count: int) -> int:
        """``count`` float32 at zero in the extension's memory."""
        return self.call("ext_buffer", count) & 0xFFFFFFFF

    def _text(self, text: str) -> tuple[int, int]:
        import numpy as np

        data = text.encode()
        return self.put(np.frombuffer(data, np.uint8), "uint8"), len(data)

    def put(self, values: Any, dtype: str = "float32") -> int:
        """``values`` in a buffer of the extension's memory."""
        import numpy as np

        array = np.ascontiguousarray(values, dtype=dtype)
        at = self.buffer(-(-array.nbytes // 4))
        self.exports["memory"].write(self.store, array.tobytes(), at)
        return at

    def get(self, at: int, shape: tuple[int, ...], dtype: str = "float32") -> Any:
        """The volume of ``shape`` at ``at``."""
        import numpy as np

        data = self.exports["memory"].read(self.store, at, at + np.dtype(dtype).itemsize * math.prod(shape))
        return np.frombuffer(bytes(data), dtype).reshape(shape)


def own_classes(config: Any) -> Iterator[tuple[str, dict[str, Any]]]:
    """Every classpath outside konfai a config names, with the mapping it is bound from: its own for a key
    (a transform, a criterion, a draw), the one that holds it for a value (a ``patch_combine``, a ``reduction``)."""
    if isinstance(config, list):
        for item in config:
            yield from own_classes(item)
    if not isinstance(config, dict):
        return
    for key, value in config.items():
        if isinstance(key, str) and _own_class(key):
            yield key.split("#", 1)[0], value if isinstance(value, dict) else {}
        elif isinstance(value, str) and _own_class(value):
            bound = config.get(value)
            yield value, bound if isinstance(bound, dict) else config
        yield from own_classes(value)


def _bound(classpath: str, given: dict[str, Any]) -> tuple[Any, inspect.BoundArguments, dict[str, Any]] | None:
    """The class a classpath names, its constructor's arguments bound from the keys of ``given`` it takes, and every
    argument it is bound with, defaults included: what KonfAI Edge hands the extension. ``None`` for no class."""
    from konfai.utils.errors import ConfigError
    from konfai.utils.utils import get_module

    try:
        module, name = get_module(classpath, "konfai")
        cls = getattr(module, name)
        signature = inspect.signature(cls)
    except ImportError as error:  # the module is there and does not import: a class nothing would check
        raise AppMetadataError(f"'{classpath}' does not import, so the extension is not checked: {error}") from error
    except (ConfigError, AttributeError, TypeError, ValueError):  # a path, a format, a module's output: no class
        return None
    bound = signature.bind_partial(
        **{key: _clean(value) for key, value in given.items() if key in signature.parameters}
    )
    bound.apply_defaults()
    # A `*args` or `**options` is no parameter konfai binds: it takes nothing, and the extension is handed none.
    variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    named = {key: value for key, value in bound.arguments.items() if signature.parameters[key].kind not in variadic}
    return cls, bound, named


def _built(classpath: str, given: dict[str, Any], kinds: tuple[type, ...]) -> tuple[Any, dict[str, Any]] | None:
    """The class a classpath names, built with the keys of ``given`` its constructor takes, and every argument it
    was built with (:func:`_bound`). ``None`` for a class of no kind an extension implements (the model), or for no
    class at all."""
    found = _bound(classpath, given)
    if found is None or not (isinstance(found[0], type) and issubclass(found[0], kinds)):
        return None
    cls, bound, named = found
    return cls(*bound.args, **bound.kwargs), named


def _close(name: str, what: str, konfai: Any, extension: Any) -> None:
    import numpy as np

    konfai = np.asarray(konfai, dtype=np.float32)
    if konfai.shape != extension.shape or not np.allclose(konfai, extension, rtol=1e-5, atol=1e-6, equal_nan=True):
        raise AppMetadataError(
            f"The extension's '{name}' does not {what} as the Python class does.",
            "Both must compute the same values: KonfAI Edge runs the extension where konfai runs the class.",
        )


class _Served:
    """The run's datasets as a checked class reads them (``read_companion``): each group of the case it reads, a
    random volume of one channel over ``shape``, the same each time it is read, recorded in the order it was."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape
        self.read: list[str] = []
        self.volumes: dict[str, Any] = {}
        #: What a class memoizes per case, as on a dataset (konfai's ``Dataset.case_facts``).
        self.case_facts: dict[Any, Any] = {}

    def own(self, volume: Any) -> None:
        """``volume`` as the checked group stored: what a class reads of its own case (``transform_shape``), what it
        memoized of another forgotten."""
        self.volumes["check"] = volume.numpy()
        self.case_facts.clear()

    def is_dataset_exist(self, group: str, name: str) -> bool:
        import numpy as np

        if group not in self.volumes:
            self.read.append(group)
            generator = np.random.default_rng(len(self.read))
            self.volumes[group] = (generator.random((1, *self.shape)) * 100).astype(np.float32)
        return True

    def read_data(self, group: str, name: str) -> tuple[Any, None]:
        return self.volumes[group], None

    def get_infos(self, group: str, name: str) -> tuple[list[int], Any]:
        self.is_dataset_exist(group, name)
        return list(self.volumes[group].shape), _geometry(self.volumes[group].ndim - 1)[1]


def _geometry(rank: int) -> tuple[dict[str, Any], Any]:
    """A grid of ``rank`` axes, and the attribute konfai's class reads it from: a spacing and a direction no axis
    shares, so a class that reads the wrong one is told apart."""
    import numpy as np
    from konfai.utils.dataset import Attribute

    geometry = {
        "Spacing": np.array([0.5, 1.0, 2.0][:rank]),
        "Origin": np.array([10.0, 20.0, 30.0][:rank]),
        "Direction": np.diag([1.0, -1.0, 1.0][:rank]),
    }
    attribute = Attribute()
    for key, value in geometry.items():
        attribute[key] = value.flatten()
    return geometry, attribute


def _check_transform(extension: Path, name: str, stage: Any, params: dict[str, Any], shape: tuple[int, ...]) -> None:
    """The extension is handed the volume with its grid, and says the grid it writes, where konfai's class records it
    in the attribute."""
    import numpy as np
    from konfai.data.transform import LocalityKind, TransformInverse

    stage, volume = _taken(name, stage, params, shape)
    channels = volume.shape[0]
    rank = len(shape)
    geometry, attribute = _geometry(rank)
    # Its plan-time facts first, as konfai settles them, then the class.
    stage.datasets[0].own(volume)
    # How it reads the case it is handed: the grid it leaves may have it read otherwise.
    reads = stage.patch_locality(attribute).kind
    stage.transform_shape("check", "check", list(shape), attribute)
    transformed = stage("check", volume.clone(), attribute)

    def grid(shape: Any, read: Any) -> Any:
        return np.concatenate([np.asarray(shape, float), *(np.asarray(read(key), float).flatten() for key in geometry)])

    opened = _Opened(extension, TRANSFORM, name, params)
    source = grid(shape, geometry.__getitem__)
    _check_locality(opened, name, stage, rank)
    _check_described(opened, name, params, stage, volume, transformed)

    def typed(values: Any) -> tuple[int, int]:
        """The grid compared with the code of the dtype of ``values`` after it, and the flags saying both follow."""
        return opened.put(np.append(source, _DTYPES.index(_dtype(values))), "float64"), _PLACED | _TYPED

    def stated(notes: int = 0, count: int = 0) -> Any:
        """The grid the extension states for the grid compared, given the ``count`` notes at ``notes``."""
        at, flags = typed(volume)
        opened.call("ext_output_grid", at, rank, flags, notes, count)
        return opened.get(at, (source.size,), "float64")

    # The groups of the case the class read, in that order.
    served = stage.datasets[0]
    groups = [served.volumes[group] for group in served.read]
    # The forward into the grid stated before the values are read, which bounds one the values settle.
    bound = stated()

    def applied(sources: list[Any], output: Any, noted: tuple[int, int], inverse: int) -> int:
        """``ext_apply_regions`` on ``sources`` (the volume, then the groups), held here and lent to the call with
        ``output``, which it writes."""
        at, flags = typed(sources[0])
        opened.lent = (sources, output)
        counts = opened.put(np.array([source.shape[0] for source in sources], np.uint32), "uint32")
        try:
            return opened.call("ext_apply_regions", at, rank, flags, counts, len(sources) - 1, *noted, inverse)
        finally:
            opened.lent = None

    held = np.zeros((transformed.shape[0], *(int(extent) for extent in bound[:rank])), np.float32)
    applied([volume.numpy(), *groups], held, (0, 0), 0)
    # What it measured on the volume, and the grid it settled on.
    count = opened.call("ext_notes_len")
    notes = opened.buffer(2 * count)
    if count:
        opened.call("ext_notes", notes)
    written = stated(notes, count)
    _close(name, "write the grid", grid(transformed.shape[1:], attribute.get_np_array), written.astype(np.float32))
    # The grid the values settle is the first box of the one bounding it.
    landed = held[(slice(None), *(slice(0, int(extent)) for extent in written[:rank]))]
    _close(name, "transform a volume", transformed, landed)
    # KonfAI Edge lays what it streams by blocks on the grid it read, and hands its inverse nothing measured.
    if reads in (LocalityKind.POINTWISE, LocalityKind.HALO):
        if not np.allclose(written, source):
            raise AppMetadataError(
                f"'{name}' reads the pixel alone or a halo and writes another grid than the one it reads.",
                "KonfAI Edge refuses it: only a class that reads the whole volume may leave the grid it reads.",
            )
        notes = count = 0
    # KonfAI Edge undoes no class that changes the channels.
    if isinstance(stage, TransformInverse) and stage.apply_inverse and transformed.shape[0] == channels:
        undone = stage.inverse("check", transformed.clone(), attribute)
        got = np.zeros((channels, *shape), np.float32)
        if not applied([transformed.numpy()], got, (notes, count), 1):
            raise AppMetadataError(f"The extension's '{name}' has no inverse, and the Python class is undone.")
        _close(name, "undo itself", undone, got)


def _dtype(values: Any) -> str:
    """The name of the dtype of ``values``, a tensor or an array, as KonfAI Edge names it."""
    return str(values.dtype).removeprefix("torch.")


def _check_locality(opened: _Opened, name: str, stage: Any, rank: int) -> None:
    """What the extension says it reads around the pixel it writes, against the class's ``patch_locality``, each asked
    as KonfAI Edge asks it: on a grid of one pixel, placed as the case is, and on three axes placed nowhere for a case
    that states no geometry."""
    import numpy as np
    from konfai.data.transform import LocalityKind
    from konfai.utils.dataset import Attribute

    def reads(stated: int) -> str:
        return {0: "the pixel alone", -1: "the whole volume"}.get(stated, f"a halo of {stated - 1}")

    geometry, placed = _geometry(rank)
    for attribute, axes, values in (
        (placed, rank, [value.flatten() for value in geometry.values()]),
        (Attribute(), 3, []),
    ):
        locality = stage.patch_locality(attribute)
        # As the extension numbers it, its u32::MAX an int32 to wasmtime. KonfAI Edge streams these two kinds only: a
        # class of any other reads the whole volume there.
        numbered = {LocalityKind.POINTWISE: 0, LocalityKind.HALO: 1 + max(locality.halo or (0,))}
        expected = numbered.get(locality.kind, -1)
        grid = np.concatenate([np.ones(axes), *values, [_DTYPES.index("float32")]])
        flags = _TYPED | (_PLACED if values else 0)
        stated = opened.call("ext_locality", opened.put(grid, "float64"), axes, flags)
        if stated != expected:
            case = "" if values else " of a case that states no geometry"
            raise AppMetadataError(
                f"The extension's '{name}' reads {reads(stated)}{case}, the Python class {reads(expected)}."
            )


def _check_described(
    opened: _Opened, name: str, params: dict[str, Any], stage: Any, volume: Any, transformed: Any
) -> None:
    """What the extension states of the class, which KonfAI Edge plans the case by (konfai-edge-ext's ``describe``),
    against what the Python class does: the groups it reads beside the volume, in order, and the dtype and the channels
    it writes."""
    length = opened.call("ext_describe", *opened._text(name), *opened._text(json.dumps(params))) & 0xFFFFFFFF
    at = opened.call("ext_described") & 0xFFFFFFFF
    described = json.loads(bytes(opened.exports["memory"].read(opened.store, at, at + length)))
    # What it records and does not state is measured again; what it states and does not record is missing.
    recorded = stage.patch_locality(_geometry(volume.dim() - 1)[1]).leaves
    if unrecorded := set(described.get("records", [])) - recorded:
        raise AppMetadataError(
            f"The extension's '{name}' declares that it records {sorted(unrecorded)} on the case, the Python class's"
            f" patch_locality declares {sorted(recorded)}."
        )
    plans = described.get("plans")
    groups, stated = list(stage.datasets[0].read), described.get("groups", [])
    if stated != groups and not plans:
        raise AppMetadataError(
            f"The extension's '{name}' reads the groups {stated} beside the volume, the Python class {groups}."
        )
    # A class that states no dtype writes the one it is handed.
    written = described.get("dtype") or _dtype(volume)
    if written != _dtype(transformed):
        raise AppMetadataError(f"The extension's '{name}' writes {written}, the Python class {_dtype(transformed)}.")
    channels = opened.call("ext_output", volume.shape[0], 1)
    if channels != transformed.shape[0]:
        raise AppMetadataError(
            f"The extension's '{name}' writes {channels} channels of {volume.shape[0]}, the Python class"
            f" {transformed.shape[0]}."
        )
    if plans:
        raise _NotLent(f"The extension's '{name}' plans on groups of the case, which KonfAI Edge alone lends it.")


def _taken(name: str, stage: Any, params: dict[str, Any], shape: tuple[int, ...]) -> tuple[Any, Any]:
    """``stage``, new after a try it refused, and a random volume of ``shape`` holding the first count of channels, up
    to 1024, the class takes, in float32 or, where it takes none, in int64 labels (past an Argmax): what its place in
    a chain hands it, which no config states."""
    import torch

    generator = torch.Generator().manual_seed(0)
    refused: Exception | None = None
    for dtype, channels in ((dtype, channels) for dtype in (torch.float32, torch.int64) for channels in range(1, 1025)):
        volume = (torch.rand((channels, *shape), generator=generator) * 100).to(dtype)
        # A first slab of zeros along each axis: a class that crops to the content crops.
        for axis in range(1, volume.dim()):
            volume.narrow(axis, 0, 1).zero_()
        attribute = _geometry(len(shape))[1]
        stage.set_datasets([_Served(shape)])
        try:
            stage.datasets[0].own(volume)
            stage.transform_shape("check", "check", list(shape), attribute)
            stage("check", volume.clone(), attribute)
        except Exception as error:  # a count the class refuses is not the one its chain hands it
            refused = refused or error
            stage = type(stage)(**params)  # what the refused try read or kept is not what the class reads
            continue
        return stage, volume
    raise AppMetadataError(
        f"'{name}' takes no volume of 1 to 1024 channels over {list(shape)}, in float32 or int64, so it is not"
        f" checked: {refused}"
    )


def _check_reduction(extension: Path, name: str, fold: Any, params: dict[str, Any], shape: tuple[int, ...]) -> None:
    import numpy as np
    import torch

    generator = torch.Generator().manual_seed(0)
    copies = [torch.rand((1, *shape), generator=generator) for _ in range(3)]
    opened = _Opened(extension, REDUCTION, name, params)
    pixels, channels = math.prod(shape), opened.call("ext_output", 1, len(copies))
    out = opened.buffer(channels * pixels)
    table = opened.put(np.array([opened.put(copy) for copy in copies]), "uint32")
    opened.call("ext_reduce", table, len(copies), 1, out, pixels)
    _close(name, "fold the copies", fold([copy[None] for copy in copies])[0], opened.get(out, (channels, *shape)))


def _check_fold(extension: Path, name: str, fold: Any, params: dict[str, Any], shape: tuple[int, ...]) -> None:
    import numpy as np
    import torch

    generator = torch.Generator().manual_seed(0)
    # What a patch enters the fold as depends on the head's channels, which no config states: the first count the
    # class takes.
    for head in (2, 3, 8, 32, 256, 1024):
        try:
            patches = [fold.enter(torch.rand((head, *shape), generator=generator)) for _ in range(3)]
            break
        except (IndexError, RuntimeError):
            continue
    else:
        raise AppMetadataError(f"'{name}' enters no patch of 2 to 1024 channels, so its extension is not checked.")
    # A lone patch, as a case of one patch folds, and three, each from nothing held.
    for count, what in ((1, "combine one patch"), (len(patches), "combine the patches")):
        held = torch.zeros_like(patches[0])
        opened = _Opened(extension, PATCH_COMBINE, name, params)
        pixels, channels = math.prod(shape), int(held.shape[0])
        held_at, runs = opened.buffer(channels * pixels), opened.put(np.zeros(2), "uint32")
        for patch in patches[:count]:
            held = fold.fold(held, patch)
            opened.call("ext_fold", held_at, pixels, opened.put(patch.float()), pixels, channels, runs, 1, pixels)
        written = opened.call("ext_output", channels, 1)
        out = opened.buffer(written * pixels)
        opened.call("ext_leave", held_at, pixels, out, pixels, channels, pixels)
        _close(name, what, fold.leave(held), opened.get(out, (written, *shape)))


def _check_criterion(
    extension: Path, name: str, criterion: Any, params: dict[str, Any], shape: tuple[int, ...]
) -> None:
    import numpy as np
    import torch

    generator = torch.Generator().manual_seed(0)
    # As many targets as the class's forward names, one for a variadic `*targets`.
    named = [
        parameter
        for parameter in inspect.signature(criterion.forward).parameters.values()
        if parameter.kind is parameter.POSITIONAL_OR_KEYWORD and parameter.default is parameter.empty
    ]
    output, *targets = (torch.rand((1, *shape), generator=generator) for _ in range(max(len(named), 2)))
    opened = _Opened(extension, CRITERION, name, params)
    table = opened.put(np.array([[opened.put(target), 1] for target in targets]), "uint32")
    opened.call("ext_measure", opened.put(output), 1, table, len(targets), math.prod(shape))
    value = opened.buffer(2)
    opened.call("ext_value", value)
    measured = opened.get(value, (1,), "float64")
    scored = criterion(output[None], *(target[None] for target in targets))
    scored = scored[0] if isinstance(scored, tuple) else scored
    _close(name, "score a case", [float(scored)], measured.astype(np.float32))


def check_extension(extension: str | Path, configs: Collection[str | Path]) -> list[str]:
    """Run every class of the app's own that ``configs`` name, in Python and from ``extension``, on the same random
    pixels: a transform and its inverse, a reduction, a ``patch_combine`` and a criterion. Returns the classpaths
    checked. A test-time draw is opened and not compared: the extension draws from the seed its step carries,
    where konfai draws from torch's generator. So is a model whose forward is the app's own (``Model.graphs``):
    its sub-networks are graphs of their own. So is a class that computes with what KonfAI Edge alone lends it: its
    tensors, the case's attribute, the groups it plans on; it is said when it happens.

    A transform is compared on the first count of channels it takes: an extension that keeps the channels a class folds
    (an argmax) is not told apart where the class takes a single one.

    Raises ``AppMetadataError`` when the extension is no module KonfAI Edge calls, whatever class the configs name,
    when it lacks a class, returns other values than the Python class, or states of a transform another way of reading
    (the pixel alone, a halo, the whole volume), other groups, dtype or channels than the Python class.
    """
    from konfai.data.augmentation import DataAugmentation
    from konfai.data.patching import Fold
    from konfai.data.reduction import Reduction
    from konfai.data.transform import Transform
    from konfai.metric.measure import Criterion
    from konfai.utils.config import _load_tree

    checks = {
        Fold: _check_fold,
        Transform: _check_transform,
        Reduction: _check_reduction,
        Criterion: _check_criterion,
        # Opened and not compared: its values are the extension's own draw.
        DataAugmentation: lambda extension, name, _draw, params, _shape: _Opened(
            extension, TRANSFORM, name, params | {"seed": 0}
        ),
    }
    extension = Path(extension)
    _Opened(extension)  # the module, whatever class the configs name
    checked: dict[tuple[str, str], None] = {}
    for config in configs:
        loaded = _load_tree(config)
        # The axes of the config's patch, which are the case's.
        root = next(iter(loaded or {}), "")
        patch = (
            _mapping(_mapping(_mapping(loaded.get(root)).get("Dataset")).get("Patch"))
            if isinstance(loaded, dict)
            else {}
        )
        rank = len(patch.get("patch_size") or [])
        shape = _EXTENTS[-(rank or 3) :]
        if isinstance(loaded, dict) and _clean(((loaded.get(root) or {}).get("Model") or {}).get("graphs")):
            # Opened with the arguments KonfAI Edge builds it with, defaults included and training's left out, and the
            # seed the runtime adds; the model is not built.
            name, params = _model_block(loaded, root)
            if (found := _bound(name, params)) is not None:
                params = {key: value for key, value in found[2].items() if key not in _TRAINING_ARGUMENTS}
            _Opened(extension, FORWARD, name, params | {"seed": 0})
            checked[name, json.dumps(params, sort_keys=True, default=str)] = None
        for name, given in own_classes(loaded):
            if (built := _built(name, given, tuple(checks))) is None:
                continue
            instance, params = built
            # A class bound twice with other parameters is two things to check.
            bound = (name, json.dumps(params, sort_keys=True, default=str))
            if bound in checked:
                continue
            try:
                next(check for base, check in checks.items() if isinstance(instance, base))(
                    extension, name, instance, params, shape
                )
            except _NotLent as lent:
                print(f"[KonfAI-Apps] Opened, not compared with the Python class. {lent.args[0]}")
            checked[bound] = None
    return list(dict.fromkeys(name for name, _ in checked))
