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

"""Shared exception types used across the KonfAI runtime and datasets."""

from collections.abc import Iterable
from pathlib import Path


class KonfAIWarning(UserWarning):
    """A warning KonfAI raises: the console capture spells it as KonfAI's own, whichever frame it names."""


#: The exit code of a run that ran out of GPU memory (sysexits' EX_TEMPFAIL): a caller running KonfAI as a child
#: process, like IMPACT-Reg, retries in smaller pieces on it instead of failing.
EXIT_OUT_OF_MEMORY = 75


class KonfAIError(Exception):
    """Base class for user-facing KonfAI exceptions."""

    TYPE: str | None = None

    def __str__(self) -> str:
        if not self.args:
            return "\n[Error]"

        if isinstance(getattr(self, "TYPE", None), str) and self.TYPE:
            type_error = self.TYPE
            messages = [str(m) for m in self.args]
        else:
            type_error = str(self.args[0])
            messages = [str(m) for m in self.args[1:]]

        if not messages:
            return f"\n[{type_error}]"

        head = f"[{type_error}] {messages[0]}"
        if len(messages) == 1:
            return "\n" + head
        return "\n" + head + "\n→\t" + "\n→\t".join(messages[1:])


class NamedKonfAIError(KonfAIError):
    """Base class for typed KonfAI errors whose label is fixed per subclass."""

    TYPE: str = "Error"


class EvaluatorError(NamedKonfAIError):
    TYPE = "Evaluator"


class ConfigError(NamedKonfAIError):
    TYPE = "Config"


class DatasetManagerError(NamedKonfAIError):
    TYPE = "DatasetManager"


class CaseReadError(DatasetManagerError):
    """Stored entries of one case or more could not be read or decoded: the files are at fault, not the configuration."""

    #: The cases a prediction left without one (:meth:`of_prediction`), among the ``total`` it was given, and the
    #: records it wrote of its run.
    cases: tuple[str, ...] = ()
    total = 0
    records: tuple[Path, ...] = ()

    @classmethod
    def of_prediction(cls, set_aside: Iterable[str], total: int, records: Iterable[Path] = ()) -> "CaseReadError":
        """The refusal of a prediction that left ``set_aside``, among its ``total`` cases, without a prediction, having
        written ``records``."""
        names = sorted(set(set_aside))
        if len(names) == total:  # a wrong tree or an unreadable disk more often than a bad file
            error = cls(
                f"None of the {total} case(s) could be read, so none was predicted.",
                "Check the dataset path and the files' permissions; the warnings name each case and why.",
            )
        else:
            error = cls(
                f"{len(names)} of {total} case(s) could not be read and have no prediction: {', '.join(names)}.",
                "The others are written; the warnings say why each case could not be read.",
            )
        error.cases, error.total, error.records = tuple(names), total, tuple(records)
        return error


class PatchError(NamedKonfAIError):
    TYPE = "Patch"


class MeasureError(NamedKonfAIError):
    TYPE = "Measure"


class TrainerError(NamedKonfAIError):
    TYPE = "Trainer"


class AugmentationError(NamedKonfAIError):
    TYPE = "Augmentation"


class PredictorError(NamedKonfAIError):
    TYPE = "Predictor"


class TransformError(NamedKonfAIError):
    TYPE = "Transform"


class TransformerError(NamedKonfAIError):
    # TYPE == root-class name: [Transformer] is the workflow, [Transform] a data transform.
    TYPE = "Transformer"


class ReductionError(NamedKonfAIError):
    TYPE = "Reduction"
