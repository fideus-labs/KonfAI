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

"""What a remote submission sends, read back from its streamed body: the ``files`` and ``data`` a
``requests.post(files=..., data=...)`` spy used to see, in the order they were sent."""

import io
import re
import types
from typing import Any

_DISPOSITION = re.compile(rb'name="([^"]*)"(?:; filename="([^"]*)")?')


def decode_multipart(body: Any) -> tuple[list[tuple[str, tuple[str, io.BytesIO]]], dict[str, str]]:
    """``(files, data)`` of a ``MultipartEncoder`` body: files as ``(field, (filename, handle))``, the
    scalar fields as strings (a repeated field keeps its last value, as a dict would)."""
    from requests_toolbelt.multipart.decoder import MultipartDecoder

    files: list[tuple[str, tuple[str, io.BytesIO]]] = []
    data: dict[str, str] = {}
    for part in MultipartDecoder(body.read(), body.content_type).parts:
        match = _DISPOSITION.search(part.headers.get(b"Content-Disposition", b""))
        assert match is not None, part.headers
        field, filename = match.group(1).decode(), match.group(2)
        if filename is None:
            data[field] = part.content.decode()
        else:
            handle = io.BytesIO(part.content)
            handle.name = filename.decode()  # type: ignore[attr-defined]
            files.append((field, (filename.decode(), handle)))
    return files, data


class _Posted:
    status_code = 200

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict:
        return {"job_id": "job-1"}

    def __enter__(self) -> "_Posted":
        return self

    def __exit__(self, *exc: object) -> None:
        pass


def stub_remote_submission(monkeypatch: Any) -> dict[str, Any]:
    """A ``client`` whose submission is read back instead of sent: its ``files`` and ``data`` join it in the dict."""
    import konfai_apps.app as app_module

    captured: dict[str, Any] = {}

    def fake_post(url: str, data: Any, headers: dict, timeout: float, verify: bool = True) -> _Posted:
        captured["files"], captured["data"] = decode_multipart(data)
        return _Posted()

    monkeypatch.setattr(app_module.requests, "post", fake_post)
    monkeypatch.setattr(app_module.KonfAIAppClient, "stream_logs", lambda self, job_id: None)
    monkeypatch.setattr(app_module.KonfAIAppClient, "download_result", lambda self, job_id, output: None)

    client = app_module.KonfAIAppClient.__new__(app_module.KonfAIAppClient)
    client.app = "demo"  # type: ignore[attr-defined]
    client.remote_server = types.SimpleNamespace(  # type: ignore[attr-defined]
        get_url=lambda: "http://server", get_headers=lambda: {}, verify=True
    )
    captured["client"] = client
    return captured
