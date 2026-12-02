import hashlib
import io
from functools import partial
from http.client import IncompleteRead

import pytest

from trtvideo import pinned_assets
from trtvideo.compatibility import input as compatibility
from trtvideo.demo import workflow as demo

PAYLOAD = b"verified source"


@pytest.fixture(params=[demo, compatibility], ids=["demo", "compatibility"])
def consumer(request, monkeypatch):
    module = request.param
    monkeypatch.setattr(module, "VIDEO_SIZE_BYTES", len(PAYLOAD))
    monkeypatch.setattr(module, "VIDEO_SHA256", hashlib.sha256(PAYLOAD).hexdigest())
    if module is demo:
        return partial(demo.download_video, force=False), demo.DemoError
    return compatibility.download_pinned_source, compatibility.CompatibilityInputError


def test_cache_policies_and_verified_download(tmp_path, monkeypatch, consumer):
    download, error = consumer
    path = tmp_path / "source.webm"
    monkeypatch.setattr(
        pinned_assets.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(PAYLOAD)
    )
    download(path)
    assert path.read_bytes() == PAYLOAD
    monkeypatch.setattr(
        pinned_assets.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("download")
    )
    download(path)
    path.write_bytes(b"invalid")
    with pytest.raises(error, match="invalid"):
        download(path)
    assert path.read_bytes() == b"invalid"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("body", [b"short", b"x" * len(PAYLOAD)], ids=["size", "digest"])
def test_corrupt_download_is_not_published(tmp_path, monkeypatch, consumer, body):
    download, error = consumer
    monkeypatch.setattr(pinned_assets.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(body))
    with pytest.raises(error, match="size/SHA256"):
        download(tmp_path / "source.webm")
    assert not list(tmp_path.iterdir())


def test_interrupted_force_preserves_prior_file_and_retry_replaces_it(tmp_path, monkeypatch):
    path = tmp_path / "source.webm"
    path.write_bytes(b"old")
    monkeypatch.setattr(demo, "VIDEO_SIZE_BYTES", len(PAYLOAD))
    monkeypatch.setattr(demo, "VIDEO_SHA256", hashlib.sha256(PAYLOAD).hexdigest())

    class Interrupted(io.BytesIO):
        def read(self, size=-1):
            if self.tell():
                raise IncompleteRead(b"", 1)
            return super().read(1)

    monkeypatch.setattr(
        pinned_assets.urllib.request, "urlopen", lambda *a, **kw: Interrupted(PAYLOAD)
    )
    with pytest.raises(demo.DemoError, match="download failed"):
        demo.download_video(path, force=True)
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]
    monkeypatch.setattr(
        pinned_assets.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(PAYLOAD)
    )
    demo.download_video(path, force=True)
    assert path.read_bytes() == PAYLOAD
