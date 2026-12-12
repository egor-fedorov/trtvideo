"""Local promotion rehearsal: a real loopback registry, tiny indexes and a simulated GPU gate."""

import hashlib
import io
import json
import os
import runpy
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

SCRIPT = Path(__file__).resolve().parents[2] / ".github/scripts/release-images.sh"
REGISTRY = "registry:2@sha256:a3d8aaa63ed8681a604f1dea0aa03f100d5895b6a58ace528858a7b332415373"
INDEX = "application/vnd.oci.image.index.v1+json"
MANIFEST = "application/vnd.oci.image.manifest.v1+json"
CONFIG = "application/vnd.oci.image.config.v1+json"
VERSION = "1.2.3"
REVISION = "a" * 40


def descriptor(media_type, data):
    return {
        "mediaType": media_type,
        "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
        "size": len(data),
    }


def request(url, method, data=None, *, media_type=INDEX):
    req = Request(
        url, data=data, method=method, headers={"Content-Type": media_type, "Accept": INDEX}
    )
    with urlopen(req, timeout=10) as response:
        return response.headers


def seed(repo, tag, generation):
    """Upload a scratch linux/amd64 index; registry behavior is not mocked."""
    api = f"http://{repo.split('/', 1)[0]}/v2/{repo.split('/', 1)[1]}"
    platform = {"os": "linux", "architecture": "amd64"}
    config = json.dumps(
        {
            **platform,
            "rootfs": {"type": "layers", "diff_ids": []},
            "config": {"Labels": {"generation": generation, "repo": repo}},
        }
    ).encode()
    blob = descriptor(CONFIG, config)
    upload = request(f"{api}/blobs/uploads/", "POST")["Location"]
    separator = "&" if "?" in upload else "?"
    request(
        upload + separator + "digest=" + blob["digest"],
        "PUT",
        config,
        media_type="application/octet-stream",
    )
    manifest = json.dumps(
        {"schemaVersion": 2, "mediaType": MANIFEST, "config": blob, "layers": []}
    ).encode()
    image = descriptor(MANIFEST, manifest)
    request(f"{api}/manifests/{image['digest']}", "PUT", manifest, media_type=MANIFEST)
    index = json.dumps(
        {"schemaVersion": 2, "mediaType": INDEX, "manifests": [{**image, "platform": platform}]}
    ).encode()
    return request(f"{api}/manifests/{tag}", "PUT", index)["Docker-Content-Digest"]


def read_tag(repo, tag):
    host, path = repo.split("/", 1)
    try:
        return request(f"http://{host}/v2/{path}/manifests/{tag}", "HEAD")["Docker-Content-Digest"]
    except HTTPError as exc:
        if exc.code != 404:
            raise
        exc.close()
        return None


class ImageNamesTest(unittest.TestCase):
    def test_upstream_and_renamed_fork(self):
        for repository in ("egor-fedorov/trtvideo", "Mixed-Owner/MyFork"):
            result = subprocess.check_output(["bash", SCRIPT, "image-env", repository], text=True)
            image = f"ghcr.io/{repository.lower()}"
            self.assertEqual(
                result.splitlines(),
                [f"IMAGE_NAME={image}", f"MODEL_TOOLS_IMAGE_NAME={image}-model-tools"],
            )

    def test_invalid_repository_writes_no_environment(self):
        result = subprocess.run(
            ["bash", SCRIPT, "image-env", "Owner/Repo\nOTHER=value"], capture_output=True
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b"")


class DigestRecordTest(unittest.TestCase):
    def test_inventory_comes_from_the_requested_digest_or_fails_closed(self):
        digest = "sha256:" + "a" * 64
        image = "ghcr.io/example/tools"
        ref = f"{image}@{digest}"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docker = root / "docker"
            docker.write_text(
                '#!/bin/sh\ntest "$*" = "run --rm --network none -i $REF bash -s" || exit 2\n'
                "exec bash -s\n"
            )
            dpkg = root / "dpkg-query"
            dpkg.write_text(
                '#!/bin/sh\nprintf "%s\\n" "installed ffmpeg 1" "installed libx264-1 2"\n'
                'test -n "$MISSING_X265" || echo "installed libx265-1 3"\n'
            )
            docker.chmod(0o700)
            dpkg.chmod(0o700)
            env = {**os.environ, "PATH": f"{root}:{os.environ['PATH']}", "REF": ref}
            command = ["bash", SCRIPT, "record", ref, f"v{VERSION}", REVISION]
            record = subprocess.check_output(command, env={**env, "MISSING_X265": ""}, text=True)
            self.assertEqual(
                record.splitlines(),
                [
                    f"image={image}",
                    f"digest={digest}",
                    f"release=v{VERSION}",
                    f"source_revision={REVISION}",
                    "ubuntu_packages:",
                    "  ffmpeg=1",
                    "  libx264-1=2",
                    "  libx265-1=3",
                ],
            )
            failed = subprocess.run(command, env={**env, "MISSING_X265": "1"}, capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(failed.stdout, b"")
            self.assertIn(b"Missing installed", failed.stderr)


class LookupTest(unittest.TestCase):
    def test_only_a_structured_manifest_404_means_absent(self):
        unknown = b'{"errors":[{"code":"MANIFEST_UNKNOWN"}]}'
        cases = [
            (404, unknown, True),
            (404, b'{"errors":[{"code":"NAME_UNKNOWN"}]}', True),
            (404, b'{"errors":[]}', False),
            (404, b'{"errors":[{"code":"MANIFEST_UNKNOWN"},{"code":"DENIED"}]}', False),
            (404, b"404 page not found", False),
            (401, unknown, False),
            (403, unknown, False),
            (429, unknown, False),
            (503, unknown, False),
        ]
        with patch("urllib.request.build_opener") as build:
            resolve = runpy.run_path(str(SCRIPT.with_name("registry-digest.py")))["resolve"]
            for status, body, missing in cases:
                with self.subTest(status=status, body=body):
                    build().open.side_effect = HTTPError(
                        "url", status, "lookup", {}, io.BytesIO(body)
                    )
                    if missing:
                        self.assertEqual(resolve("127.0.0.1:5000/example:v1"), "")
                    else:
                        with self.assertRaises((HTTPError, ValueError)):
                            resolve("127.0.0.1:5000/example:v1")
            build().open.side_effect = URLError("unavailable")
            with self.assertRaises(URLError):
                resolve("127.0.0.1:5000/example:v1")

    def test_token_errors_are_not_missing_tags(self):
        with (
            patch.dict(os.environ, GITHUB_ACTOR="runner", GH_TOKEN="test-only"),
            patch("urllib.request.build_opener") as build,
        ):
            resolve = runpy.run_path(str(SCRIPT.with_name("registry-digest.py")))["resolve"]
            build().open.side_effect = HTTPError(
                "url", 404, "token service", {}, io.BytesIO(b'{"errors":[{"code":"NAME_UNKNOWN"}]}')
            )
            with self.assertRaises(HTTPError):
                resolve("ghcr.io/owner/example:v1")
            self.assertEqual(build().open.call_count, 1)

    def test_scoped_ghcr_read_verifies_returned_bytes(self):
        body = b'{"schemaVersion":2}'
        digest = "sha256:" + hashlib.sha256(body).hexdigest()
        with (
            patch.dict(os.environ, GITHUB_ACTOR="runner", GH_TOKEN="test-only"),
            patch("urllib.request.build_opener") as build,
        ):
            resolve = runpy.run_path(str(SCRIPT.with_name("registry-digest.py")))["resolve"]
            for expected in (digest, "sha256:" + "0" * 64, None):
                with self.subTest(header=expected):
                    response = io.BytesIO(body)
                    response.headers = {"Docker-Content-Digest": expected}
                    response.status = 200
                    build().open.side_effect = [io.BytesIO(b'{"token":"pull-token"}'), response]
                    if expected == digest:
                        self.assertEqual(resolve("ghcr.io/owner/example:v1"), digest)
                    else:
                        with self.assertRaises(ValueError):
                            resolve("ghcr.io/owner/example:v1")
                    token, manifest = (call.args[0] for call in build().open.call_args_list[-2:])
                    self.assertTrue(token.full_url.startswith("https://ghcr.io/token?"))
                    self.assertIn("scope=repository%3Aowner%2Fexample%3Apull", token.full_url)
                    self.assertTrue(token.get_header("Authorization").startswith("Basic "))
                    self.assertEqual(
                        manifest.full_url, "https://ghcr.io/v2/owner/example/manifests/v1"
                    )
                    self.assertEqual(manifest.get_header("Authorization"), "Bearer pull-token")


class PromotionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        container = subprocess.check_output(
            [
                "docker",
                "run",
                "--rm",
                "-d",
                "-e",
                "REGISTRY_STORAGE_DELETE_ENABLED=true",
                "-p",
                "127.0.0.1::5000",
                REGISTRY,
            ],
            text=True,
        ).strip()
        cls.addClassCleanup(subprocess.run, ["docker", "stop", container], check=True)
        cls.host = subprocess.check_output(
            ["docker", "port", container, "5000/tcp"], text=True
        ).strip()
        assert cls.host.startswith("127.0.0.1:")
        for _ in range(50):
            try:
                request(f"http://{cls.host}/v2/", "GET")
                break
            except URLError:
                time.sleep(0.1)
        else:
            raise RuntimeError("Loopback registry did not become ready")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "test@example.org")
        self.git("config", "user.name", "Release test")
        self.git("commit", "--allow-empty", "-qm", "Release")
        self.git("tag", "-a", f"v{VERSION}", "-m", "Annotated")
        self.revision = self.git("rev-parse", "HEAD")
        self.git("clone", "--bare", "-q", ".", "origin.git")
        self.git("remote", "add", "origin", "origin.git")
        self.repos = [f"{self.host}/{self._testMethodName}/{name}" for name in ("prod", "tools")]
        self.old = [seed(repo, "latest", "old") for repo in self.repos]
        self.new = [seed(repo, "candidate-123", "new") for repo in self.repos]
        self.refs = [f"{r}@{d}" for r, d in zip(self.repos, self.new, strict=True)]
        (self.root / "Makefile").write_text(
            f'test-release-gpu:\n\t@test "$(IMAGE)" = {self.refs[0]}\n'
            f'\t@test "$(MODEL_TOOLS_IMAGE)" = {self.refs[1]}\n\t@test -z "$$FAIL_TOOLS"\n'
        )
        self.env = {
            **os.environ,
            "PATH": f"{self.root}:{os.environ['PATH']}",
            "REAL_DOCKER": shutil.which("docker"),
            "GITHUB_REPOSITORY": "local/rehearsal",
            "CURRENT_RELEASE": f"v{VERSION}",
            "FAIL_TOOLS": "",
        }
        gh = self.root / "gh"
        gh.write_text(
            '#!/bin/sh\ntest "$*" = "api repos/local/rehearsal/releases/latest --jq .tag_name" '
            '|| exit 2\necho "$CURRENT_RELEASE"\n'
        )
        gh.chmod(0o700)

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def publish(self, *, prerelease=False, fails=False, **env):
        result = subprocess.run(
            [
                "bash",
                SCRIPT,
                "publish",
                *self.refs,
                VERSION,
                self.revision,
                str(prerelease).lower(),
            ],
            cwd=self.root,
            env={**self.env, **env},
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode == 0, not fails, result.stdout + result.stderr)

    def tags(self, tag):
        return [read_tag(r, tag) for r in self.repos]

    def test_record_candidate(self):
        command = ["bash", SCRIPT, "candidate", self.refs[0], "candidate-456"]
        for _ in range(2):
            subprocess.run(command, check=True, capture_output=True)
        command[3] = f"{self.repos[0]}@{self.old[0]}"
        conflict = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(conflict.returncode, 0)
        self.assertIn("Refusing to replace", conflict.stderr)
        self.assertEqual(self.tags("candidate-456"), [self.new[0], None])
        self.assertEqual(self.tags("latest"), self.old)

    def test_stable_and_retry(self):
        for _ in range(2):
            self.publish()
            for tag in (VERSION, f"v{VERSION}", f"sha-{self.revision}", "latest"):
                self.assertEqual(self.tags(tag), self.new)

    def test_prerelease_and_old_stable(self):
        self.publish(prerelease=True)
        self.assertEqual(self.tags("latest"), self.old)
        self.assertEqual(self.tags(f"v{VERSION}"), self.new)
        self.publish(CURRENT_RELEASE="v2.0.0")
        self.assertEqual(self.tags("latest"), self.old)

    def test_second_gate_failure(self):
        self.publish(fails=True, FAIL_TOOLS="1")
        self.assertEqual(self.tags("latest"), self.old)
        for tag in (VERSION, f"v{VERSION}", f"sha-{self.revision}"):
            self.assertEqual(self.tags(tag), [None, None])

    def test_tag_changes_during_gpu_gate(self):
        self.git("commit", "--allow-empty", "-qm", "Other")
        self.git("push", "-q", "origin", "main")
        self.git("checkout", "-q", "--detach", self.revision)
        with (self.root / "Makefile").open("a") as makefile:
            makefile.write(f'\t@git --git-dir=origin.git tag "$$CHANGE" v{VERSION}\n')
        for action in ("-f", "-d"):
            with self.subTest(action=action):
                self.git("--git-dir=origin.git", "tag", "-f", f"v{VERSION}", self.revision)
                self.publish(fails=True, CHANGE=action)
                self.assertEqual(self.tags("latest"), self.old)
                for tag in (VERSION, f"v{VERSION}", f"sha-{self.revision}"):
                    self.assertEqual(self.tags(tag), [None, None])

    def test_candidate_retention_does_not_remove_promoted_digest(self):
        self.publish()
        repo = self.repos[0]
        abandoned = seed(repo, "candidate-456", "abandoned")

        # Registry v2 has no GHCR version IDs/timestamps; supply example API metadata.
        def version(digest, tags, updated_at="2000-01-01T00:00:00Z"):
            return {
                "id": 123,
                "name": digest,
                "updated_at": updated_at,
                "metadata": {"package_type": "container", "container": {"tags": tags}},
            }

        old = version(abandoned, ["candidate-456"])
        versions = [old, version(self.new[0], ["candidate-123", VERSION, "latest"])]
        for alias in (
            VERSION,
            f"v{VERSION}",
            f"sha-{self.revision}",
            "latest",
            "custom",
            "candidate-x",
        ):
            versions.append(version(self.new[0], ["candidate-123", alias]))
        versions.extend(
            [
                version(self.new[0], []),
                version(abandoned, ["candidate-456"], "2099-01-01T00:00:00Z"),
            ]
        )
        output = subprocess.check_output(
            ["jq", "-cf", SCRIPT.with_name("review-release-candidates.jq")],
            input=json.dumps(versions),
            text=True,
        )
        self.assertEqual([json.loads(line)["digest"] for line in output.splitlines()], [abandoned])
        # Rehearse version-by-digest removal only in this test's disposable registry.
        self.assertEqual(read_tag(repo, "candidate-456"), abandoned)
        path = repo.split("/", 1)[1]
        request(f"http://{self.host}/v2/{path}/manifests/{abandoned}", "DELETE")
        self.assertIsNone(read_tag(repo, "candidate-456"))
        for tag in ("candidate-123", VERSION, f"v{VERSION}", f"sha-{self.revision}", "latest"):
            self.assertEqual(self.tags(tag), self.new)

    def test_conflict_in_second_package(self):
        conflict = seed(self.repos[1], f"v{VERSION}", "different")
        self.publish(fails=True)
        self.assertEqual(self.tags("latest"), self.old)
        self.assertEqual(self.tags(VERSION), [None, None])
        self.assertEqual(self.tags(f"v{VERSION}"), [None, conflict])

    def test_interrupted_latest(self):
        docker = self.root / "docker"
        docker.write_text(
            '#!/bin/sh\nif [ "$3" = create ] && [ "$6" = "$FAIL_WRITE" ]; then exit 75; fi\n'
            'exec "$REAL_DOCKER" "$@"\n'
        )
        docker.chmod(0o700)
        self.publish(fails=True, FAIL_WRITE=self.repos[1] + ":latest")
        self.assertEqual(self.tags("latest"), [self.new[0], self.old[1]])
        self.publish()
        self.assertEqual(self.tags("latest"), self.new)


if __name__ == "__main__":
    unittest.main()
