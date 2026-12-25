# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pyyaml==6.0.4"]
# ///
"""Exercise the actual inline release guards without a release, credentials or GPU."""

import hashlib
import os
import runpy
import shlex
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/release.yml"
JOBS = yaml.safe_load(WORKFLOW.read_text())["jobs"]
TAG = "v1.2.3"


def step(job, step_id):
    return next(s for s in JOBS[job]["steps"] if s.get("id") == step_id)


class SourceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "test@example.org")
        self.git("config", "user.name", "Release test")
        self.git("commit", "--allow-empty", "-qm", "Release")
        self.revision = self.git("rev-parse", "HEAD")
        self.git("tag", TAG)
        self.git("init", "--bare", "-q", "../origin.git")
        self.git("remote", "add", "origin", "../origin.git")
        self.git("push", "-q", "origin", "main", f"refs/tags/{TAG}")

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.repo, text=True).strip()

    def verify(self, job, *, error=None, **env):
        output = self.root / job
        result = subprocess.run(
            ["bash", "-c", step(job, "source")["run"]],
            cwd=self.repo,
            env={
                **os.environ,
                "GITHUB_SHA": self.revision,
                "GITHUB_REF": f"refs/tags/{TAG}",
                "GITHUB_OUTPUT": str(output),
                "RELEASE_TAG": TAG,
                **env,
            },
            capture_output=True,
            text=True,
        )
        if error is None:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(output.read_text(), f"revision={self.revision}\n")
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            self.assertFalse(output.exists())

    def test_both_runners_verify_immediately_after_pinned_checkout(self):
        for job, ref in (
            ("prepare", "${{ github.sha }}"),
            ("publish", "${{ needs.prepare.outputs.revision }}"),
        ):
            checkout, guard = JOBS[job]["steps"][:2]
            self.assertTrue(checkout["uses"].startswith("actions/checkout@"))
            self.assertEqual(checkout["with"]["ref"], ref)
            self.assertEqual(checkout["with"]["fetch-depth"], 0)
            self.assertEqual(guard, step("prepare", "source"))
            self.assertNotIn("if", guard)
        revision = JOBS["prepare"]["outputs"]["revision"]
        self.assertEqual(revision, "${{ steps.source.outputs.revision }}")

    def test_annotated_tag_and_older_commit_on_main(self):
        self.git("tag", "-fa", TAG, "-m", "Annotated")
        self.git("commit", "--allow-empty", "-qm", "Next")
        self.git("push", "-q", "origin", "main", f"+refs/tags/{TAG}")
        self.git("checkout", "-q", "--detach", self.revision)
        self.verify("prepare")
        self.verify("publish")

    def test_deleted_remote_tag_rejects_retry_with_stale_local_tag(self):
        self.verify("prepare")
        self.git("push", "-q", "origin", f":refs/tags/{TAG}", f"HEAD:refs/heads/{TAG}")
        self.assertEqual(self.git("rev-parse", f"refs/tags/{TAG}"), self.revision)
        self.verify("publish", error="Cannot fetch release tag")

    def test_retargeted_remote_tag_rejects_retry_with_stale_local_tag(self):
        self.verify("prepare")
        self.git("commit", "--allow-empty", "-qm", "Moved")
        self.git("push", "-q", "origin", "main", f"+HEAD:refs/tags/{TAG}")
        self.git("checkout", "-q", "--detach", self.revision)
        self.assertEqual(self.git("rev-parse", f"refs/tags/{TAG}"), self.revision)
        self.verify("publish", error="source mismatch")

    def test_tag_moved_between_jobs_even_with_same_named_branch(self):
        self.verify("prepare")
        self.git("branch", TAG)
        self.git("commit", "--allow-empty", "-qm", "Other")
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.git("tag", "-f", TAG)
        self.git("checkout", "-q", "--detach", self.revision)
        self.verify("publish", error="source mismatch")

    def test_checkout_and_tag_agree_but_event_differs(self):
        self.verify("prepare", error="source mismatch", GITHUB_SHA="a" * 40)

    def test_wrong_checkout(self):
        self.git("commit", "--allow-empty", "-qm", "Other")
        self.verify("publish", error="source mismatch")

    def test_not_on_main(self):
        self.git("commit", "--allow-empty", "-qm", "Unmerged")
        self.git("tag", "-f", TAG)
        revision = self.git("rev-parse", "HEAD")
        self.verify("prepare", error="not contained in origin/main", GITHUB_SHA=revision)

    def test_dirty_checkout(self):
        (self.repo / "untracked").touch()
        self.verify("publish", error="dirty")

    def test_release_version_must_match_and_only_prereleases_accept_rc(self):
        for version, tag, prerelease, valid in (
            ("1.2.3", TAG, False, True),
            ("1.2.4", TAG, False, False),
            ("1.2.3rc1", TAG + "rc1", False, False),
            ("1.2.3rc1", TAG + "rc1", True, True),
            ("1.2.3rc1", TAG, True, False),
        ):
            with self.subTest(version=version, tag=tag, prerelease=prerelease):
                (self.repo / "pyproject.toml").write_text(f'[project]\nversion = "{version}"\n')
                result = subprocess.run(
                    ["bash", "-c", step("prepare", "version")["run"]],
                    cwd=self.repo,
                    env={
                        **os.environ,
                        "PRERELEASE": str(prerelease).lower(),
                        "RELEASE_TAG": tag,
                        "GITHUB_OUTPUT": str(self.root / "version"),
                    },
                    capture_output=True,
                )
                self.assertEqual(result.returncode == 0, valid, result.stderr)


class ExportRuntimeTest(unittest.TestCase):
    def test_cpu_install_example_matches_export_pins(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        pins = [
            req.split(";")[0] for req in project["optional-dependencies"]["export"] if "+cpu" in req
        ]
        docs = (ROOT / "docs/TESTING.md").read_text().splitlines()
        command = next(line for line in docs if "https://download.pytorch.org/whl/cpu" in line)
        self.assertCountEqual([arg for arg in shlex.split(command) if "+cpu" in arg], pins)

    def test_rejects_cuda_runtime_and_wrong_wheel_variants(self):
        for cuda, torch, vision, package in (
            ("13.5", "1+cpu", "1+cpu", "torch"),
            (None, "1+cu135", "1+cpu", "torch"),
            (None, "1+cpu", "1+cu135", "torchvision"),
        ):
            modules = {
                "torch": SimpleNamespace(__version__=torch, version=SimpleNamespace(cuda=cuda)),
                "torchvision": SimpleNamespace(__version__=vision),
                "spandrel": SimpleNamespace(__name__="spandrel"),
                "onnxruntime": SimpleNamespace(__name__="onnxruntime"),
            }
            with (
                self.subTest(cuda=cuda, torch=torch, torchvision=vision),
                patch.dict(sys.modules, modules),
                self.assertRaisesRegex(SystemExit, f"CPU-only {package} build"),
            ):
                runpy.run_path(str(ROOT / ".github/scripts/check-export-runtime.py"))


class DistributionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dist = self.root / "dist"
        self.dist.mkdir()
        self.wheel = self.dist / "trtvideo-1.2.3-py3-none-any.whl"
        self.sdist = self.dist / "trtvideo-1.2.3.tar.gz"
        self.wheel.write_bytes(b"wheel")
        self.sdist.write_bytes(b"source")
        self.checksums = "\n".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
            for p in (self.wheel, self.sdist)
        )

    def test_build_records_both_hashes_and_consumers_reject_changed_files(self):
        output = self.root / "output"
        subprocess.run(
            ["bash", "-c", step("prepare", "distributions")["run"]],
            cwd=self.dist,
            env={**os.environ, "GITHUB_OUTPUT": str(output), "GITHUB_STEP_SUMMARY": os.devnull},
            check=True,
        )
        self.assertEqual(output.read_text(), f"checksums<<EOF\n{self.checksums}\nEOF\n")
        for job in ("publish", "pypi"):
            command = ["bash", "-c", step(job, "verify-dist")["run"]]
            env = {**os.environ, "CHECKSUMS": self.checksums}
            subprocess.run(command, cwd=self.dist, env=env, check=True)
            for path in (self.wheel, self.sdist, self.dist / "extra.zip"):
                with self.subTest(job=job, path=path.name):
                    original = path.read_bytes() if path.exists() else None
                    path.write_bytes(b"unexpected")
                    result = subprocess.run(command, cwd=self.dist, env=env, capture_output=True)
                    self.assertNotEqual(result.returncode, 0)
                    if original is None:
                        path.unlink()
                    else:
                        path.write_bytes(original)

    def test_release_manifest_identifies_both_images_and_only_stable_distributions(self):
        revision = "a" * 40
        prod = "ghcr.io/example/project@sha256:" + "b" * 64
        tools = "ghcr.io/example/project-model-tools@sha256:" + "c" * 64
        constraints = []
        for extra in ("gpu", "demo"):
            path = self.root / f"trtvideo-{extra}-constraints.txt"
            path.write_text(f"example-{extra}==1.0\n")
            constraints.append(path)
        for prerelease in (True, False):
            subprocess.run(
                ["bash", "-c", step("publish", "manifest")["run"]],
                env={
                    **os.environ,
                    "RUNNER_TEMP": str(self.root),
                    "PRERELEASE": str(prerelease).lower(),
                    "RELEASE_TAG": TAG,
                    "REVISION": revision,
                    "PRODUCTION": prod,
                    "MODEL_TOOLS": tools,
                    "CHECKSUMS": "" if prerelease else self.checksums,
                },
                check=True,
            )
            expected = (
                f"release={TAG}\nsource_revision={revision}\n"
                f"production={prod}\nmodel_tools={tools}\n"
            )
            if not prerelease:
                expected += f"python_sha256:\n{self.checksums}\n"
                expected += "native_constraints_sha256:\n"
                for path in constraints:
                    expected += f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
            self.assertEqual((self.root / "trtvideo-release.txt").read_text(), expected)

    def test_only_stable_releases_attach_native_constraints(self):
        attach = step("publish", "attach")
        self.assertEqual(attach["env"]["PRERELEASE"], "${{ github.event.release.prerelease }}")
        for prerelease in (True, False):
            args = subprocess.check_output(
                ["bash", "-c", 'gh() { printf "%s\\n" "$@"; }\n' + attach["run"]],
                cwd=self.root,
                env={
                    **os.environ,
                    "PRERELEASE": str(prerelease).lower(),
                    "RELEASE_TAG": TAG,
                    "GITHUB_REPOSITORY": "example/project",
                    "GITHUB_STEP_SUMMARY": os.devnull,
                    "IMAGE_NAME": "production",
                    "IMAGE_DIGEST": "digest",
                    "MODEL_TOOLS_IMAGE_NAME": "tools",
                    "MODEL_TOOLS_DIGEST": "digest",
                },
                text=True,
            ).splitlines()
            expected = [
                "trtvideo-release.txt",
                "trtvideo-image-digest.txt",
                "trtvideo-model-tools-image-digest.txt",
            ]
            if not prerelease:
                expected.extend(["trtvideo-gpu-constraints.txt", "trtvideo-demo-constraints.txt"])
            self.assertCountEqual([arg for arg in args if arg.endswith(".txt")], expected)


if __name__ == "__main__":
    unittest.main()
