# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pyyaml==6.0.4"]
# ///
"""Exercise the actual inline release guards without a release, credentials or GPU."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/release.yml"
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
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")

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
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.git("checkout", "-q", "--detach", self.revision)
        self.verify("prepare")
        self.verify("publish")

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


if __name__ == "__main__":
    unittest.main()
