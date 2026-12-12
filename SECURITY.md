# Security Policy

## Supported Versions

Security fixes target `main` and the latest published release. If you use an
older release, a maintainer may ask whether the issue reproduces on a
supported revision.

## Reporting A Vulnerability

Use [GitHub private vulnerability reporting](https://github.com/egor-fedorov/trtvideo/security/advisories/new).
Do not open a public issue, discussion, or pull request for a suspected
vulnerability.

Include:

- the affected release or commit and how it was installed (image digest or
  native package version);
- impact and the conditions required to trigger it;
- minimal reproduction steps or a proof of concept;
- relevant host, GPU, driver, Docker, CUDA, and TensorRT versions;
- any known workaround.

Remove credentials, private media, proprietary model data, absolute host paths,
hostnames, and GPU UUIDs from the report. Reports are handled on a best-effort
basis; this project does not currently promise a response or remediation SLA.

Vulnerabilities originating in TensorRT, CUDA, CV-CUDA, FFmpeg,
PyNvVideoCodec, Docker, or another dependency should also be reported to the
appropriate upstream project. Report them here as well when the project's
default configuration or integration materially changes their impact.

## Model Artifacts

Treat loading a TensorRT engine as running code from its producer. Use trusted
checkpoints, ONNX graphs and external weights. Prefer building an engine in
your own controlled environment. For a supplied engine, verify its origin
independently before use. A matching SHA-256 from the same download, a color
declaration or a community compatibility report does not establish trust.

## Dependency Review

Keep Dependabot alerts enabled and triage advisories as they arrive, without
waiting for a scheduled update. Automatic security PRs and auto-merge stay off.

The [Dependabot configuration](.github/dependabot.yml) proposes monthly version
updates for two sets of dependencies:

- GitHub Actions in workflows and the release composite action are grouped,
  including major updates. Review migration notes for each major update in
  the group and keep external actions pinned to full commit SHAs.
- Ruff, mypy, ty, and pytest in a single dev-tools PR. Keep ty exactly pinned
  and the other tools within their declared ranges. Inspect the shared
  `uv.lock` diff: tool dependencies may change, unrelated runtime packages
  must not. Rebuild the checks image with `make build-dev` before `make check`.

Update the NVIDIA base image, GPU runtime libraries, and model export stack
manually as compatible sets. Exercise decode, inference, and encode for runtime
changes, and model export and conformance for export changes. Keep historical
benchmark pins separate from production upgrades.

When updating dependencies or preparing a release, maintainers review upstream
advisories against the Python versions pinned in `uv.lock`, the GitHub Actions
revisions used by workflows, and the OS and runtime packages in each candidate
image's SBOM. CodeQL checks project code; an SBOM lists components. Neither is
a vulnerability scan of the shipped images.

For an affected version, record which installs or image digests are exposed.
Submit a reviewed update to the affected pin and run the applicable checks in
the [testing guide](docs/TESTING.md). If an upstream fix cannot yet be used,
document the mitigation or remaining exposure in the private report.
