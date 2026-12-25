"""Validate tuned sweep evidence and select one winner per competitor."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmarks.scripts.contracts.manifest import (
    ManifestContractError,
    RunExpectation,
    RunIdentity,
    VideoPolicy,
    artifact_path,
    execution_profile,
    load_json,
    validate_run_manifest,
    validate_sdr_conversion,
    validate_video_measurement,
)
from benchmarks.scripts.contracts.model_space import (
    validate_inference_report,
    verify_tensor_captures,
)
from benchmarks.scripts.contracts.numbers import is_integer
from benchmarks.scripts.contracts.repeatability import verify_repeats
from benchmarks.scripts.contracts.winner_quality import (
    quality_requirements,
    tensor_report_expectation,
)
from benchmarks.scripts.quality.preflight_tas import PreflightError, load_preflight_report
from benchmarks.scripts.runtime.io import read_json_snapshot, read_verified_json
from benchmarks.scripts.runtime.suite import compute_suite_statistics, should_extend_suite
from benchmarks.scripts.tuning.adaptive import (
    CandidatePoint,
    has_confirmed_decline,
    resource_medians,
    select_peak_equivalent,
    sentinel_recovers,
    shortlist,
    stream_count,
    upper_boundary_unresolved,
)
from benchmarks.scripts.tuning.contract import (
    Candidate,
    ImplementationProfile,
    MeasurementPolicy,
    TasCandidate,
    TunedCandidate,
    TuningContract,
)
from benchmarks.scripts.tuning.evidence import EvidencePaths, RepositoryEvidence
from benchmarks.scripts.tuning.resource_limit import (
    ResourceLimitError,
    validate_cuda_oom_record,
)
from benchmarks.scripts.workloads.manifest import WorkloadError, find_clip_variant

PRODUCTS = {
    "vstrt": "vs-mlrt",
    "tas": "TheAnimeScripter",
}


class TuningEvidenceError(RuntimeError):
    """Raised when tuned evidence cannot be read safely."""


def _non_negative_float(value: Any, *, label: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
        raise TuningEvidenceError(f"{label} must be a non-negative finite number")
    return float(value)


@dataclass
class CandidateAssessment:
    """Eligibility and ranking data for one declared candidate."""

    candidate: Candidate
    evidence_complete: bool = True
    errors: list[str] = field(default_factory=list)
    spread_exclusion: str | None = None
    median_fps: float | None = None
    relative_spread: float | None = None
    identity: RunIdentity | None = None
    suite_path: str | None = None
    suite_sha256: str | None = None
    run_sha256: list[str] = field(default_factory=list)
    run_paths: list[str] = field(default_factory=list)
    median_peak_vram_mib: float | None = None
    median_cpu_cores: float | None = None

    @property
    def eligible(self) -> bool:
        return self.evidence_complete and not self.errors and self.spread_exclusion is None

    def reject(self, error: str, *, evidence_complete: bool = True) -> None:
        if error not in self.errors:
            self.errors.append(error)
        if not evidence_complete:
            self.evidence_complete = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate.candidate_id,
            "implementation": self.candidate.implementation,
            "execution_profile": self.candidate.execution_profile(),
            "runner_arguments": self.candidate.runner_arguments(),
            "status": "eligible" if self.eligible else "disqualified",
            "evidence_complete": self.evidence_complete,
            "median_fps": self.median_fps,
            "relative_spread": self.relative_spread,
            **(
                {
                    "median_peak_vram_mib": self.median_peak_vram_mib,
                    "median_cpu_cores": self.median_cpu_cores,
                }
                if isinstance(self.candidate, TasCandidate)
                else {}
            ),
            "identity": self.identity.as_dict() if self.identity is not None else None,
            "evidence": {
                "suite": self.suite_path,
                "suite_sha256": self.suite_sha256,
                "run_sha256": self.run_sha256,
            },
            "errors": [*self.errors, *([self.spread_exclusion] if self.spread_exclusion else [])],
        }


@dataclass(frozen=True)
class TunedRanking:
    """Selection and the measurements used to produce it, from one read of each run."""

    selection: dict[str, Any]
    reconnaissance: list[CandidateAssessment]
    confirmation: list[CandidateAssessment]


def candidate_directory(sweep_dir: Path, candidate: Candidate) -> Path:
    """Return the collision-free root for one candidate."""
    return sweep_dir / "candidates" / candidate.implementation / candidate.candidate_id


def _verified_quality_report(root: Path, record: Any) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise TuningEvidenceError("TAS preflight is missing hashed quality evidence")
    path = artifact_path(root, record.get("path"), label="TAS preflight quality")
    return read_verified_json(
        path,
        sha256=record.get("sha256"),
        label="TAS preflight quality evidence",
        error=TuningEvidenceError,
    )


def load_tas_preflight(
    path: Path,
    *,
    root: Path,
    contract: TuningContract,
    workload: dict[str, Any],
    variant: str,
    engine_sha256: str | None = None,
    tas_engine_sha256: str | None = None,
    workload_sha256: str | None = None,
    gpu_id: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Consume the quality module's verified preflight, never infer failures from exit codes."""
    if not path.is_file():
        raise TuningEvidenceError(f"TAS preflight is missing; run preflight-tas-quality: {path}")
    try:
        report = load_preflight_report(path, root=root, gpu_id=gpu_id)
    except PreflightError as exc:
        raise TuningEvidenceError(f"TAS preflight evidence is invalid: {exc}") from exc
    identity = report["identity"]
    if identity["workload_id"] != workload["id"] or identity["variant"] != variant:
        raise TuningEvidenceError("TAS preflight changed workload or variant")
    for key, expected in (
        ("engine", engine_sha256),
        ("tas_engine", tas_engine_sha256),
        ("workload_manifest", workload_sha256),
    ):
        if expected is not None and identity["files"][key]["sha256"] != expected:
            raise TuningEvidenceError(f"TAS preflight {key} SHA256 changed")
    profiles = report["profiles"]
    if set(profiles) != {
        candidate.candidate_id for candidate in contract.for_implementation("tas")
    }:
        raise TuningEvidenceError("TAS preflight must cover all four I/O configurations")
    result = {}
    for candidate_id, entry in profiles.items():
        candidate = contract.candidate(candidate_id)
        if entry["execution_profile"] != candidate.execution_profile():
            raise TuningEvidenceError("TAS preflight changed candidate execution profile")
        if entry["status"] not in {"valid", "disqualified"}:
            raise TuningEvidenceError(
                "TAS preflight did not prove eligibility or a quality failure"
            )
        evidence = entry["evidence"]
        result[candidate_id] = {
            "status": "valid" if entry["status"] == "valid" else "invalid",
            "execution_profile": candidate.execution_profile(),
            "quality": {
                "inference_parity": evidence["inference"],
                "preprocessing_diagnostic": evidence["preprocessing"],
                **(
                    {"product_output": evidence["product_output"]}
                    if "product_output" in evidence
                    else {}
                ),
            },
        }
    if not any(entry["status"] == "valid" for entry in result.values()):
        raise TuningEvidenceError("No TAS configuration passed preflight quality")
    return result


def _preflight_product_identity(
    comparison: dict[str, Any],
    candidate: Candidate,
    root: Path,
    workload: dict[str, Any],
    variant: str,
) -> RunIdentity:
    manifest = _verified_quality_report(
        root,
        {
            "path": comparison.get("run_manifest"),
            "sha256": comparison.get("run_manifest_sha256"),
        },
    )
    return validate_run_manifest(
        manifest,
        expectation=RunExpectation(
            product=PRODUCTS["tas"],
            workload_id=workload["id"],
            variant=variant,
            benchmark_contract_version=int(workload["benchmark"]["contract_version"]),
            implementation="tas",
            execution_profile=candidate.execution_profile(),
            require_media_validation=True,
            require_hardware_environment=True,
        ),
        checksum_length=64,
    )


def load_disqualifications(
    path: Path | None,
    *,
    contract: TuningContract,
) -> dict[str, dict[str, str]]:
    """Load candidate rejections produced by the full winner quality gate."""
    if path is None or not path.exists():
        return {}
    value = load_json(path)
    if value.get("schema_version") != 1:
        raise TuningEvidenceError("Unsupported disqualification schema version")
    entries = value.get("entries")
    if not isinstance(entries, list):
        raise TuningEvidenceError("Disqualifications entries must be an array")
    known_ids = {candidate.candidate_id for candidate in contract.candidates}
    result: dict[str, dict[str, str]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise TuningEvidenceError("Disqualification entry must be an object")
        candidate_id = entry.get("candidate_id")
        reason = entry.get("reason")
        evidence = entry.get("evidence")
        if candidate_id not in known_ids:
            raise TuningEvidenceError(
                f"Disqualification references unknown candidate: {candidate_id!r}"
            )
        if not isinstance(reason, str) or not reason:
            raise TuningEvidenceError(f"Disqualification {candidate_id} has no reason")
        if not isinstance(evidence, str) or not evidence:
            raise TuningEvidenceError(f"Disqualification {candidate_id} has no evidence path")
        if candidate_id in result:
            raise TuningEvidenceError(f"Duplicate disqualification: {candidate_id}")
        result[str(candidate_id)] = {
            "reason": reason,
            "evidence": evidence,
        }
    return result


def _check_stage_parameters(manifest: dict[str, Any], policy: MeasurementPolicy) -> None:
    parameters = manifest["parameters"]
    expected_parameters = {
        "frames": policy.measured_frames,
        "warmup_frames": policy.warmup_frames,
        "bitrate_validation": policy.bitrate_validation,
    }
    changed = [
        key for key, expected in expected_parameters.items() if parameters.get(key) != expected
    ]
    if changed:
        raise TuningEvidenceError("Performance run changed stage parameters: " + ", ".join(changed))


def _validate_suite(
    assessment: CandidateAssessment,
    *,
    source: EvidencePaths,
    suite_path: Path,
    workload_id: str,
    variant: str,
    contract_version: int,
    max_relative_spread: float,
    policy: MeasurementPolicy,
    video_policy: VideoPolicy,
    allow_unstable: bool = False,
) -> None:
    assessment.suite_path = source.canonical(suite_path)
    if not suite_path.is_file():
        assessment.reject("Performance suite evidence is missing", evidence_complete=False)
        return
    try:
        suite, assessment.suite_sha256 = read_json_snapshot(suite_path, error=TuningEvidenceError)
        unstable = allow_unstable and suite.get("status") == "unstable"
        if suite.get("status") != "valid" and not unstable:
            assessment.reject(f"Performance suite status is {suite.get('status')!r}")
        if suite.get("errors"):
            assessment.reject("Performance suite reported invariant errors")
        if suite.get("workload_id") != workload_id or suite.get("variant") != variant:
            assessment.reject("Performance suite changed workload or variant")
        if suite.get("benchmark_contract_version") != contract_version:
            assessment.reject("Performance suite changed benchmark contract version")
        parameters = suite.get("parameters")
        if not isinstance(parameters, dict):
            raise TuningEvidenceError("Performance suite has no parameters")
        if execution_profile(parameters) != assessment.candidate.execution_profile():
            assessment.reject("Performance suite execution profile changed")
        expected_parameters = policy.suite_parameters()
        changed = [
            key for key, expected in expected_parameters.items() if parameters.get(key) != expected
        ]
        if changed:
            assessment.reject("Performance suite changed stage parameters: " + ", ".join(changed))
        statistics = suite.get("statistics")
        if not isinstance(statistics, dict):
            raise TuningEvidenceError("Performance suite has no statistics")
        runs = suite.get("runs")
        if not isinstance(runs, list) or not runs:
            raise TuningEvidenceError("Performance suite has no run manifests")
        identities = []
        manifests = []
        values = []
        manifest_paths: set[Path] = set()
        for run_index, run in enumerate(runs, start=1):
            if not isinstance(run, dict):
                raise TuningEvidenceError("Performance suite run entry is invalid")
            manifest_path = source.resolve(run.get("manifest", ""))
            if manifest_path in manifest_paths:
                raise TuningEvidenceError("Performance suite repeats a run manifest")
            manifest_paths.add(manifest_path)
            if not is_integer(run.get("index")) or run["index"] != run_index:
                raise TuningEvidenceError("Performance suite run indices must be consecutive")
            expected_path = suite_path.parent.resolve() / f"run-{run_index:02d}" / "manifest.json"
            if manifest_path != expected_path:
                raise TuningEvidenceError("Performance run manifest does not belong to this suite")
            if run.get("status") != "valid":
                raise TuningEvidenceError("Performance suite run entry status is not valid")
            if not manifest_path.is_file():
                raise TuningEvidenceError(f"Performance run manifest is missing: {manifest_path}")
            manifest, digest = read_json_snapshot(manifest_path, error=TuningEvidenceError)
            assessment.run_paths.append(source.canonical(manifest_path))
            assessment.run_sha256.append(digest)
            if not is_integer(manifest.get("run_index")):
                raise TuningEvidenceError("Run manifest changed run index")
            if unstable:
                nvml = manifest.get("measured", {}).get("metrics", {}).get("nvml", {})
                if manifest.get("errors") or nvml.get("valid") is not True or nvml.get("errors"):
                    raise TuningEvidenceError("Unstable confirmation has invalid run telemetry")
            _check_stage_parameters(manifest, policy)
            manifests.append(manifest)
            identities.append(
                validate_run_manifest(
                    manifest,
                    expectation=RunExpectation(
                        product=PRODUCTS[assessment.candidate.implementation],
                        workload_id=workload_id,
                        variant=variant,
                        benchmark_contract_version=contract_version,
                        run_index=run_index,
                        implementation=assessment.candidate.implementation,
                        execution_profile=assessment.candidate.execution_profile(),
                        require_media_validation=True,
                        require_hardware_environment=True,
                    ),
                    checksum_length=64,
                )
            )
            fps = validate_video_measurement(
                manifest, bitrate_validation=policy.bitrate_validation, video_policy=video_policy
            )
            if run.get("end_to_end_fps") != fps:
                raise TuningEvidenceError("Performance suite run FPS differs from its raw manifest")
            values.append(fps)
        verify_repeats(manifests, label="Performance suite")
        computed_statistics = compute_suite_statistics(values)
        changed_statistics = [
            key for key, expected in computed_statistics.items() if statistics.get(key) != expected
        ]
        if changed_statistics:
            assessment.reject(
                "Performance suite statistics differ from raw runs: "
                + ", ".join(changed_statistics)
            )
        assessment.median_fps = computed_statistics["median_fps"]
        assessment.relative_spread = computed_statistics["relative_spread"]
        assert assessment.relative_spread is not None
        if assessment.relative_spread > max_relative_spread:
            reason = (
                "Performance spread exceeds the tuning selection contract "
                f"({assessment.relative_spread:.2%} > {max_relative_spread:.2%})"
            )
            if unstable:
                assessment.spread_exclusion = reason
            else:
                assessment.reject(reason)
        elif unstable:
            assessment.reject("Unstable suite does not exceed the spread threshold")
        # Match SuiteRunner's decision before the extra runs can change the median.
        expected_runs = policy.initial_runs
        if should_extend_suite(values[: policy.initial_runs], policy.spread_threshold):
            expected_runs += policy.extra_runs_on_spread
        if len(runs) != expected_runs:
            assessment.reject(
                "Performance suite run count does not match its initial spread policy"
            )
        first_identity = identities[0]
        if any(
            identity.implementation_key() != first_identity.implementation_key()
            for identity in identities[1:]
        ):
            assessment.reject("Performance runs changed immutable evidence")
        assessment.identity = first_identity
        assessment.median_peak_vram_mib, assessment.median_cpu_cores = resource_medians(manifests)
        if not all(
            cpu.get("accounting") == "getrusage(RUSAGE_CHILDREN)"
            and cpu.get("scope") == "measured-child-process-tree"
            for cpu in (run["measured"]["metrics"]["cpu"] for run in manifests)
        ):
            assessment.reject("Candidate resource accounting is invalid")
    except (ManifestContractError, TuningEvidenceError, ValueError) as exc:
        assessment.reject(str(exc), evidence_complete=False)


def _enforce_shared_contract(assessments: list[CandidateAssessment]) -> None:
    identities = [
        assessment.identity for assessment in assessments if assessment.identity is not None
    ]
    if not identities:
        return
    shared_key = identities[0].shared_model_key()
    for assessment in assessments:
        identity = assessment.identity
        if identity is not None and identity.shared_model_key() != shared_key:
            raise TuningEvidenceError(
                "Tuned evidence changed shared workload, model, encoder, revision, "
                "or CPU/GPU environment contract"
            )
    for implementation in PRODUCTS:
        implementation_assessments = [
            assessment
            for assessment in assessments
            if assessment.candidate.implementation == implementation
            and assessment.identity is not None
        ]
        if not implementation_assessments:
            continue
        implementation_key = implementation_assessments[0].identity
        assert implementation_key is not None
        expected = implementation_key.implementation_key()
        for assessment in implementation_assessments:
            identity = assessment.identity
            assert identity is not None
            if identity.implementation_key() != expected:
                assessment.reject("Candidate changed implementation image or engine")


def _enforce_tuning_session_contract(assessments: list[CandidateAssessment]) -> None:
    identities = [
        assessment.identity for assessment in assessments if assessment.identity is not None
    ]
    if not identities:
        return
    expected_session = identities[0].tuning_session_key()
    if any(identity.tuning_session_key() != expected_session for identity in identities[1:]):
        raise TuningEvidenceError(
            "Tuned evidence changed shared workload, model, encoder, revision, "
            "or CPU/GPU environment contract"
        )
    for implementation in PRODUCTS:
        implementation_identities = [
            assessment.identity
            for assessment in assessments
            if assessment.candidate.implementation == implementation
            and assessment.identity is not None
        ]
        if not implementation_identities:
            continue
        expected_implementation = implementation_identities[0].tuning_implementation_key()
        if any(
            identity.tuning_implementation_key() != expected_implementation
            for identity in implementation_identities[1:]
        ):
            raise TuningEvidenceError(
                f"Tuned evidence changed {implementation} image or engine between search stages"
            )


@dataclass(frozen=True)
class InferenceEvidence:
    """Expectations independent of the failed report, including both confirmed profiles."""

    source: EvidencePaths
    workload: dict[str, Any]
    variant: str
    preflight: dict[str, Any]
    profiles: dict[str, dict[str, Any]]

    def failures(self, path: Path, report: dict[str, Any]) -> dict[str, str]:
        try:
            preflight = self.source.resolve(self.preflight["path"])
            identity = read_verified_json(
                preflight,
                sha256=self.preflight["sha256"],
                label="TAS preflight",
                error=TuningEvidenceError,
            )["identity"]
            pair = path.parent.parent.name
            tas, vstrt = pair.split("__")
            expected = (
                preflight.parent.parent
                / "winner-quality"
                / pair
                / "tensor-quality/inference-parity.json"
            )
            if (
                path != expected
                or identity["workload_id"] != self.workload["id"]
                or identity["variant"] != self.variant
            ):
                raise TuningEvidenceError("Disqualification differs from the tuning session")
            files = identity["files"]
            contract = {
                **quality_requirements(
                    self.workload, find_clip_variant(self.workload, self.variant)
                ),
                "workload_id": self.workload["id"],
                "variant": self.variant,
                "input_sha256": files["input"]["sha256"],
                "onnx_sha256": files["onnx"]["sha256"],
                "engine_hashes": {
                    "trtvideo": files["engine"]["sha256"],
                    "vstrt": files["engine"]["sha256"],
                    "tas": files["tas_engine"]["sha256"],
                },
                "image_ids": {key: image["id"] for key, image in identity["images"].items()},
                "repository_revision": identity["repository_revision"],
                "execution_profile": "tuned",
                "execution_profiles": {"tas": self.profiles[tas], "vstrt": self.profiles[vstrt]},
                "sdr_conversion": validate_sdr_conversion(
                    report["reference"]["execution_profile"]["sdr_conversion"]
                ),
            }
            comparisons = validate_inference_report(
                report, expectation=tensor_report_expectation(contract), rejected=True
            )
            verify_tensor_captures(self.source, path.parent, report=report, contract=contract)
        except (KeyError, TypeError, ValueError, ManifestContractError, WorkloadError) as exc:
            raise TuningEvidenceError(f"Shared-input inference evidence failed: {exc}") from exc
        return {
            key: "; ".join(comparisons[name]["errors"])
            for key, name in PRODUCTS.items()
            if comparisons[name]["status"] == "invalid"
        }


def product_failures(report: dict[str, Any]) -> dict[str, str]:
    """Both competitors producing the same invalid MP4 is a common failure."""
    comparisons = report.get("comparisons")
    if not isinstance(comparisons, list) or not all(isinstance(row, dict) for row in comparisons):
        raise TuningEvidenceError("Invalid quality comparisons")
    failures: dict[str, str] = {}
    seen: set[str] = set()
    for row in comparisons:
        name = next(
            (k for k, product in PRODUCTS.items() if product == row.get("implementation")), None
        )
        if name is None or name in seen:
            raise TuningEvidenceError("Unknown or duplicate quality comparison")
        seen.add(name)
        errors = row.get("errors", [])
        if row.get("status") == "valid" and not errors:
            continue
        if (
            row.get("status") != "invalid"
            or not isinstance(errors, list)
            or not errors
            or not all(isinstance(error, str) and error for error in errors)
        ):
            raise TuningEvidenceError("Invalid candidate quality failure")
        failures[name] = "; ".join(errors)
    if not failures:
        raise TuningEvidenceError(
            "Winner product-output gate failed without a candidate-specific failure"
        )
    if failures.keys() == PRODUCTS.keys():
        hashes = [row.get("output_sha256") for row in comparisons]
        if not all(isinstance(digest, str) and digest for digest in hashes):
            raise TuningEvidenceError("Missing hashes for invalid product outputs")
        if len(set(hashes)) == 1:
            raise TuningEvidenceError(
                f"Both competitors produced the same invalid MP4 ({str(hashes[0])[:12]}): "
                + "; ".join(sorted(set(failures.values())))
                + ". This is a common product-path failure, not evidence against either candidate"
            )
    return failures


def _validate_disqualification(
    assessment: CandidateAssessment,
    rejection: dict[str, str],
    *,
    evidence: InferenceEvidence,
) -> None:
    source = evidence.source
    workload_id = evidence.workload["id"]
    variant = evidence.variant
    evidence_path = source.resolve(rejection["evidence"])
    if not evidence_path.is_file():
        raise TuningEvidenceError(f"Disqualification evidence is missing: {evidence_path}")
    report = load_json(evidence_path)
    if report.get("document_type") not in {
        "inference-parity",
        "product-output-parity",
    }:
        raise TuningEvidenceError("Candidate disqualification is not a full quality report")
    if report.get("status") != "invalid":
        raise TuningEvidenceError(
            "Candidate disqualification must reference an invalid quality report"
        )
    if report.get("workload_id") != workload_id or report.get("variant") != variant:
        raise TuningEvidenceError("Candidate disqualification changed workload or variant")
    implementation = assessment.candidate.implementation
    failures = (
        evidence.failures(evidence_path, report)
        if report["document_type"] == "inference-parity"
        else product_failures(report)
    )
    if failures.get(implementation) != rejection["reason"]:
        raise TuningEvidenceError("Candidate disqualification does not match the recorded failure")
    product = PRODUCTS[implementation]
    comparison = next(row for row in report["comparisons"] if row["implementation"] == product)
    profile = comparison.get("execution_profile")
    if (
        report["document_type"] == "inference-parity" or profile is not None
    ) and profile != assessment.candidate.execution_profile():
        raise TuningEvidenceError("Candidate disqualification execution profile changed")
    run_manifest_value = comparison.get("run_manifest")
    if report["document_type"] == "product-output-parity" and not run_manifest_value:
        raise TuningEvidenceError("Candidate disqualification has no product-output run")
    if run_manifest_value is not None:
        run_manifest_path = source.resolve(run_manifest_value)
        run = read_verified_json(
            run_manifest_path,
            sha256=comparison.get("run_manifest_sha256"),
            label="Disqualified product-output run",
            error=TuningEvidenceError,
        )
        if run["measured"]["output"]["sha256"] != comparison.get("output_sha256"):
            raise TuningEvidenceError("Disqualified product-output hash changed")
        identity = validate_run_manifest(
            run,
            expectation=RunExpectation(
                product=PRODUCTS[assessment.candidate.implementation],
                workload_id=workload_id,
                variant=variant,
                benchmark_contract_version=int(evidence.workload["benchmark"]["contract_version"]),
                implementation=assessment.candidate.implementation,
                execution_profile=assessment.candidate.execution_profile(),
                require_media_validation=True,
            ),
            checksum_length=64,
        )
        if (
            assessment.identity is not None
            and identity.implementation_key() != assessment.identity.implementation_key()
        ):
            raise TuningEvidenceError("Candidate disqualification changed implementation evidence")
    assessment.reject("Full winner quality gate failed: " + rejection["reason"])


def _state_entries(
    value: Any,
    *,
    label: str,
) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise TuningEvidenceError(f"Adaptive search {label} must be an object array")
    return value


def _assessment_point(assessment: CandidateAssessment) -> CandidatePoint:
    if (
        assessment.median_fps is None
        or assessment.relative_spread is None
        or assessment.suite_path is None
    ):
        raise TuningEvidenceError(
            f"Candidate {assessment.candidate.candidate_id} has incomplete statistics: "
            + ", ".join(assessment.errors)
        )
    tas = isinstance(assessment.candidate, TasCandidate)
    return CandidatePoint(
        candidate=assessment.candidate,
        median_fps=assessment.median_fps,
        relative_spread=assessment.relative_spread,
        suite_path=assessment.suite_path,
        median_peak_vram_mib=assessment.median_peak_vram_mib if tas else None,
        median_cpu_cores=assessment.median_cpu_cores if tas else None,
    )


def verify_unstable_confirmation(
    candidate: Candidate,
    *,
    suite_path: Path,
    root: Path,
    policy: MeasurementPolicy,
    workload: dict[str, Any],
    variant: str,
) -> CandidatePoint:
    """Only treat spread as candidate-local when the full set of raw runs proves it."""
    assessment = CandidateAssessment(candidate)
    _validate_suite(
        assessment,
        suite_path=suite_path,
        source=RepositoryEvidence(root),
        policy=policy,
        workload_id=workload["id"],
        contract_version=workload["benchmark"]["contract_version"],
        variant=variant,
        max_relative_spread=policy.max_relative_spread,
        video_policy=VideoPolicy.from_workload(workload, variant),
        allow_unstable=True,
    )
    if assessment.errors or not assessment.spread_exclusion:
        raise TuningEvidenceError(
            f"Unverified unstable confirmation: {suite_path}: {assessment.errors}"
        )
    return _assessment_point(assessment)


def _validate_state_stage(
    entries: list[dict[str, Any]],
    *,
    implementation: str,
    stage: str,
    contract: TuningContract,
    workload_id: str,
    variant: str,
    contract_version: int,
    sweep_dir: Path,
    source: EvidencePaths,
    policy: MeasurementPolicy,
    video_policy: VideoPolicy,
) -> list[CandidateAssessment]:
    assessments = []
    seen = set()
    for entry in entries:
        candidate_id = entry.get("candidate_id")
        if not isinstance(candidate_id, str) or candidate_id in seen:
            raise TuningEvidenceError(
                f"Adaptive search {stage} contains an invalid or duplicate candidate"
            )
        seen.add(candidate_id)
        candidate = contract.candidate(candidate_id)
        if candidate.implementation != implementation:
            raise TuningEvidenceError(f"Adaptive search {stage} changed candidate implementation")
        expected_suite = (
            candidate_directory(sweep_dir, candidate) / stage / "performance" / "suite.json"
        )
        suite_value = entry.get("suite")
        if not isinstance(suite_value, str):
            raise TuningEvidenceError(f"Adaptive search {candidate_id} has no suite path")
        if source.resolve(suite_value) != expected_suite:
            raise TuningEvidenceError(f"Adaptive search {candidate_id} changed its suite path")
        assessment = CandidateAssessment(candidate=candidate)
        _validate_suite(
            assessment,
            source=source,
            suite_path=expected_suite,
            workload_id=workload_id,
            variant=variant,
            contract_version=contract_version,
            max_relative_spread=policy.max_relative_spread,
            policy=policy,
            video_policy=video_policy,
            allow_unstable=stage == "confirmation",
        )
        if assessment.median_fps != entry.get("median_fps"):
            assessment.reject("Adaptive search changed recorded median FPS")
        if assessment.relative_spread != entry.get("relative_spread"):
            assessment.reject("Adaptive search changed recorded relative spread")
        if isinstance(candidate, TasCandidate):
            if (
                entry.get("decode_method") != candidate.decode_method
                or entry.get("writer") != candidate.writer
                or entry.get("cuda_graph") is not True
            ):
                assessment.reject("Finite search changed recorded execution profile")
            if assessment.median_peak_vram_mib != entry.get(
                "median_peak_vram_mib"
            ) or assessment.median_cpu_cores != entry.get("median_cpu_cores"):
                assessment.reject("Finite search changed recorded resource medians")
        elif (
            not is_integer(entry.get("num_streams"))
            or entry["num_streams"] != candidate.num_streams
            or entry.get("cuda_graph") is not candidate.cuda_graph
            or (stage == "reconnaissance" and candidate.cuda_graph)
        ):
            assessment.reject("Adaptive search changed recorded execution profile")
        assessments.append(assessment)
    return assessments


def _validate_finite_completion(
    *,
    state: dict[str, Any],
    tas_identities: dict[str, RunIdentity],
    reconnaissance: list[CandidateAssessment],
    confirmation: list[CandidateAssessment],
    contract: TuningContract,
    workload_id: str,
    variant: str,
    contract_version: int,
    sweep_dir: Path,
    source: EvidencePaths,
) -> None:
    """Require every TAS configuration to have measured or hashed OOM evidence."""
    if state.get("completion_reason") != "grid-exhausted" or "cuda_graph_resource_limit" in state:
        raise TuningEvidenceError("Finite TAS search must exhaust the I/O grid")
    if any(
        key in state for key in ("early_stop_after_streams", "cuda_graph_probe", "resource_limit")
    ):
        raise TuningEvidenceError("Finite TAS search cannot contain stream-search decisions")
    points = [_assessment_point(item) for item in reconnaissance]
    measured_ids = [point.candidate.candidate_id for point in points]
    limits = _state_entries(state.get("resource_limits"), label="TAS resource limits")
    limit_ids = []
    for record in limits:
        candidate_id = record.get("candidate_id")
        if not isinstance(candidate_id, str):
            raise TuningEvidenceError("TAS resource limit has no candidate id")
        candidate = contract.candidate(candidate_id)
        if not isinstance(candidate, TasCandidate):
            raise TuningEvidenceError("TAS resource limit changed implementation")
        limit_ids.append(candidate_id)
        suite = candidate_directory(sweep_dir, candidate) / "reconnaissance/performance/suite.json"
        try:
            validate_cuda_oom_record(
                record,
                candidate=candidate,
                policy=contract.search.reconnaissance,
                workload_id=workload_id,
                variant=variant,
                contract_version=contract_version,
                source=source,
                suite_path=suite,
            )
        except ResourceLimitError as exc:
            raise TuningEvidenceError(f"TAS resource-limit evidence is invalid: {exc}") from exc
    actual = measured_ids + limit_ids
    expected_ids = [
        candidate.candidate_id
        for candidate in contract.for_implementation("tas")
        if candidate.candidate_id in tas_identities
    ]
    expected_exclusions = [
        candidate.candidate_id
        for candidate in contract.for_implementation("tas")
        if candidate.candidate_id not in tas_identities
    ]
    if state.get("quality_exclusions") != expected_exclusions:
        raise TuningEvidenceError("Finite TAS search changed quality exclusions")
    if len(actual) != len(set(actual)) or set(actual) != set(expected_ids):
        raise TuningEvidenceError("Finite TAS search has incomplete or duplicate grid evidence")
    if measured_ids != [
        candidate_id for candidate_id in expected_ids if candidate_id in measured_ids
    ]:
        raise TuningEvidenceError("Finite TAS reconnaissance changed grid order")
    expected_shortlist = [
        candidate.candidate_id
        for candidate in shortlist(points, size=contract.search.shortlist_size)
    ]
    if state.get("shortlist") != expected_shortlist:
        raise TuningEvidenceError("Finite TAS search changed its shortlist")
    if [item.candidate.candidate_id for item in confirmation] != expected_shortlist:
        raise TuningEvidenceError(
            "Finite TAS search must confirm exactly its best three candidates"
        )


def _validate_completion(
    *,
    implementation: str,
    state: dict[str, Any],
    reconnaissance: list[CandidateAssessment],
    confirmation: list[CandidateAssessment],
    contract: TuningContract,
    workload_id: str,
    variant: str,
    contract_version: int,
    sweep_dir: Path,
    source: EvidencePaths,
    tas_identities: dict[str, RunIdentity],
) -> None:
    if implementation == "tas":
        _validate_finite_completion(
            state=state,
            tas_identities=tas_identities,
            reconnaissance=reconnaissance,
            confirmation=confirmation,
            contract=contract,
            workload_id=workload_id,
            variant=variant,
            contract_version=contract_version,
            sweep_dir=sweep_dir,
            source=source,
        )
        return
    reconnaissance_points = [_assessment_point(item) for item in reconnaissance]
    streams = [stream_count(point.candidate) for point in reconnaissance_points]
    if streams != sorted(set(streams)):
        raise TuningEvidenceError(
            f"Adaptive search {implementation} reconnaissance is not stream-ordered"
        )
    reason = state.get("completion_reason")
    early_stop_after = state.get("early_stop_after_streams")
    resource_limit = state.get("resource_limit")
    full_range = list(contract.search.stream_range)
    if early_stop_after is not None and (
        not is_integer(early_stop_after) or early_stop_after not in full_range[:-1]
    ):
        raise TuningEvidenceError("Adaptive search has an invalid early-stop point")
    # The runner probes the sentinel on the first confirmed decline, before filling any gaps.
    first_decline = next(
        (
            streams[index]
            for index in range(len(streams))
            if streams[index] != contract.search.sentinel_streams
            and has_confirmed_decline(
                reconnaissance_points[: index + 1],
                relative_margin=contract.search.decline_margin,
                patience=contract.search.decline_patience,
            )
        ),
        None,
    )
    if first_decline != early_stop_after:
        raise TuningEvidenceError(
            f"Adaptive search {implementation} stopped without a confirmed decline "
            "or missed the first decline"
        )
    if reason in {"range-exhausted", "sentinel-recovery-range-exhausted"}:
        if resource_limit is not None:
            raise TuningEvidenceError(
                f"Adaptive search {implementation} recorded an unexpected resource limit"
            )
        if streams != full_range:
            raise TuningEvidenceError(
                f"Adaptive search {implementation} did not exhaust the stream range"
            )
        if reason == "range-exhausted" and early_stop_after is not None:
            raise TuningEvidenceError(
                f"Adaptive search {implementation} recorded an unexpected early stop"
            )
        if reason == "sentinel-recovery-range-exhausted" and (
            early_stop_after is None
            or not sentinel_recovers(
                reconnaissance_points[: streams.index(early_stop_after) + 1],
                reconnaissance_points[-1],
                relative_margin=contract.search.decline_margin,
            )
        ):
            raise TuningEvidenceError(
                f"Adaptive search {implementation} has no recovered early-stop point"
            )
        if upper_boundary_unresolved(
            reconnaissance_points,
            relative_margin=contract.search.decline_margin,
        ):
            raise TuningEvidenceError(
                f"Adaptive search {implementation} ended at an increasing upper boundary"
            )
    elif reason == "decline-confirmed":
        if resource_limit is not None:
            raise TuningEvidenceError(
                f"Adaptive search {implementation} recorded an unexpected resource limit"
            )
        if not isinstance(early_stop_after, int):
            raise TuningEvidenceError(f"Adaptive search {implementation} has no early-stop point")
        expected = list(range(contract.search.minimum_streams, early_stop_after + 1))
        expected.append(contract.search.sentinel_streams)
        if streams != expected:
            raise TuningEvidenceError(
                f"Adaptive search {implementation} changed the decline-confirmed range"
            )
        regular = [
            point
            for point in reconnaissance_points
            if stream_count(point.candidate) != contract.search.sentinel_streams
        ]
        sentinel = reconnaissance_points[-1]
        if sentinel_recovers(
            regular,
            sentinel,
            relative_margin=contract.search.decline_margin,
        ):
            raise TuningEvidenceError(
                f"Adaptive search {implementation} ignored a recovering sentinel"
            )
    elif reason == "resource-ceiling":
        if not isinstance(resource_limit, dict):
            raise TuningEvidenceError(
                f"Adaptive search {implementation} has no resource-limit evidence"
            )
        candidate_id = resource_limit.get("candidate_id")
        if not isinstance(candidate_id, str):
            raise TuningEvidenceError(
                f"Adaptive search {implementation} resource limit has no candidate"
            )
        candidate = contract.candidate(candidate_id)
        if candidate.implementation != implementation or candidate.cuda_graph:
            raise TuningEvidenceError(
                f"Adaptive search {implementation} changed its resource-limit candidate"
            )
        if resource_limit.get("num_streams") != stream_count(candidate):
            raise TuningEvidenceError(
                f"Adaptive search {implementation} changed its resource-limit stream count"
            )
        expected_suite = (
            candidate_directory(sweep_dir, candidate)
            / "reconnaissance"
            / "performance"
            / "suite.json"
        )
        try:
            validate_cuda_oom_record(
                resource_limit,
                candidate=candidate,
                policy=contract.search.reconnaissance,
                workload_id=workload_id,
                variant=variant,
                contract_version=contract_version,
                source=source,
                suite_path=expected_suite,
            )
        except ResourceLimitError as exc:
            raise TuningEvidenceError(
                f"Adaptive search {implementation} resource-limit evidence is invalid: {exc}"
            ) from exc
        if not streams or stream_count(candidate) <= streams[-1]:
            raise TuningEvidenceError(
                f"Adaptive search {implementation} resource ceiling is not above valid points"
            )
        if early_stop_after is None:
            expected = list(range(contract.search.minimum_streams, stream_count(candidate)))
            if streams != expected:
                raise TuningEvidenceError(
                    f"Adaptive search {implementation} skipped points before its resource ceiling"
                )
        else:
            if (
                not isinstance(early_stop_after, int)
                or stream_count(candidate) != contract.search.sentinel_streams
            ):
                raise TuningEvidenceError(
                    f"Adaptive search {implementation} has an invalid OOM sentinel stop"
                )
            expected = list(range(contract.search.minimum_streams, early_stop_after + 1))
            if streams != expected:
                raise TuningEvidenceError(
                    f"Adaptive search {implementation} has an unproven pre-sentinel decline"
                )
    else:
        raise TuningEvidenceError(
            f"Adaptive search {implementation} has an invalid completion reason"
        )

    expected_shortlist = [
        candidate.candidate_id
        for candidate in shortlist(
            reconnaissance_points,
            size=contract.search.shortlist_size,
        )
    ]
    if state.get("shortlist") != expected_shortlist:
        raise TuningEvidenceError(f"Adaptive search {implementation} changed its shortlist")
    confirmation_by_id = {
        assessment.candidate.candidate_id: assessment for assessment in confirmation
    }
    if not set(expected_shortlist).issubset(confirmation_by_id):
        raise TuningEvidenceError(
            f"Adaptive search {implementation} has incomplete confirmation evidence"
        )
    provisional = select_peak_equivalent(
        [
            _assessment_point(confirmation_by_id[candidate_id])
            for candidate_id in expected_shortlist
            if confirmation_by_id[candidate_id].eligible
        ],
        equivalence_margin=contract.selection.equivalence_margin,
    )
    graph_probe = state.get("cuda_graph_probe")
    profile = contract.implementation("vstrt")
    expected_graph = (
        contract.make_candidate(
            provisional.candidate.implementation,
            stream_count(provisional.candidate),
            cuda_graph=True,
        ).candidate_id
        if provisional is not None
        and isinstance(profile, ImplementationProfile)
        and profile.probe_cuda_graph
        and isinstance(provisional.candidate, TunedCandidate)
        else None
    )
    if graph_probe != expected_graph:
        raise TuningEvidenceError(f"Adaptive search {implementation} changed its CUDA Graph probe")
    expected_confirmation = expected_shortlist.copy()
    graph_limit = state.get("cuda_graph_resource_limit")
    if graph_limit is not None:
        if expected_graph is None or not isinstance(graph_limit, dict):
            raise TuningEvidenceError("Unexpected CUDA Graph resource limit")
        candidate = contract.candidate(expected_graph)
        suite = candidate_directory(sweep_dir, candidate) / "confirmation/performance/suite.json"
        try:
            validate_cuda_oom_record(
                graph_limit,
                candidate=candidate,
                policy=contract.search.confirmation,
                workload_id=workload_id,
                variant=variant,
                contract_version=contract_version,
                source=source,
                suite_path=suite,
            )
        except ResourceLimitError as exc:
            raise TuningEvidenceError(
                f"CUDA Graph resource-limit evidence is invalid: {exc}"
            ) from exc
    elif expected_graph is not None:
        expected_confirmation.append(expected_graph)
    if list(confirmation_by_id) != expected_confirmation:
        raise TuningEvidenceError(
            f"Adaptive search {implementation} has unexpected confirmation candidates"
        )


def _load_adaptive_assessments(
    *,
    contract: TuningContract,
    workload: dict[str, Any],
    variant: str,
    sweep_dir: Path,
    source: EvidencePaths,
    state: dict[str, Any],
    tas_identities: dict[str, RunIdentity],
) -> tuple[list[CandidateAssessment], list[CandidateAssessment]]:
    contract_version = int(workload["benchmark"]["contract_version"])
    expected = {
        "schema_version": 3,
        "document_type": "adaptive-tuning-search",
        "status": "complete",
        "workload_id": workload["id"],
        "variant": variant,
        "benchmark_contract_version": contract_version,
        "search_policy": contract.search.as_dict(),
        "selection_policy": contract.selection.as_dict(),
    }
    changed = [key for key, value in expected.items() if state.get(key) != value]
    if changed:
        raise TuningEvidenceError(
            "Adaptive search state changed its contract: " + ", ".join(changed)
        )
    implementations = state.get("implementations")
    if not isinstance(implementations, dict) or set(implementations) != set(PRODUCTS):
        raise TuningEvidenceError("Adaptive search state must contain vstrt and tas")
    preflight_record = state.get("tas_preflight")
    preflight_path = sweep_dir / "tas-preflight" / "preflight.json"
    if (
        not isinstance(preflight_record, dict)
        or source.resolve(preflight_record.get("path", "")) != preflight_path
    ):
        raise TuningEvidenceError("Adaptive search changed its TAS preflight path")

    reconnaissance_all = []
    confirmation_all = []
    for implementation in PRODUCTS:
        implementation_state = implementations[implementation]
        if not isinstance(implementation_state, dict):
            raise TuningEvidenceError(f"Adaptive search {implementation} state must be an object")
        reconnaissance = _validate_state_stage(
            _state_entries(
                implementation_state.get("reconnaissance"),
                label=f"{implementation} reconnaissance",
            ),
            implementation=implementation,
            stage="reconnaissance",
            contract=contract,
            workload_id=workload["id"],
            variant=variant,
            contract_version=contract_version,
            sweep_dir=sweep_dir,
            source=source,
            video_policy=VideoPolicy.from_workload(workload, variant),
            policy=contract.search.reconnaissance,
        )
        confirmation = _validate_state_stage(
            _state_entries(
                implementation_state.get("confirmation"),
                label=f"{implementation} confirmation",
            ),
            implementation=implementation,
            stage="confirmation",
            contract=contract,
            workload_id=workload["id"],
            variant=variant,
            contract_version=contract_version,
            sweep_dir=sweep_dir,
            source=source,
            video_policy=VideoPolicy.from_workload(workload, variant),
            policy=contract.search.confirmation,
        )
        _validate_completion(
            implementation=implementation,
            state=implementation_state,
            reconnaissance=reconnaissance,
            confirmation=confirmation,
            contract=contract,
            workload_id=workload["id"],
            variant=variant,
            contract_version=contract_version,
            sweep_dir=sweep_dir,
            source=source,
            tas_identities=tas_identities,
        )
        reconnaissance_all.extend(reconnaissance)
        confirmation_all.extend(confirmation)
    for assessment in [*reconnaissance_all, *confirmation_all]:
        if isinstance(assessment.candidate, TasCandidate) and assessment.identity is not None:
            identity = tas_identities[assessment.candidate.candidate_id]
            if (
                identity.tuning_implementation_key()
                != assessment.identity.tuning_implementation_key()
            ):
                raise TuningEvidenceError(
                    "TAS preflight changed image, engine, or session evidence"
                )
    return reconnaissance_all, confirmation_all


def _winner(
    assessments: list[CandidateAssessment],
    implementation: str,
    *,
    equivalence_margin: float,
) -> CandidateAssessment | None:
    eligible = {
        assessment.candidate: assessment
        for assessment in assessments
        if assessment.candidate.implementation == implementation
        and assessment.eligible
        and assessment.median_fps is not None
    }
    winner = select_peak_equivalent(
        (_assessment_point(item) for item in eligible.values()),
        equivalence_margin=equivalence_margin,
    )
    return eligible[winner.candidate] if winner is not None else None


def rank_tuned_candidates(
    *,
    contract: TuningContract,
    workload: dict[str, Any],
    variant: str,
    sweep_dir: Path,
    root: Path,
    disqualifications: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Validate adaptive search evidence and select one winner per competitor."""
    root = root.resolve()
    sweep_dir = sweep_dir.resolve()
    state_path = sweep_dir / "search-state.json"
    if not state_path.is_file():
        raise TuningEvidenceError(f"Adaptive search state is missing: {state_path}")
    state, state_sha = read_json_snapshot(state_path, error=TuningEvidenceError)
    preflight_path = sweep_dir / "tas-preflight" / "preflight.json"
    record = state.get("tas_preflight")
    if (
        not isinstance(record, dict)
        or artifact_path(root, record.get("path"), label="TAS preflight") != preflight_path
    ):
        raise TuningEvidenceError("Adaptive search changed its TAS preflight path")
    _verified_quality_report(root, record)
    preflight = load_tas_preflight(
        preflight_path, root=root, contract=contract, workload=workload, variant=variant
    )
    tas_identities = {}
    for candidate_id, profile in preflight.items():
        if profile["status"] != "valid":
            continue
        product = _verified_quality_report(root, profile["quality"]["product_output"])
        comparison = next(
            row for row in product["comparisons"] if row["implementation"] == PRODUCTS["tas"]
        )
        tas_identities[candidate_id] = _preflight_product_identity(
            comparison, contract.candidate(candidate_id), root, workload, variant
        )
    return replay_tuned_search(
        contract=contract,
        workload=workload,
        variant=variant,
        sweep_dir=sweep_dir,
        source=RepositoryEvidence(root),
        search_state=state,
        state_sha=state_sha,
        tas_identities=tas_identities,
        disqualifications=disqualifications,
    ).selection


def replay_tuned_search(
    *,
    contract: TuningContract,
    workload: dict[str, Any],
    variant: str,
    sweep_dir: Path,
    source: EvidencePaths,
    search_state: dict[str, Any],
    state_sha: str,
    tas_identities: dict[str, RunIdentity],
    disqualifications: dict[str, dict[str, str]] | None = None,
) -> TunedRanking:
    """Reproduce selection from the verified state and eligible TAS product runs."""
    contract_version = int(workload["benchmark"]["contract_version"])
    reconnaissance, assessments = _load_adaptive_assessments(
        contract=contract,
        workload=workload,
        variant=variant,
        sweep_dir=sweep_dir,
        source=source,
        state=search_state,
        tas_identities=tas_identities,
    )
    _enforce_shared_contract(reconnaissance)
    _enforce_shared_contract(assessments)
    _enforce_tuning_session_contract([*reconnaissance, *assessments])
    search_errors = [
        f"{assessment.candidate.candidate_id}: {error}"
        for assessment in [*reconnaissance, *assessments]
        for error in assessment.errors
    ]
    disqualifications = disqualifications or {}
    if not disqualifications.keys() <= {
        item.candidate.candidate_id for item in assessments if item.eligible
    }:
        raise TuningEvidenceError(
            "Disqualification references an ineligible or unconfirmed candidate"
        )
    evidence = InferenceEvidence(
        source,
        workload,
        variant,
        search_state["tas_preflight"],
        {
            a.candidate.candidate_id: a.candidate.execution_profile()
            for a in assessments
            if a.eligible
        },
    )
    for assessment in assessments:
        rejection = disqualifications.get(assessment.candidate.candidate_id)
        if rejection is not None:
            _validate_disqualification(assessment, rejection, evidence=evidence)

    winners = {
        implementation: _winner(
            assessments,
            implementation,
            equivalence_margin=contract.selection.equivalence_margin,
        )
        for implementation in PRODUCTS
    }
    incomplete = [
        assessment.candidate.candidate_id
        for assessment in assessments
        if not assessment.evidence_complete
    ]
    errors = []
    if incomplete:
        errors.append(
            "Complete confirmation evidence is missing for shortlisted candidates: "
            + ", ".join(incomplete)
        )
    errors.extend(search_errors)
    for implementation, winner in winners.items():
        if winner is None:
            errors.append(f"No eligible {implementation} candidate remains")

    first_identity = next(
        (assessment.identity for assessment in assessments if assessment.identity is not None),
        None,
    )
    hardware_environment = (
        first_identity.environment
        if first_identity is not None and first_identity.environment is not None
        else {}
    )
    report = {
        "schema_version": 3,
        "document_type": "tuned-candidate-selection",
        "status": "valid" if not errors else "invalid",
        "publishable": False,
        "scope": "tuning-selection",
        "workload_id": workload["id"],
        "variant": variant,
        "benchmark_contract_version": contract_version,
        "selection_policy": contract.selection.as_dict(),
        "tas_preflight": search_state["tas_preflight"],
        "search": {
            "path": source.canonical(sweep_dir / "search-state.json"),
            "sha256": state_sha,
            "completion": {
                implementation: search_state["implementations"][implementation]["completion_reason"]
                for implementation in PRODUCTS
            },
            **(
                {
                    "cuda_graph_resource_limit": search_state["implementations"]["vstrt"][
                        "cuda_graph_resource_limit"
                    ]
                }
                if "cuda_graph_resource_limit" in search_state["implementations"]["vstrt"]
                else {}
            ),
            "resource_limits": {
                implementation: search_state["implementations"][implementation].get(
                    "resource_limits" if implementation == "tas" else "resource_limit"
                )
                for implementation in PRODUCTS
            },
        },
        "project_profile": contract.project_profile.as_dict(),
        "disqualifications": disqualifications,
        "environment": {
            "repository_revision": (
                first_identity.repository_revision if first_identity is not None else None
            ),
            **hardware_environment,
        },
        "reconnaissance": [assessment.as_dict() for assessment in reconnaissance],
        "candidates": [assessment.as_dict() for assessment in assessments],
        "winners": {
            implementation: (
                {
                    "candidate_id": winner.candidate.candidate_id,
                    "median_fps": winner.median_fps,
                    "relative_spread": winner.relative_spread,
                    **(
                        {
                            "median_peak_vram_mib": winner.median_peak_vram_mib,
                            "median_cpu_cores": winner.median_cpu_cores,
                        }
                        if isinstance(winner.candidate, TasCandidate)
                        else {}
                    ),
                    "execution_profile": winner.candidate.execution_profile(),
                    "runner_arguments": winner.candidate.runner_arguments(),
                }
                if winner is not None
                else None
            )
            for implementation, winner in winners.items()
        },
        "errors": errors,
    }
    return TunedRanking(report, reconnaissance, assessments)
