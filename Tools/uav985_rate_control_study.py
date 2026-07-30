#!/usr/bin/env python3
"""Canonical definitions and provenance helpers for the UAV985 rate-control study."""

import copy
import hashlib
import itertools
import json
import math
import platform
import random
import struct
import sys
from importlib import metadata
from pathlib import Path


STUDY_SCHEMA_VERSION = 1
FREEZE_SCHEMA_VERSION = 1
INSTALLATION_RECEIPT_SCHEMA_VERSION = 1
INSTALLATION_RECEIPT_SCHEMA_ID = "uav985-rate-controller-installation-receipt"
DEFAULT_STUDY_PATH = Path(__file__).with_name("uav985_rate_control_study_v1.json")
DEFAULT_SCHEMA_PATH = Path(__file__).with_name("uav985_rate_control_study_schema_v1.json")
CONTROLLER_IDENTITIES = {
    0: "pid",
    2: "model_smc",
    3: "implicit_super_twisting",
}
EVIDENCE_CLASSES = {
    "development",
    "pilot",
    "confirmatory",
    "mechanism_ablation",
    "bench_replication",
}
CONFIRMATORY_SOURCE_CLASSES = {"confirmatory"}
PRIMARY_PROTOCOL = "primary_native"
AXES = ("R", "P", "Y")
MAV_PARAM_TYPE_UINT8 = 1
MAV_PARAM_TYPE_INT8 = 2
MAV_PARAM_TYPE_UINT16 = 3
MAV_PARAM_TYPE_INT16 = 4
MAV_PARAM_TYPE_UINT32 = 5
MAV_PARAM_TYPE_INT32 = 6
MAV_PARAM_TYPE_REAL32 = 9
INTEGER_PARAMETER_TYPES = {
    MAV_PARAM_TYPE_UINT8,
    MAV_PARAM_TYPE_INT8,
    MAV_PARAM_TYPE_UINT16,
    MAV_PARAM_TYPE_INT16,
    MAV_PARAM_TYPE_UINT32,
    MAV_PARAM_TYPE_INT32,
}

PID_SIGNATURE = (
    "MC_RATE_CTRL_T",
    "MC_ROLLRATE_K", "MC_ROLLRATE_P", "MC_ROLLRATE_I", "MC_ROLLRATE_D",
    "MC_ROLLRATE_FF", "MC_RR_INT_LIM", "MC_ROLLRATE_MAX",
    "MC_PITCHRATE_K", "MC_PITCHRATE_P", "MC_PITCHRATE_I", "MC_PITCHRATE_D",
    "MC_PITCHRATE_FF", "MC_PR_INT_LIM", "MC_PITCHRATE_MAX",
    "MC_YAWRATE_K", "MC_YAWRATE_P", "MC_YAWRATE_I", "MC_YAWRATE_D",
    "MC_YAWRATE_FF", "MC_YR_INT_LIM", "MC_YAWRATE_MAX",
)
MODE2_SIGNATURE = (
    "MC_RATE_CTRL_T", "MC_MSMC_CFG",
    *(f"MC_MSMC_J_{axis}" for axis in AXES),
    *(f"MC_MSMC_EFF_{axis}" for axis in AXES),
    *(f"MC_MSMC_C_{axis}" for axis in AXES),
    *(f"MC_MSMC_ETA_{axis}" for axis in AXES),
    *(f"MC_MSMC_BND_{axis}" for axis in AXES),
    *(f"MC_MSMC_KS_{axis}" for axis in AXES),
    "MC_MSMC_RSPD_L",
    *(f"MC_MSMC_ILIM_{axis}" for axis in AXES),
    *(f"MC_MSMC_TMAX_{axis}" for axis in AXES),
    *(f"MC_MSMC_A1_{axis}" for axis in AXES),
    "MC_MSMC_JR", "MC_MSMC_ROTOR_K", "MC_MSMC_ROTOR_D",
    "MC_SMC_LPF", "MC_SMC_SLEW", "MC_SMC_WD_ERR", "MC_SMC_WD_TOUT",
)
MODE3_SIGNATURE = (
    "MC_RATE_CTRL_T", "MC_AST_CFG", "MC_AST_ABL",
    *(f"MC_AST_J_{axis}" for axis in AXES),
    *(f"MC_AST_EFF_{axis}" for axis in AXES),
    *(f"MC_AST_K1_{axis}" for axis in AXES),
    *(f"MC_AST_K2_{axis}" for axis in AXES),
    *(f"MC_AST_TMAX_{axis}" for axis in AXES),
    *(f"MC_AST_RACC_{axis}" for axis in AXES),
    *(f"MC_AST_RJERK_{axis}" for axis in AXES),
    *(f"MC_AST_TRES_{axis}" for axis in AXES),
    "MC_AST_RP_EXT", "MC_AST_RP_K1_B", "MC_AST_RP_AIR", "MC_AST_YAW_EXT",
    *(f"MC_AST_TAU_{axis}" for axis in AXES),
    *(f"MC_AST_SLEW_{axis}" for axis in AXES),
    *(f"MC_AST_DU_{axis}" for axis in AXES),
    *(f"MC_AST_SBD_{axis}" for axis in AXES),
    "MC_AST_TRK_B", "MC_AST_RFF", "MC_AST_RFF_RP", "MC_AST_GYRO",
    "MC_AST_DT_MIN", "MC_AST_DT_MAX", "MC_AST_REC_ERR", "MC_AST_QK1_ERR",
    "MC_AST_REL_ERR", "MC_AST_REL_RATE", "MC_AST_TRIM_CMD", "MC_AST_TRIM_ERR",
    "MC_AST_TRIM_ACC", "MC_AST_TRIM_DWL", "MC_AST_TRIM_TC",
)
CONTROLLER_SIGNATURES = {
    0: PID_SIGNATURE,
    2: MODE2_SIGNATURE,
    3: MODE3_SIGNATURE,
}
SHARED_PLATFORM_SIGNATURE = (
    "MC_BAT_SCALE_EN", "MC_YAW_TQ_CUTOFF", "MC_AIRMODE",
    "MC_ROLL_P", "MC_PITCH_P", "MC_YAW_P",
    "MIS_TKO_ALT_MAX", "SDLOG_PROFILE", "IMU_GYRO_CUTOFF", "IMU_GYRO_RATEMAX",
)
INT32_PARAMETER_NAMES = {
    "MC_RATE_CTRL_T", "MC_MSMC_CFG", "MC_AST_CFG", "MC_AST_ABL",
    "MC_AST_RP_AIR", "MC_MSMC_ROTOR_D", "MC_AIRMODE", "MC_BAT_SCALE_EN",
    "SDLOG_PROFILE", "IMU_GYRO_RATEMAX",
}
REQUIRED_FREEZE_FIELDS = (
    "freeze_id", "study_definition_sha256", "git_sha", "git_tree_clean",
    "target", "toolchain", "build_config", "firmware_artifact_sha256",
    "firmware_reported_revision", "cards", "card_receipts", "full_parameter_sha256",
    "resource_qualification", "logging_profile", "ulog_schema_sha256", "gate_profile_id", "endpoint_profile_id",
    "statistics_profile_id", "sample_size_blocks", "schedule_seed", "schedule",
    "exclusions", "environment_bounds", "battery_bounds", "source_bundle_sha256",
    "analysis_environment", "protocol_id",
)


class StudyDefinitionError(ValueError):
    pass


def canonical_json_bytes(value):
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def object_sha256(value):
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_bundle_manifest(paths, root=None):
    root = Path(root).resolve() if root is not None else None
    bundle = []
    for path in sorted((Path(path).resolve() for path in paths), key=str):
        try:
            name = str(path.relative_to(root)) if root is not None else path.name
        except ValueError as exc:
            raise ValueError(f"source path is outside bundle root: {path}") from exc
        bundle.append({"path": name, "sha256": file_sha256(path)})
    return bundle


def source_bundle_sha256(paths, root=None):
    return object_sha256(source_bundle_manifest(paths, root=root))


def _resolved_profile(items, id_field, profile_id, hash_field, context):
    matches = [item for item in items if item.get(id_field) == profile_id]
    if not matches:
        raise StudyDefinitionError(f"unknown {context} ID {profile_id}")
    profile = copy.deepcopy(matches[0])
    payload = copy.deepcopy(profile)
    payload.pop(hash_field, None)
    profile[hash_field] = object_sha256(payload)
    return profile


def resolve_gate_profile(profile_id, document=None):
    document = load_study_definition() if document is None else document
    validate_study_definition(document)
    return _resolved_profile(
        document["gate_profiles"], "gate_profile_id", profile_id,
        "gate_profile_sha256", "gate profile",
    )


def resolve_endpoint_profile(profile_id, document=None):
    document = load_study_definition() if document is None else document
    validate_study_definition(document)
    return _resolved_profile(
        document["endpoint_profiles"], "endpoint_profile_id", profile_id,
        "endpoint_profile_sha256", "endpoint profile",
    )


def resolve_statistics_profile(profile_id, document=None):
    document = load_study_definition() if document is None else document
    validate_study_definition(document)
    return _resolved_profile(
        document["statistics_profiles"], "statistics_profile_id", profile_id,
        "statistics_profile_sha256", "statistics profile",
    )


def resolve_scenario(scenario_id, document=None):
    document = load_study_definition() if document is None else document
    validate_study_definition(document)
    return _resolved_profile(
        document["scenarios"], "scenario_id", scenario_id,
        "scenario_sha256", "scenario",
    )


def resolve_logging_profile(document=None):
    document = load_study_definition() if document is None else document
    validate_study_definition(document)
    profile = copy.deepcopy(document["logging_profile"])
    payload = copy.deepcopy(profile)
    payload.pop("logging_profile_sha256", None)
    profile["logging_profile_sha256"] = object_sha256(payload)
    return profile


def resolve_source_bundle(bundle_id, document=None, root=None):
    document = load_study_definition() if document is None else document
    validate_study_definition(document)
    bundle = _resolved_profile(
        document["source_bundles"], "bundle_id", bundle_id,
        "bundle_definition_sha256", "source bundle",
    )
    if root is not None:
        root = Path(root).resolve()
        paths = [root / path for path in bundle["paths"]]
        bundle["manifest"] = source_bundle_manifest(paths, root=root)
        bundle["source_sha256"] = object_sha256(bundle["manifest"])
    return bundle


def study_source_bundle_manifest(document=None, root=None):
    document = load_study_definition() if document is None else document
    validate_study_definition(document)
    root = Path(__file__).resolve().parents[1] if root is None else Path(root).resolve()
    return [
        resolve_source_bundle(bundle["bundle_id"], document, root)
        for bundle in sorted(document["source_bundles"], key=lambda item: item["bundle_id"])
    ]


def study_source_bundle_sha256(document=None, root=None):
    return object_sha256(study_source_bundle_manifest(document, root))


def ulog_schema_manifest(document=None, root=None):
    profile = resolve_logging_profile(document)
    root = Path(__file__).resolve().parents[1] if root is None else Path(root).resolve()
    paths = [root / path for path in profile["message_definition_paths"]]
    return source_bundle_manifest(paths, root=root)


def ulog_schema_sha256(document=None, root=None):
    return object_sha256(ulog_schema_manifest(document, root))


def analysis_environment(include_scipy=False):
    distributions = ("numpy", "scipy") if include_scipy else ("numpy",)
    packages = {}
    for distribution in distributions:
        try:
            packages[distribution] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            packages[distribution] = None
    try:
        packages["pyulog"] = metadata.version("pyulog")
    except metadata.PackageNotFoundError:
        try:
            import pyulog
            packages["pyulog"] = getattr(pyulog, "__version__", "unknown")
        except ImportError:
            packages["pyulog"] = None
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": sys.platform,
        "packages": packages,
    }


def validate_analysis_environment(expected, actual=None, require_scipy=False):
    actual = analysis_environment(include_scipy=require_scipy) if actual is None else actual
    if expected != actual:
        raise StudyDefinitionError("analysis environment does not match the freeze")
    required = {"numpy", "pyulog"}
    if require_scipy:
        required.add("scipy")
    packages = actual.get("packages", {})
    missing = sorted(name for name in required if not packages.get(name))
    if missing:
        raise StudyDefinitionError(
            f"analysis environment lacks required packages: {', '.join(missing)}"
        )
    return True


def real32_bits(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("REAL32 value must be finite")
    return struct.pack(">f", value).hex()


def normalize_parameter_entry(entry):
    if not isinstance(entry, dict) or not {"value", "type"} <= set(entry):
        raise ValueError("parameter entry must contain value and type")
    param_type = int(entry["type"])
    allowed_keys = {"value", "type", "real32_be_hex"} if param_type == MAV_PARAM_TYPE_REAL32 else {"value", "type"}
    if set(entry) - allowed_keys:
        raise ValueError("parameter entry contains unknown fields")
    value = entry["value"]
    if param_type == MAV_PARAM_TYPE_REAL32:
        rounded = struct.unpack(">f", struct.pack(">f", float(value)))[0]
        if not math.isfinite(rounded):
            raise ValueError("REAL32 parameter is not finite")
        bits = real32_bits(rounded)
        if "real32_be_hex" in entry and entry["real32_be_hex"] != bits:
            raise ValueError("REAL32 parameter bit representation does not match its value")
        return {"type": param_type, "value": rounded, "real32_be_hex": bits}
    if param_type in INTEGER_PARAMETER_TYPES:
        integer = int(value)
        if float(value) != integer:
            raise ValueError(f"integer MAVLink parameter has fractional value {value}")
        return {"type": param_type, "value": integer}
    raise ValueError(f"unsupported MAVLink parameter type {param_type}")


def normalize_parameter_snapshot(snapshot):
    if not isinstance(snapshot, dict) or not snapshot:
        raise ValueError("parameter snapshot must be a non-empty object")
    return {name: normalize_parameter_entry(snapshot[name]) for name in sorted(snapshot)}


def parameter_snapshot_sha256(snapshot):
    return object_sha256(normalize_parameter_snapshot(snapshot))


def parameter_entries_equal(left, right):
    try:
        left_normalized = normalize_parameter_entry(left)
        right_normalized = normalize_parameter_entry(right)
    except (TypeError, ValueError):
        return False
    return left_normalized == right_normalized


def controller_signature(controller_type):
    try:
        return CONTROLLER_SIGNATURES[int(controller_type)]
    except (KeyError, TypeError, ValueError) as exc:
        raise StudyDefinitionError(f"unsupported study controller type {controller_type}") from exc


def load_study_definition(path=DEFAULT_STUDY_PATH):
    path = Path(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StudyDefinitionError(f"cannot load study definition {path}: {exc}") from exc
    validate_study_definition(document)
    return document


def _require_keys(value, keys, context):
    missing = sorted(set(keys) - set(value))
    if missing:
        raise StudyDefinitionError(f"{context} is missing: {', '.join(missing)}")


def _finite_parameter_map(parameters, context):
    if not isinstance(parameters, dict):
        raise StudyDefinitionError(f"{context} parameters must be an object")
    for name, value in parameters.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise StudyDefinitionError(f"{context} parameter {name} must be numeric")
        if not math.isfinite(float(value)):
            raise StudyDefinitionError(f"{context} parameter {name} is not finite")


def ablation_known_mask(document):
    bits = []
    for entry in document["ablations"]:
        bit = entry["bit"]
        if not isinstance(bit, int) or bit <= 0 or bit & (bit - 1):
            raise StudyDefinitionError(f"ablation bit must be a positive power of two: {bit}")
        bits.append(bit)
    if len(bits) != len(set(bits)):
        raise StudyDefinitionError("duplicate ablation bit")
    return sum(bits)


def validate_card_completeness(card, document=None):
    _require_keys(
        card,
        (
            "card_id", "controller_type", "protocol_class", "status", "bench_only",
            "freeze_eligible", "source_evidence", "parameters", "derived",
        ),
        "card",
    )
    controller_type = int(card["controller_type"])
    signature = set(controller_signature(controller_type))
    parameters = card["parameters"]
    _finite_parameter_map(parameters, card["card_id"])
    actual = set(parameters)
    missing = sorted(signature - actual)
    unknown = sorted(actual - signature)
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing {', '.join(missing)}")
        if unknown:
            details.append(f"unknown {', '.join(unknown)}")
        raise StudyDefinitionError(f"incomplete card {card['card_id']}: {'; '.join(details)}")
    if int(parameters["MC_RATE_CTRL_T"]) != controller_type:
        raise StudyDefinitionError(f"card {card['card_id']} selects the wrong controller")
    if card["status"] not in {"candidate", "qualified", "historical", "bench_replication"}:
        raise StudyDefinitionError(f"unknown card status {card['status']}")
    if card["freeze_eligible"] and card["status"] != "qualified":
        raise StudyDefinitionError(f"card {card['card_id']} is freeze-eligible without qualification")
    if card["bench_only"] and card["freeze_eligible"]:
        raise StudyDefinitionError(f"bench-only card {card['card_id']} cannot be freeze-eligible")
    if controller_type == 2 and int(parameters["MC_MSMC_CFG"]) != 1:
        raise StudyDefinitionError(f"Mode 2 card {card['card_id']} is not acknowledged")
    if controller_type == 2:
        derived = card["derived"]
        if derived.get("authority_audit_id") != "mode2-authority-v1":
            raise StudyDefinitionError(f"Mode 2 card {card['card_id']} lacks the authority audit")
        expected_axes = mode2_authority_audit(card)["axes"]
        recorded_axes = derived.get("axes")
        if not isinstance(recorded_axes, dict) or set(recorded_axes) != set(AXES):
            raise StudyDefinitionError(f"Mode 2 card {card['card_id']} has an incomplete authority audit")
        for axis in AXES:
            for name, expected in expected_axes[axis].items():
                if name not in recorded_axes[axis] or not math.isclose(
                    float(recorded_axes[axis][name]), float(expected), rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise StudyDefinitionError(f"Mode 2 card {card['card_id']} authority audit mismatch: {axis}.{name}")
    if controller_type == 3:
        if int(parameters["MC_AST_CFG"]) != 1:
            raise StudyDefinitionError(f"Mode 3 card {card['card_id']} is not acknowledged")
        mask = int(parameters["MC_AST_ABL"])
        known_mask = ablation_known_mask(document) if document is not None else 0x7f
        if mask < 0 or mask & ~known_mask:
            raise StudyDefinitionError(f"Mode 3 card {card['card_id']} has unknown ablation bits")
        if card["protocol_class"] == PRIMARY_PROTOCOL and mask != 0:
            raise StudyDefinitionError(f"primary native card {card['card_id']} must use MC_AST_ABL=0")
    return True


def _validate_gate(gate, gate_ids):
    _require_keys(gate, ("gate_id", "scope", "metric", "operator", "threshold", "unit"), "gate")
    if gate["gate_id"] in gate_ids:
        raise StudyDefinitionError(f"duplicate gate ID {gate['gate_id']}")
    gate_ids.add(gate["gate_id"])
    if gate["operator"] not in {"<=", ">=", "=="}:
        raise StudyDefinitionError(f"unsupported gate operator {gate['operator']}")
    if not isinstance(gate["threshold"], (int, float)) or not math.isfinite(float(gate["threshold"])):
        raise StudyDefinitionError(f"gate {gate['gate_id']} threshold is not finite")


def validate_study_definition(document):
    if not isinstance(document, dict):
        raise StudyDefinitionError("study definition must be an object")
    _require_keys(
        document,
        (
            "schema_version", "study_id", "title", "controllers", "shared_platform_policy",
            "parameter_type_policy", "cards", "protocols", "scenarios", "logging_profile", "gate_profiles",
            "endpoint_profiles", "statistics_profiles", "counterbalancing", "ablations",
            "evidence_classes", "exclusions", "source_bundles", "claim_limitations",
        ),
        "study definition",
    )
    if document["schema_version"] != STUDY_SCHEMA_VERSION:
        raise StudyDefinitionError(f"unsupported study schema version {document['schema_version']}")
    controllers = document["controllers"]
    expected_controllers = {str(value) for value in CONTROLLER_IDENTITIES}
    if set(controllers) != expected_controllers:
        raise StudyDefinitionError("study controllers must be exactly Mode 0, Mode 2, and Mode 3")
    for controller_type, identity in CONTROLLER_IDENTITIES.items():
        entry = controllers[str(controller_type)]
        if entry.get("identity") != identity:
            raise StudyDefinitionError(f"controller {controller_type} identity mismatch")
        if tuple(entry.get("parameter_signature", ())) != controller_signature(controller_type):
            raise StudyDefinitionError(f"controller {controller_type} signature mismatch")
    shared = document["shared_platform_policy"]
    _require_keys(shared, ("policy_id", "parameter_signature", "parameters", "policy_note"), "shared platform policy")
    if tuple(shared.get("parameter_signature", ())) != SHARED_PLATFORM_SIGNATURE:
        raise StudyDefinitionError("shared platform signature mismatch")
    _finite_parameter_map(shared.get("parameters"), "shared platform policy")
    if set(shared["parameters"]) != set(SHARED_PLATFORM_SIGNATURE):
        raise StudyDefinitionError("shared platform policy is incomplete")
    type_policy = document["parameter_type_policy"]
    _require_keys(type_policy, ("policy_id", "int32", "real32", "reboot_required"), "parameter type policy")
    int32_names = set(type_policy["int32"])
    real32_names = set(type_policy["real32"])
    reboot_required = set(type_policy["reboot_required"])
    installable_names = set(SHARED_PLATFORM_SIGNATURE)
    for signature in CONTROLLER_SIGNATURES.values():
        installable_names.update(signature)
    if int32_names != INT32_PARAMETER_NAMES:
        raise StudyDefinitionError("parameter type policy INT32 set mismatch")
    if int32_names & real32_names:
        raise StudyDefinitionError("parameter type policy overlaps INT32 and REAL32")
    if int32_names | real32_names != installable_names:
        raise StudyDefinitionError("parameter type policy does not cover installable parameters exactly")
    if not reboot_required <= installable_names:
        raise StudyDefinitionError("parameter type policy has unknown reboot-required parameters")
    if not {"MC_AST_ABL", "SDLOG_PROFILE"} <= reboot_required:
        raise StudyDefinitionError("parameter type policy omits required reboot parameters")
    if set(document["evidence_classes"]) != EVIDENCE_CLASSES:
        raise StudyDefinitionError("evidence class registry is incomplete")
    ablation_known_mask(document)
    card_ids = set()
    for card in document["cards"]:
        if card.get("card_id") in card_ids:
            raise StudyDefinitionError(f"duplicate card ID {card.get('card_id')}")
        card_ids.add(card.get("card_id"))
        validate_card_completeness(card, document)
    def profile_ids(items, field, context):
        identifiers = []
        for item in items:
            identifier = item.get(field)
            if not isinstance(identifier, str) or not identifier:
                raise StudyDefinitionError(f"{context} lacks {field}")
            identifiers.append(identifier)
        if len(identifiers) != len(set(identifiers)):
            raise StudyDefinitionError(f"duplicate {context} ID")
        return set(identifiers)

    scenario_ids = profile_ids(document["scenarios"], "scenario_id", "scenario")
    primary_scenario = next(
        (scenario for scenario in document["scenarios"]
         if scenario["scenario_id"] == "offboard-square-smooth-v1"),
        None,
    )
    if primary_scenario is not None:
        _require_keys(
            primary_scenario.get("requirements", {}),
            (
                "common_raw_rate_setpoint", "complete_square", "yaw_transitions",
                "takeoff_hold_s", "move_s", "hold_s", "side_m", "altitude_m",
                "yaw_step_deg", "yaw_hold_s",
            ),
            "primary scenario requirements",
        )
    gate_profile_ids = profile_ids(document["gate_profiles"], "gate_profile_id", "gate profile")
    endpoint_profile_ids = profile_ids(
        document["endpoint_profiles"], "endpoint_profile_id", "endpoint profile"
    )
    statistics_profile_ids = profile_ids(
        document["statistics_profiles"], "statistics_profile_id", "statistics profile"
    )
    source_bundle_ids = profile_ids(document["source_bundles"], "bundle_id", "source bundle")
    if not source_bundle_ids:
        raise StudyDefinitionError("source bundle registry is empty")
    for bundle in document["source_bundles"]:
        paths = bundle.get("paths")
        if not isinstance(paths, list) or not paths or len(paths) != len(set(paths)):
            raise StudyDefinitionError(f"source bundle {bundle['bundle_id']} paths are invalid")

    logging_profile = document["logging_profile"]
    _require_keys(
        logging_profile,
        (
            "SDLOG_PROFILE", "required_topics", "mode2_required_topics",
            "mode3_required_topics", "required_fields", "mode2_required_fields",
            "mode3_required_fields", "message_definition_paths",
        ),
        "logging profile",
    )
    for field in (
        "required_topics", "mode2_required_topics", "mode3_required_topics",
        "message_definition_paths",
    ):
        values = logging_profile[field]
        if not isinstance(values, list) or not values or len(values) != len(set(values)):
            raise StudyDefinitionError(f"logging profile {field} is invalid")
    for field in (
        "required_fields", "mode2_required_fields", "mode3_required_fields",
    ):
        field_map = logging_profile[field]
        if not isinstance(field_map, dict) or not field_map:
            raise StudyDefinitionError(f"logging profile {field} is invalid")
        for topic, fields in field_map.items():
            if not isinstance(topic, str) or not topic \
                    or not isinstance(fields, list) or not fields \
                    or len(fields) != len(set(fields)) \
                    or any(not isinstance(name, str) or not name for name in fields):
                raise StudyDefinitionError(f"logging profile {field} is invalid")

    protocol_ids = set()
    for protocol in document["protocols"]:
        _require_keys(protocol, ("protocol_id", "evidence_class", "scenario_id", "card_ids", "gate_profile_id", "endpoint_profile_id", "statistics_profile_id", "free_flight"), "protocol")
        if protocol["protocol_id"] in protocol_ids:
            raise StudyDefinitionError(f"duplicate protocol ID {protocol['protocol_id']}")
        protocol_ids.add(protocol["protocol_id"])
        if protocol["evidence_class"] not in EVIDENCE_CLASSES:
            raise StudyDefinitionError(f"unknown protocol evidence class {protocol['evidence_class']}")
        for field, identifiers in (
            ("scenario_id", scenario_ids),
            ("gate_profile_id", gate_profile_ids),
            ("endpoint_profile_id", endpoint_profile_ids),
            ("statistics_profile_id", statistics_profile_ids),
        ):
            if protocol[field] not in identifiers:
                raise StudyDefinitionError(
                    f"protocol references unknown {field} {protocol[field]}"
                )
        for card_id in protocol["card_ids"]:
            if card_id not in card_ids:
                raise StudyDefinitionError(f"protocol references unknown card {card_id}")
            card = next(item for item in document["cards"] if item["card_id"] == card_id)
            if protocol["free_flight"] and card["bench_only"]:
                raise StudyDefinitionError(f"free-flight protocol selects bench-only card {card_id}")
    gate_ids = set()
    for profile in document["gate_profiles"]:
        for gate in profile["gates"]:
            _validate_gate(gate, gate_ids)
    if document["counterbalancing"].get("orders") != [list(order) for order in itertools.permutations((0, 2, 3))]:
        raise StudyDefinitionError("counterbalancing orders must contain all six controller permutations")
    return True


def resolve_card(card_id, document=None, protocol_id=None):
    document = load_study_definition() if document is None else document
    validate_study_definition(document)
    matches = [card for card in document["cards"] if card["card_id"] == card_id]
    if not matches:
        raise StudyDefinitionError(f"unknown card ID {card_id}")
    card = copy.deepcopy(matches[0])
    if protocol_id is not None:
        protocols = [protocol for protocol in document["protocols"] if protocol["protocol_id"] == protocol_id]
        if not protocols:
            raise StudyDefinitionError(f"unknown protocol ID {protocol_id}")
        protocol = protocols[0]
        if card_id not in protocol["card_ids"]:
            raise StudyDefinitionError(f"card {card_id} is not part of protocol {protocol_id}")
        if protocol["free_flight"] and card["bench_only"]:
            raise StudyDefinitionError(f"bench-only card {card_id} cannot be used for free flight")
    card["card_sha256"] = card_sha256(card)
    return card


def card_sha256(card):
    payload = copy.deepcopy(card)
    payload.pop("card_sha256", None)
    return object_sha256(payload)


def resolve_protocol(protocol_id, document=None):
    document = load_study_definition() if document is None else document
    validate_study_definition(document)
    matches = [protocol for protocol in document["protocols"] if protocol["protocol_id"] == protocol_id]
    if not matches:
        raise StudyDefinitionError(f"unknown protocol ID {protocol_id}")
    protocol = copy.deepcopy(matches[0])
    protocol["protocol_sha256"] = protocol_sha256(protocol)
    return protocol


def protocol_sha256(protocol):
    payload = copy.deepcopy(protocol)
    payload.pop("protocol_sha256", None)
    return object_sha256(payload)


def resolve_shared_platform_policy(document=None):
    document = load_study_definition() if document is None else document
    validate_study_definition(document)
    policy = copy.deepcopy(document["shared_platform_policy"])
    policy["policy_sha256"] = shared_platform_policy_sha256(policy)
    return policy


def shared_platform_policy_sha256(policy):
    payload = copy.deepcopy(policy)
    payload.pop("policy_sha256", None)
    return object_sha256(payload)


def resolve_parameter_type_policy(document=None):
    document = load_study_definition() if document is None else document
    validate_study_definition(document)
    policy = copy.deepcopy(document["parameter_type_policy"])
    policy["policy_sha256"] = parameter_type_policy_sha256(policy)
    return policy


def parameter_type_policy_sha256(policy):
    payload = copy.deepcopy(policy)
    payload.pop("policy_sha256", None)
    return object_sha256(payload)


def parameter_type_for(name, document=None):
    policy = resolve_parameter_type_policy(document)
    if name in policy["int32"]:
        return MAV_PARAM_TYPE_INT32
    if name in policy["real32"]:
        return MAV_PARAM_TYPE_REAL32
    raise StudyDefinitionError(f"parameter has no canonical MAVLink type: {name}")


def typed_parameter_snapshot(parameters, document=None):
    return normalize_parameter_snapshot({
        name: {"value": value, "type": parameter_type_for(name, document)}
        for name, value in parameters.items()
    })


def mode2_authority_audit(card):
    parameters = card["parameters"] if "parameters" in card else card
    axes = {}
    warnings = []
    for axis in AXES:
        model_scale = float(parameters[f"MC_MSMC_J_{axis}"]) / float(parameters[f"MC_MSMC_EFF_{axis}"])
        c_gain = float(parameters[f"MC_MSMC_C_{axis}"])
        ks_gain = float(parameters[f"MC_MSMC_KS_{axis}"])
        eta = float(parameters[f"MC_MSMC_ETA_{axis}"])
        boundary = float(parameters[f"MC_MSMC_BND_{axis}"])
        integral_limit = float(parameters[f"MC_MSMC_ILIM_{axis}"])
        torque_limit = float(parameters[f"MC_MSMC_TMAX_{axis}"])
        switching_slope = eta / boundary
        c_slope = model_scale * c_gain
        ks_slope = model_scale * ks_gain
        switching_local_slope = model_scale * switching_slope
        local_slope = c_slope + ks_slope + switching_local_slope
        switching_authority = model_scale * eta
        integral_ceiling = model_scale * ks_gain * c_gain * integral_limit
        conservative_ceiling = integral_ceiling + switching_authority
        values = {
            "model_scale_j_over_eff": model_scale,
            "c_gain": c_gain,
            "c_normalized_torque_slope": c_slope,
            "ks_gain": ks_gain,
            "ks_normalized_torque_slope": ks_slope,
            "switching_in_layer_gain_eta_over_bnd": switching_slope,
            "switching_in_layer_normalized_torque_slope": switching_local_slope,
            "total_local_normalized_torque_slope": local_slope,
            "saturated_switching_authority": switching_authority,
            "linear_integral_ceiling": integral_ceiling,
            "conservative_bias_ceiling": conservative_ceiling,
            "tmax": torque_limit,
            "reserve_above_linear_integral_ceiling": torque_limit - integral_ceiling,
            "reserve_above_saturated_switching_authority": torque_limit - switching_authority,
            "reserve_above_conservative_bias_ceiling": torque_limit - conservative_ceiling,
        }
        if values["reserve_above_linear_integral_ceiling"] < 0:
            warnings.append(f"{axis} TMAX is below the linear integral ceiling")
        if values["reserve_above_conservative_bias_ceiling"] < 0:
            warnings.append(f"{axis} TMAX is below the conservative bias ceiling")
        axes[axis] = values
    return {"audit_id": "mode2-authority-v1", "axes": axes, "warnings": warnings}


def validate_mode2_card_semantics(card, shared_policy):
    parameters = card["parameters"] if "parameters" in card else card
    shared = shared_policy["parameters"] if "parameters" in shared_policy else shared_policy
    for axis, outer_name in zip(AXES, ("MC_ROLL_P", "MC_PITCH_P", "MC_YAW_P")):
        if float(parameters[f"MC_MSMC_A1_{axis}"]) != float(shared[outer_name]):
            raise StudyDefinitionError(f"MC_MSMC_A1_{axis} does not match {outer_name}")
        if float(parameters[f"MC_MSMC_C_{axis}"]) + float(parameters[f"MC_MSMC_KS_{axis}"]) \
                - float(parameters[f"MC_MSMC_A1_{axis}"]) <= 0:
            raise StudyDefinitionError(f"Mode 2 {axis} paper alpha2 must remain positive")
    rotor_inertia = float(parameters["MC_MSMC_JR"])
    rotor_gain = float(parameters["MC_MSMC_ROTOR_K"])
    rotor_directions = float(parameters["MC_MSMC_ROTOR_D"])
    if rotor_directions != int(rotor_directions):
        raise StudyDefinitionError("MC_MSMC_ROTOR_D must be an integer bitmask")
    if rotor_inertia > 0 and (rotor_gain <= 0 or rotor_directions == 0):
        raise StudyDefinitionError("Mode 2 rotor term requires a speed map and direction mask")
    if rotor_inertia == 0 and (rotor_gain != 0 or rotor_directions != 0):
        raise StudyDefinitionError("Mode 2 rotor speed map set without rotor inertia")
    return True


def validate_mode3_card_semantics(card, shared_policy, document=None):
    parameters = card["parameters"] if "parameters" in card else card
    shared = shared_policy["parameters"] if "parameters" in shared_policy else shared_policy
    if int(parameters["MC_AST_RP_AIR"]) not in (0, 1):
        raise StudyDefinitionError("MC_AST_RP_AIR must be exactly 0 or 1")
    if int(shared["MC_BAT_SCALE_EN"]) != 0:
        raise StudyDefinitionError("Mode 3 requires MC_BAT_SCALE_EN=0")
    if int(shared["MC_AIRMODE"]) != 0:
        raise StudyDefinitionError("Mode 3 study policy requires MC_AIRMODE=0")
    if float(parameters["MC_AST_DT_MIN"]) <= 0 or float(parameters["MC_AST_DT_MAX"]) < float(parameters["MC_AST_DT_MIN"]):
        raise StudyDefinitionError("invalid Mode 3 timing interval")
    if not 0.05 <= float(parameters["MC_AST_QK1_ERR"]) <= float(parameters["MC_AST_REC_ERR"]):
        raise StudyDefinitionError("invalid MC_AST_QK1_ERR")
    if not 0.05 <= float(parameters["MC_AST_REL_ERR"]) <= float(parameters["MC_AST_REC_ERR"]):
        raise StudyDefinitionError("invalid MC_AST_REL_ERR")
    known_mask = ablation_known_mask(load_study_definition() if document is None else document)
    mask = int(parameters["MC_AST_ABL"])
    if mask < 0 or mask & ~known_mask:
        raise StudyDefinitionError("Mode 3 card has unknown ablation bits")
    if card.get("protocol_class") == PRIMARY_PROTOCOL and mask != 0:
        raise StudyDefinitionError("primary native Mode 3 card must use MC_AST_ABL=0")
    for axis in AXES:
        inertia = float(parameters[f"MC_AST_J_{axis}"])
        effectiveness = float(parameters[f"MC_AST_EFF_{axis}"])
        residual = float(parameters[f"MC_AST_TRES_{axis}"])
        total = float(parameters[f"MC_AST_TMAX_{axis}"])
        if inertia <= 0 or effectiveness <= 0 or residual <= 0 or total <= 0 or residual > total:
            raise StudyDefinitionError(f"invalid Mode 3 {axis} model or torque partition")
    for axis in ("R", "P"):
        maximum_residual = float(parameters[f"MC_AST_TRES_{axis}"]) + float(parameters["MC_AST_RP_EXT"])
        if maximum_residual > float(parameters[f"MC_AST_TMAX_{axis}"]) + 1e-6:
            raise StudyDefinitionError(f"Mode 3 {axis} residual extension exceeds TMAX")
        reference_feedforward = float(parameters["MC_AST_RFF"]) * float(parameters["MC_AST_RFF_RP"])
        control_gain = float(parameters[f"MC_AST_EFF_{axis}"]) / float(parameters[f"MC_AST_J_{axis}"])
        demand = reference_feedforward * float(parameters[f"MC_AST_RACC_{axis}"]) / control_gain
        nominal_partition = float(parameters[f"MC_AST_TMAX_{axis}"]) - float(parameters[f"MC_AST_TRES_{axis}"])
        if demand > nominal_partition + 1e-6:
            raise StudyDefinitionError(f"Mode 3 {axis} reference demand exceeds nominal partition")
    yaw_residual = float(parameters["MC_AST_TRES_Y"]) + float(parameters["MC_AST_YAW_EXT"])
    if yaw_residual > float(parameters["MC_AST_TMAX_Y"]) + 1e-6:
        raise StudyDefinitionError("Mode 3 governed yaw reserve exceeds TMAX")
    return True


def mode3_authority_audit(card, shared_policy=None):
    parameters = card["parameters"] if "parameters" in card else card
    axes = {}
    for axis in AXES:
        control_gain = float(parameters[f"MC_AST_EFF_{axis}"]) / float(parameters[f"MC_AST_J_{axis}"])
        residual = float(parameters[f"MC_AST_TRES_{axis}"])
        total = float(parameters[f"MC_AST_TMAX_{axis}"])
        extension = float(parameters["MC_AST_YAW_EXT"] if axis == "Y" else parameters["MC_AST_RP_EXT"])
        feedforward = float(parameters["MC_AST_RFF"])
        if axis in ("R", "P"):
            feedforward *= float(parameters["MC_AST_RFF_RP"])
        axes[axis] = {
            "control_gain_eff_over_j": control_gain,
            "residual_reaching_authority": control_gain * residual,
            "maximum_governed_residual_reaching_authority": control_gain * min(total, residual + extension),
            "nominal_torque_partition": total - residual,
            "nominal_acceleration_demand": feedforward * float(parameters[f"MC_AST_RACC_{axis}"]) / control_gain,
        }
    return {"audit_id": "mode3-authority-v1", "axes": axes, "warnings": []}


def installation_authorization(card, protocol, bench_locked=False):
    card_in_protocol = card["card_id"] in protocol["card_ids"]
    bench_lock_required = bool(card["bench_only"] or not protocol["free_flight"])
    reasons = []
    if not card_in_protocol:
        reasons.append("card is not part of the selected protocol")
    if bench_lock_required and not bench_locked:
        reasons.append("rotation-locked bench acknowledgement is required")
    installation_authorized = card_in_protocol and (not bench_lock_required or bench_locked)
    return {
        "card_in_protocol": card_in_protocol,
        "protocol_free_flight": bool(protocol["free_flight"]),
        "card_bench_only": bool(card["bench_only"]),
        "bench_lock_required": bench_lock_required,
        "bench_lock_acknowledged": bool(bench_locked),
        "installation_authorized": installation_authorized,
        "free_flight_authorized": installation_authorized and bool(protocol["free_flight"]) and not bool(card["bench_only"]),
        "reasons": reasons,
    }


def installation_write_plan(card, shared_policy, document=None):
    controller_type = int(card["controller_type"])
    parameters = card["parameters"]
    shared_parameters = shared_policy["parameters"]
    plan = []

    def append(phase, name, value):
        plan.append({
            "sequence": len(plan),
            "phase": phase,
            "name": name,
            "expected": normalize_parameter_entry({"value": value, "type": parameter_type_for(name, document)}),
        })

    if controller_type in (2, 3):
        append("deactivate_controller", "MC_RATE_CTRL_T", 0)
        cfg_name = "MC_MSMC_CFG" if controller_type == 2 else "MC_AST_CFG"
        append("invalidate_card", cfg_name, 0)
        for name in controller_signature(controller_type):
            if name not in ("MC_RATE_CTRL_T", cfg_name):
                append("write_controller_card", name, parameters[name])
        for name in SHARED_PLATFORM_SIGNATURE:
            append("write_shared_policy", name, shared_parameters[name])
        append("acknowledge_card", cfg_name, 1)
        append("activate_controller", "MC_RATE_CTRL_T", controller_type)
    else:
        for name in controller_signature(controller_type):
            if name != "MC_RATE_CTRL_T":
                append("write_controller_card", name, parameters[name])
        for name in SHARED_PLATFORM_SIGNATURE:
            append("write_shared_policy", name, shared_parameters[name])
        append("activate_controller", "MC_RATE_CTRL_T", 0)
    return plan


def resolve_installation_target(card_id, protocol_id, document=None, bench_locked=False):
    document = load_study_definition() if document is None else document
    validate_study_definition(document)
    card = resolve_card(card_id, document, protocol_id)
    protocol = resolve_protocol(protocol_id, document)
    shared = resolve_shared_platform_policy(document)
    type_policy = resolve_parameter_type_policy(document)
    if card["controller_type"] == 2:
        validate_mode2_card_semantics(card, shared)
        authority = mode2_authority_audit(card)
    elif card["controller_type"] == 3:
        validate_mode3_card_semantics(card, shared, document)
        authority = mode3_authority_audit(card, shared)
    else:
        authority = {"audit_id": "pid-native-v1", "axes": {}, "warnings": []}
    merged = dict(card["parameters"])
    overlap = set(merged) & set(shared["parameters"])
    if overlap:
        raise StudyDefinitionError(f"card and shared policy overlap: {', '.join(sorted(overlap))}")
    merged.update(shared["parameters"])
    expected = typed_parameter_snapshot(merged, document)
    return {
        "study_id": document["study_id"],
        "study_definition_sha256": object_sha256(document),
        "card": card,
        "protocol": protocol,
        "shared_platform_policy": shared,
        "parameter_type_policy": type_policy,
        "expected_parameters": expected,
        "expected_parameter_sha256": parameter_snapshot_sha256(expected),
        "write_plan": installation_write_plan(card, shared, document),
        "authority_audit": authority,
        "authorization": installation_authorization(card, protocol, bench_locked),
    }


def effective_torque_envelope(card):
    controller_type = int(card["controller_type"])
    if controller_type == 0:
        limits = {axis: [-1.0, 1.0] for axis in AXES}
        source = "normalized_allocator_interface"
    elif controller_type == 2:
        limits = {
            axis: [-float(card["parameters"][f"MC_MSMC_TMAX_{axis}"]), float(card["parameters"][f"MC_MSMC_TMAX_{axis}"])]
            for axis in AXES
        }
        source = "controller_local_MC_MSMC_TMAX"
    elif controller_type == 3:
        limits = {
            axis: [-float(card["parameters"][f"MC_AST_TMAX_{axis}"]), float(card["parameters"][f"MC_AST_TMAX_{axis}"])]
            for axis in AXES
        }
        source = "controller_local_MC_AST_TMAX"
    else:
        raise StudyDefinitionError(f"unsupported study controller type {controller_type}")
    return {"source": source, "normalized_torque": limits}


def _finite_metric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(float(value))


def required_resource_metric_names(profile_id, document=None):
    document = load_study_definition() if document is None else document
    profile = resolve_gate_profile(profile_id, document)
    return tuple(
        gate["metric"] for gate in profile["gates"]
        if gate["scope"] == "resource"
    )


def validate_resource_qualification(qualification, profile_id, document=None):
    document = load_study_definition() if document is None else document
    if not isinstance(qualification, dict):
        raise StudyDefinitionError("resource qualification must be an object")
    _require_keys(
        qualification,
        ("qualification_id", "status", "gate_profile_id", "metrics", "evidence_sha256"),
        "resource qualification",
    )
    if not isinstance(qualification["qualification_id"], str) \
            or not qualification["qualification_id"]:
        raise StudyDefinitionError("resource qualification ID must be non-empty")
    if qualification["status"] != "passed":
        raise StudyDefinitionError("resource qualification must have passed")
    if qualification["gate_profile_id"] != profile_id:
        raise StudyDefinitionError("resource qualification gate profile mismatch")
    if not isinstance(qualification["metrics"], dict):
        raise StudyDefinitionError("resource qualification metrics must be an object")
    required_metrics = required_resource_metric_names(profile_id, document)
    if set(qualification["metrics"]) != set(required_metrics):
        raise StudyDefinitionError("resource qualification metric set mismatch")
    if not all(_finite_metric(qualification["metrics"][name]) for name in required_metrics):
        raise StudyDefinitionError("resource qualification metrics must be finite")
    evidence_sha256 = qualification["evidence_sha256"]
    if not isinstance(evidence_sha256, str) or len(evidence_sha256) != 64 \
            or any(character not in "0123456789abcdef" for character in evidence_sha256):
        raise StudyDefinitionError("resource qualification evidence hash is invalid")
    evaluated = evaluate_gate_profile(
        {}, 0, profile_id, document, resource_metrics=qualification["metrics"]
    )
    if not evaluated["resource_valid"]:
        raise StudyDefinitionError("resource qualification does not pass frozen gates")
    return True


def evaluate_gate_profile(metrics, controller_type, profile_id, document=None,
                          resource_metrics=None):
    document = load_study_definition() if document is None else document
    profile = resolve_gate_profile(profile_id, document)
    resource_metrics = {} if resource_metrics is None else resource_metrics
    scope_for_controller = {0: "pid", 2: "mode2", 3: "mode3"}
    active_scope = scope_for_controller.get(int(controller_type))
    results = []

    for gate in profile["gates"]:
        scope = gate["scope"]
        metric_name = gate["metric"]
        observed = resource_metrics.get(metric_name) if scope == "resource" \
            else metrics.get(metric_name)
        if scope in scope_for_controller.values() and scope != active_scope:
            status = "not_applicable"
            passed = None
        elif scope == "resource" and not _finite_metric(observed):
            status = "deferred_resource"
            passed = None
        elif not _finite_metric(observed):
            status = "unavailable"
            passed = False
        else:
            operators = {
                "<=": lambda value, threshold: value <= threshold,
                ">=": lambda value, threshold: value >= threshold,
                "==": lambda value, threshold: value == threshold,
            }
            passed = bool(operators[gate["operator"]](float(observed), float(gate["threshold"])))
            status = "pass" if passed else "fail"
        results.append({
            "gate_profile_id": profile["gate_profile_id"],
            "gate_profile_sha256": profile["gate_profile_sha256"],
            "gate_id": gate["gate_id"],
            "scope": scope,
            "metric": metric_name,
            "operator": gate["operator"],
            "threshold": gate["threshold"],
            "unit": gate["unit"],
            "observed": float(observed) if _finite_metric(observed) else None,
            "status": status,
            "passed": passed,
        })

    flight_valid = all(
        result["passed"] is True
        for result in results
        if result["status"] != "not_applicable" and result["scope"] != "resource"
    )
    resource_valid = all(
        result["passed"] is True
        for result in results
        if result["scope"] == "resource"
    )
    return {
        "gate_profile_id": profile["gate_profile_id"],
        "gate_profile_sha256": profile["gate_profile_sha256"],
        "controller_type": int(controller_type),
        "results": results,
        "flight_valid": flight_valid,
        "resource_valid": resource_valid,
        "all_valid": flight_valid and resource_valid,
    }


def balanced_three_arm_schedule(block_count, seed):
    if not isinstance(block_count, int) or block_count <= 0 or block_count % 6:
        raise ValueError("block count must be a positive multiple of six")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("schedule seed must be an integer")
    canonical_orders = list(itertools.permutations((0, 2, 3)))
    rng = random.Random(seed)
    schedule = []
    supercycle_count = block_count // 6
    for supercycle_index in range(supercycle_count):
        orders = canonical_orders.copy()
        rng.shuffle(orders)
        for local_index, order in enumerate(orders):
            block_index = len(schedule)
            schedule.append(
                {
                    "block_index": block_index,
                    "block_id": f"block-{block_index + 1:03d}",
                    "supercycle_index": supercycle_index,
                    "supercycle_period": local_index,
                    "controller_order": list(order),
                }
            )
    return schedule


def classify_evidence(requested_class, source_class=None, legacy=False):
    if requested_class not in EVIDENCE_CLASSES:
        raise StudyDefinitionError(f"unknown evidence class {requested_class}")
    if source_class is not None and source_class not in EVIDENCE_CLASSES:
        raise StudyDefinitionError(f"unknown source evidence class {source_class}")
    if requested_class == "confirmatory" and (legacy or source_class not in CONFIRMATORY_SOURCE_CLASSES):
        raise StudyDefinitionError("legacy, development, ablation, or bench evidence cannot be promoted to confirmatory")
    return requested_class


def installation_receipt_sha256(receipt):
    payload = copy.deepcopy(receipt)
    payload.pop("receipt_sha256", None)
    return object_sha256(payload)


def partial_installation_receipt_valid(receipt):
    if not isinstance(receipt, dict):
        return False
    required = {
        "schema_id", "schema_version", "receipt_sha256", "status", "canonical",
        "vehicle", "authorization", "authority_audit", "snapshots", "write_plan",
        "ordered_writes", "reboot", "installation_integrity", "failure",
    }
    return required <= set(receipt) \
        and receipt.get("schema_id") == INSTALLATION_RECEIPT_SCHEMA_ID \
        and receipt.get("schema_version") == INSTALLATION_RECEIPT_SCHEMA_VERSION \
        and receipt.get("receipt_sha256") == installation_receipt_sha256(receipt)


def _validate_snapshot_record(record, context, required=True):
    if record is None and not required:
        return
    if not isinstance(record, dict):
        raise StudyDefinitionError(f"{context} must be an object")
    _require_keys(record, ("parameters", "sha256"), context)
    normalized = normalize_parameter_snapshot(record["parameters"])
    if record["parameters"] != normalized:
        raise StudyDefinitionError(f"{context} parameters are not normalized")
    if record["sha256"] != parameter_snapshot_sha256(normalized):
        raise StudyDefinitionError(f"{context} hash mismatch")


def validate_installation_receipt(receipt, document=None, expected_card_id=None,
                                  expected_protocol_id=None, require_passed=False):
    document = load_study_definition() if document is None else document
    validate_study_definition(document)
    if not isinstance(receipt, dict):
        raise StudyDefinitionError("installation receipt must be an object")
    _require_keys(
        receipt,
        (
            "schema_id", "schema_version", "receipt_sha256", "status", "canonical",
            "vehicle", "authorization", "authority_audit", "snapshots", "write_plan",
            "ordered_writes", "reboot", "installation_integrity", "failure",
        ),
        "installation receipt",
    )
    if receipt["schema_id"] != INSTALLATION_RECEIPT_SCHEMA_ID \
            or receipt["schema_version"] != INSTALLATION_RECEIPT_SCHEMA_VERSION:
        raise StudyDefinitionError("unsupported installation receipt schema")
    if not partial_installation_receipt_valid(receipt):
        raise StudyDefinitionError("installation receipt hash mismatch")
    canonical = receipt["canonical"]
    _require_keys(
        canonical,
        (
            "study_id", "study_definition_sha256", "card_id", "card_sha256",
            "protocol_id", "protocol_sha256", "shared_policy_id", "shared_policy_sha256",
            "parameter_type_policy_id", "parameter_type_policy_sha256", "expected_parameter_sha256",
        ),
        "receipt canonical identity",
    )
    card_id = canonical["card_id"]
    protocol_id = canonical["protocol_id"]
    if expected_card_id is not None and card_id != expected_card_id:
        raise StudyDefinitionError("installation receipt card mismatch")
    if expected_protocol_id is not None and protocol_id != expected_protocol_id:
        raise StudyDefinitionError("installation receipt protocol mismatch")
    target = resolve_installation_target(
        card_id,
        protocol_id,
        document,
        bench_locked=bool(receipt["authorization"].get("bench_lock_acknowledged")),
    )
    expected_identity = {
        "study_id": target["study_id"],
        "study_definition_sha256": target["study_definition_sha256"],
        "card_id": card_id,
        "card_sha256": target["card"]["card_sha256"],
        "protocol_id": protocol_id,
        "protocol_sha256": target["protocol"]["protocol_sha256"],
        "shared_policy_id": target["shared_platform_policy"]["policy_id"],
        "shared_policy_sha256": target["shared_platform_policy"]["policy_sha256"],
        "parameter_type_policy_id": target["parameter_type_policy"]["policy_id"],
        "parameter_type_policy_sha256": target["parameter_type_policy"]["policy_sha256"],
        "expected_parameter_sha256": target["expected_parameter_sha256"],
    }
    if canonical != expected_identity:
        raise StudyDefinitionError("installation receipt canonical identity mismatch")
    if receipt["authorization"] != target["authorization"]:
        raise StudyDefinitionError("installation receipt authorization mismatch")
    if receipt["authority_audit"] != target["authority_audit"]:
        raise StudyDefinitionError("installation receipt authority audit mismatch")
    if receipt["write_plan"] != target["write_plan"]:
        raise StudyDefinitionError("installation receipt write plan mismatch")
    snapshots = receipt["snapshots"]
    _require_keys(
        snapshots,
        (
            "full_before", "target_before", "expected", "acknowledged", "immediate_readback",
            "post_reboot_readback", "full_after",
        ),
        "receipt snapshots",
    )
    _validate_snapshot_record(snapshots["full_before"], "full-before snapshot", required=False)
    _validate_snapshot_record(snapshots["target_before"], "target-before snapshot", required=False)
    _validate_snapshot_record(snapshots["expected"], "expected snapshot")
    _validate_snapshot_record(snapshots["acknowledged"], "acknowledged snapshot", required=False)
    _validate_snapshot_record(snapshots["immediate_readback"], "immediate readback", required=False)
    _validate_snapshot_record(snapshots["post_reboot_readback"], "post-reboot readback", required=False)
    _validate_snapshot_record(snapshots["full_after"], "full-after snapshot", required=False)
    if snapshots["expected"]["parameters"] != target["expected_parameters"]:
        raise StudyDefinitionError("installation receipt expected snapshot mismatch")
    if require_passed:
        if receipt["status"] != "passed":
            raise StudyDefinitionError("installation receipt is not passed")
        if receipt["failure"] is not None:
            raise StudyDefinitionError("passing installation receipt contains a failure")
        integrity = receipt["installation_integrity"]
        if integrity.get("status") != "passed":
            raise StudyDefinitionError("installation integrity is not passed")
        for field in (
            "exact_types_passed", "exact_acknowledgments_passed", "immediate_readback_passed",
            "new_boot_proof_passed", "post_reboot_readback_passed", "full_parameter_downloads_complete",
        ):
            if integrity.get(field) is not True:
                raise StudyDefinitionError(f"installation integrity did not pass {field}")
        if not receipt["authorization"].get("installation_authorized"):
            raise StudyDefinitionError("installation receipt was not authorized")
        if not receipt["reboot"].get("proof_passed") \
                or not receipt["reboot"].get("positive_new_boot_evidence"):
            raise StudyDefinitionError("installation receipt lacks positive new-boot proof")
        expected_parameters = target["expected_parameters"]
        for name in ("acknowledged", "immediate_readback", "post_reboot_readback"):
            record = snapshots[name]
            if record is None or record["parameters"] != expected_parameters:
                raise StudyDefinitionError(f"installation receipt {name} mismatch")
        if snapshots["full_before"] is None or snapshots["full_after"] is None:
            raise StudyDefinitionError("installation receipt lacks complete parameter downloads")
        target_names = set(expected_parameters)
        if not target_names <= set(snapshots["full_before"]["parameters"]) \
                or not target_names <= set(snapshots["full_after"]["parameters"]):
            raise StudyDefinitionError("installation receipt full snapshot is incomplete")
        ordered_names = [event.get("name") for event in receipt["ordered_writes"]]
        if ordered_names != [entry["name"] for entry in target["write_plan"]]:
            raise StudyDefinitionError("installation receipt ordered writes mismatch")
        for event, planned in zip(receipt["ordered_writes"], target["write_plan"]):
            if event.get("sequence") != planned["sequence"] or event.get("phase") != planned["phase"]:
                raise StudyDefinitionError("installation receipt write event ordering mismatch")
            if not parameter_entries_equal(event.get("requested"), planned["expected"]) \
                    or not parameter_entries_equal(event.get("acknowledged"), planned["expected"]):
                raise StudyDefinitionError("installation receipt write acknowledgement mismatch")
        firmware_revision = receipt["vehicle"].get("firmware_reported_revision")
        if not isinstance(firmware_revision, dict) or not firmware_revision.get("raw_hex"):
            raise StudyDefinitionError("installation receipt lacks firmware-reported revision")
    return True


def validate_freeze_manifest(freeze, runtime_context=None, document=None):
    document = load_study_definition() if document is None else document
    validate_study_definition(document)
    if not isinstance(freeze, dict):
        raise StudyDefinitionError("freeze manifest must be an object")
    if freeze.get("schema_version") != FREEZE_SCHEMA_VERSION:
        raise StudyDefinitionError(f"unsupported freeze schema version {freeze.get('schema_version')}")
    _require_keys(freeze, REQUIRED_FREEZE_FIELDS, "freeze manifest")
    if not freeze["git_tree_clean"]:
        raise StudyDefinitionError("confirmatory freeze requires a clean Git tree")
    expected_definition_hash = object_sha256(document)
    if freeze["study_definition_sha256"] != expected_definition_hash:
        raise StudyDefinitionError("freeze study-definition hash mismatch")
    if freeze["sample_size_blocks"] < 12 or freeze["sample_size_blocks"] > 36 or freeze["sample_size_blocks"] % 6:
        raise StudyDefinitionError("freeze sample size must be 12-36 blocks and a multiple of six")
    expected_schedule = balanced_three_arm_schedule(freeze["sample_size_blocks"], freeze["schedule_seed"])
    if freeze["schedule"] != expected_schedule:
        raise StudyDefinitionError("freeze schedule does not match its sample size and seed")
    if freeze["logging_profile"] != document["logging_profile"]["SDLOG_PROFILE"]:
        raise StudyDefinitionError("freeze logging profile mismatch")
    for required in ("wind_max_m_s", "temperature_min_c", "temperature_max_c", "visibility_min_m", "site_id"):
        if required not in freeze["environment_bounds"] or freeze["environment_bounds"][required] in (None, ""):
            raise StudyDefinitionError(f"freeze environment bounds are incomplete: {required}")
    for required in ("voltage_min_v", "soc_min", "warning_max"):
        if required not in freeze["battery_bounds"] or freeze["battery_bounds"][required] is None:
            raise StudyDefinitionError(f"freeze battery bounds are incomplete: {required}")
    protocol = next((item for item in document["protocols"] if item["protocol_id"] == freeze["protocol_id"]), None)
    if protocol is None:
        raise StudyDefinitionError(f"freeze references unknown protocol {freeze['protocol_id']}")
    for freeze_field, protocol_field in (
        ("gate_profile_id", "gate_profile_id"),
        ("endpoint_profile_id", "endpoint_profile_id"),
        ("statistics_profile_id", "statistics_profile_id"),
    ):
        if freeze[freeze_field] != protocol[protocol_field]:
            raise StudyDefinitionError(f"freeze {freeze_field} does not match the protocol")
    if freeze["exclusions"] != document["exclusions"]:
        raise StudyDefinitionError("freeze exclusions do not match the study definition")
    validate_resource_qualification(
        freeze["resource_qualification"], freeze["gate_profile_id"], document
    )
    if freeze["ulog_schema_sha256"] != ulog_schema_sha256(document):
        raise StudyDefinitionError("freeze ULog schema hash mismatch")
    if freeze["source_bundle_sha256"] != study_source_bundle_sha256(document):
        raise StudyDefinitionError("freeze source bundle hash mismatch")
    validate_analysis_environment(
        freeze["analysis_environment"],
        require_scipy=freeze["statistics_profile_id"] == "paired-three-arm-v1",
    )
    expected_cards = set(protocol["card_ids"])
    if set(freeze["cards"]) != expected_cards:
        raise StudyDefinitionError("freeze card set does not match the protocol")
    for card_id, recorded_hash in freeze["cards"].items():
        card = resolve_card(card_id, document)
        if not card["freeze_eligible"]:
            raise StudyDefinitionError(f"card {card_id} is not freeze-eligible")
        if recorded_hash != card["card_sha256"]:
            raise StudyDefinitionError(f"freeze card hash mismatch for {card_id}")
        receipt = freeze["card_receipts"].get(card_id)
        try:
            validate_installation_receipt(
                receipt,
                document=document,
                expected_card_id=card_id,
                expected_protocol_id=freeze["protocol_id"],
                require_passed=True,
            )
        except StudyDefinitionError as exc:
            raise StudyDefinitionError(f"freeze lacks a valid passing receipt for {card_id}: {exc}") from exc
        if receipt["vehicle"]["firmware_reported_revision"]["raw_hex"] != freeze["firmware_reported_revision"]:
            raise StudyDefinitionError(f"freeze firmware revision does not match receipt for {card_id}")
    if runtime_context is not None:
        validate_analysis_runtime(freeze, runtime_context, document)
    return True


def validate_analysis_runtime(freeze, runtime_context, document=None):
    document = load_study_definition() if document is None else document
    if not isinstance(runtime_context, dict):
        raise StudyDefinitionError("analysis runtime context must be an object")
    _require_keys(
        runtime_context,
        (
            "git_sha", "source_bundle_sha256", "cards",
            "study_definition_sha256", "ulog_schema_sha256",
            "analysis_environment",
        ),
        "analysis runtime context",
    )
    for field in (
        "git_sha", "source_bundle_sha256", "cards",
        "study_definition_sha256", "ulog_schema_sha256",
    ):
        if runtime_context[field] != freeze[field]:
            raise StudyDefinitionError(f"runtime freeze mismatch: {field}")
    require_scipy = freeze["statistics_profile_id"] == "paired-three-arm-v1"
    validate_analysis_environment(
        freeze["analysis_environment"],
        runtime_context["analysis_environment"],
        require_scipy=require_scipy,
    )
    return True
