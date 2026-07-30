#!/usr/bin/env python3
import argparse
import itertools
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parents[1] / "Tools"
sys.path.insert(0, str(TOOLS_DIR))

from analyze_smc_flight import analyze_log as analyze_airborne_log
from analyze_smc_flight import check_result as check_airborne_result
from analyze_offboard_square import (
    AXES,
    analyze_log,
    canonical_metric_map,
    print_result,
    refresh_analysis_result_sha256,
)
from run_uav985_trajectory_grid import ACCEPTANCE_LOG_PROFILE, GridConfig, run_one
import uav985_rate_control_study as study


DEFAULT_INERTIA = (0.040461, 0.035366, 0.050951)
DEFAULT_EFFECTIVENESS = (6.978, 6.978, 1.163)
DEFAULT_TORQUE_LIMITS = {
    1: (0.20, 0.20, 0.10),
    2: (0.20, 0.20, 0.15),
    3: (0.20, 0.20, 0.15),
}
METRIC_REGISTRY = {
    "track_rms": {
        "direction": "lower",
        "class": "primary",
        "relative_margin": 0.05,
        "absolute_margin": 0.002,
    },
    "track_p95": {
        "direction": "lower",
        "class": "non_inferiority",
        "relative_margin": 0.05,
        "absolute_margin": 0.003,
    },
    "track_max": {
        "direction": "lower",
        "class": "non_inferiority",
        "relative_margin": 0.05,
        "absolute_margin": 0.005,
    },
    "roll_rate_error_rms": {
        "direction": "lower",
        "class": "primary",
        "relative_margin": 0.10,
        "absolute_margin": 0.01,
    },
    "pitch_rate_error_rms": {
        "direction": "lower",
        "class": "primary",
        "relative_margin": 0.10,
        "absolute_margin": 0.01,
    },
    "roll_rate_osc_rms": {
        "direction": "lower",
        "class": "primary",
        "relative_margin": 0.15,
        "absolute_margin": 0.01,
    },
    "pitch_rate_osc_rms": {
        "direction": "lower",
        "class": "primary",
        "relative_margin": 0.15,
        "absolute_margin": 0.01,
    },
    "roll_torque_hf_rms": {
        "direction": "lower",
        "class": "primary",
        "relative_margin": 0.15,
        "absolute_margin": 0.002,
    },
    "pitch_torque_hf_rms": {
        "direction": "lower",
        "class": "primary",
        "relative_margin": 0.15,
        "absolute_margin": 0.002,
    },
    "roll_torque_variation_per_s": {
        "direction": "lower",
        "class": "primary",
        "relative_margin": 0.15,
        "absolute_margin": 0.005,
    },
    "pitch_torque_variation_per_s": {
        "direction": "lower",
        "class": "primary",
        "relative_margin": 0.15,
        "absolute_margin": 0.005,
    },
    "terminal_roll_rate_error_rms": {
        "direction": "lower",
        "class": "primary",
        "relative_margin": 0.15,
        "absolute_margin": 0.005,
    },
    "terminal_pitch_rate_error_rms": {
        "direction": "lower",
        "class": "primary",
        "relative_margin": 0.15,
        "absolute_margin": 0.005,
    },
    "terminal_roll_oscillation_rms": {
        "direction": "lower",
        "class": "primary",
        "relative_margin": 0.15,
        "absolute_margin": 0.005,
    },
    "terminal_pitch_oscillation_rms": {
        "direction": "lower",
        "class": "primary",
        "relative_margin": 0.15,
        "absolute_margin": 0.005,
    },
    "yaw_final_error_max_deg": {
        "direction": "lower",
        "class": "primary",
        "relative_margin": 0.05,
        "absolute_margin": 0.25,
    },
    "yaw_settling_max_s": {
        "direction": "lower",
        "class": "primary",
        "relative_margin": 0.05,
        "absolute_margin": 0.10,
    },
    "unallocated_torque_max": {
        "direction": "lower",
        "class": "invariant",
        "relative_margin": 0.0,
        "absolute_margin": 0.0,
    },
}
DEFAULT_METRIC_SPEC = {
    "direction": "lower",
    "class": "descriptive",
    "relative_margin": 0.0,
    "absolute_margin": 0.0,
}
CAMPAIGN_INPUT_SCHEMA_ID = "uav985-rate-control-campaign-input"
CAMPAIGN_INPUT_SCHEMA_VERSION = 1
CAMPAIGN_ARTIFACT_SCHEMA_ID = "uav985-rate-control-campaign-artifact"
CAMPAIGN_ARTIFACT_SCHEMA_VERSION = 1
PRIMARY_CONTROLLERS = (0, 2, 3)
PRIMARY_TRACKING_ENDPOINT = "roll-pitch-rate-error-rms"
PRIMARY_ACTIVITY_ENDPOINT = "roll-pitch-hf-torque-rms"
CONTRAST_CONTROLLERS = {
    "mode3-minus-pid": 0,
    "mode3-minus-mode2": 2,
}


def parse_vector(value):
    values = tuple(float(item) for item in value.split(","))

    if len(values) != 3:
        raise argparse.ArgumentTypeError("expected three comma-separated values")

    return values


def load_campaign_input(path):
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    if payload.get("schema_id") != CAMPAIGN_INPUT_SCHEMA_ID:
        raise ValueError("campaign input schema ID mismatch")

    if payload.get("schema_version") != CAMPAIGN_INPUT_SCHEMA_VERSION:
        raise ValueError("unsupported campaign input schema version")

    required = {
        "protocol_id", "evidence_class", "block_count", "schedule_seed", "records",
    }

    if not required <= set(payload):
        missing = ", ".join(sorted(required - set(payload)))
        raise ValueError(f"campaign input is missing: {missing}")

    if payload["evidence_class"] not in study.EVIDENCE_CLASSES:
        raise ValueError(f"unknown campaign evidence class {payload['evidence_class']}")

    records = payload["records"]

    if not isinstance(records, list) or not records:
        raise ValueError("campaign input records must be a nonempty list")

    record_fields = {
        "schedule_block_id", "attempt_id", "period", "controller_type", "path",
        "source_evidence_class", "legacy",
    }

    for index, record in enumerate(records):
        if not isinstance(record, dict) or not record_fields <= set(record):
            raise ValueError(f"campaign input record {index} is incomplete")
        if record["source_evidence_class"] not in study.EVIDENCE_CLASSES:
            raise ValueError(
                f"campaign input record {index} has unknown source evidence class"
            )
        if int(record["controller_type"]) not in PRIMARY_CONTROLLERS:
            raise ValueError(
                f"campaign input record {index} controller must be 0, 2, or 3"
            )
        if int(record["period"]) not in range(3):
            raise ValueError(f"campaign input record {index} period must be 0, 1, or 2")

    return payload


def parse_campaign_log(value):
    parts = value.split(",", 2)

    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "campaign log must be round,controller,path"
        )

    round_index = int(parts[0]) - 1
    controller = int(parts[1])

    if round_index < 0:
        raise argparse.ArgumentTypeError("campaign-log round is one-based")

    if controller not in (0, 1, 2, 3):
        raise argparse.ArgumentTypeError("campaign-log controller must be 0, 1, 2, or 3")

    return round_index, controller, Path(parts[2])


def looks_like_local_udp(connection):
    return connection.startswith("udp:") and (
        "127.0.0.1" in connection or "localhost" in connection
    )


def torque_limits_for_controller(args, controller=None):
    controller = args.controller if controller is None else controller
    return args.expected_torque_limit or DEFAULT_TORQUE_LIMITS[controller]


def canonical_controller_parameters(controller, protocol_id="primary-native-v1", document=None):
    document = study.load_study_definition() if document is None else document
    protocol = study.resolve_protocol(protocol_id, document)
    cards = [
        study.resolve_card(card_id, document, protocol_id)
        for card_id in protocol["card_ids"]
    ]
    matching = [card for card in cards if int(card["controller_type"]) == int(controller)]

    if len(matching) != 1:
        raise ValueError(
            f"protocol {protocol_id} does not define exactly one card for controller {controller}"
        )

    target = study.resolve_installation_target(
        matching[0]["card_id"], protocol_id, document
    )
    return {
        name: entry["value"]
        for name, entry in target["expected_parameters"].items()
    }


def expected_controller_parameters(args, controller=None):
    controller = args.controller if controller is None else controller

    if controller in (0, 2, 3) and getattr(args, "canonical_cards", False):
        return canonical_controller_parameters(
            controller,
            getattr(args, "protocol", "primary-native-v1"),
        )

    torque_limits = torque_limits_for_controller(args, controller)
    expected_parameters = {
        "MC_RATE_CTRL_T": controller,
        "MIS_TKO_ALT_MAX": 1.0,
    }

    if controller == 1:
        expected_parameters.update(
            {
                "MC_MPC_J_R": args.expected_inertia[0],
                "MC_MPC_J_P": args.expected_inertia[1],
                "MC_MPC_J_Y": args.expected_inertia[2],
                "MC_MPC_EFF_R": args.expected_effectiveness[0],
                "MC_MPC_EFF_P": args.expected_effectiveness[1],
                "MC_MPC_EFF_Y": args.expected_effectiveness[2],
                "MC_MPC_Q_R": args.expected_mpc_q[0],
                "MC_MPC_Q_P": args.expected_mpc_q[1],
                "MC_MPC_Q_Y": args.expected_mpc_q[2],
                "MC_MPC_R_R": args.expected_mpc_r[0],
                "MC_MPC_R_P": args.expected_mpc_r[1],
                "MC_MPC_R_Y": args.expected_mpc_r[2],
                "MC_MPC_DU_R": args.expected_mpc_du[0],
                "MC_MPC_DU_P": args.expected_mpc_du[1],
                "MC_MPC_DU_Y": args.expected_mpc_du[2],
                "MC_MPC_TAU": args.expected_actuator_tau,
                "MC_MPC_HORIZON": args.expected_horizon,
                "MC_MPC_SLEW": args.expected_mpc_slew,
                "MC_MPC_GYRO": args.expected_mpc_gyro,
                "MC_MPC_TMAX_R": torque_limits[0],
                "MC_MPC_TMAX_P": torque_limits[1],
                "MC_MPC_TMAX_Y": torque_limits[2],
            }
        )

    elif controller == 2:
        expected_parameters.update(
            {
                "MC_MSMC_CFG": 1,
                "MC_MSMC_J_R": args.expected_inertia[0],
                "MC_MSMC_J_P": args.expected_inertia[1],
                "MC_MSMC_J_Y": args.expected_inertia[2],
                "MC_MSMC_EFF_R": args.expected_effectiveness[0],
                "MC_MSMC_EFF_P": args.expected_effectiveness[1],
                "MC_MSMC_EFF_Y": args.expected_effectiveness[2],
                "MC_MSMC_C_R": args.expected_smc_c[0],
                "MC_MSMC_C_P": args.expected_smc_c[1],
                "MC_MSMC_C_Y": args.expected_smc_c[2],
                "MC_MSMC_ETA_R": args.expected_smc_eta[0],
                "MC_MSMC_ETA_P": args.expected_smc_eta[1],
                "MC_MSMC_ETA_Y": args.expected_smc_eta[2],
                "MC_MSMC_BND_R": args.expected_smc_boundary[0],
                "MC_MSMC_BND_P": args.expected_smc_boundary[1],
                "MC_MSMC_BND_Y": args.expected_smc_boundary[2],
                "MC_MSMC_KS_R": args.expected_smc_ks[0],
                "MC_MSMC_KS_P": args.expected_smc_ks[1],
                "MC_MSMC_KS_Y": args.expected_smc_ks[2],
                "MC_MSMC_RSPD_L": args.expected_smc_rate_sp_derivative,
                "MC_SMC_LPF": args.expected_smc_lpf,
                "MC_SMC_SLEW": args.expected_smc_slew,
                "MC_MSMC_ILIM_R": args.expected_smc_integral_limit[0],
                "MC_MSMC_ILIM_P": args.expected_smc_integral_limit[1],
                "MC_MSMC_ILIM_Y": args.expected_smc_integral_limit[2],
                "MC_MSMC_TMAX_R": torque_limits[0],
                "MC_MSMC_TMAX_P": torque_limits[1],
                "MC_MSMC_TMAX_Y": torque_limits[2],
            }
        )

    elif controller == 3:
        expected_parameters.update(
            {
                "MC_AST_CFG": 1,
                "MC_BAT_SCALE_EN": 0,
                "MC_AST_J_R": args.expected_inertia[0],
                "MC_AST_J_P": args.expected_inertia[1],
                "MC_AST_J_Y": args.expected_inertia[2],
                "MC_AST_EFF_R": args.expected_effectiveness[0],
                "MC_AST_EFF_P": args.expected_effectiveness[1],
                "MC_AST_EFF_Y": args.expected_effectiveness[2],
                "MC_AST_K1_R": args.expected_ast_k1[0],
                "MC_AST_K1_P": args.expected_ast_k1[1],
                "MC_AST_K1_Y": args.expected_ast_k1[2],
                "MC_AST_K2_R": args.expected_ast_k2[0],
                "MC_AST_K2_P": args.expected_ast_k2[1],
                "MC_AST_K2_Y": args.expected_ast_k2[2],
                "MC_AST_TMAX_R": torque_limits[0],
                "MC_AST_TMAX_P": torque_limits[1],
                "MC_AST_TMAX_Y": torque_limits[2],
                "MC_AST_RACC_R": args.expected_ast_reference_acceleration[0],
                "MC_AST_RACC_P": args.expected_ast_reference_acceleration[1],
                "MC_AST_RACC_Y": args.expected_ast_reference_acceleration[2],
                "MC_AST_RJERK_R": args.expected_ast_reference_jerk[0],
                "MC_AST_RJERK_P": args.expected_ast_reference_jerk[1],
                "MC_AST_RJERK_Y": args.expected_ast_reference_jerk[2],
                "MC_AST_TRES_R": args.expected_ast_residual_torque[0],
                "MC_AST_TRES_P": args.expected_ast_residual_torque[1],
                "MC_AST_TRES_Y": args.expected_ast_residual_torque[2],
                "MC_AST_TAU_R": args.expected_ast_actuator_tau[0],
                "MC_AST_TAU_P": args.expected_ast_actuator_tau[1],
                "MC_AST_TAU_Y": args.expected_ast_actuator_tau[2],
                "MC_AST_SLEW_R": args.expected_ast_slew[0],
                "MC_AST_SLEW_P": args.expected_ast_slew[1],
                "MC_AST_SLEW_Y": args.expected_ast_slew[2],
                "MC_AST_DU_R": args.expected_ast_variation_weight[0],
                "MC_AST_DU_P": args.expected_ast_variation_weight[1],
                "MC_AST_DU_Y": args.expected_ast_variation_weight[2],
                "MC_AST_SBD_R": args.expected_ast_sliding_boundary[0],
                "MC_AST_SBD_P": args.expected_ast_sliding_boundary[1],
                "MC_AST_SBD_Y": args.expected_ast_sliding_boundary[2],
                "MC_AST_TRK_B": args.expected_ast_tracking_blend,
                "MC_AST_RFF": args.expected_ast_reference_feedforward,
                "MC_AST_RFF_RP": args.expected_ast_reference_feedforward_rp,
                "MC_AST_GYRO": args.expected_ast_gyro,
                "MC_AST_DT_MIN": args.expected_ast_dt_min,
                "MC_AST_DT_MAX": args.expected_ast_dt_max,
                "MC_AST_REC_ERR": args.expected_ast_recovery_error,
            }
        )

    else:
        raise ValueError(f"unsupported controller {controller}")

    return expected_parameters


def validate_canonical_campaign(payload, document=None, freeze=None):
    document = study.load_study_definition() if document is None else document
    protocol = study.resolve_protocol(payload["protocol_id"], document)
    requested_class = payload["evidence_class"]
    schedule = study.balanced_three_arm_schedule(
        int(payload["block_count"]), int(payload["schedule_seed"])
    )

    if requested_class != protocol["evidence_class"]:
        development_downgrade = (
            requested_class == "development"
            and protocol["evidence_class"] == "pilot"
        )
        confirmatory_freeze = (
            requested_class == "confirmatory"
            and protocol["evidence_class"] == "pilot"
            and freeze is not None
        )
        if not (development_downgrade or confirmatory_freeze):
            raise ValueError("campaign evidence class does not match the protocol")

    if requested_class in ("pilot", "confirmatory") and int(payload["block_count"]) < 6:
        raise ValueError("pilot and confirmatory campaigns require at least one supercycle")

    if requested_class == "confirmatory":
        if freeze is None:
            raise ValueError("confirmatory analysis requires a freeze manifest")
        study.validate_freeze_manifest(freeze, document=document)
        for field in ("protocol_id", "sample_size_blocks", "schedule_seed", "schedule"):
            expected = {
                "protocol_id": freeze["protocol_id"],
                "sample_size_blocks": freeze["sample_size_blocks"],
                "schedule_seed": freeze["schedule_seed"],
                "schedule": freeze["schedule"],
            }[field]
            actual = {
                "protocol_id": payload["protocol_id"],
                "sample_size_blocks": payload["block_count"],
                "schedule_seed": payload["schedule_seed"],
                "schedule": schedule,
            }[field]
            if actual != expected:
                raise ValueError(f"confirmatory campaign does not match freeze {field}")

    attempts_by_id = {}

    for record in payload["records"]:
        attempt_id = record["attempt_id"]
        attempts_by_id.setdefault(attempt_id, []).append(record)
        try:
            study.classify_evidence(
                requested_class,
                record["source_evidence_class"],
                bool(record["legacy"]),
            )
        except study.StudyDefinitionError as error:
            raise ValueError(str(error)) from error

    included_by_slot = {}
    excluded_attempts = []

    for attempt_id, records in attempts_by_id.items():
        block_ids = {record["schedule_block_id"] for record in records}

        if len(block_ids) != 1:
            raise ValueError(f"attempt {attempt_id} spans multiple schedule blocks")

        block_id = next(iter(block_ids))
        expected = next((block for block in schedule if block["block_id"] == block_id), None)

        if expected is None:
            raise ValueError(f"attempt {attempt_id} references unknown schedule block {block_id}")

        by_period = {int(record["period"]): record for record in records}

        if len(records) != 3 or set(by_period) != {0, 1, 2}:
            raise ValueError(f"attempt {attempt_id} is not a complete three-run block")

        actual_order = [int(by_period[period]["controller_type"]) for period in range(3)]
        paths = [str(by_period[period]["path"]) for period in range(3)]

        if len(set(paths)) != 3:
            raise ValueError(f"attempt {attempt_id} reuses a log path within the block")

        if actual_order != expected["controller_order"]:
            raise ValueError(f"attempt {attempt_id} does not match its frozen controller order")

        exclusion_reasons = {record.get("exclusion_reason") for record in records}
        exclusion_evidence = {record.get("exclusion_evidence") for record in records}
        replacement_for = {record.get("replacement_for") for record in records}

        if len(exclusion_reasons) != 1 or len(replacement_for) != 1:
            raise ValueError(f"attempt {attempt_id} has inconsistent block metadata")

        exclusion_reason = next(iter(exclusion_reasons))
        replacement_id = next(iter(replacement_for))

        if exclusion_reason is not None:
            if exclusion_reason not in document["exclusions"]["external_only"]:
                raise ValueError(f"attempt {attempt_id} has an unapproved exclusion reason")
            if not exclusion_evidence or exclusion_evidence == {None}:
                raise ValueError(f"attempt {attempt_id} exclusion lacks evidence")
            if replacement_id is not None:
                raise ValueError(f"excluded attempt {attempt_id} cannot itself be a replacement")
            excluded_attempts.append(attempt_id)
            continue

        if replacement_id is None:
            if block_id in included_by_slot:
                raise ValueError(f"schedule block {block_id} has multiple included attempts")
            included_by_slot[block_id] = attempt_id

    for attempt_id in excluded_attempts:
        records = attempts_by_id[attempt_id]
        block_id = records[0]["schedule_block_id"]
        replacements = [
            candidate_id
            for candidate_id, candidate_records in attempts_by_id.items()
            if candidate_records[0].get("replacement_for") == attempt_id
        ]
        if len(replacements) != 1:
            raise ValueError(f"excluded attempt {attempt_id} requires exactly one replacement")
        replacement_records = attempts_by_id[replacements[0]]
        if replacement_records[0]["schedule_block_id"] != block_id:
            raise ValueError(f"replacement for {attempt_id} does not preserve the schedule slot")
        included_by_slot[block_id] = replacements[0]

    expected_block_ids = {block["block_id"] for block in schedule}

    if set(included_by_slot) != expected_block_ids:
        missing = sorted(expected_block_ids - set(included_by_slot))
        raise ValueError(f"campaign is missing included schedule blocks: {', '.join(missing)}")

    included_records = [
        record
        for block in schedule
        for record in sorted(
            attempts_by_id[included_by_slot[block["block_id"]]],
            key=lambda item: int(item["period"]),
        )
    ]
    return {
        "protocol": protocol,
        "schedule": schedule,
        "included_attempt_ids": [included_by_slot[block["block_id"]] for block in schedule],
        "included_records": included_records,
        "all_attempts": attempts_by_id,
    }


def comparison_schedule(primary_controller, compare_controller, repeat):
    schedule = []

    for round_index in range(repeat):
        controllers = [primary_controller, compare_controller]

        if round_index % 2 == 1:
            controllers.reverse()

        schedule.extend((round_index, controller) for controller in controllers)

    return schedule


def evaluate_numeric_checks(checks):
    failures = []

    for label, value, operator, threshold in checks:
        finite = math.isfinite(float(value))
        passed = finite and (value <= threshold if operator == "<=" else value >= threshold)
        status = "PASS" if passed else "FAIL"
        print(f"{status} {label}: {value:.5f} {operator} {threshold:.5f}")

        if not passed:
            failures.append(label)

    return failures


def evaluate_boolean_checks(checks):
    failures = []

    for label, passed in checks:
        status = "PASS" if passed else "FAIL"
        print(f"{status} {label}")

        if not passed:
            failures.append(label)

    return failures


def astsmc_threshold_checks(result, args):
    ast = result["astsmc_diagnostics"]

    if ast is None:
        return [], [("ASTSMC diagnostics present", False)]

    numeric_checks = [
        ("ASTSMC diagnostic samples", ast["airborne_samples"], ">=", args.min_ast_samples),
        ("ASTSMC diagnostic rate", ast["sample_rate_hz"], ">=", args.min_ast_rate_hz),
        (
            "ASTSMC invalid-dt fraction",
            ast["dt_invalid_fraction"],
            "<=",
            args.max_ast_invalid_dt_fraction,
        ),
        (
            "ASTSMC allocator feedback-valid fraction",
            ast["allocator"].get("feedback_valid_fraction", math.nan),
            ">=",
            args.min_ast_allocator_feedback_valid_fraction,
        ),
        (
            "ASTSMC stale allocator-feedback fraction",
            ast["allocator"].get("stale_fraction", math.nan),
            "<=",
            args.max_ast_allocator_stale_fraction,
        ),
        (
            "ASTSMC allocator residual norm",
            ast["allocator"].get("residual_norm", {}).get("max", math.nan),
            "<=",
            args.max_ast_allocation_residual,
        ),
        (
            "ASTSMC torque timestamp match fraction",
            ast["torque_timestamp_match_fraction"],
            ">=",
            args.min_ast_torque_timestamp_match_fraction,
        ),
        (
            "ASTSMC consecutive invalid-dt holds",
            ast["dt_invalid_consecutive_count"],
            "<=",
            0,
        ),
        (
            "ASTSMC invalid-dt yaw-transition clusters",
            ast["dt_invalid_transition_cluster_count"],
            "<=",
            0,
        ),
        (
            "ASTSMC total-bound invariant violations",
            ast["total_bound_violation_count_delta"],
            "<=",
            0,
        ),
        (
            "ASTSMC state-recovery interventions",
            ast["state_recovery_count_delta"],
            "<=",
            0,
        ),
        (
            "ASTSMC ground-containment interventions",
            ast["ground_containment_count_delta"],
            "<=",
            0,
        ),
        (
            "ASTSMC wrong-direction large-error escapes",
            ast["wrong_direction_escape_count"],
            "<=",
            0,
        ),
    ]

    for axis in AXES:
        diagnostics = ast["axes"].get(axis, {})
        numeric_checks.extend(
            [
                (
                    f"{axis} ASTSMC internal saturation",
                    diagnostics.get("internal_saturation_fraction", math.nan),
                    "<=",
                    args.max_ast_internal_saturation_fraction,
                ),
                (
                    f"{axis} ASTSMC torque bound excess",
                    diagnostics.get("torque_bound_max_excess", math.nan),
                    "<=",
                    args.torque_limit_tolerance,
                ),
                (
                    f"{axis} ASTSMC residual bound excess",
                    diagnostics.get("residual_bound_max_excess", math.nan),
                    "<=",
                    args.torque_limit_tolerance,
                ),
                (
                    f"{axis} ASTSMC torque decomposition error",
                    diagnostics.get("decomposition_error", {}).get("max", math.nan),
                    "<=",
                    args.torque_limit_tolerance,
                ),
                (
                    f"{axis} ASTSMC published command mismatch",
                    ast["command_mismatch"].get(axis, {}).get("max", math.nan),
                    "<=",
                    args.torque_limit_tolerance,
                ),
            ]
        )

    boolean_checks = [
        ("ASTSMC schema complete", not ast["missing_fields"]),
        ("ASTSMC runtime identity and configuration valid", ast["runtime_valid"]),
        ("ASTSMC recovery threshold valid", ast["recovery_threshold_valid"]),
        ("ASTSMC runtime fault clear", not ast["runtime_fault_latched"]),
        ("ASTSMC ground containment inactive", ast["ground_containment_active_count"] == 0),
        ("ASTSMC diagnostics finite", ast["nonfinite_rows"] == 0),
        ("ASTSMC timing bounds valid and constant", ast["timing_bounds_consistent"]),
        ("ASTSMC accepted dt matches validity and bounds", ast["accepted_dt_consistent"]),
        ("ASTSMC counters monotonic or wrapped", ast["counter_reset_count"] == 0),
        ("ASTSMC sample timestamps monotonic", ast["timestamps_monotonic"]),
        ("ASTSMC publication timestamps valid", ast["publication_before_sample_count"] == 0),
        ("ASTSMC active gains match logged card", ast["gains_match_parameters"]),
        ("ASTSMC total-bound invariant valid", ast["total_bound_violation_count_delta"] == 0),
        (
            "ASTSMC allocator timestamps not in future",
            ast["allocator"].get("future_timestamp_count", 1) == 0,
        ),
    ]
    return numeric_checks, boolean_checks


def check_thresholds(result, args):
    checks = [
        ("tracking RMS", result["track_square"]["rms"], "<=", args.max_track_rms),
        ("tracking p95", result["track_square"]["p95"], "<=", args.max_track_p95),
        ("tracking max", result["track_square"]["max"], "<=", args.max_track_max),
        ("square final mean", result["final_square"]["mean"], "<=", args.max_final_mean),
        ("square final max", result["final_square"]["max"], "<=", args.max_final_max),
        ("takeoff final max", result["final_takeoff"]["max"], "<=", args.max_takeoff_final),
        ("unallocated torque max", result["unallocated_torque_max"], "<=", args.max_unallocated_torque),
        ("unallocated thrust max", result["unallocated_thrust_max"], "<=", args.max_unallocated_thrust),
        ("motor max", result["motor_max"], "<=", args.max_motor),
    ]

    for axis in AXES:
        rate_error_limit = args.max_rate_error_rms_yaw if axis == "yaw" else args.max_rate_error_rms_rp
        oscillation_limit = args.max_rate_osc_rms_yaw if axis == "yaw" else args.max_rate_osc_rms_rp
        checks.extend(
            [
                (f"{axis} rate error RMS", result["rate_error"][axis]["rms"], "<=", rate_error_limit),
                (f"{axis} high-frequency rate RMS", result["rate_oscillation"][axis]["rms"], "<=", oscillation_limit),
                (
                    f"{axis} torque-limit occupancy",
                    result["torque_limit_fraction"][axis],
                    "<=",
                    args.max_torque_limit_fraction,
                ),
                (
                    f"{axis} torque command bound",
                    result["torque"][axis]["max"],
                    "<=",
                    result["torque_limits"][axis] + args.torque_limit_tolerance,
                ),
            ]
        )

        if axis != "yaw":
            checks.append(
                (
                    f"{axis} rate excitation RMS",
                    result["rate"][axis]["rms"],
                    ">=",
                    args.min_rate_excitation_rms_rp,
                )
            )

    if args.controller == 2 and result["smc_diagnostics"] is not None:
        for axis_index, axis in enumerate(AXES):
            checks.append(
                (
                    f"{axis} internal SMC limit occupancy",
                    result["smc_diagnostics"]["limit_fraction"][axis_index],
                    "<=",
                    args.max_smc_limit_fraction,
                )
            )

    if args.yaw_step_deg > 0.0:
        yaw_steps = result["yaw_steps"]

        if yaw_steps is None:
            return ["yaw-step metrics missing"]

        final_error_max = max(segment["final_error"]["max"] for segment in yaw_steps["segments"])
        settling_max = max(
            segment["settling_s"] if math.isfinite(segment["settling_s"]) else math.inf
            for segment in yaw_steps["segments"]
        )
        checks.extend(
            [
                ("yaw commanded excursion", math.degrees(yaw_steps["commanded_excursion"]), ">=", args.min_yaw_excursion_deg),
                ("yaw step error RMS", math.degrees(yaw_steps["error"]["rms"]), "<=", args.max_yaw_error_rms_deg),
                ("yaw final error max", math.degrees(final_error_max), "<=", args.max_yaw_final_error_deg),
                ("yaw settling max", settling_max, "<=", args.max_yaw_settling),
                ("yaw rate excitation", math.degrees(yaw_steps["max_rate"]), ">=", args.min_yaw_rate_deg_s),
                ("yaw-hold position error RMS", yaw_steps["position_error"]["rms"], "<=", args.max_yaw_position_rms),
                ("yaw-hold position error max", yaw_steps["position_error"]["max"], "<=", args.max_yaw_position_max),
            ]
        )

    failures = evaluate_numeric_checks(checks)
    boolean_checks = [
        ("failsafe clear", not result["failsafe"]),
        ("controller parameters unchanged in flight", not result["controller_parameter_changes"]),
        ("thrust achieved", result["thrust_all"]),
        ("no motor high saturation samples", result["motor_near_high"] == 0),
    ]

    if args.require_torque_all:
        boolean_checks.append(("torque achieved", result["torque_all"]))

    else:
        print(f"INFO torque_all={result['torque_all']} gated by unallocated torque threshold")

    if args.controller == 2:
        boolean_checks.append(("SMC runtime status valid", result["smc_status_valid"]))

    if args.controller == 3:
        ast_numeric_checks, ast_boolean_checks = astsmc_threshold_checks(result, args)
        failures.extend(evaluate_numeric_checks(ast_numeric_checks))
        boolean_checks.extend(ast_boolean_checks)

    failures.extend(evaluate_boolean_checks(boolean_checks))
    expected_parameters = expected_controller_parameters(args)

    for name, expected in expected_parameters.items():
        actual = result["parameters"].get(name)
        passed = actual is not None and math.isclose(
            float(actual),
            float(expected),
            rel_tol=args.parameter_relative_tolerance,
            abs_tol=args.parameter_absolute_tolerance,
        )
        status = "PASS" if passed else "FAIL"
        print(f"{status} {name}: logged={actual} expected={expected}")

        if not passed:
            failures.append(name)

    if getattr(args, "validate_live_log_profile", False):
        actual = result["parameters"].get("SDLOG_PROFILE")
        passed = actual is not None and int(actual) == ACCEPTANCE_LOG_PROFILE
        print(f"{'PASS' if passed else 'FAIL'} SDLOG_PROFILE: logged={actual} expected={ACCEPTANCE_LOG_PROFILE}")

        if not passed:
            failures.append("SDLOG_PROFILE")

    return failures


def analysis_args(args, config):
    return Namespace(
        takeoff_hold=args.takeoff_hold,
        move=config.move_s,
        hold=config.hold_s,
        side=args.side,
        altitude=args.altitude,
        final_s=args.final_s,
        motor_low=args.motor_low,
        motor_high=args.motor_high,
        rate_osc_cutoff=args.rate_osc_cutoff,
        torque_limit_ratio=args.torque_limit_ratio,
        yaw_step_deg=args.yaw_step_deg,
        yaw_hold=args.yaw_hold,
        yaw_final_s=args.yaw_final_s,
        yaw_settle_threshold_deg=args.yaw_settle_threshold_deg,
        yaw_settle_dwell=args.yaw_settle_dwell,
        protocol_id=getattr(args, "protocol", "primary-native-v1"),
        canonical_scenario=getattr(args, "canonical_scenario", False),
    )


def analyze_acceptance_run(log_path, args, config):
    result = analyze_log(log_path, analysis_args(args, config))
    print_result(result, args.final_s, compact=False)
    failures = check_thresholds(result, args)
    print("\nairborne_terminal_health:")
    airborne_result = analyze_airborne_log(
        log_path,
        terminal_window_s=args.terminal_window,
        cutoff_hz=args.rate_osc_cutoff,
        growth_floor=args.terminal_growth_floor,
    )
    failures.extend(
        check_airborne_result(
            airborne_result,
            max_oscillation_rms_rp=args.max_rate_osc_rms_rp,
            max_rate_error_rms_rp=args.max_rate_error_rms_rp,
            max_growth_ratio=args.max_terminal_growth_ratio,
        )
    )
    return result, airborne_result, failures


def comparison_metrics(result, airborne_result):
    yaw_steps = result["yaw_steps"]
    metrics = {
        "track_rms": result["track_square"]["rms"],
        "track_p95": result["track_square"]["p95"],
        "track_max": result["track_square"]["max"],
        "square_final_mean": result["final_square"]["mean"],
        "square_final_max": result["final_square"]["max"],
        "unallocated_torque_max": result["unallocated_torque_max"],
        "motor_max": result["motor_max"],
    }

    for axis in AXES:
        metrics[f"{axis}_rate_error_rms"] = result["rate_error"][axis]["rms"]
        metrics[f"{axis}_rate_osc_rms"] = result["rate_oscillation"][axis]["rms"]
        metrics[f"{axis}_torque_rms"] = result["torque"][axis]["rms"]
        metrics[f"{axis}_torque_peak"] = result["torque"][axis]["max"]
        metrics[f"{axis}_torque_hf_rms"] = result["torque_dynamics"][axis]["high_frequency"]["rms"]
        metrics[f"{axis}_torque_variation_per_s"] = result["torque_dynamics"][axis]["variation_per_s"]
        metrics[f"{axis}_torque_limit_fraction"] = result["torque_limit_fraction"][axis]

        if result["astsmc_diagnostics"] is not None:
            diagnostics = result["astsmc_diagnostics"]
            tracking = diagnostics["tracking"].get(axis, {})
            components = diagnostics["axes"].get(axis, {}).get(
                "torque_components", {}
            )

            for name, key in (
                ("raw_rate_error_rms", "raw_error"),
                ("reference_shaping_lag_rms", "reference_shaping_lag"),
                ("conditioned_rate_error_rms", "conditioned_error"),
            ):
                metrics[f"{axis}_ast_{name}"] = tracking.get(key, {}).get(
                    "rms", math.nan
                )

            for component in ("nominal", "residual", "total"):
                component_metrics = components.get(component, {})

                for metric in (
                    "rms",
                    "peak",
                    "high_frequency_rms",
                    "variation_per_s",
                    "saturation_fraction",
                ):
                    metrics[f"{axis}_ast_{component}_{metric}"] = (
                        component_metrics.get(metric, math.nan)
                    )

    if yaw_steps is not None:
        metrics["yaw_error_rms_deg"] = math.degrees(yaw_steps["error"]["rms"])
        metrics["yaw_final_error_max_deg"] = math.degrees(
            max(segment["final_error"]["max"] for segment in yaw_steps["segments"])
        )
        metrics["yaw_settling_max_s"] = max(
            segment["settling_s"] if math.isfinite(segment["settling_s"]) else math.inf
            for segment in yaw_steps["segments"]
        )
        metrics["yaw_position_max"] = yaw_steps["position_error"]["max"]

    terminal_segment = max(airborne_result["segments"], key=lambda segment: segment["end_s"])

    for axis in ("roll", "pitch"):
        terminal = terminal_segment["axes"][axis]
        metrics[f"terminal_{axis}_rate_error_rms"] = terminal["rate_error_rms"]
        metrics[f"terminal_{axis}_oscillation_rms"] = terminal["oscillation_rms"]
        metrics[f"terminal_{axis}_growth_ratio"] = terminal["growth_ratio"]

    return metrics


def metric_spec(metric_name):
    return METRIC_REGISTRY.get(metric_name, DEFAULT_METRIC_SPEC)


def comparison_margin(reference, spec):
    return max(
        abs(float(reference)) * spec["relative_margin"],
        spec["absolute_margin"],
    )


def paired_metric_decision(primary, compared, metric_name):
    spec = metric_spec(metric_name)

    if not math.isfinite(primary) or not math.isfinite(compared):
        return {
            "status": "invalid",
            "passed": False,
            "delta": math.nan,
            "margin": math.nan,
            "spec": spec,
        }

    direction = spec["direction"]
    delta = primary - compared
    signed_delta = delta if direction == "lower" else -delta
    margin = comparison_margin(compared, spec)

    if spec["class"] in ("descriptive", "invariant"):
        return {
            "status": spec["class"],
            "passed": None,
            "delta": delta,
            "regression": signed_delta,
            "margin": margin,
            "spec": spec,
        }

    return {
        "status": "pass" if signed_delta <= margin else "fail",
        "passed": signed_delta <= margin,
        "delta": delta,
        "regression": signed_delta,
        "margin": margin,
        "spec": spec,
    }


def comparison_decisions(records, primary_controller, compare_controller):
    rounds = sorted(set(record["round"] for record in records))
    decisions = {}

    for round_index in rounds:
        by_controller = {
            record["controller"]: record
            for record in records
            if record["round"] == round_index
        }

        if primary_controller not in by_controller or compare_controller not in by_controller:
            continue

        common_metrics = sorted(
            set(by_controller[primary_controller]["metrics"])
            & set(by_controller[compare_controller]["metrics"])
        )
        decisions[str(round_index)] = {
            metric_name: paired_metric_decision(
                by_controller[primary_controller]["metrics"][metric_name],
                by_controller[compare_controller]["metrics"][metric_name],
                metric_name,
            )
            for metric_name in common_metrics
        }

    return decisions


def _finite_array(values, context):
    values = np.asarray(values, dtype=float)

    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError(f"{context} requires at least two finite paired values")

    return values


def paired_t_summary(differences, alpha, alternative, margin=0.0):
    from scipy import stats as scipy_stats

    differences = _finite_array(differences, "paired Student-t analysis")
    sample_count = len(differences)
    estimate = float(np.mean(differences))
    standard_deviation = float(np.std(differences, ddof=1))
    standard_error = standard_deviation / math.sqrt(sample_count)
    degrees_of_freedom = sample_count - 1

    if standard_error == 0.0:
        if alternative == "less":
            statistic = -math.inf if estimate < margin else math.inf if estimate > margin else 0.0
            p_value = 0.0 if estimate < margin else 1.0 if estimate > margin else 0.5
        else:
            statistic = math.inf if estimate > margin else -math.inf if estimate < margin else 0.0
            p_value = 0.0 if estimate > margin else 1.0 if estimate < margin else 0.5
    else:
        statistic = (estimate - margin) / standard_error
        p_value = float(
            scipy_stats.t.cdf(statistic, degrees_of_freedom)
            if alternative == "less"
            else scipy_stats.t.sf(statistic, degrees_of_freedom)
        )

    result = {
        "n": sample_count,
        "estimate": estimate,
        "standard_deviation": standard_deviation,
        "standard_error": standard_error,
        "degrees_of_freedom": degrees_of_freedom,
        "statistic": float(statistic),
        "alternative": alternative,
        "null_margin": float(margin),
        "one_sided_alpha": float(alpha),
        "p_value": p_value,
    }

    if alternative == "less":
        critical = float(scipy_stats.t.ppf(1.0 - alpha, degrees_of_freedom))
        result["upper_confidence_bound"] = estimate + critical * standard_error

    return result


def holm_adjust(p_values, family_wise_alpha):
    ordered = sorted(p_values, key=p_values.get)
    adjusted = {}
    running_adjusted = 0.0
    rejection_open = True
    results = {}
    count = len(ordered)

    for rank, name in enumerate(ordered, start=1):
        raw = float(p_values[name])
        multiplier = count - rank + 1
        threshold = family_wise_alpha / multiplier
        running_adjusted = max(running_adjusted, min(1.0, multiplier * raw))
        adjusted[name] = running_adjusted
        rejected = rejection_open and raw <= threshold

        if not rejected:
            rejection_open = False

        results[name] = {
            "rank": rank,
            "raw_p_value": raw,
            "adjusted_p_value": adjusted[name],
            "holm_threshold": threshold,
            "rejected": rejected,
        }

    return results


def bootstrap_paired_difference(differences, replicates, confidence, seed):
    differences = _finite_array(differences, "paired bootstrap")
    if not isinstance(replicates, int) or replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    rng = np.random.default_rng(int(seed))
    indexes = rng.integers(0, len(differences), size=(replicates, len(differences)))
    estimates = np.mean(differences[indexes], axis=1)
    tail = (1.0 - float(confidence)) / 2.0
    return {
        "replicates": replicates,
        "seed": int(seed),
        "confidence": float(confidence),
        "estimate": float(np.mean(differences)),
        "confidence_interval": [
            float(np.quantile(estimates, tail)),
            float(np.quantile(estimates, 1.0 - tail)),
        ],
        "bootstrap_standard_error": float(np.std(estimates, ddof=1)),
    }


def paired_sign_flip(differences, exhaustive_max_blocks, monte_carlo_draws, seed):
    differences = _finite_array(differences, "paired sign-flip analysis")
    observed = float(np.mean(differences))
    absolute = np.abs(differences)
    sample_count = len(differences)

    if sample_count <= int(exhaustive_max_blocks):
        extreme = 0
        draws = 1 << sample_count

        for bits in range(draws):
            signs = np.fromiter(
                (1.0 if bits & (1 << index) else -1.0 for index in range(sample_count)),
                dtype=float,
                count=sample_count,
            )
            extreme += float(np.mean(signs * absolute)) <= observed

        p_value = extreme / draws
        method = "exhaustive"

    else:
        draws = int(monte_carlo_draws)
        if draws <= 0:
            raise ValueError("sign-flip Monte Carlo draws must be positive")
        rng = np.random.default_rng(int(seed))
        signs = rng.choice((-1.0, 1.0), size=(draws, sample_count))
        simulated = np.mean(signs * absolute, axis=1)
        extreme = int(np.sum(simulated <= observed))
        p_value = (extreme + 1.0) / (draws + 1.0)
        method = "monte_carlo"

    return {
        "method": method,
        "n": sample_count,
        "draws": draws,
        "seed": int(seed),
        "observed_mean": observed,
        "alternative": "less",
        "p_value": float(p_value),
    }


def paired_block_table(records, schedule):
    by_block = {}

    for record in records:
        block_id = record["schedule_block_id"]
        controller = int(record["controller_type"])
        by_block.setdefault(block_id, {})[controller] = record

    table = []

    for block in schedule:
        block_id = block["block_id"]
        controllers = by_block.get(block_id, {})

        if set(controllers) != set(PRIMARY_CONTROLLERS):
            raise ValueError(f"matched block {block_id} is incomplete")

        row = {
            "block_id": block_id,
            "block_index": block["block_index"],
            "controller_order": block["controller_order"],
            "controllers": {},
        }

        for controller in PRIMARY_CONTROLLERS:
            record = controllers[controller]
            endpoints = record["result"]["primary_endpoints"]
            row["controllers"][str(controller)] = {
                "period": int(record["period"]),
                "tracking": float(endpoints[PRIMARY_TRACKING_ENDPOINT]),
                "activity": float(endpoints[PRIMARY_ACTIVITY_ENDPOINT]),
                "flight_valid": bool(record["gates"]["flight_valid"]),
                "resource_valid": bool(record["gates"]["resource_valid"]),
                "all_valid": bool(record["gates"]["all_valid"]),
            }

        table.append(row)

    return table


def paired_contrasts(block_table, endpoint):
    values = {}

    for contrast, comparator in CONTRAST_CONTROLLERS.items():
        values[contrast] = np.asarray([
            row["controllers"]["3"][endpoint]
            - row["controllers"][str(comparator)][endpoint]
            for row in block_table
        ], dtype=float)

    return values


def period_adjusted_model(block_table, endpoint):
    observations = []

    for block_index, row in enumerate(block_table):
        for controller in PRIMARY_CONTROLLERS:
            cell = row["controllers"][str(controller)]
            observations.append((block_index, cell["period"], controller, cell[endpoint]))

    block_count = len(block_table)
    columns = ["intercept"]
    columns.extend(f"block[{index}]" for index in range(1, block_count))
    columns.extend(("period[1]", "period[2]", "controller[2]", "controller[3]"))
    design = []
    response = []

    for block_index, period, controller, value in observations:
        row = [1.0]
        row.extend(float(block_index == index) for index in range(1, block_count))
        row.extend((float(period == 1), float(period == 2)))
        row.extend((float(controller == 2), float(controller == 3)))
        design.append(row)
        response.append(value)

    design = np.asarray(design, dtype=float)
    response = np.asarray(response, dtype=float)
    coefficients, _residuals, rank, singular_values = np.linalg.lstsq(
        design, response, rcond=None
    )
    residual = response - design @ coefficients
    degrees_of_freedom = len(response) - rank
    covariance = None

    if degrees_of_freedom > 0 and rank == design.shape[1]:
        sigma_squared = float(residual @ residual / degrees_of_freedom)
        covariance = sigma_squared * np.linalg.inv(design.T @ design)

    controller2_index = columns.index("controller[2]")
    controller3_index = columns.index("controller[3]")
    contrast_vectors = {
        "mode3-minus-pid": np.eye(len(columns))[controller3_index],
        "mode3-minus-mode2": (
            np.eye(len(columns))[controller3_index]
            - np.eye(len(columns))[controller2_index]
        ),
    }
    contrasts = {}

    for name, vector in contrast_vectors.items():
        variance = float(vector @ covariance @ vector) if covariance is not None else math.nan
        contrasts[name] = {
            "estimate": float(vector @ coefficients),
            "standard_error": math.sqrt(max(variance, 0.0)) if math.isfinite(variance) else math.nan,
        }

    return {
        "endpoint": endpoint,
        "fixed_effects": ["block", "period", "controller"],
        "observations": len(response),
        "columns": columns,
        "rank": int(rank),
        "degrees_of_freedom": int(degrees_of_freedom),
        "condition_number": (
            float(singular_values[0] / singular_values[-1])
            if len(singular_values) and singular_values[-1] > 0.0 else math.inf
        ),
        "residual_sum_squares": float(residual @ residual),
        "contrasts": contrasts,
    }


def primary_inference(block_table, statistics_profile):
    tracking_spec = statistics_profile["tracking_noninferiority"]
    activity_spec = statistics_profile["activity_superiority"]
    all_flight_gates_valid = all(
        cell["flight_valid"]
        for row in block_table
        for cell in row["controllers"].values()
    )
    all_resource_gates_valid = all(
        cell.get("resource_valid", False)
        for row in block_table
        for cell in row["controllers"].values()
    )
    all_gates_valid = all_flight_gates_valid and all_resource_gates_valid
    tracking_differences = paired_contrasts(block_table, "tracking")
    tracking = {}

    for name in tracking_spec["contrasts"]:
        summary = paired_t_summary(
            tracking_differences[name],
            float(tracking_spec["one_sided_alpha_each"]),
            "less",
            margin=float(tracking_spec["margin_rad_s"]),
        )
        summary["noninferiority_passed"] = (
            summary["upper_confidence_bound"]
            <= float(tracking_spec["margin_rad_s"])
        )
        tracking[name] = summary

    tracking_gate_passed = all(
        tracking[name]["noninferiority_passed"]
        for name in tracking_spec["contrasts"]
    )
    activity_differences = paired_contrasts(block_table, "activity")
    activity = {
        name: paired_t_summary(
            activity_differences[name],
            float(activity_spec["family_wise_alpha"]),
            "less",
        )
        for name in activity_spec["contrasts"]
    }
    holm = holm_adjust(
        {name: summary["p_value"] for name, summary in activity.items()},
        float(activity_spec["family_wise_alpha"]),
    )

    for name, decision in holm.items():
        activity[name].update(decision)
        activity[name]["superiority_passed"] = (
            tracking_gate_passed
            and activity[name]["estimate"] < 0.0
            and decision["rejected"]
        )

    activity_gate_passed = tracking_gate_passed and all(
        activity[name]["superiority_passed"]
        for name in activity_spec["contrasts"]
    )
    return {
        "experimental_unit": statistics_profile["experimental_unit"],
        "block_count": len(block_table),
        "all_flight_gates_valid": all_flight_gates_valid,
        "all_resource_gates_valid": all_resource_gates_valid,
        "all_run_gates_valid": all_gates_valid,
        "tracking_noninferiority": tracking,
        "tracking_gate_passed": tracking_gate_passed,
        "activity_superiority": activity,
        "activity_gate_passed": activity_gate_passed,
        "hierarchical_decision": bool(
            all_gates_valid and tracking_gate_passed and activity_gate_passed
        ),
    }


def sensitivity_analyses(block_table, statistics_profile):
    sensitivity = statistics_profile["sensitivity"]
    results = {}

    for endpoint in ("tracking", "activity"):
        differences = paired_contrasts(block_table, endpoint)
        results[endpoint] = {}

        for contrast, values in differences.items():
            results[endpoint][contrast] = {
                "block_bootstrap": bootstrap_paired_difference(
                    values, **sensitivity["block_bootstrap"]
                ),
                "paired_sign_flip": paired_sign_flip(
                    values, **sensitivity["paired_sign_flip"]
                ),
            }

        results[endpoint]["period_adjusted_model"] = period_adjusted_model(
            block_table, endpoint
        )

    return results


def pilot_sample_size(block_table, statistics_profile):
    from scipy import stats as scipy_stats

    pilot = statistics_profile["pilot"]
    tracking = statistics_profile["tracking_noninferiority"]
    power = float(pilot["power"])
    alpha = float(tracking["one_sided_alpha_each"])
    z_sum = float(scipy_stats.norm.ppf(1.0 - alpha) + scipy_stats.norm.ppf(power))
    criteria = {}

    for endpoint, effect in (
        ("tracking", float(tracking["margin_rad_s"])),
        ("activity", float(pilot["activity_effect"])),
    ):
        for contrast, values in paired_contrasts(block_table, endpoint).items():
            values = _finite_array(values, "pilot sample-size analysis")
            standard_deviation = float(np.std(values, ddof=1))
            raw_blocks = (z_sum * standard_deviation / effect) ** 2
            rounded = int(
                math.ceil(raw_blocks / int(pilot["round_to_multiple"]))
                * int(pilot["round_to_multiple"])
            )
            bounded = max(int(pilot["sample_size_min_blocks"]), rounded)
            capped = min(int(pilot["sample_size_max_blocks"]), bounded)
            criteria[f"{endpoint}:{contrast}"] = {
                "standard_deviation": standard_deviation,
                "effect": effect,
                "raw_blocks": raw_blocks,
                "rounded_blocks": rounded,
                "recommended_blocks": capped,
                "exceeds_cap": rounded > int(pilot["sample_size_max_blocks"]),
            }

    recommended = max(item["recommended_blocks"] for item in criteria.values())
    return {
        "power": power,
        "one_sided_alpha": alpha,
        "criteria": criteria,
        "recommended_blocks": recommended,
        "any_criterion_exceeds_cap": any(
            item["exceeds_cap"] for item in criteria.values()
        ),
        "confirmatory_conclusion": False,
    }


def terminal_growth_ratio(airborne_result):
    terminal_segment = max(
        airborne_result["segments"], key=lambda segment: segment["end_s"]
    )
    return max(
        terminal_segment["axes"][axis]["growth_ratio"]
        for axis in ("roll", "pitch")
    )


def analyze_canonical_record(record, args, config, document=None, resource_metrics=None):
    document = study.load_study_definition() if document is None else document
    expected_controller = int(record["controller_type"])
    log_path = Path(record["path"])
    result = analyze_log(log_path, analysis_args(args, config), document=document)
    airborne = analyze_airborne_log(
        log_path,
        terminal_window_s=args.terminal_window,
        cutoff_hz=args.rate_osc_cutoff,
        growth_floor=args.terminal_growth_floor,
    )
    result["metrics"] = canonical_metric_map(
        result, terminal_growth_ratio(airborne)
    )
    refresh_analysis_result_sha256(result)
    protocol = study.resolve_protocol(getattr(args, "protocol", "primary-native-v1"), document)
    gates = study.evaluate_gate_profile(
        result["metrics"],
        expected_controller,
        protocol["gate_profile_id"],
        document,
        resource_metrics=resource_metrics,
    )
    declared_hash = record.get("ulog_sha256")
    provenance = {
        "controller_type_matches": result["controller_type"] == expected_controller,
        "canonical_card_matches": bool(result["canonical_card"]["passed"]),
        "logging_profile_matches": bool(result["logging_check"]["passed"]),
        "declared_ulog_hash_matches": (
            declared_hash is None or declared_hash == result["ulog_sha256"]
        ),
    }
    run_valid = gates["all_valid"] and all(provenance.values())
    return {
        **record,
        "controller_type": expected_controller,
        "path": log_path,
        "ulog_sha256": result["ulog_sha256"],
        "result": result,
        "airborne": airborne,
        "gates": gates,
        "provenance": provenance,
        "run_valid": run_valid,
    }


def normalize_firmware_revision(value):
    if isinstance(value, bytes):
        try:
            value = value.decode("ascii")
        except UnicodeDecodeError:
            return value.hex()
    elif isinstance(value, bytearray):
        return normalize_firmware_revision(bytes(value))
    elif isinstance(value, memoryview):
        return normalize_firmware_revision(value.tobytes())
    elif isinstance(value, np.integer):
        value = int(value)

    if isinstance(value, int) and not isinstance(value, bool):
        if value < 0:
            return None
        return f"{value:x}"

    if not isinstance(value, str):
        return None

    normalized = value.strip().lower()
    if normalized.startswith("0x"):
        normalized = normalized[2:]
    if not normalized or any(character not in "0123456789abcdef" for character in normalized):
        return None
    return normalized


def firmware_revision_matches(reported, frozen):
    reported = normalize_firmware_revision(reported)
    frozen = normalize_firmware_revision(frozen)
    if reported is None or frozen is None:
        return False
    return reported == frozen or (
        min(len(reported), len(frozen)) >= 10
        and (reported.startswith(frozen) or frozen.startswith(reported))
    )


def logged_git_revision_matches_freeze(reported, freeze):
    reported = normalize_firmware_revision(reported)
    git_sha = normalize_firmware_revision(freeze.get("git_sha"))
    frozen = normalize_firmware_revision(freeze.get("firmware_reported_revision"))
    if reported is None or git_sha is None:
        return False
    if reported == git_sha:
        return True
    return frozen is not None and len(frozen) == 40 \
        and firmware_revision_matches(reported, frozen)


def validate_confirmatory_run_provenance(records, freeze):
    for record in records:
        result = record["result"]
        firmware = result["firmware_metadata"]
        reported_revision = firmware.get("ver_sw") or firmware.get("build_git_version")

        if not logged_git_revision_matches_freeze(reported_revision, freeze):
            raise ValueError(
                f"confirmatory run {record['attempt_id']} firmware revision does not match freeze"
            )

        card_id = result["canonical_card"].get("card_id")
        card_hash = result["canonical_card"].get("card_sha256")

        if freeze["cards"].get(card_id) != card_hash:
            raise ValueError(
                f"confirmatory run {record['attempt_id']} card does not match freeze"
            )

        if not result["canonical_card"].get("passed"):
            raise ValueError(
                f"confirmatory run {record['attempt_id']} lacks an exact typed card match"
            )

        if not result["logging_check"].get("passed"):
            raise ValueError(
                f"confirmatory run {record['attempt_id']} logging contract is incomplete"
            )

        declared_hash = record.get("ulog_sha256")

        if declared_hash is None or declared_hash != result["ulog_sha256"]:
            raise ValueError(
                f"confirmatory run {record['attempt_id']} lacks an exact closed-log hash"
            )


def analyze_canonical_campaign(payload, args, config, input_root=None, document=None,
                               freeze=None, resource_metrics=None,
                               runtime_context=None):
    document = study.load_study_definition() if document is None else document
    validated = validate_canonical_campaign(payload, document, freeze)

    if payload["evidence_class"] == "confirmatory":
        if runtime_context is None:
            raise ValueError("confirmatory analysis requires a validated runtime context")
        study.validate_analysis_runtime(freeze, runtime_context, document)
        frozen_resource_metrics = freeze["resource_qualification"]["metrics"]
        if resource_metrics is not None and resource_metrics != frozen_resource_metrics:
            raise ValueError("confirmatory resource metrics do not match the freeze")
        resource_metrics = frozen_resource_metrics

    input_root = Path.cwd() if input_root is None else Path(input_root)
    analyzed = []

    for source_record in payload["records"]:
        record = dict(source_record)
        path = Path(record["path"])
        record["path"] = path if path.is_absolute() else input_root / path
        analyzed.append(
            analyze_canonical_record(
                record, args, config, document, resource_metrics=resource_metrics
            )
        )

    included_attempts = set(validated["included_attempt_ids"])
    included = [
        record for record in analyzed if record["attempt_id"] in included_attempts
    ]

    if payload["evidence_class"] == "confirmatory":
        validate_confirmatory_run_provenance(included, freeze)

    block_table = paired_block_table(included, validated["schedule"])
    statistics_profile = study.resolve_statistics_profile(
        validated["protocol"]["statistics_profile_id"], document
    )
    inference = None
    sensitivity = None
    sizing = None

    if payload["evidence_class"] == "confirmatory":
        inference = primary_inference(block_table, statistics_profile)
        sensitivity = sensitivity_analyses(block_table, statistics_profile)

    elif payload["evidence_class"] == "pilot":
        sensitivity = sensitivity_analyses(block_table, statistics_profile)
        sizing = pilot_sample_size(block_table, statistics_profile)

    return {
        "validated": validated,
        "records": analyzed,
        "included_records": included,
        "block_table": block_table,
        "primary_inference": inference,
        "sensitivities": sensitivity,
        "pilot_sizing": sizing,
    }


def print_comparison(records, primary_controller, compare_controller):
    print("\ncomparison summary:")
    grouped = {primary_controller: [], compare_controller: []}

    for record in records:
        grouped[record["controller"]].append(record)

    metric_names = sorted(
        set.intersection(
            *(set(record["metrics"]) for record in records)
        )
    )

    for metric_name in metric_names:
        parts = []

        for controller in (primary_controller, compare_controller):
            values = [record["metrics"][metric_name] for record in grouped[controller]]
            finite_values = [value for value in values if math.isfinite(value)]

            if finite_values:
                parts.append(
                    f"ctrl{controller} median={statistics.median(finite_values):.6f} "
                    f"range=[{min(finite_values):.6f},{max(finite_values):.6f}] "
                    f"values={','.join(f'{value:.6f}' for value in values)}"
                )

        if parts:
            print(f"  {metric_name}: {'; '.join(parts)}")

    print("paired decisions (primary - compare):")
    decisions = comparison_decisions(
        records, primary_controller, compare_controller
    )

    for round_index, round_decisions in decisions.items():
        parts = []

        for metric_name in metric_names:
            decision = round_decisions.get(metric_name)

            if decision is None or decision["status"] == "invalid":
                continue

            parts.append(
                f"{metric_name}={decision['delta']:+.6f} "
                f"margin={decision['margin']:.6f} "
                f"{decision['status'].upper()}[{decision['spec']['class']}]"
            )

        print(f"  round {int(round_index) + 1}: {'; '.join(parts)}")

    return decisions


def json_value(value):
    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if hasattr(value, "item"):
        return json_value(value.item())

    return value


def git_state(root):
    def run(*command):
        completed = subprocess.run(
            command,
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip() if completed.returncode == 0 else None

    status = run("git", "status", "--short")
    return {
        "head": run("git", "rev-parse", "HEAD"),
        "branch": run("git", "branch", "--show-current"),
        "dirty": bool(status),
        "status_short": status.splitlines() if status else [],
    }


def campaign_artifact(args, config, records, decisions):
    root = Path(__file__).resolve().parents[1]
    controllers = sorted(set(record["controller"] for record in records))
    cards = {
        str(controller): expected_controller_parameters(args, controller)
        for controller in controllers
    }
    return {
        "schema_version": 1,
        "command": [str(argument) for argument in sys.argv],
        "scenario": {
            "sitl_target": args.sitl_target,
            "move_s": config.move_s,
            "hold_s": config.hold_s,
            "accel_scale": config.accel_scale,
            "side_m": args.side,
            "altitude_m": args.altitude,
            "yaw_step_deg": args.yaw_step_deg,
            "yaw_hold_s": args.yaw_hold,
        },
        "git": git_state(root),
        "cards": cards,
        "metric_registry": METRIC_REGISTRY,
        "records": [
            {
                "round": record["round"],
                "controller": record["controller"],
                "log": record["log"],
                "metrics": record["metrics"],
                "failures": record["failures"],
                "logged_parameters": record["result"]["parameters"],
                "rate_timestamp_source": record["result"]["rate_timestamp_source"],
            }
            for record in records
        ],
        "paired_decisions": decisions,
    }


def artifact_sha256(artifact):
    payload = json_value(artifact)
    payload.pop("artifact_sha256", None)
    return study.object_sha256(payload)


def relative_path(path, root):
    path = Path(path).resolve()
    root = Path(root).resolve()

    try:
        return str(path.relative_to(root))
    except ValueError as error:
        raise ValueError(f"artifact path is outside repository root: {path}") from error


def canonical_campaign_artifact(payload, campaign, document=None, freeze=None,
                                root=None):
    document = study.load_study_definition() if document is None else document
    root = Path(__file__).resolve().parents[1] if root is None else Path(root).resolve()
    protocol = campaign["validated"]["protocol"]
    gate_profile = study.resolve_gate_profile(protocol["gate_profile_id"], document)
    endpoint_profile = study.resolve_endpoint_profile(
        protocol["endpoint_profile_id"], document
    )
    statistics_profile = study.resolve_statistics_profile(
        protocol["statistics_profile_id"], document
    )
    logging_profile = study.resolve_logging_profile(document)
    shared_policy = study.resolve_shared_platform_policy(document)
    cards = {
        str(controller): study.resolve_card(
            next(
                card_id
                for card_id in protocol["card_ids"]
                if int(study.resolve_card(card_id, document)["controller_type"])
                == controller
            ),
            document,
            protocol["protocol_id"],
        )
        for controller in PRIMARY_CONTROLLERS
    }
    records = []

    for record in campaign["records"]:
        result = record["result"]
        records.append({
            "schedule_block_id": record["schedule_block_id"],
            "attempt_id": record["attempt_id"],
            "period": record["period"],
            "controller_type": record["controller_type"],
            "path": relative_path(record["path"], root),
            "source_evidence_class": record["source_evidence_class"],
            "legacy": record["legacy"],
            "replacement_for": record.get("replacement_for"),
            "exclusion_reason": record.get("exclusion_reason"),
            "exclusion_evidence": record.get("exclusion_evidence"),
            "ulog_sha256": result["ulog_sha256"],
            "analysis_result_sha256": result["analysis_result_sha256"],
            "firmware_metadata": result["firmware_metadata"],
            "logging_check": result["logging_check"],
            "canonical_card": result["canonical_card"],
            "primary_endpoints": result["primary_endpoints"],
            "metrics": result["metrics"],
            "gates": record["gates"],
            "provenance": record["provenance"],
            "run_valid": record["run_valid"],
        })

    git = git_state(root)
    if payload["evidence_class"] == "confirmatory" and git["dirty"]:
        raise ValueError("confirmatory artifacts require a clean Git tree")

    artifact = {
        "schema_id": CAMPAIGN_ARTIFACT_SCHEMA_ID,
        "schema_version": CAMPAIGN_ARTIFACT_SCHEMA_VERSION,
        "artifact_sha256": "",
        "study": {
            "study_id": document["study_id"],
            "study_definition_sha256": study.object_sha256(document),
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": protocol["protocol_sha256"],
            "evidence_class": payload["evidence_class"],
        },
        "profiles": {
            "gate": {
                "id": gate_profile["gate_profile_id"],
                "sha256": gate_profile["gate_profile_sha256"],
            },
            "endpoint": {
                "id": endpoint_profile["endpoint_profile_id"],
                "sha256": endpoint_profile["endpoint_profile_sha256"],
            },
            "statistics": {
                "id": statistics_profile["statistics_profile_id"],
                "sha256": statistics_profile["statistics_profile_sha256"],
            },
            "logging": {
                "SDLOG_PROFILE": logging_profile["SDLOG_PROFILE"],
                "sha256": logging_profile["logging_profile_sha256"],
                "ulog_schema_sha256": study.ulog_schema_sha256(document, root),
            },
            "shared_policy": {
                "id": shared_policy["policy_id"],
                "sha256": shared_policy["policy_sha256"],
            },
        },
        "cards": {
            controller: {
                "card_id": card["card_id"],
                "card_sha256": card["card_sha256"],
            }
            for controller, card in cards.items()
        },
        "freeze": (
            None if freeze is None else {
                "freeze_id": freeze["freeze_id"],
                "freeze_sha256": study.object_sha256(freeze),
                "resource_qualification": freeze["resource_qualification"],
            }
        ),
        "schedule": campaign["validated"]["schedule"],
        "included_attempt_ids": campaign["validated"]["included_attempt_ids"],
        "records": records,
        "matched_block_table": campaign["block_table"],
        "primary_inference": campaign["primary_inference"],
        "sensitivities": campaign["sensitivities"],
        "pilot_sizing": campaign["pilot_sizing"],
        "analysis_environment": study.analysis_environment(
            include_scipy=payload["evidence_class"] in ("pilot", "confirmatory")
        ),
        "source_bundle_manifest": study.study_source_bundle_manifest(document, root),
        "source_bundle_sha256": study.study_source_bundle_sha256(document, root),
        "git": git,
        "limitations": [
            "Dirty Git state limits this artifact to development or pilot evidence."
        ] if git["dirty"] else [],
        "disposition": {
            "all_included_runs_valid": all(
                record["run_valid"] for record in campaign["included_records"]
            ),
            "confirmatory_passed": (
                campaign["primary_inference"]["hierarchical_decision"]
                if campaign["primary_inference"] is not None else None
            ),
        },
    }
    artifact["artifact_sha256"] = artifact_sha256(artifact)
    return artifact


def write_campaign_artifact(path, artifact):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {path}")

    payload = json.dumps(json_value(artifact), indent=2, sort_keys=True) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )

    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def build_run_args(args, controller, live):
    run_args = Namespace(**vars(args))
    run_args.controller = controller
    run_args.validate_live_log_profile = live
    apply_expected = controller == 3 or args.apply_expected_parameters or args.compare_controller is not None
    run_args.parameter_overrides = expected_controller_parameters(run_args) if live and apply_expected else {}
    return run_args


def run_canonical_cli(args, config):
    args.canonical_scenario = True
    input_path = Path(args.campaign_input)
    payload = load_campaign_input(input_path)
    args.protocol = payload["protocol_id"]
    document = study.load_study_definition(args.study_definition)
    freeze = None
    runtime = None

    if args.freeze is not None:
        freeze = json.loads(Path(args.freeze).read_text(encoding="utf-8"))

    if payload["evidence_class"] == "confirmatory":
        if freeze is None:
            raise ValueError("confirmatory analysis requires a freeze manifest")
        if args.artifact is None:
            raise ValueError("confirmatory analysis requires an immutable artifact path")
        root = Path(__file__).resolve().parents[1]
        protocol = study.resolve_protocol(payload["protocol_id"], document)
        runtime = {
            "git_sha": git_state(root)["head"],
            "source_bundle_sha256": study.study_source_bundle_sha256(document, root),
            "cards": {
                card_id: study.resolve_card(
                    card_id, document, protocol["protocol_id"]
                )["card_sha256"]
                for card_id in protocol["card_ids"]
            },
            "study_definition_sha256": study.object_sha256(document),
            "ulog_schema_sha256": study.ulog_schema_sha256(document, root),
            "analysis_environment": study.analysis_environment(include_scipy=True),
        }
        study.validate_analysis_runtime(freeze, runtime, document)

    campaign = analyze_canonical_campaign(
        payload,
        args,
        config,
        input_root=input_path.parent,
        document=document,
        freeze=freeze,
        runtime_context=runtime,
    )
    artifact = canonical_campaign_artifact(
        payload, campaign, document=document, freeze=freeze
    )

    if args.artifact is not None:
        write_campaign_artifact(args.artifact, artifact)
        print(f"campaign artifact: {args.artifact}")

    all_valid = artifact["disposition"]["all_included_runs_valid"]
    confirmatory_passed = artifact["disposition"]["confirmatory_passed"]

    if payload["evidence_class"] == "confirmatory":
        passed = all_valid and confirmatory_passed is True
    else:
        passed = all_valid

    print(
        f"{'CAMPAIGN PASSED' if passed else 'CAMPAIGN FAILED'} "
        f"evidence={payload['evidence_class']} blocks={payload['block_count']} "
        f"artifact_sha256={artifact['artifact_sha256']}"
    )
    return 0 if passed else 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--connection", default="udp:127.0.0.1:14540")
    parser.add_argument("--takeoff-hold", type=float, default=8.0)
    parser.add_argument("--move", type=float, default=3.2)
    parser.add_argument("--hold", type=float, default=2.0)
    parser.add_argument("--side", type=float, default=0.6)
    parser.add_argument("--altitude", type=float, default=2.0)
    parser.add_argument("--accel-scale", type=float, default=0.75)
    parser.add_argument("--yaw-step-deg", type=float, default=30.0)
    parser.add_argument("--yaw-hold", type=float, default=3.0)
    parser.add_argument("--yaw-final-s", type=float, default=0.5)
    parser.add_argument("--yaw-settle-threshold-deg", type=float, default=5.0)
    parser.add_argument("--yaw-settle-dwell", type=float, default=0.25)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--campaign-input",
        type=Path,
        help="analyze a canonical versioned Mode 0/2/3 campaign input",
    )
    parser.add_argument(
        "--protocol",
        default="primary-native-v1",
        help="canonical study protocol used for card resolution",
    )
    parser.add_argument(
        "--study-definition",
        type=Path,
        default=study.DEFAULT_STUDY_PATH,
    )
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--log", action="append", type=Path, help="analyze an existing log instead of flying")
    parser.add_argument(
        "--campaign-log",
        action="append",
        type=parse_campaign_log,
        help="analyze an existing paired log as round,controller,path",
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        help="write a machine-readable campaign manifest and result",
    )
    parser.add_argument("--startup-wait", type=float, default=35.0)
    parser.add_argument("--controller", type=int, choices=(0, 1, 2, 3), default=1)
    parser.add_argument("--compare-controller", type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--sitl-target", choices=("gz_uav985", "gz_uav985_flow"), default="gz_uav985")
    parser.add_argument("--final-s", type=float, default=1.0)
    parser.add_argument("--motor-low", type=float, default=0.05)
    parser.add_argument("--motor-high", type=float, default=0.95)
    parser.add_argument("--max-track-rms", type=float, default=0.05)
    parser.add_argument("--max-track-p95", type=float, default=0.08)
    parser.add_argument("--max-track-max", type=float, default=0.12)
    parser.add_argument("--max-final-mean", type=float, default=0.03)
    parser.add_argument("--max-repeat-final-mean", type=float, default=0.03)
    parser.add_argument("--max-final-max", type=float, default=0.055)
    parser.add_argument("--max-takeoff-final", type=float, default=0.08)
    parser.add_argument("--max-unallocated-torque", type=float, default=0.005)
    parser.add_argument("--max-unallocated-thrust", type=float, default=0.001)
    parser.add_argument("--max-motor", type=float, default=0.95)
    parser.add_argument("--rate-osc-cutoff", type=float, default=4.0)
    parser.add_argument("--torque-limit-ratio", type=float, default=0.98)
    parser.add_argument("--max-rate-error-rms-rp", type=float, default=0.12)
    parser.add_argument("--max-rate-error-rms-yaw", type=float, default=0.10)
    parser.add_argument("--max-rate-osc-rms-rp", type=float, default=0.08)
    parser.add_argument("--max-rate-osc-rms-yaw", type=float, default=0.06)
    parser.add_argument("--terminal-window", type=float, default=6.0)
    parser.add_argument("--terminal-growth-floor", type=float, default=0.02)
    parser.add_argument("--max-terminal-growth-ratio", type=float, default=2.5)
    parser.add_argument("--min-rate-excitation-rms-rp", type=float, default=0.01)
    parser.add_argument("--max-torque-limit-fraction", type=float, default=0.05)
    parser.add_argument("--max-smc-limit-fraction", type=float, default=0.05)
    parser.add_argument("--min-ast-samples", type=int, default=100)
    parser.add_argument("--min-ast-rate-hz", type=float, default=100.0)
    parser.add_argument("--max-ast-invalid-dt-fraction", type=float, default=0.0)
    parser.add_argument("--min-ast-allocator-feedback-valid-fraction", type=float, default=1.0)
    parser.add_argument("--max-ast-allocator-stale-fraction", type=float, default=0.0)
    parser.add_argument("--max-ast-internal-saturation-fraction", type=float, default=0.05)
    parser.add_argument("--max-ast-allocation-residual", type=float, default=0.005)
    parser.add_argument("--min-ast-torque-timestamp-match-fraction", type=float, default=0.99)
    parser.add_argument("--min-yaw-excursion-deg", type=float, default=50.0)
    parser.add_argument("--max-yaw-error-rms-deg", type=float, default=18.0)
    parser.add_argument("--max-yaw-final-error-deg", type=float, default=5.0)
    parser.add_argument("--max-yaw-settling", type=float, default=1.5)
    parser.add_argument("--min-yaw-rate-deg-s", type=float, default=20.0)
    parser.add_argument("--max-yaw-position-rms", type=float, default=0.08)
    parser.add_argument("--max-yaw-position-max", type=float, default=0.15)
    parser.add_argument("--torque-limit-tolerance", type=float, default=0.002)
    parser.add_argument("--expected-inertia", type=parse_vector, default=DEFAULT_INERTIA)
    parser.add_argument("--expected-effectiveness", type=parse_vector, default=DEFAULT_EFFECTIVENESS)
    parser.add_argument(
        "--expected-torque-limit",
        type=parse_vector,
        default=None,
        help="override the controller-specific default torque limits",
    )
    parser.add_argument("--expected-mpc-q", type=parse_vector, default=(1.0, 1.0, 0.7))
    parser.add_argument("--expected-mpc-r", type=parse_vector, default=(1.0, 1.0, 1.0))
    parser.add_argument("--expected-mpc-du", type=parse_vector, default=(0.05, 0.05, 0.05))
    parser.add_argument("--expected-actuator-tau", type=float, default=0.025)
    parser.add_argument("--expected-horizon", type=int, default=8)
    parser.add_argument("--expected-mpc-slew", type=float, default=10.0)
    parser.add_argument("--expected-mpc-gyro", type=float, default=1.0)
    parser.add_argument("--expected-smc-c", type=parse_vector, default=(2.0, 2.0, 2.0))
    parser.add_argument("--expected-smc-eta", type=parse_vector, default=(7.0, 8.2, 1.0))
    parser.add_argument("--expected-smc-boundary", type=parse_vector, default=(0.5, 0.5, 0.20))
    parser.add_argument("--expected-smc-ks", type=parse_vector, default=(1.0, 1.0, 1.0))
    parser.add_argument("--expected-smc-rate-sp-derivative", type=float, default=0.0)
    parser.add_argument("--expected-smc-lpf", type=float, default=20.0)
    parser.add_argument("--expected-smc-slew", type=float, default=15.0)
    parser.add_argument(
        "--expected-smc-integral-limit",
        type=parse_vector,
        default=(0.3, 0.3, 0.3),
    )
    parser.add_argument("--expected-ast-k1", type=parse_vector, default=(3.0, 3.0, 1.5))
    parser.add_argument("--expected-ast-k2", type=parse_vector, default=(4.5, 4.5, 1.5))
    parser.add_argument("--expected-ast-reference-acceleration", type=parse_vector, default=(20.0, 20.0, 5.0))
    parser.add_argument("--expected-ast-reference-jerk", type=parse_vector, default=(100.0, 100.0, 40.0))
    parser.add_argument("--expected-ast-residual-torque", type=parse_vector, default=(0.10, 0.10, 0.05))
    parser.add_argument("--expected-ast-actuator-tau", type=parse_vector, default=(0.0, 0.0, 0.0))
    parser.add_argument("--expected-ast-slew", type=parse_vector, default=(0.0, 0.0, 0.0))
    parser.add_argument("--expected-ast-variation-weight", type=parse_vector, default=(0.0, 0.0, 0.0))
    parser.add_argument("--expected-ast-sliding-boundary", type=parse_vector, default=(0.0, 0.0, 0.0))
    parser.add_argument("--expected-ast-tracking-blend", type=float, default=0.0)
    parser.add_argument("--expected-ast-reference-feedforward", type=float, default=1.0)
    parser.add_argument("--expected-ast-reference-feedforward-rp", type=float, default=1.0)
    parser.add_argument("--expected-ast-gyro", type=float, default=1.0)
    parser.add_argument("--expected-ast-dt-min", type=float, default=0.0005)
    parser.add_argument("--expected-ast-dt-max", type=float, default=0.005)
    parser.add_argument("--expected-ast-recovery-error", type=float, default=1.0)
    parser.add_argument("--parameter-relative-tolerance", type=float, default=0.01)
    parser.add_argument("--parameter-absolute-tolerance", type=float, default=1e-5)
    parser.add_argument("--require-torque-all", action="store_true")
    parser.add_argument(
        "--apply-expected-parameters",
        action="store_true",
        help="apply the expected controller signature to a locally launched UDP SITL instance",
    )
    args = parser.parse_args()
    config = GridConfig(args.move, args.hold, args.accel_scale)

    if args.campaign_input is not None:
        if args.log or args.campaign_log:
            raise ValueError("--campaign-input cannot be combined with legacy log inputs")
        return run_canonical_cli(args, config)

    existing_logs = bool(args.log or args.campaign_log)

    if args.repeat < 1 and not existing_logs:
        raise ValueError("--repeat must be at least 1")

    if args.compare_controller == args.controller:
        raise ValueError("--compare-controller must differ from --controller")

    if args.log and args.campaign_log:
        raise ValueError("--log and --campaign-log cannot be combined")

    if args.compare_controller is not None and args.log:
        raise ValueError("paired existing-log analysis requires --campaign-log")

    if args.campaign_log and args.compare_controller is None:
        raise ValueError("--campaign-log requires --compare-controller")

    if args.apply_expected_parameters and existing_logs:
        raise ValueError("--apply-expected-parameters cannot be used with existing logs")

    live_controllers = {args.controller}

    if args.compare_controller is not None:
        live_controllers.add(args.compare_controller)

    if not existing_logs and (3 in live_controllers or args.apply_expected_parameters or args.compare_controller is not None):
        if not looks_like_local_udp(args.connection):
            raise ValueError("controller-card overrides are restricted to explicit localhost UDP SITL")

    records = []
    all_failures = []

    if args.campaign_log:
        schedule = [
            (round_index, controller, path)
            for round_index, controller, path in args.campaign_log
        ]

    elif args.log:
        schedule = [(index, args.controller, path) for index, path in enumerate(args.log)]

    elif args.compare_controller is not None:
        schedule = [
            (round_index, controller, None)
            for round_index, controller in comparison_schedule(
                args.controller, args.compare_controller, args.repeat
            )
        ]

    else:
        schedule = [(index, args.controller, None) for index in range(args.repeat)]

    for run_index, (round_index, controller, existing_log) in enumerate(schedule, start=1):
        run_args = build_run_args(args, controller, live=existing_log is None)
        print(
            f"\n== acceptance run {run_index}/{len(schedule)}: "
            f"round={round_index + 1} controller={controller} {config.tag}",
            flush=True,
        )
        log_path = existing_log if existing_log is not None else run_one(config, run_args)
        result, airborne_result, failures = analyze_acceptance_run(log_path, run_args, config)
        record = {
            "round": round_index,
            "controller": controller,
            "log": log_path,
            "result": result,
            "airborne": airborne_result,
            "metrics": comparison_metrics(result, airborne_result),
            "failures": failures,
        }
        records.append(record)

        if failures:
            all_failures.append((log_path, failures))

    controllers = sorted(set(record["controller"] for record in records))

    for controller in controllers:
        controller_records = [record for record in records if record["controller"] == controller]

        if len(controller_records) >= 2:
            repeat_final_mean = statistics.mean(
                record["result"]["final_square"]["mean"] for record in controller_records
            )
            passed = repeat_final_mean <= args.max_repeat_final_mean
            print(
                f"{'PASS' if passed else 'FAIL'} controller {controller} repeat square-final mean: "
                f"{repeat_final_mean:.5f} <= {args.max_repeat_final_mean:.5f}"
            )

            if not passed:
                all_failures.append(
                    (Path(f"controller-{controller}-repeat-aggregate"), ["repeat square-final mean"])
                )

    decisions = {}

    if args.compare_controller is not None:
        decisions = print_comparison(
            records, args.controller, args.compare_controller
        )
        comparative_failures = [
            f"round {int(round_index) + 1} {metric_name}"
            for round_index, round_decisions in decisions.items()
            for metric_name, decision in round_decisions.items()
            if decision["passed"] is False
        ]

        if comparative_failures:
            all_failures.append(
                (Path("paired-comparison"), comparative_failures)
            )

    if args.artifact is not None:
        write_campaign_artifact(
            args.artifact,
            campaign_artifact(args, config, records, decisions),
        )
        print(f"\ncampaign artifact: {args.artifact}")

    print("\nacceptance logs:")

    for record in records:
        print(f"controller={record['controller']} round={record['round'] + 1} {record['log']}")

    if all_failures:
        print("\nACCEPTANCE FAILED")

        for log_path, failures in all_failures:
            print(f"{log_path.name}: {', '.join(failures)}")

        return 2

    print(
        "\nACCEPTANCE PASSED "
        f"runs={len(records)} move={args.move:.2f} hold={args.hold:.2f} "
        f"side={args.side:.2f} altitude={args.altitude:.2f} accel_scale={args.accel_scale:.2f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
