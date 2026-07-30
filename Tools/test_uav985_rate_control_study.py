#!/usr/bin/env python3
import copy
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock


def stub_analysis_environment(include_scipy=False):
    """A complete analysis environment, independent of what the host has installed.

    The freeze manifest records the environment it was produced in and
    validation re-probes the live interpreter, so building a freeze from the
    real environment makes these tests pass or fail on whether the machine
    running them happens to have pyulog and scipy. A fresh dict is returned on
    every call because tests mutate the copy stored in the freeze to assert
    that a divergence is caught.
    """
    packages = {"numpy": "1.26.4", "pyulog": "1.2.0"}
    if include_scipy:
        packages["scipy"] = "1.13.1"
    return {
        "python": "3.13.0",
        "python_implementation": "CPython",
        "platform": "linux",
        "packages": packages,
    }


MODULE_PATH = Path(__file__).with_name("uav985_rate_control_study.py")
SPEC = importlib.util.spec_from_file_location("uav985_rate_control_study", MODULE_PATH)
STUDY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STUDY)


class Uav985RateControlStudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = STUDY.load_study_definition()

    def setUp(self):
        patcher = mock.patch.object(STUDY, "analysis_environment", stub_analysis_environment)
        patcher.start()
        self.addCleanup(patcher.stop)

    def card(self, card_id):
        return STUDY.resolve_card(card_id, self.document)

    def test_checked_in_definition_and_schema_are_valid_json(self):
        self.assertTrue(STUDY.validate_study_definition(self.document))
        schema = json.loads(STUDY.DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
        self.assertEqual(schema["properties"]["schema_version"]["const"], 1)
        self.assertEqual(set(schema["properties"]["controllers"]["required"]), {"0", "2", "3"})

    def test_logging_profile_freezes_required_field_schemas(self):
        profile = STUDY.resolve_logging_profile(self.document)
        self.assertIn("vehicle_torque_setpoint", profile["required_fields"])
        self.assertIn(
            "timestamp_sample", profile["required_fields"]["vehicle_torque_setpoint"]
        )
        self.assertIn("model_valid", profile["mode2_required_fields"]["rate_ctrl_status"])
        self.assertIn("abl", profile["mode3_required_fields"]["astsmc_status"])

        broken = copy.deepcopy(self.document)
        broken["logging_profile"]["mode3_required_fields"] = {}
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "mode3_required_fields"):
            STUDY.validate_study_definition(broken)

    def test_primary_scenario_freezes_analysis_timing_and_geometry(self):
        scenario = STUDY.resolve_scenario("offboard-square-smooth-v1", self.document)
        requirements = scenario["requirements"]
        self.assertEqual(requirements["takeoff_hold_s"], 8.0)
        self.assertEqual(requirements["move_s"], 3.2)
        self.assertEqual(requirements["hold_s"], 2.0)
        self.assertEqual(requirements["side_m"], 0.6)
        self.assertEqual(requirements["altitude_m"], 2.0)
        self.assertEqual(requirements["yaw_step_deg"], 30.0)
        self.assertEqual(requirements["yaw_hold_s"], 3.0)

    def test_complete_signatures_cover_each_primary_card_exactly(self):
        for card_id in (
            "uav985-pid-native-candidate-v1",
            "uav985-mode2-authority-candidate-v1",
            "uav985-mode3-allocator-aware-candidate-v1",
        ):
            with self.subTest(card_id=card_id):
                card = self.card(card_id)
                self.assertEqual(
                    set(card["parameters"]),
                    set(STUDY.controller_signature(card["controller_type"])),
                )

    def test_missing_and_unknown_card_fields_are_rejected(self):
        card = self.card("uav985-mode3-allocator-aware-candidate-v1")
        card["parameters"].pop("MC_AST_TRIM_TC")
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "missing MC_AST_TRIM_TC"):
            STUDY.validate_card_completeness(card, self.document)

        card = self.card("uav985-pid-native-candidate-v1")
        card["parameters"]["MC_PID_TMAX_R"] = 0.2
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "unknown MC_PID_TMAX_R"):
            STUDY.validate_card_completeness(card, self.document)

    def test_primary_mode3_card_requires_zero_known_ablation_mask(self):
        card = self.card("uav985-mode3-allocator-aware-candidate-v1")
        card["parameters"]["MC_AST_ABL"] = 1
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "MC_AST_ABL=0"):
            STUDY.validate_card_completeness(card, self.document)

    def test_unknown_ablation_bits_fail_closed(self):
        card = self.card("uav985-mode3-allocator-aware-candidate-v1")
        card["protocol_class"] = "mechanism_ablation"
        card["parameters"]["MC_AST_ABL"] = 128
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "unknown ablation bits"):
            STUDY.validate_card_completeness(card, self.document)

    def test_pid_uses_allocator_interface_envelope_without_fictitious_tmax(self):
        card = self.card("uav985-pid-native-candidate-v1")
        envelope = STUDY.effective_torque_envelope(card)
        self.assertEqual(envelope["source"], "normalized_allocator_interface")
        self.assertEqual(envelope["normalized_torque"]["R"], [-1.0, 1.0])
        self.assertFalse(any("TMAX" in name for name in card["parameters"]))

    def test_native_controller_envelopes_use_their_actual_limits(self):
        mode2 = STUDY.effective_torque_envelope(self.card("uav985-mode2-authority-candidate-v1"))
        mode3 = STUDY.effective_torque_envelope(self.card("uav985-mode3-allocator-aware-candidate-v1"))
        self.assertEqual(mode2["source"], "controller_local_MC_MSMC_TMAX")
        self.assertEqual(mode2["normalized_torque"]["Y"], [-0.25, 0.25])
        self.assertEqual(mode3["source"], "controller_local_MC_AST_TMAX")
        self.assertEqual(mode3["normalized_torque"]["R"], [-0.2, 0.2])

    def test_mode2_candidate_encodes_the_validated_authority_card(self):
        card = self.card("uav985-mode2-authority-candidate-v1")
        parameters = card["parameters"]
        self.assertEqual(parameters["MC_MSMC_C_Y"], 4.0)
        self.assertEqual(parameters["MC_MSMC_KS_Y"], 4.0)
        self.assertEqual(parameters["MC_MSMC_ILIM_Y"], 0.8)
        self.assertEqual(parameters["MC_MSMC_TMAX_Y"], 0.25)
        self.assertEqual(parameters["MC_MSMC_KS_R"], 2.0)
        self.assertEqual(parameters["MC_MSMC_KS_P"], 2.0)
        self.assertEqual(parameters["MC_MSMC_ILIM_R"], 2.0)
        self.assertEqual(parameters["MC_MSMC_ILIM_P"], 2.0)
        self.assertFalse(card["freeze_eligible"])

    def test_no_candidate_is_silently_freeze_eligible(self):
        primary_cards = [card for card in self.document["cards"] if card["protocol_class"] == "primary_native"]
        self.assertEqual(len(primary_cards), 3)
        self.assertTrue(all(card["status"] == "candidate" for card in primary_cards))
        self.assertTrue(all(not card["freeze_eligible"] for card in primary_cards))

    def test_canonical_object_hash_is_stable_across_key_order(self):
        left = {"z": [3, 2, 1], "a": {"b": 2, "a": 1}}
        right = {"a": {"a": 1, "b": 2}, "z": [3, 2, 1]}
        self.assertEqual(STUDY.object_sha256(left), STUDY.object_sha256(right))
        self.assertEqual(
            STUDY.object_sha256(left),
            "1091dc174dc6c07ac67ef2d72bdb0c7e0ed77ee2179b638970c8ed6a2bc2ed1b",
        )

    def test_nonfinite_json_is_rejected(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    STUDY.canonical_json_bytes({"value": value})

    def test_parameter_snapshot_hash_retains_real32_bits_and_type(self):
        snapshot = {
            "REAL": {"value": 0.2, "type": STUDY.MAV_PARAM_TYPE_REAL32},
            "INT": {"value": 3, "type": STUDY.MAV_PARAM_TYPE_INT32},
        }
        normalized = STUDY.normalize_parameter_snapshot(snapshot)
        self.assertEqual(normalized["REAL"]["real32_be_hex"], "3e4ccccd")
        self.assertEqual(normalized["REAL"]["value"], 0.20000000298023224)
        different_type = copy.deepcopy(snapshot)
        different_type["INT"]["type"] = STUDY.MAV_PARAM_TYPE_UINT32
        self.assertNotEqual(
            STUDY.parameter_snapshot_sha256(snapshot),
            STUDY.parameter_snapshot_sha256(different_type),
        )

    def test_parameter_snapshot_rejects_fractional_integer(self):
        with self.assertRaisesRegex(ValueError, "fractional"):
            STUDY.parameter_snapshot_sha256(
                {"BAD": {"value": 1.5, "type": STUDY.MAV_PARAM_TYPE_INT32}}
            )

    def test_normalized_parameter_entries_are_idempotent_and_validate_bits(self):
        normalized = STUDY.normalize_parameter_entry(
            {"value": 0.2, "type": STUDY.MAV_PARAM_TYPE_REAL32}
        )
        self.assertEqual(STUDY.normalize_parameter_entry(normalized), normalized)
        normalized["real32_be_hex"] = "00000000"
        with self.assertRaisesRegex(ValueError, "bit representation"):
            STUDY.normalize_parameter_entry(normalized)

    def test_type_policy_exactly_covers_installable_parameters(self):
        policy = STUDY.resolve_parameter_type_policy(self.document)
        installable = set(STUDY.SHARED_PLATFORM_SIGNATURE)
        for controller_type in (0, 2, 3):
            installable.update(STUDY.controller_signature(controller_type))
        self.assertEqual(set(policy["int32"]), STUDY.INT32_PARAMETER_NAMES)
        self.assertFalse(set(policy["int32"]) & set(policy["real32"]))
        self.assertEqual(set(policy["int32"]) | set(policy["real32"]), installable)
        self.assertEqual(STUDY.parameter_type_for("MC_AST_ABL", self.document), STUDY.MAV_PARAM_TYPE_INT32)

    def test_resolved_targets_use_fail_safe_write_order(self):
        cases = (
            ("uav985-pid-native-candidate-v1", ["activate_controller"]),
            (
                "uav985-mode2-authority-candidate-v1",
                ["deactivate_controller", "invalidate_card", "acknowledge_card", "activate_controller"],
            ),
            (
                "uav985-mode3-allocator-aware-candidate-v1",
                ["deactivate_controller", "invalidate_card", "acknowledge_card", "activate_controller"],
            ),
        )
        for card_id, terminal_phases in cases:
            with self.subTest(card_id=card_id):
                target = STUDY.resolve_installation_target(card_id, "primary-native-v1", self.document)
                plan = target["write_plan"]
                self.assertEqual([entry["sequence"] for entry in plan], list(range(len(plan))))
                if card_id.startswith("uav985-pid"):
                    self.assertEqual(plan[-1]["phase"], terminal_phases[-1])
                    self.assertEqual(plan[-1]["name"], "MC_RATE_CTRL_T")
                else:
                    self.assertEqual(plan[0]["name"], "MC_RATE_CTRL_T")
                    self.assertEqual(plan[0]["expected"]["value"], 0)
                    self.assertEqual(plan[1]["expected"]["value"], 0)
                    self.assertEqual(plan[-2]["phase"], terminal_phases[-2])
                    self.assertEqual(plan[-1]["phase"], terminal_phases[-1])
                    self.assertEqual(plan[-1]["name"], "MC_RATE_CTRL_T")
        mode3 = STUDY.resolve_installation_target(
            "uav985-mode3-allocator-aware-candidate-v1", "primary-native-v1", self.document
        )
        ablation = next(entry for entry in mode3["write_plan"] if entry["name"] == "MC_AST_ABL")
        self.assertEqual(ablation["expected"]["type"], STUDY.MAV_PARAM_TYPE_INT32)

    def test_mode2_audit_preserves_negative_yaw_reserve_as_warning(self):
        target = STUDY.resolve_installation_target(
            "uav985-mode2-authority-candidate-v1", "primary-native-v1", self.document
        )
        yaw = target["authority_audit"]["axes"]["Y"]
        self.assertAlmostEqual(yaw["linear_integral_ceiling"], 0.3104, places=4)
        self.assertAlmostEqual(yaw["reserve_above_linear_integral_ceiling"], -0.0604, places=4)
        self.assertIn("Y TMAX is below the linear integral ceiling", target["authority_audit"]["warnings"])

    def test_bench_protocol_requires_explicit_rotation_lock(self):
        denied = STUDY.resolve_installation_target(
            "uav985-mode2-paper-candidate-v1", "mode2-paper-replication-v1", self.document
        )
        allowed = STUDY.resolve_installation_target(
            "uav985-mode2-paper-candidate-v1", "mode2-paper-replication-v1", self.document,
            bench_locked=True,
        )
        self.assertFalse(denied["authorization"]["installation_authorized"])
        self.assertTrue(allowed["authorization"]["installation_authorized"])
        self.assertFalse(allowed["authorization"]["free_flight_authorized"])

    def test_source_bundle_hash_includes_paths_not_only_file_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.txt"
            second = root / "second.txt"
            first.write_text("same", encoding="utf-8")
            second.write_text("same", encoding="utf-8")
            first_hash = STUDY.source_bundle_sha256([first], root=root)
            second_hash = STUDY.source_bundle_sha256([second], root=root)
        self.assertNotEqual(first_hash, second_hash)

    def test_balanced_schedule_is_deterministic_and_uses_each_order_once_per_supercycle(self):
        first = STUDY.balanced_three_arm_schedule(12, 985)
        second = STUDY.balanced_three_arm_schedule(12, 985)
        other = STUDY.balanced_three_arm_schedule(12, 986)
        expected_orders = {tuple(order) for order in self.document["counterbalancing"]["orders"]}
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)
        self.assertEqual({tuple(block["controller_order"]) for block in first[:6]}, expected_orders)
        self.assertEqual({tuple(block["controller_order"]) for block in first[6:]}, expected_orders)

    def test_schedule_requires_complete_supercycles(self):
        for count in (0, 1, 5, 7, 13):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    STUDY.balanced_three_arm_schedule(count, 1)

    def test_bench_only_card_cannot_enter_a_free_flight_protocol(self):
        document = copy.deepcopy(self.document)
        primary = next(protocol for protocol in document["protocols"] if protocol["free_flight"])
        primary["card_ids"][1] = "uav985-mode2-paper-strict-bench-v1"
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "bench-only"):
            STUDY.validate_study_definition(document)

    def test_nonconfirmatory_evidence_cannot_be_promoted_to_confirmatory(self):
        for source_class, legacy in (
            ("development", False),
            ("mechanism_ablation", False),
            ("bench_replication", False),
            ("pilot", False),
            ("confirmatory", True),
        ):
            with self.subTest(source_class=source_class, legacy=legacy):
                with self.assertRaisesRegex(STUDY.StudyDefinitionError, "cannot be promoted"):
                    STUDY.classify_evidence("confirmatory", source_class, legacy)
        self.assertEqual(
            STUDY.classify_evidence("confirmatory", "confirmatory"),
            "confirmatory",
        )

    def make_passing_installation_receipt(self, document, card_id, protocol_id,
                                          firmware_revision="a" * 40):
        target = STUDY.resolve_installation_target(card_id, protocol_id, document)
        expected = target["expected_parameters"]

        def snapshot(parameters):
            normalized = STUDY.normalize_parameter_snapshot(parameters)
            return {
                "parameters": normalized,
                "sha256": STUDY.parameter_snapshot_sha256(normalized),
            }

        receipt = {
            "schema_id": STUDY.INSTALLATION_RECEIPT_SCHEMA_ID,
            "schema_version": STUDY.INSTALLATION_RECEIPT_SCHEMA_VERSION,
            "receipt_sha256": "",
            "status": "passed",
            "canonical": {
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
            },
            "vehicle": {
                "firmware_reported_revision": {
                    "source": "AUTOPILOT_VERSION.flight_custom_version",
                    "raw_hex": firmware_revision,
                },
            },
            "authorization": target["authorization"],
            "authority_audit": target["authority_audit"],
            "snapshots": {
                "full_before": snapshot(expected),
                "target_before": snapshot(expected),
                "expected": snapshot(expected),
                "acknowledged": snapshot(expected),
                "immediate_readback": snapshot(expected),
                "post_reboot_readback": snapshot(expected),
                "full_after": snapshot(expected),
            },
            "write_plan": target["write_plan"],
            "ordered_writes": [
                {
                    "sequence": entry["sequence"],
                    "phase": entry["phase"],
                    "name": entry["name"],
                    "requested": entry["expected"],
                    "acknowledged": entry["expected"],
                }
                for entry in target["write_plan"]
            ],
            "reboot": {
                "proof_passed": True,
                "positive_new_boot_evidence": [
                    {"kind": "time_boot_ms_reset", "before": 50000, "after": 500}
                ],
            },
            "installation_integrity": {
                "status": "passed",
                "exact_types_passed": True,
                "exact_acknowledgments_passed": True,
                "immediate_readback_passed": True,
                "new_boot_proof_passed": True,
                "post_reboot_readback_passed": True,
                "full_parameter_downloads_complete": True,
            },
            "failure": None,
        }
        receipt["receipt_sha256"] = STUDY.installation_receipt_sha256(receipt)
        return receipt

    def make_freeze(self, document):
        qualified = copy.deepcopy(document)
        primary = next(protocol for protocol in qualified["protocols"] if protocol["protocol_id"] == "primary-native-v1")
        for card in qualified["cards"]:
            if card["card_id"] in primary["card_ids"]:
                card["status"] = "qualified"
                card["freeze_eligible"] = True
        cards = {
            card_id: STUDY.resolve_card(card_id, qualified)["card_sha256"]
            for card_id in primary["card_ids"]
        }
        receipts = {
            card_id: self.make_passing_installation_receipt(
                qualified, card_id, primary["protocol_id"]
            )
            for card_id in primary["card_ids"]
        }
        return qualified, {
            "schema_version": 1,
            "freeze_id": "uav985-freeze-test-v1",
            "study_definition_sha256": STUDY.object_sha256(qualified),
            "git_sha": "a" * 40,
            "git_tree_clean": True,
            "target": "px4_fmu-v6c_default",
            "toolchain": "arm-none-eabi-test",
            "build_config": "release",
            "firmware_artifact_sha256": "b" * 64,
            "firmware_reported_revision": "a" * 40,
            "cards": cards,
            "card_receipts": receipts,
            "full_parameter_sha256": "c" * 64,
            "resource_qualification": {
                "qualification_id": "target-resource-test-v1",
                "status": "passed",
                "gate_profile_id": "absolute-flight-gates-v1",
                "metrics": {
                    "target.deadline_misses": 0,
                    "target.mc_rate_control_cycle_max": 400.0,
                    "target.wq_rate_ctrl_stack_free": 1024.0,
                },
                "evidence_sha256": "d" * 64,
            },
            "logging_profile": 25,
            "ulog_schema_sha256": STUDY.ulog_schema_sha256(qualified),
            "gate_profile_id": "absolute-flight-gates-v1",
            "endpoint_profile_id": "primary-endpoints-v1",
            "statistics_profile_id": "paired-three-arm-v1",
            "sample_size_blocks": 12,
            "schedule_seed": 985,
            "schedule": STUDY.balanced_three_arm_schedule(12, 985),
            "exclusions": qualified["exclusions"],
            "environment_bounds": {"wind_max_m_s": 5.0, "temperature_min_c": 10.0, "temperature_max_c": 35.0, "visibility_min_m": 1000.0, "site_id": "test-site"},
            "battery_bounds": {"voltage_min_v": 15.0, "soc_min": 0.4, "warning_max": 0},
            "source_bundle_sha256": STUDY.study_source_bundle_sha256(qualified),
            "analysis_environment": STUDY.analysis_environment(include_scipy=True),
            "protocol_id": "primary-native-v1",
        }

    def test_freeze_validation_rejects_unqualified_repository_candidates(self):
        freeze = {
            "schema_version": 1,
            "study_definition_sha256": STUDY.object_sha256(self.document),
        }
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "missing"):
            STUDY.validate_freeze_manifest(freeze, document=self.document)

    def test_complete_qualified_freeze_and_matching_runtime_are_accepted(self):
        document, freeze = self.make_freeze(self.document)
        runtime = {
            field: freeze[field]
            for field in (
                "git_sha", "source_bundle_sha256", "cards",
                "study_definition_sha256", "ulog_schema_sha256",
                "analysis_environment",
            )
        }
        self.assertTrue(STUDY.validate_freeze_manifest(freeze, runtime, document))

    def test_freeze_rejects_card_runtime_and_schedule_mismatches(self):
        document, freeze = self.make_freeze(self.document)
        bad_card = copy.deepcopy(freeze)
        bad_card["cards"]["uav985-pid-native-candidate-v1"] = "0" * 64
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "card hash mismatch"):
            STUDY.validate_freeze_manifest(bad_card, document=document)

        bad_schedule = copy.deepcopy(freeze)
        bad_schedule["schedule"][0]["controller_order"] = [3, 2, 0]
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "schedule"):
            STUDY.validate_freeze_manifest(bad_schedule, document=document)

        runtime = {
            field: freeze[field]
            for field in (
                "git_sha", "source_bundle_sha256", "cards",
                "study_definition_sha256", "ulog_schema_sha256",
                "analysis_environment",
            )
        }
        runtime["source_bundle_sha256"] = "f" * 64
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "source_bundle_sha256"):
            STUDY.validate_freeze_manifest(freeze, runtime, document)

    def test_freeze_requires_passing_resource_qualification(self):
        document, freeze = self.make_freeze(self.document)
        freeze["resource_qualification"]["metrics"].pop(
            "target.deadline_misses"
        )
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "metric set"):
            STUDY.validate_freeze_manifest(freeze, document=document)

        document, freeze = self.make_freeze(self.document)
        freeze["resource_qualification"]["metrics"][
            "target.mc_rate_control_cycle_max"
        ] = 501.0
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "frozen gates"):
            STUDY.validate_freeze_manifest(freeze, document=document)

    def test_analysis_runtime_requires_independently_observed_fields(self):
        document, freeze = self.make_freeze(self.document)
        runtime = {
            "git_sha": freeze["git_sha"],
            "source_bundle_sha256": freeze["source_bundle_sha256"],
            "cards": freeze["cards"],
            "study_definition_sha256": freeze["study_definition_sha256"],
            "ulog_schema_sha256": freeze["ulog_schema_sha256"],
        }
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "missing"):
            STUDY.validate_analysis_runtime(freeze, runtime, document)

    def test_freeze_rejects_schema_source_and_analysis_environment_mismatches(self):
        document, freeze = self.make_freeze(self.document)
        freeze["ulog_schema_sha256"] = "0" * 64
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "ULog schema"):
            STUDY.validate_freeze_manifest(freeze, document=document)

        document, freeze = self.make_freeze(self.document)
        freeze["source_bundle_sha256"] = "0" * 64
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "source bundle"):
            STUDY.validate_freeze_manifest(freeze, document=document)

        document, freeze = self.make_freeze(self.document)
        freeze["analysis_environment"]["python"] = "mismatch"
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "analysis environment"):
            STUDY.validate_freeze_manifest(freeze, document=document)

    def test_freeze_requires_explicit_environment_and_battery_bounds(self):
        document, freeze = self.make_freeze(self.document)
        freeze["environment_bounds"]["site_id"] = ""
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "site_id"):
            STUDY.validate_freeze_manifest(freeze, document=document)

        document, freeze = self.make_freeze(self.document)
        freeze["battery_bounds"]["soc_min"] = None
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "soc_min"):
            STUDY.validate_freeze_manifest(freeze, document=document)

    def test_freeze_rejects_stub_receipt_and_firmware_revision_mismatch(self):
        document, freeze = self.make_freeze(self.document)
        card_id = "uav985-pid-native-candidate-v1"
        freeze["card_receipts"][card_id] = {
            "status": "passed",
            "post_reboot_readback_sha256": "stub",
        }
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "valid passing receipt"):
            STUDY.validate_freeze_manifest(freeze, document=document)

        document, freeze = self.make_freeze(self.document)
        receipt = freeze["card_receipts"][card_id]
        receipt["vehicle"]["firmware_reported_revision"]["raw_hex"] = "f" * 40
        receipt["receipt_sha256"] = STUDY.installation_receipt_sha256(receipt)
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "firmware revision"):
            STUDY.validate_freeze_manifest(freeze, document=document)


if __name__ == "__main__":
    unittest.main()
