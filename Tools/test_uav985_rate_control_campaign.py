#!/usr/bin/env python3
import copy
import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TMP_MPC_LOGS = ROOT / "tmp_mpc_logs"
sys.path.insert(0, str(TMP_MPC_LOGS))
RUNNER_PATH = TMP_MPC_LOGS / "run_uav985_mpc_acceptance.py"
SPEC = importlib.util.spec_from_file_location("run_uav985_mpc_acceptance", RUNNER_PATH)
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)
STUDY = RUNNER.study


def campaign_payload(block_count=6, seed=985, evidence_class="pilot"):
    schedule = STUDY.balanced_three_arm_schedule(block_count, seed)
    records = []

    for block in schedule:
        attempt_id = f"attempt-{block['block_index'] + 1:03d}"

        for period, controller in enumerate(block["controller_order"]):
            records.append({
                "schedule_block_id": block["block_id"],
                "attempt_id": attempt_id,
                "period": period,
                "controller_type": controller,
                "path": f"{attempt_id}-{controller}.ulg",
                "source_evidence_class": evidence_class,
                "legacy": False,
                "replacement_for": None,
                "exclusion_reason": None,
                "exclusion_evidence": None,
            })

    return {
        "schema_id": RUNNER.CAMPAIGN_INPUT_SCHEMA_ID,
        "schema_version": RUNNER.CAMPAIGN_INPUT_SCHEMA_VERSION,
        "protocol_id": "primary-native-v1",
        "evidence_class": evidence_class,
        "block_count": block_count,
        "schedule_seed": seed,
        "records": records,
    }


def matched_blocks(block_count=12, tracking_offsets=(-0.01, -0.008),
                   activity_offsets=(-0.003, -0.0025), gates_valid=True):
    table = []

    for block_index, block in enumerate(STUDY.balanced_three_arm_schedule(block_count, 985)):
        pid_tracking = 0.10 + 0.001 * (block_index % 3)
        mode2_tracking = 0.095 + 0.001 * ((block_index + 1) % 3)
        pid_activity = 0.012 + 0.0002 * (block_index % 4)
        mode2_activity = 0.011 + 0.0002 * ((block_index + 1) % 4)
        mode3_tracking = min(
            pid_tracking + tracking_offsets[0],
            mode2_tracking + tracking_offsets[1],
        )
        mode3_activity = min(
            pid_activity + activity_offsets[0],
            mode2_activity + activity_offsets[1],
        )
        periods = {controller: period for period, controller in enumerate(block["controller_order"])}
        table.append({
            "block_id": block["block_id"],
            "block_index": block_index,
            "controller_order": block["controller_order"],
            "controllers": {
                "0": {
                    "period": periods[0],
                    "tracking": pid_tracking,
                    "activity": pid_activity,
                    "flight_valid": gates_valid,
                },
                "2": {
                    "period": periods[2],
                    "tracking": mode2_tracking,
                    "activity": mode2_activity,
                    "flight_valid": gates_valid,
                },
                "3": {
                    "period": periods[3],
                    "tracking": mode3_tracking,
                    "activity": mode3_activity,
                    "flight_valid": gates_valid,
                },
            },
        })

    return table


class CampaignValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = STUDY.load_study_definition()

    def test_complete_balanced_campaign_is_accepted(self):
        payload = campaign_payload()
        validated = RUNNER.validate_canonical_campaign(payload, self.document)

        self.assertEqual(len(validated["schedule"]), 6)
        self.assertEqual(len(validated["included_records"]), 18)
        self.assertEqual(len(validated["included_attempt_ids"]), 6)

    def test_missing_period_and_wrong_order_fail_closed(self):
        payload = campaign_payload()
        payload["records"].pop(0)
        with self.assertRaisesRegex(ValueError, "complete three-run block"):
            RUNNER.validate_canonical_campaign(payload, self.document)

        payload = campaign_payload()
        first = payload["records"][:3]
        first[0]["controller_type"], first[1]["controller_type"] = (
            first[1]["controller_type"], first[0]["controller_type"]
        )
        with self.assertRaisesRegex(ValueError, "frozen controller order"):
            RUNNER.validate_canonical_campaign(payload, self.document)

    def test_duplicate_log_path_within_block_is_rejected(self):
        payload = campaign_payload()
        payload["records"][1]["path"] = payload["records"][0]["path"]
        with self.assertRaisesRegex(ValueError, "reuses a log path"):
            RUNNER.validate_canonical_campaign(payload, self.document)

    def test_evidence_promotion_is_denied(self):
        payload = campaign_payload()
        payload["evidence_class"] = "confirmatory"
        payload["records"][0]["source_evidence_class"] = "pilot"
        with self.assertRaisesRegex(STUDY.StudyDefinitionError, "cannot be promoted"):
            STUDY.classify_evidence(
                payload["evidence_class"],
                payload["records"][0]["source_evidence_class"],
                payload["records"][0]["legacy"],
            )

    def test_whole_block_exclusion_requires_complete_linked_replacement(self):
        payload = campaign_payload()
        original = payload["records"][:3]

        for record in original:
            record["exclusion_reason"] = "airspace interruption"
            record["exclusion_evidence"] = "observer-report-001"

        replacement = []

        for record in original:
            copied = copy.deepcopy(record)
            copied["attempt_id"] = "replacement-001"
            copied["path"] = f"replacement-{copied['controller_type']}.ulg"
            copied["replacement_for"] = original[0]["attempt_id"]
            copied["exclusion_reason"] = None
            copied["exclusion_evidence"] = None
            replacement.append(copied)

        payload["records"].extend(replacement)
        validated = RUNNER.validate_canonical_campaign(payload, self.document)
        self.assertIn("replacement-001", validated["included_attempt_ids"])
        self.assertNotIn(original[0]["attempt_id"], validated["included_attempt_ids"])

        broken = copy.deepcopy(payload)
        broken["records"].pop()
        with self.assertRaisesRegex(ValueError, "complete three-run block"):
            RUNNER.validate_canonical_campaign(broken, self.document)

    def test_controller_fault_cannot_be_an_exclusion_reason(self):
        payload = campaign_payload()

        for record in payload["records"][:3]:
            record["exclusion_reason"] = "controller fault"
            record["exclusion_evidence"] = "ulog"

        with self.assertRaisesRegex(ValueError, "unapproved exclusion"):
            RUNNER.validate_canonical_campaign(payload, self.document)


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = STUDY.load_study_definition()
        cls.profile = STUDY.resolve_statistics_profile("paired-three-arm-v1", cls.document)

    def test_paired_t_upper_bound_and_hierarchical_decision(self):
        result = RUNNER.primary_inference(matched_blocks(), self.profile)

        self.assertTrue(result["tracking_gate_passed"])
        self.assertTrue(result["activity_gate_passed"])
        self.assertTrue(result["hierarchical_decision"])

        for contrast in RUNNER.CONTRAST_CONTROLLERS:
            tracking = result["tracking_noninferiority"][contrast]
            self.assertLessEqual(tracking["upper_confidence_bound"], 0.02)
            activity = result["activity_superiority"][contrast]
            self.assertLess(activity["estimate"], 0.0)
            self.assertTrue(activity["rejected"])

    def test_invalid_flight_gate_prevents_confirmatory_pass(self):
        result = RUNNER.primary_inference(
            matched_blocks(gates_valid=False), self.profile
        )
        self.assertTrue(result["tracking_gate_passed"])
        self.assertTrue(result["activity_gate_passed"])
        self.assertFalse(result["all_run_gates_valid"])
        self.assertFalse(result["hierarchical_decision"])

    def test_holm_step_down_is_deterministic(self):
        decisions = RUNNER.holm_adjust({"first": 0.01, "second": 0.03}, 0.05)
        self.assertTrue(decisions["first"]["rejected"])
        self.assertTrue(decisions["second"]["rejected"])
        self.assertEqual(decisions["first"]["holm_threshold"], 0.025)
        self.assertEqual(decisions["second"]["holm_threshold"], 0.05)

    def test_sensitivities_are_deterministic_and_model_is_full_rank(self):
        table = matched_blocks()
        first = RUNNER.sensitivity_analyses(table, self.profile)
        second = RUNNER.sensitivity_analyses(table, self.profile)

        self.assertEqual(first, second)
        model = first["tracking"]["period_adjusted_model"]
        self.assertEqual(model["rank"], len(model["columns"]))
        self.assertGreater(model["degrees_of_freedom"], 0)

    def test_sign_flip_exhaustive_and_monte_carlo_paths(self):
        small = RUNNER.paired_sign_flip([-1.0, -2.0], 2, 100, 1)
        large = RUNNER.paired_sign_flip([-1.0, -2.0, -3.0], 2, 1000, 1)
        self.assertEqual(small["method"], "exhaustive")
        self.assertEqual(small["draws"], 4)
        self.assertEqual(large["method"], "monte_carlo")
        self.assertEqual(large["draws"], 1000)

    def test_pilot_sample_size_is_rounded_and_bounded(self):
        sizing = RUNNER.pilot_sample_size(matched_blocks(6), self.profile)
        self.assertEqual(sizing["recommended_blocks"] % 6, 0)
        self.assertGreaterEqual(sizing["recommended_blocks"], 12)
        self.assertLessEqual(sizing["recommended_blocks"], 36)
        self.assertFalse(sizing["confirmatory_conclusion"])


class ArtifactTest(unittest.TestCase):
    def test_artifact_hash_excludes_only_self_hash(self):
        artifact = {
            "schema_id": RUNNER.CAMPAIGN_ARTIFACT_SCHEMA_ID,
            "schema_version": 1,
            "artifact_sha256": "",
            "payload": {"b": 2, "a": [1, 3]},
        }
        first = RUNNER.artifact_sha256(artifact)
        artifact["artifact_sha256"] = first
        self.assertEqual(RUNNER.artifact_sha256(artifact), first)

    def test_atomic_writer_refuses_overwrite(self):
        artifact = {
            "schema_id": RUNNER.CAMPAIGN_ARTIFACT_SCHEMA_ID,
            "schema_version": 1,
            "artifact_sha256": "abc",
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "campaign.json"
            RUNNER.write_campaign_artifact(path, artifact)
            first = path.read_bytes()

            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                RUNNER.write_campaign_artifact(path, artifact)

            self.assertEqual(path.read_bytes(), first)


if __name__ == "__main__":
    unittest.main()
