#!/usr/bin/env python3
import copy
import importlib.util
import json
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
                    "resource_valid": gates_valid,
                    "all_valid": gates_valid,
                },
                "2": {
                    "period": periods[2],
                    "tracking": mode2_tracking,
                    "activity": mode2_activity,
                    "flight_valid": gates_valid,
                    "resource_valid": gates_valid,
                    "all_valid": gates_valid,
                },
                "3": {
                    "period": periods[3],
                    "tracking": mode3_tracking,
                    "activity": mode3_activity,
                    "flight_valid": gates_valid,
                    "resource_valid": gates_valid,
                    "all_valid": gates_valid,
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

    def test_development_campaign_can_use_pilot_protocol_without_promotion(self):
        payload = campaign_payload(evidence_class="development")
        validated = RUNNER.validate_canonical_campaign(
            payload, self.document
        )

        self.assertEqual(len(validated["included_records"]), 18)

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


class ConfirmatoryProvenanceTest(unittest.TestCase):
    def make_record(self, revision="a" * 40, declared_hash="b" * 64):
        return {
            "attempt_id": "attempt-001",
            "ulog_sha256": declared_hash,
            "result": {
                "firmware_metadata": {"ver_sw": revision},
                "canonical_card": {
                    "card_id": "card-0",
                    "card_sha256": "c" * 64,
                    "passed": True,
                },
                "logging_check": {"passed": True},
                "ulog_sha256": "b" * 64,
            },
        }

    def make_freeze(self):
        return {
            "git_sha": "a" * 40,
            "firmware_reported_revision": "a" * 16,
            "cards": {"card-0": "c" * 64},
        }

    def test_firmware_revision_normalization_accepts_logged_forms(self):
        self.assertEqual(RUNNER.normalize_firmware_revision(b"A" * 40), "a" * 40)
        self.assertEqual(RUNNER.normalize_firmware_revision("0xABCDEF1234"), "abcdef1234")
        self.assertEqual(RUNNER.normalize_firmware_revision(0xABCDEF1234), "abcdef1234")
        self.assertTrue(RUNNER.firmware_revision_matches("a" * 16, "a" * 40))
        self.assertTrue(RUNNER.logged_git_revision_matches_freeze(
            "a" * 40, self.make_freeze()
        ))
        self.assertFalse(RUNNER.firmware_revision_matches("bad revision", "a" * 40))

    def test_exact_confirmatory_provenance_is_accepted(self):
        RUNNER.validate_confirmatory_run_provenance(
            [self.make_record()], self.make_freeze()
        )
        short = self.make_record(revision="a" * 16)
        with self.assertRaisesRegex(ValueError, "firmware revision"):
            RUNNER.validate_confirmatory_run_provenance([short], self.make_freeze())

    def test_confirmatory_provenance_mismatches_fail_closed(self):
        cases = [
            (lambda record: record["result"]["firmware_metadata"].update(
                {"ver_sw": "f" * 40}
            ), "firmware revision"),
            (lambda record: record["result"]["canonical_card"].update(
                {"card_sha256": "d" * 64}
            ), "card does not match"),
            (lambda record: record["result"]["canonical_card"].update(
                {"passed": False}
            ), "exact typed card"),
            (lambda record: record["result"]["logging_check"].update(
                {"passed": False}
            ), "logging contract"),
            (lambda record: record.update({"ulog_sha256": None}), "closed-log hash"),
        ]

        for mutate, message in cases:
            with self.subTest(message=message):
                record = self.make_record()
                mutate(record)
                with self.assertRaisesRegex(ValueError, message):
                    RUNNER.validate_confirmatory_run_provenance(
                        [record], self.make_freeze()
                    )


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

    def test_invalid_resource_gate_prevents_confirmatory_pass(self):
        table = matched_blocks()
        table[0]["controllers"]["3"]["resource_valid"] = False
        result = RUNNER.primary_inference(table, self.profile)
        self.assertTrue(result["tracking_gate_passed"])
        self.assertTrue(result["activity_gate_passed"])
        self.assertTrue(result["all_flight_gates_valid"])
        self.assertFalse(result["all_resource_gates_valid"])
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
    @classmethod
    def setUpClass(cls):
        cls.document = STUDY.load_study_definition()

    def synthetic_campaign(self, root):
        payload = campaign_payload()
        protocol = STUDY.resolve_protocol(payload["protocol_id"], self.document)
        cards = {
            int(STUDY.resolve_card(card_id, self.document)["controller_type"]):
                STUDY.resolve_card(card_id, self.document, protocol["protocol_id"])
            for card_id in protocol["card_ids"]
        }
        records = []

        for index, source in enumerate(payload["records"]):
            path = root / source["path"]
            path.write_bytes(f"ulog-{index}".encode("ascii"))
            card = cards[int(source["controller_type"])]
            controller = int(source["controller_type"])
            tracking = {0: 0.10, 2: 0.095, 3: 0.09}[controller]
            activity = {0: 0.012, 2: 0.011, 3: 0.009}[controller]
            result = {
                "controller_type": controller,
                "canonical_card": {
                    "card_id": card["card_id"],
                    "card_sha256": card["card_sha256"],
                    "passed": True,
                },
                "logging_check": {"passed": True},
                "firmware_metadata": {"ver_sw": "a" * 40},
                "frozen_square_window": {
                    "start_s": 8.0,
                    "end_s": 28.8,
                    "rate_samples": 100,
                    "torque_samples": 100,
                },
                "primary_endpoints": {
                    RUNNER.PRIMARY_TRACKING_ENDPOINT: tracking,
                    RUNNER.PRIMARY_ACTIVITY_ENDPOINT: activity,
                },
                "metrics": {"synthetic.metric": float(index)},
                "ulog_sha256": STUDY.file_sha256(path),
            }
            RUNNER.refresh_analysis_result_sha256(result)
            records.append({
                **source,
                "path": path,
                "ulog_sha256": result["ulog_sha256"],
                "result": result,
                "airborne": {"segments": []},
                "gates": {
                    "flight_valid": True,
                    "resource_valid": False,
                    "all_valid": False,
                    "results": [],
                },
                "provenance": {
                    "controller_type_matches": True,
                    "canonical_card_matches": True,
                    "logging_profile_matches": True,
                    "declared_ulog_hash_matches": True,
                },
                "run_valid": False,
            })

        validated = RUNNER.validate_canonical_campaign(payload, self.document)
        included_attempts = set(validated["included_attempt_ids"])
        included = [record for record in records if record["attempt_id"] in included_attempts]
        block_table = RUNNER.paired_block_table(included, validated["schedule"])
        profile = STUDY.resolve_statistics_profile(
            protocol["statistics_profile_id"], self.document
        )
        return payload, {
            "validated": validated,
            "records": records,
            "included_records": included,
            "block_table": block_table,
            "primary_inference": None,
            "sensitivities": RUNNER.sensitivity_analyses(block_table, profile),
            "pilot_sizing": RUNNER.pilot_sample_size(block_table, profile),
        }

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

    def test_synthetic_campaign_artifact_replay_is_byte_stable(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            payload, campaign = self.synthetic_campaign(root)
            first = RUNNER.canonical_campaign_artifact(
                payload, campaign, document=self.document, root=ROOT
            )
            second = RUNNER.canonical_campaign_artifact(
                payload, campaign, document=self.document, root=ROOT
            )
            first_path = root / "first.json"
            second_path = root / "second.json"
            RUNNER.write_campaign_artifact(first_path, first)
            RUNNER.write_campaign_artifact(second_path, second)
            self.assertEqual(first["artifact_sha256"], second["artifact_sha256"])
            self.assertEqual(first_path.read_bytes(), second_path.read_bytes())
            decoded = json.loads(first_path.read_text(encoding="utf-8"))
            self.assertEqual(
                RUNNER.artifact_sha256(decoded), decoded["artifact_sha256"]
            )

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
