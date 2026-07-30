#!/usr/bin/env python3
import argparse
import importlib.util
import json
import struct
import tempfile
import unittest
from collections import deque
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
INSTALLER_PATH = REPOSITORY_ROOT / "tmp_mpc_logs" / "px4_rate_control_study_configure.py"
SPEC = importlib.util.spec_from_file_location("px4_rate_control_study_configure", INSTALLER_PATH)
INSTALLER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSTALLER)
STUDY = INSTALLER.study


class FakeMessage:
    def __init__(self, message_type, **fields):
        self._message_type = message_type
        self.__dict__.update(fields)

    def get_type(self):
        return self._message_type


class FakeClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        self.value += 0.01
        return self.value


class FakeMavlink:
    MAV_MODE_FLAG_SAFETY_ARMED = 128
    MAV_CMD_REQUEST_MESSAGE = 512
    MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN = 246
    MAV_RESULT_ACCEPTED = 0
    MAVLINK_MSG_ID_AUTOPILOT_VERSION = 148
    MAVLINK_MSG_ID_SYSTEM_TIME = 2


class FakeTransport:
    def __init__(self, parameters, boot_ms=50000, armed=False, version_hex="a" * 40,
                 count_delta=0, conflict_duplicate=False, omit_indices=(),
                 arm_on_write=None, corrupt_write=None,
                 prepend_named_response=False):
        self.parameters = STUDY.normalize_parameter_snapshot(parameters)
        self.names = list(sorted(self.parameters))
        self.boot_ms = boot_ms
        self.armed = armed
        self.version_hex = version_hex
        self.count_delta = count_delta
        self.conflict_duplicate = conflict_duplicate
        self.omit_indices = set(omit_indices)
        self.arm_on_write = arm_on_write
        self.corrupt_write = corrupt_write
        self.prepend_named_response = prepend_named_response
        self.queue = deque()
        self.target_system = 1
        self.target_component = 1
        self.mav = self
        self.write_names = []

    def heartbeat(self):
        return FakeMessage(
            "HEARTBEAT",
            type=2,
            autopilot=12,
            system_status=3,
            base_mode=FakeMavlink.MAV_MODE_FLAG_SAFETY_ARMED if self.armed else 0,
        )

    def wait_heartbeat(self, timeout=None):
        return self.heartbeat()

    def recv_match(self, type=None, blocking=False, timeout=None):
        accepted = {type} if isinstance(type, str) else set(type or ())
        if "HEARTBEAT" in accepted and not self.queue:
            return self.heartbeat()
        while self.queue:
            message = self.queue.popleft()
            if not accepted or message.get_type() in accepted:
                return message
        if "HEARTBEAT" in accepted:
            return self.heartbeat()
        return None

    def parameter_message(self, name, index, count=None, entry=None):
        entry = self.parameters[name] if entry is None else entry
        return FakeMessage(
            "PARAM_VALUE",
            param_id=name.encode("ascii"),
            param_value=INSTALLER.encode_parameter_value(entry["value"], entry["type"]),
            param_type=entry["type"],
            param_index=index,
            param_count=len(self.names) if count is None else count,
        )

    def param_request_list_send(self, target_system, target_component):
        count = len(self.names)
        if self.prepend_named_response and self.names:
            self.queue.append(self.parameter_message(
                self.names[0], 0xFFFF
            ))
        indices = list(range(count))[::-1]
        if self.count_delta and indices:
            first = indices.pop(0)
            self.queue.append(self.parameter_message(self.names[first], first))
            second = indices.pop(0)
            self.queue.append(self.parameter_message(
                self.names[second], second, count=count + self.count_delta
            ))
        for index in indices:
            if index not in self.omit_indices:
                name = self.names[index]
                self.queue.append(self.parameter_message(name, index))
        if self.conflict_duplicate:
            name = self.names[0]
            entry = dict(self.parameters[name])
            entry["value"] = entry["value"] + (1 if entry["type"] != STUDY.MAV_PARAM_TYPE_REAL32 else 1.0)
            self.queue.append(self.parameter_message(name, 0, entry=entry))
        elif self.names:
            self.queue.append(self.parameter_message(self.names[0], 0))

    def param_request_read_send(self, target_system, target_component, parameter_id, index):
        if index >= 0:
            name = self.names[index]
        else:
            name = parameter_id.decode("ascii")
            index = self.names.index(name)
        self.queue.append(self.parameter_message(name, index))

    def param_set_send(self, target_system, target_component, parameter_id, encoded_value, param_type):
        name = parameter_id.decode("ascii")
        entry = STUDY.normalize_parameter_entry({
            "value": INSTALLER.decode_parameter_value(encoded_value, param_type),
            "type": param_type,
        })
        if name == self.corrupt_write:
            entry = STUDY.normalize_parameter_entry({
                "value": entry["value"] + (1 if entry["type"] != STUDY.MAV_PARAM_TYPE_REAL32 else 1.0),
                "type": entry["type"],
            })
        self.parameters[name] = entry
        if name not in self.names:
            self.names = list(sorted(self.parameters))
        self.write_names.append(name)
        if len(self.write_names) == self.arm_on_write:
            self.armed = True
            self.queue.append(self.heartbeat())
        self.queue.append(self.parameter_message(name, self.names.index(name)))

    def command_long_send(self, target_system, target_component, command, confirmation, *parameters):
        if command == FakeMavlink.MAV_CMD_REQUEST_MESSAGE:
            message_id = int(parameters[0])
            if message_id == FakeMavlink.MAVLINK_MSG_ID_AUTOPILOT_VERSION:
                raw = bytes.fromhex(self.version_hex.ljust(16, "0")[:16])
                self.queue.append(FakeMessage(
                    "AUTOPILOT_VERSION",
                    capabilities=0,
                    flight_sw_version=0,
                    middleware_sw_version=0,
                    os_sw_version=0,
                    board_version=1,
                    vendor_id=26,
                    product_id=1,
                    uid=985,
                    uid2=bytes(18),
                    flight_custom_version=raw,
                ))
            elif message_id == FakeMavlink.MAVLINK_MSG_ID_SYSTEM_TIME:
                self.queue.append(FakeMessage("SYSTEM_TIME", time_boot_ms=self.boot_ms))
        elif command == FakeMavlink.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN:
            self.queue.append(FakeMessage("COMMAND_ACK", command=command, result=FakeMavlink.MAV_RESULT_ACCEPTED))


class InstallerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = STUDY.load_study_definition()

    def target(self, card_id="uav985-pid-native-candidate-v1"):
        return STUDY.resolve_installation_target(card_id, "primary-native-v1", self.document)

    def test_integer_and_real32_encoding_round_trip(self):
        integer_values = {
            STUDY.MAV_PARAM_TYPE_UINT8: 255,
            STUDY.MAV_PARAM_TYPE_INT8: -4,
            STUDY.MAV_PARAM_TYPE_UINT16: 65535,
            STUDY.MAV_PARAM_TYPE_INT16: -1234,
            STUDY.MAV_PARAM_TYPE_UINT32: 123456789,
            STUDY.MAV_PARAM_TYPE_INT32: -123456789,
        }
        for parameter_type, value in integer_values.items():
            with self.subTest(parameter_type=parameter_type):
                encoded = INSTALLER.encode_parameter_value(value, parameter_type)
                self.assertEqual(INSTALLER.decode_parameter_value(encoded, parameter_type), value)
        real = INSTALLER.decode_parameter_value(
            INSTALLER.encode_parameter_value(0.2, STUDY.MAV_PARAM_TYPE_REAL32),
            STUDY.MAV_PARAM_TYPE_REAL32,
        )
        self.assertEqual(struct.pack(">f", real).hex(), "3e4ccccd")

    def test_real32_one_ulp_and_integer_type_mismatches_are_rejected(self):
        left = STUDY.normalize_parameter_entry({"value": 0.2, "type": STUDY.MAV_PARAM_TYPE_REAL32})
        next_bits = int(left["real32_be_hex"], 16) + 1
        right_value = struct.unpack(">f", next_bits.to_bytes(4, "big"))[0]
        right = {"value": right_value, "type": STUDY.MAV_PARAM_TYPE_REAL32}
        self.assertFalse(STUDY.parameter_entries_equal(left, right))
        self.assertFalse(STUDY.parameter_entries_equal(
            {"value": 3, "type": STUDY.MAV_PARAM_TYPE_INT32},
            {"value": 3, "type": STUDY.MAV_PARAM_TYPE_UINT32},
        ))

    def test_complete_download_accepts_out_of_order_and_identical_duplicates(self):
        target = self.target()
        transport = FakeTransport(target["expected_parameters"])
        client = INSTALLER.MavlinkParameterClient(transport, FakeMavlink, clock=FakeClock())
        record = client.download_all_parameters()
        self.assertEqual(record["parameters"], target["expected_parameters"])
        self.assertTrue(record["download"]["complete"])

    def test_download_ignores_delayed_named_read_response(self):
        target = self.target()
        transport = FakeTransport(
            target["expected_parameters"], prepend_named_response=True
        )
        client = INSTALLER.MavlinkParameterClient(
            transport, FakeMavlink, clock=FakeClock()
        )

        record = client.download_all_parameters()

        self.assertEqual(record["parameters"], target["expected_parameters"])
        self.assertTrue(record["download"]["complete"])

    def test_download_recovers_missing_indices(self):
        target = self.target()
        transport = FakeTransport(target["expected_parameters"], omit_indices={2, 5})
        client = INSTALLER.MavlinkParameterClient(transport, FakeMavlink, clock=FakeClock())
        record = client.download_all_parameters(timeout=0.8)
        self.assertEqual(record["download"]["retry_count"], 2)

    def test_read_only_type_failure_preserves_full_download(self):
        target = self.target("uav985-mode3-allocator-aware-candidate-v1")
        parameters = dict(target["expected_parameters"])
        parameters.pop("MC_AST_ABL")
        transport = FakeTransport(parameters)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            with self.assertRaisesRegex(INSTALLER.InstallationError, "MC_AST_ABL is missing"):
                INSTALLER.run_installation(
                    self.make_args(
                        path,
                        card="uav985-mode3-allocator-aware-candidate-v1",
                        apply=False,
                    ),
                    connection_factory=lambda port, baud: (transport, FakeMavlink),
                    clock=FakeClock(),
                )

            saved = json.loads(path.read_text(encoding="utf-8"))
            full_before = saved["snapshots"]["full_before"]
            self.assertIsNotNone(full_before)
            self.assertEqual(full_before["parameters"], parameters)
            self.assertEqual(saved["full_parameter_before_sha256"], full_before["sha256"])
            self.assertTrue(saved["installation_integrity"]["full_parameter_downloads_complete"])
            self.assertIsNone(saved["snapshots"]["target_before"])
            self.assertEqual(saved["failure"]["stage"], "preflight_types")
            self.assertEqual(saved["ordered_writes"], [])

    def test_conflicting_duplicate_and_changing_count_fail_closed(self):
        target = self.target()
        for options, message in (({"conflict_duplicate": True}, "conflicting duplicate"), ({"count_delta": 1}, "count changed")):
            with self.subTest(options=options):
                transport = FakeTransport(target["expected_parameters"], **options)
                client = INSTALLER.MavlinkParameterClient(transport, FakeMavlink, clock=FakeClock())
                with self.assertRaisesRegex(INSTALLER.InstallationError, message):
                    client.download_all_parameters()

    def test_armed_guard_rejects_parameter_access(self):
        transport = FakeTransport(self.target()["expected_parameters"], armed=True)
        client = INSTALLER.MavlinkParameterClient(transport, FakeMavlink, clock=FakeClock())
        client.wait_for_heartbeat()
        with self.assertRaisesRegex(INSTALLER.InstallationError, "armed"):
            client.assert_disarmed("test")

    def test_arming_during_write_aborts_and_preserves_failure_receipt(self):
        target = self.target("uav985-mode3-allocator-aware-candidate-v1")
        transport = FakeTransport(target["expected_parameters"], arm_on_write=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            with self.assertRaisesRegex(INSTALLER.InstallationError, "armed"):
                INSTALLER.run_installation(
                    self.make_args(
                        path,
                        card="uav985-mode3-allocator-aware-candidate-v1",
                    ),
                    connection_factory=lambda port, baud: (transport, FakeMavlink),
                    clock=FakeClock(),
                )
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "failed")
            self.assertTrue(STUDY.partial_installation_receipt_valid(saved))

    def make_args(self, receipt_path, **overrides):
        values = {
            "port": "fake",
            "card": "uav985-pid-native-candidate-v1",
            "protocol": "primary-native-v1",
            "baud": 115200,
            "apply": True,
            "reboot": False,
            "bench_locked": False,
            "receipt": receipt_path,
            "firmware_artifact": None,
            "study_definition": STUDY.DEFAULT_STUDY_PATH,
            "argv": [],
        }
        values.update(overrides)
        return argparse.Namespace(**values)

    def test_apply_without_reboot_is_applied_unproven_and_durable(self):
        target = self.target()
        transport = FakeTransport(target["expected_parameters"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            receipt = INSTALLER.run_installation(
                self.make_args(path),
                connection_factory=lambda port, baud: (transport, FakeMavlink),
                clock=FakeClock(),
            )
            self.assertEqual(receipt["status"], "applied_unproven")
            self.assertTrue(path.exists())
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "applied_unproven")
            with self.assertRaisesRegex(STUDY.StudyDefinitionError, "not passed"):
                STUDY.validate_installation_receipt(saved, self.document, require_passed=True)

    def test_exact_bad_acknowledgement_prevents_activation(self):
        target = self.target("uav985-mode3-allocator-aware-candidate-v1")
        transport = FakeTransport(
            target["expected_parameters"],
            corrupt_write="MC_AST_ABL",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            with self.assertRaisesRegex(INSTALLER.InstallationError, "acknowledged"):
                INSTALLER.run_installation(
                    self.make_args(
                        path,
                        card="uav985-mode3-allocator-aware-candidate-v1",
                    ),
                    connection_factory=lambda port, baud: (transport, FakeMavlink),
                    clock=FakeClock(),
                )
            self.assertNotEqual(transport.parameters["MC_RATE_CTRL_T"]["value"], 3)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["failure"]["stage"], "parameter_write")

    def test_reboot_with_time_reset_produces_passing_receipt(self):
        target = self.target()
        before = FakeTransport(target["expected_parameters"], boot_ms=50000)
        after = FakeTransport(target["expected_parameters"], boot_ms=500)
        connections = iter((before, after))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            receipt = INSTALLER.run_installation(
                self.make_args(path, reboot=True),
                connection_factory=lambda port, baud: (next(connections), FakeMavlink),
                clock=FakeClock(),
            )
            self.assertEqual(receipt["status"], "passed")
            self.assertTrue(STUDY.validate_installation_receipt(receipt, self.document, require_passed=True))

    def test_heartbeat_only_reconnect_is_not_reboot_proof(self):
        target = self.target()
        before = FakeTransport(target["expected_parameters"], boot_ms=50000)
        after = FakeTransport(target["expected_parameters"], boot_ms=51000)
        connections = iter((before, after))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            with self.assertRaisesRegex(INSTALLER.InstallationError, "positive new-boot proof"):
                INSTALLER.run_installation(
                    self.make_args(path, reboot=True),
                    connection_factory=lambda port, baud: (next(connections), FakeMavlink),
                    clock=FakeClock(),
                )
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(saved["failure"]["stage"], "post_reboot_proof")
            self.assertTrue(STUDY.partial_installation_receipt_valid(saved))

    def test_bench_denial_is_journaled_before_connection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            args = self.make_args(
                path,
                card="uav985-mode2-paper-candidate-v1",
                protocol="mode2-paper-replication-v1",
            )
            called = False

            def connection_factory(port, baud):
                nonlocal called
                called = True
                raise AssertionError("connection must not be attempted")

            with self.assertRaisesRegex(INSTALLER.InstallationError, "rotation-locked"):
                INSTALLER.run_installation(args, connection_factory=connection_factory)
            self.assertFalse(called)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["failure"]["stage"], "authorization")
            self.assertTrue(STUDY.partial_installation_receipt_valid(saved))

    def test_existing_receipt_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            path.write_text("sentinel\n", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                INSTALLER.run_installation(self.make_args(path))
            self.assertEqual(path.read_text(encoding="utf-8"), "sentinel\n")

    def test_mode3_write_order_includes_integer_ablation_before_activation(self):
        target = self.target("uav985-mode3-allocator-aware-candidate-v1")
        transport = FakeTransport(target["expected_parameters"])
        with tempfile.TemporaryDirectory() as directory:
            receipt = INSTALLER.run_installation(
                self.make_args(
                    Path(directory) / "receipt.json",
                    card="uav985-mode3-allocator-aware-candidate-v1",
                ),
                connection_factory=lambda port, baud: (transport, FakeMavlink),
                clock=FakeClock(),
            )
        names = [event["name"] for event in receipt["ordered_writes"]]
        self.assertEqual(names, [entry["name"] for entry in target["write_plan"]])
        self.assertLess(names.index("MC_AST_ABL"), names.index("MC_AST_CFG", 2))
        event = next(item for item in receipt["ordered_writes"] if item["name"] == "MC_AST_ABL")
        self.assertEqual(event["requested"]["type"], STUDY.MAV_PARAM_TYPE_INT32)


if __name__ == "__main__":
    unittest.main()
