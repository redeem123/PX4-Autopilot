#!/usr/bin/env python3
"""Install one canonical UAV985 rate-controller card and emit a typed receipt."""

import argparse
import json
import os
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPOSITORY_ROOT / "Tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import uav985_rate_control_study as study


INTEGER_FORMATS = {
    study.MAV_PARAM_TYPE_UINT8: ">xxxB",
    study.MAV_PARAM_TYPE_INT8: ">xxxb",
    study.MAV_PARAM_TYPE_UINT16: ">xxH",
    study.MAV_PARAM_TYPE_INT16: ">xxh",
    study.MAV_PARAM_TYPE_UINT32: ">I",
    study.MAV_PARAM_TYPE_INT32: ">i",
}


class InstallationError(RuntimeError):
    """A fail-closed installation or verification failure."""

    def __init__(self, stage, message):
        super().__init__(message)
        self.stage = stage


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parameter_name(message):
    name = message.param_id
    if isinstance(name, bytes):
        name = name.decode("ascii")
    return name.rstrip("\x00")


def decode_parameter_value(value, param_type):
    param_type = int(param_type)
    if param_type == study.MAV_PARAM_TYPE_REAL32:
        return struct.unpack(">f", struct.pack(">f", float(value)))[0]
    if param_type not in INTEGER_FORMATS:
        raise ValueError(f"unsupported MAVLink parameter type {param_type}")
    return struct.unpack(INTEGER_FORMATS[param_type], struct.pack(">f", float(value)))[0]


def encode_parameter_value(value, param_type):
    param_type = int(param_type)
    if param_type == study.MAV_PARAM_TYPE_REAL32:
        return struct.unpack(">f", struct.pack(">f", float(value)))[0]
    if param_type not in INTEGER_FORMATS:
        raise ValueError(f"unsupported MAVLink parameter type {param_type}")
    return struct.unpack(">f", struct.pack(INTEGER_FORMATS[param_type], int(value)))[0]


def message_parameter_entry(message):
    return study.normalize_parameter_entry({
        "value": decode_parameter_value(message.param_value, int(message.param_type)),
        "type": int(message.param_type),
    })


def snapshot_record(parameters, **metadata):
    normalized = study.normalize_parameter_snapshot(parameters)
    record = {
        "parameters": normalized,
        "sha256": study.parameter_snapshot_sha256(normalized),
    }
    record.update(metadata)
    return record


def target_subset(full_snapshot, names):
    missing = sorted(set(names) - set(full_snapshot))
    if missing:
        raise InstallationError("parameter_download", f"target parameters missing: {', '.join(missing)}")
    return {name: full_snapshot[name] for name in sorted(names)}


def canonical_identity(target):
    return {
        "study_id": target["study_id"],
        "study_definition_sha256": target["study_definition_sha256"],
        "card_id": target["card"]["card_id"],
        "card_sha256": target["card"]["card_sha256"],
        "protocol_id": target["protocol"]["protocol_id"],
        "protocol_sha256": target["protocol"]["protocol_sha256"],
        "shared_policy_id": target["shared_platform_policy"]["policy_id"],
        "shared_policy_sha256": target["shared_platform_policy"]["policy_sha256"],
        "parameter_type_policy_id": target["parameter_type_policy"]["policy_id"],
        "parameter_type_policy_sha256": target["parameter_type_policy"]["policy_sha256"],
        "expected_parameter_sha256": target["expected_parameter_sha256"],
    }


def initial_receipt(target, invocation):
    return {
        "schema_id": study.INSTALLATION_RECEIPT_SCHEMA_ID,
        "schema_version": study.INSTALLATION_RECEIPT_SCHEMA_VERSION,
        "receipt_id": invocation["receipt_id"],
        "receipt_sha256": "",
        "started_at_utc": utc_now(),
        "completed_at_utc": None,
        "status": "inspecting",
        "invocation": invocation,
        "canonical": canonical_identity(target),
        "vehicle": {},
        "authorization": target["authorization"],
        "authority_audit": target["authority_audit"],
        "snapshots": {
            "full_before": None,
            "target_before": None,
            "expected": snapshot_record(target["expected_parameters"]),
            "acknowledged": None,
            "immediate_readback": None,
            "post_reboot_readback": None,
            "full_after": None,
        },
        "full_parameter_before_sha256": None,
        "full_parameter_after_sha256": None,
        "post_reboot_readback_sha256": None,
        "write_plan": target["write_plan"],
        "ordered_writes": [],
        "containment_attempts": [],
        "reboot": {
            "requested": bool(invocation["reboot"]),
            "reason": None,
            "command": None,
            "command_parameters": None,
            "ack": None,
            "pre_boot_evidence": None,
            "post_boot_evidence": None,
            "positive_new_boot_evidence": [],
            "proof_passed": False,
        },
        "installation_integrity": {
            "status": "not_applied",
            "exact_types_passed": False,
            "exact_acknowledgments_passed": False,
            "immediate_readback_passed": False,
            "new_boot_proof_passed": False,
            "post_reboot_readback_passed": False,
            "full_parameter_downloads_complete": False,
            "limitations": [],
            "reasons": [],
        },
        "failure": None,
    }


class ReceiptJournal:
    def __init__(self, path, receipt, replace_existing=False):
        self.path = Path(path) if path is not None else None
        self.receipt = receipt
        if self.path is not None and self.path.exists() and not replace_existing:
            raise FileExistsError(f"refusing to overwrite receipt {self.path}")
        self.checkpoint()

    def checkpoint(self):
        self.receipt["receipt_sha256"] = study.installation_receipt_sha256(self.receipt)
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps(self.receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)

    def fail(self, stage, error):
        self.receipt["status"] = "failed"
        self.receipt["completed_at_utc"] = utc_now()
        self.receipt["installation_integrity"]["status"] = "failed"
        self.receipt["installation_integrity"]["reasons"].append(str(error))
        self.receipt["failure"] = {
            "stage": stage,
            "exception_type": type(error).__name__,
            "message": str(error),
            "last_completed_write_sequence": (
                self.receipt["ordered_writes"][-1]["sequence"]
                if self.receipt["ordered_writes"] else None
            ),
        }
        self.checkpoint()
        if not study.partial_installation_receipt_valid(self.receipt):
            raise RuntimeError("failed installation receipt is not structurally valid")


class MavlinkParameterClient:
    def __init__(self, master, mavlink, clock=time.monotonic, sleep=time.sleep):
        self.master = master
        self.mavlink = mavlink
        self.clock = clock
        self.sleep = sleep
        self.last_heartbeat = None

    def wait_for_heartbeat(self, timeout=10.0):
        heartbeat = self.master.wait_heartbeat(timeout=timeout)
        if heartbeat is None:
            raise InstallationError("connect", "timeout waiting for heartbeat")
        self.last_heartbeat = heartbeat
        return heartbeat

    def heartbeat_identity(self, heartbeat):
        return {
            "system_id": int(self.master.target_system),
            "component_id": int(self.master.target_component),
            "heartbeat_type": int(heartbeat.type),
            "heartbeat_autopilot": int(heartbeat.autopilot),
            "system_status": int(heartbeat.system_status),
        }

    def assert_disarmed(self, stage, timeout=3.0):
        heartbeat = self.master.recv_match(type="HEARTBEAT", blocking=True, timeout=timeout)
        if heartbeat is None:
            heartbeat = self.last_heartbeat
        if heartbeat is None:
            raise InstallationError(stage, "no recent heartbeat for disarmed guard")
        self.last_heartbeat = heartbeat
        armed = bool(heartbeat.base_mode & self.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
        guard = {
            "checked_at_monotonic": self.clock(),
            "armed": armed,
            "system_status": int(heartbeat.system_status),
        }
        if armed:
            raise InstallationError(stage, "refusing parameter operation while vehicle is armed")
        return guard

    def _observe_heartbeat(self, message, stage):
        if message is None or message.get_type() != "HEARTBEAT":
            return
        self.last_heartbeat = message
        if message.base_mode & self.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
            raise InstallationError(stage, "vehicle armed during parameter operation")

    def read_parameter(self, name, timeout=3.0, index=-1):
        parameter_id = name.encode("ascii") if name else b""
        self.master.mav.param_request_read_send(
            self.master.target_system,
            self.master.target_component,
            parameter_id,
            index,
        )
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            message = self.master.recv_match(type=["PARAM_VALUE", "HEARTBEAT"], blocking=True, timeout=0.25)
            self._observe_heartbeat(message, "parameter_read")
            if message is not None and message.get_type() == "PARAM_VALUE":
                if (index >= 0 and int(message.param_index) == index) or (name and parameter_name(message) == name):
                    return parameter_name(message), message_parameter_entry(message), message
        label = name if name else f"index {index}"
        raise InstallationError("parameter_read", f"timeout reading {label}")

    def write_parameter_exact(self, name, expected, timeout=3.0):
        expected = study.normalize_parameter_entry(expected)
        self.master.mav.param_set_send(
            self.master.target_system,
            self.master.target_component,
            name.encode("ascii"),
            encode_parameter_value(expected["value"], expected["type"]),
            expected["type"],
        )
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            message = self.master.recv_match(type=["PARAM_VALUE", "HEARTBEAT"], blocking=True, timeout=0.25)
            self._observe_heartbeat(message, "parameter_write")
            if message is None or message.get_type() != "PARAM_VALUE" or parameter_name(message) != name:
                continue
            actual = message_parameter_entry(message)
            if not study.parameter_entries_equal(actual, expected):
                raise InstallationError(
                    "parameter_write",
                    f"{name} acknowledged {actual}, expected {expected}",
                )
            return actual
        raise InstallationError("parameter_write", f"timeout writing {name}")

    def download_all_parameters(self, timeout=12.0, retry_timeout=2.0):
        self.master.mav.param_request_list_send(self.master.target_system, self.master.target_component)
        deadline = self.clock() + timeout
        expected_count = None
        by_index = {}
        names = {}
        duplicate_count = 0
        idle_after_complete = 0
        while self.clock() < deadline:
            message = self.master.recv_match(type=["PARAM_VALUE", "HEARTBEAT"], blocking=True, timeout=0.25)
            self._observe_heartbeat(message, "parameter_download")
            if message is None or message.get_type() != "PARAM_VALUE":
                if expected_count is not None and len(by_index) == expected_count:
                    idle_after_complete += 1
                    if idle_after_complete >= 2:
                        break
                continue
            idle_after_complete = 0
            count = int(message.param_count)
            index = int(message.param_index)
            name = parameter_name(message)
            entry = message_parameter_entry(message)
            if index == 0xFFFF:
                # PARAM_REQUEST_READ responses use UINT16_MAX to mean that the
                # parameter is not part of the active list transfer. A delayed
                # named read can legitimately arrive after PARAM_REQUEST_LIST;
                # ignore it rather than treating it as a corrupt list index.
                continue
            if expected_count is None:
                expected_count = count
            if count != expected_count:
                raise InstallationError("parameter_download", "PARAM_VALUE count changed during download")
            if index < 0 or index >= expected_count:
                raise InstallationError("parameter_download", f"parameter index {index} is outside count {expected_count}")
            if index in by_index:
                previous_name, previous_entry = by_index[index]
                if previous_name != name or not study.parameter_entries_equal(previous_entry, entry):
                    raise InstallationError("parameter_download", f"conflicting duplicate parameter index {index}")
                duplicate_count += 1
            elif name in names:
                raise InstallationError("parameter_download", f"parameter name {name} appears at multiple indices")
            else:
                by_index[index] = (name, entry)
                names[name] = index
        if expected_count is None:
            raise InstallationError("parameter_download", "no PARAM_VALUE messages received")
        retries = 0
        for index in sorted(set(range(expected_count)) - set(by_index)):
            retries += 1
            name, entry, message = self.read_parameter("", timeout=retry_timeout, index=index)
            if int(message.param_count) != expected_count or int(message.param_index) != index:
                raise InstallationError("parameter_download", f"invalid retry response for index {index}")
            if name in names and names[name] != index:
                raise InstallationError("parameter_download", f"parameter name {name} appears at multiple indices")
            by_index[index] = (name, entry)
            names[name] = index
        if len(by_index) != expected_count:
            raise InstallationError("parameter_download", "complete parameter download could not be proven")
        snapshot = {name: entry for _, (name, entry) in sorted(by_index.items())}
        return snapshot_record(
            snapshot,
            download={
                "param_count": expected_count,
                "received_indices": sorted(by_index),
                "duplicate_count": duplicate_count,
                "retry_count": retries,
                "complete": True,
            },
        )

    def request_message(self, message_id, response_type, timeout=3.0):
        command = self.mavlink.MAV_CMD_REQUEST_MESSAGE
        self.master.mav.command_long_send(
            self.master.target_system,
            self.master.target_component,
            command,
            0,
            float(message_id), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            message = self.master.recv_match(type=[response_type, "HEARTBEAT"], blocking=True, timeout=0.25)
            self._observe_heartbeat(message, "request_message")
            if message is not None and message.get_type() == response_type:
                return message
        raise InstallationError("request_message", f"timeout waiting for {response_type}")

    def autopilot_version(self):
        message = self.request_message(self.mavlink.MAVLINK_MSG_ID_AUTOPILOT_VERSION, "AUTOPILOT_VERSION")
        custom = bytes(message.flight_custom_version)
        uid2 = bytes(message.uid2)
        return {
            "capabilities": int(message.capabilities),
            "flight_sw_version": int(message.flight_sw_version),
            "middleware_sw_version": int(message.middleware_sw_version),
            "os_sw_version": int(message.os_sw_version),
            "board_version": int(message.board_version),
            "vendor_id": int(message.vendor_id),
            "product_id": int(message.product_id),
            "uid": int(message.uid),
            "uid2_hex": uid2.hex(),
            "flight_custom_version_hex": custom.hex(),
        }

    def boot_evidence(self):
        try:
            message = self.request_message(self.mavlink.MAVLINK_MSG_ID_SYSTEM_TIME, "SYSTEM_TIME")
        except InstallationError:
            return {"time_boot_ms": None}
        return {"time_boot_ms": int(message.time_boot_ms)}

    def optional_parameter(self, name):
        try:
            _, entry, _ = self.read_parameter(name)
        except (InstallationError, ValueError):
            return None
        return entry

    def reboot(self, timeout=3.0):
        command = self.mavlink.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN
        parameters = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.master.mav.command_long_send(
            self.master.target_system,
            self.master.target_component,
            command,
            0,
            *parameters,
        )
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            message = self.master.recv_match(type=["COMMAND_ACK", "HEARTBEAT"], blocking=True, timeout=0.25)
            self._observe_heartbeat(message, "reboot")
            if message is None or message.get_type() != "COMMAND_ACK" or int(message.command) != command:
                continue
            if int(message.result) != self.mavlink.MAV_RESULT_ACCEPTED:
                raise InstallationError("reboot", f"reboot rejected with MAV_RESULT {message.result}")
            return {
                "command": command,
                "command_parameters": parameters,
                "ack": {"command": int(message.command), "result": int(message.result)},
            }
        raise InstallationError("reboot", "timeout waiting for reboot acknowledgement")


def default_connection_factory(port, baud):
    os.environ.setdefault("MAVLINK20", "1")
    from pymavlink import mavutil
    return mavutil.mavlink_connection(port, baud=baud, autoreconnect=False), mavutil.mavlink


def default_receipt_path(card_id):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(f"{card_id}-{timestamp}-installation-receipt.json")


def make_invocation(args, receipt_path, entrypoint=None):
    installer_path = Path(__file__).resolve()
    wrapper_path = Path(entrypoint).resolve() if entrypoint is not None else None
    firmware_artifact = None
    if args.firmware_artifact is not None:
        artifact = Path(args.firmware_artifact).resolve()
        firmware_artifact = {"path": str(artifact), "sha256": study.file_sha256(artifact)}
    return {
        "receipt_id": f"{args.card}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "entrypoint": str(wrapper_path or installer_path),
        "wrapper_sha256": study.file_sha256(wrapper_path) if wrapper_path is not None else None,
        "installer_sha256": study.file_sha256(installer_path),
        "argv": list(getattr(args, "argv", [])),
        "port": args.port,
        "baud": int(args.baud),
        "apply": bool(args.apply),
        "reboot": bool(args.reboot),
        "receipt_path": str(receipt_path) if receipt_path is not None else None,
        "local_firmware_artifact": firmware_artifact,
    }


def _verify_expected_types(before, expected):
    for name, expected_entry in expected.items():
        if name not in before:
            raise InstallationError("preflight_types", f"parameter {name} is missing")
        if before[name]["type"] != expected_entry["type"]:
            raise InstallationError(
                "preflight_types",
                f"{name} has MAVLink type {before[name]['type']}, expected {expected_entry['type']}",
            )


def _fresh_boot_proofs(pre_boot, post_boot, device_cycle_observed=False):
    proofs = []
    pre_time = pre_boot.get("time_boot_ms")
    post_time = post_boot.get("time_boot_ms")
    if pre_time is not None and post_time is not None and post_time + 1000 < pre_time:
        proofs.append({"kind": "time_boot_ms_reset", "before": pre_time, "after": post_time})
    if device_cycle_observed:
        proofs.append({"kind": "transport_device_cycle"})
    return proofs


def _attempt_containment(client, target, receipt):
    if int(target["card"]["controller_type"]) not in (2, 3):
        return
    cfg_name = "MC_MSMC_CFG" if int(target["card"]["controller_type"]) == 2 else "MC_AST_CFG"
    attempt = {"started_at_utc": utc_now(), "writes": [], "completed": False}
    receipt["containment_attempts"].append(attempt)
    try:
        client.assert_disarmed("containment")
        for name in ("MC_RATE_CTRL_T", cfg_name):
            expected = study.normalize_parameter_entry({"value": 0, "type": study.MAV_PARAM_TYPE_INT32})
            actual = client.write_parameter_exact(name, expected)
            attempt["writes"].append({"name": name, "acknowledged": actual})
        attempt["completed"] = True
    except Exception as error:
        attempt["error"] = str(error)


def run_installation(args, connection_factory=default_connection_factory, entrypoint=None,
                     clock=time.monotonic, sleep=time.sleep, device_cycle_observer=None):
    document = study.load_study_definition(args.study_definition)
    target = study.resolve_installation_target(
        args.card,
        args.protocol,
        document,
        bench_locked=args.bench_locked,
    )
    receipt_path = Path(args.receipt) if args.receipt is not None else (default_receipt_path(args.card) if args.apply else None)
    invocation = make_invocation(args, receipt_path, entrypoint)
    receipt = initial_receipt(target, invocation)
    journal = ReceiptJournal(receipt_path, receipt)
    client = None
    try:
        if args.apply and not target["authorization"]["installation_authorized"]:
            raise InstallationError("authorization", "; ".join(target["authorization"]["reasons"]))
        if args.reboot and not args.apply:
            raise InstallationError("arguments", "--reboot requires --apply")
        master, mavlink = connection_factory(args.port, args.baud)
        client = MavlinkParameterClient(master, mavlink, clock=clock, sleep=sleep)
        heartbeat = client.wait_for_heartbeat()
        initial_guard = client.assert_disarmed("initial_disarmed_guard")
        identity = client.heartbeat_identity(heartbeat)
        version = client.autopilot_version()
        identity["autopilot_version"] = version
        identity["board_identity"] = {
            name: version[name]
            for name in ("board_version", "vendor_id", "product_id", "uid", "uid2_hex")
        }
        identity["firmware_reported_revision"] = {
            "source": "AUTOPILOT_VERSION.flight_custom_version",
            "raw_hex": version["flight_custom_version_hex"],
        }
        identity["initial_disarmed_guard"] = initial_guard
        identity["local_firmware_artifact"] = invocation["local_firmware_artifact"]
        identity["sys_autostart"] = client.optional_parameter("SYS_AUTOSTART")
        receipt["vehicle"] = identity
        journal.checkpoint()

        full_before = client.download_all_parameters()
        receipt["snapshots"]["full_before"] = full_before
        receipt["full_parameter_before_sha256"] = full_before["sha256"]
        receipt["installation_integrity"]["full_parameter_downloads_complete"] = True
        journal.checkpoint()

        expected = target["expected_parameters"]
        before_parameters = full_before["parameters"]
        _verify_expected_types(before_parameters, expected)
        receipt["snapshots"]["target_before"] = snapshot_record(target_subset(before_parameters, expected))
        receipt["installation_integrity"]["exact_types_passed"] = True
        journal.checkpoint()

        if not args.apply:
            receipt["status"] = "inspected"
            receipt["completed_at_utc"] = utc_now()
            receipt["snapshots"]["full_after"] = full_before
            receipt["full_parameter_after_sha256"] = full_before["sha256"]
            receipt["installation_integrity"]["status"] = "not_applied"
            receipt["installation_integrity"]["full_parameter_downloads_complete"] = True
            journal.checkpoint()
            return receipt

        receipt["installation_integrity"]["status"] = "incomplete"
        acknowledged = {}
        current_phase = None
        for planned in target["write_plan"]:
            if planned["phase"] != current_phase:
                guard = client.assert_disarmed(planned["phase"])
                current_phase = planned["phase"]
            else:
                guard = client.assert_disarmed(planned["phase"])
            started = clock()
            actual = client.write_parameter_exact(planned["name"], planned["expected"])
            event = {
                "sequence": planned["sequence"],
                "phase": planned["phase"],
                "name": planned["name"],
                "requested": planned["expected"],
                "acknowledged": actual,
                "started_monotonic": started,
                "completed_monotonic": clock(),
                "disarmed_guard": guard,
            }
            receipt["ordered_writes"].append(event)
            acknowledged[planned["name"]] = actual
            journal.checkpoint()
        receipt["snapshots"]["acknowledged"] = snapshot_record(acknowledged)
        receipt["installation_integrity"]["exact_acknowledgments_passed"] = True

        immediate = {}
        for name, expected_entry in expected.items():
            _, actual, _ = client.read_parameter(name)
            if not study.parameter_entries_equal(actual, expected_entry):
                raise InstallationError("immediate_readback", f"{name} immediate readback mismatch")
            immediate[name] = actual
        receipt["snapshots"]["immediate_readback"] = snapshot_record(immediate)
        receipt["installation_integrity"]["immediate_readback_passed"] = True
        journal.checkpoint()

        if not args.reboot:
            full_after = client.download_all_parameters()
            receipt["snapshots"]["full_after"] = full_after
            receipt["full_parameter_after_sha256"] = full_after["sha256"]
            receipt["status"] = "applied_unproven"
            receipt["completed_at_utc"] = utc_now()
            receipt["installation_integrity"]["status"] = "applied_unproven"
            receipt["installation_integrity"]["full_parameter_downloads_complete"] = True
            receipt["installation_integrity"]["limitations"].append(
                "no reboot/new-boot proof/post-reboot readback was requested"
            )
            journal.checkpoint()
            return receipt

        reboot_names = set(target["parameter_type_policy"]["reboot_required"])
        changed_reboot_names = [
            name for name in reboot_names
            if name in expected and not study.parameter_entries_equal(before_parameters[name], expected[name])
        ]
        receipt["reboot"]["reason"] = (
            "changed reboot-required parameters: " + ", ".join(sorted(changed_reboot_names))
            if changed_reboot_names else "explicit post-installation verification reboot"
        )
        receipt["reboot"]["pre_boot_evidence"] = client.boot_evidence()
        client.assert_disarmed("reboot")
        receipt["reboot"].update(client.reboot())
        journal.checkpoint()

        device_cycle_observed = bool(device_cycle_observer(args.port)) if device_cycle_observer is not None else False
        master, mavlink = connection_factory(args.port, args.baud)
        post_client = MavlinkParameterClient(master, mavlink, clock=clock, sleep=sleep)
        post_heartbeat = post_client.wait_for_heartbeat()
        post_client.assert_disarmed("post_reboot_disarmed_guard")
        post_identity = post_client.heartbeat_identity(post_heartbeat)
        for field in ("system_id", "component_id", "heartbeat_type", "heartbeat_autopilot"):
            if post_identity[field] != identity[field]:
                raise InstallationError("post_reboot_identity", f"vehicle identity changed: {field}")
        post_version = post_client.autopilot_version()
        for field in ("board_version", "vendor_id", "product_id", "uid", "uid2_hex"):
            if post_version[field] != version[field]:
                raise InstallationError("post_reboot_identity", f"vehicle board identity changed: {field}")
        if post_version["flight_custom_version_hex"] != version["flight_custom_version_hex"]:
            raise InstallationError("post_reboot_identity", "firmware-reported revision changed")
        receipt["vehicle"]["post_reboot_identity"] = {
            **post_identity,
            "board_identity": {
                name: post_version[name]
                for name in ("board_version", "vendor_id", "product_id", "uid", "uid2_hex")
            },
            "firmware_reported_revision": post_version["flight_custom_version_hex"],
        }
        client = post_client
        post_boot = post_client.boot_evidence()
        receipt["reboot"]["post_boot_evidence"] = post_boot
        proofs = _fresh_boot_proofs(receipt["reboot"]["pre_boot_evidence"], post_boot, device_cycle_observed)
        receipt["reboot"]["positive_new_boot_evidence"] = proofs
        receipt["reboot"]["proof_passed"] = bool(proofs)
        if not proofs:
            raise InstallationError("post_reboot_proof", "heartbeat returned without positive new-boot proof")
        receipt["installation_integrity"]["new_boot_proof_passed"] = True

        full_after = post_client.download_all_parameters()
        after_parameters = full_after["parameters"]
        post_target = target_subset(after_parameters, expected)
        for name, expected_entry in expected.items():
            if not study.parameter_entries_equal(post_target[name], expected_entry):
                raise InstallationError("post_reboot_readback", f"{name} post-reboot readback mismatch")
        receipt["snapshots"]["post_reboot_readback"] = snapshot_record(post_target)
        receipt["snapshots"]["full_after"] = full_after
        receipt["full_parameter_after_sha256"] = full_after["sha256"]
        receipt["post_reboot_readback_sha256"] = receipt["snapshots"]["post_reboot_readback"]["sha256"]
        receipt["installation_integrity"].update({
            "status": "passed",
            "post_reboot_readback_passed": True,
            "full_parameter_downloads_complete": True,
        })
        receipt["status"] = "passed"
        receipt["completed_at_utc"] = utc_now()
        journal.checkpoint()
        study.validate_installation_receipt(receipt, document=document, require_passed=True)
        return receipt
    except Exception as error:
        if client is not None and args.apply:
            _attempt_containment(client, target, receipt)
        stage = getattr(error, "stage", "unexpected")
        journal.fail(stage, error)
        raise


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port")
    parser.add_argument("--card", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--reboot", action="store_true")
    parser.add_argument("--bench-locked", action="store_true")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--firmware-artifact", type=Path)
    parser.add_argument("--study-definition", type=Path, default=study.DEFAULT_STUDY_PATH)
    return parser


def main(argv=None, entrypoint=None, connection_factory=default_connection_factory):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.argv = list(sys.argv[1:] if argv is None else argv)
    try:
        receipt = run_installation(args, connection_factory=connection_factory, entrypoint=entrypoint)
    except (InstallationError, study.StudyDefinitionError, OSError, ValueError) as error:
        parser.exit(1, f"ERROR: {error}\n")
    print(json.dumps({
        "status": receipt["status"],
        "receipt": receipt["invocation"]["receipt_path"],
        "card_id": receipt["canonical"]["card_id"],
        "card_sha256": receipt["canonical"]["card_sha256"],
    }, sort_keys=True))
    return receipt


if __name__ == "__main__":
    main()
