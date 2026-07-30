#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "Tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import uav985_rate_control_study as study


BUILD_DIR = ROOT / "build/px4_sitl_default"
ROOTFS = BUILD_DIR / "rootfs"
LOG_ROOT = ROOTFS / "log"
OUTPUT_DIR = ROOT / "tmp_mpc_logs"
CAMPAIGN_INPUT_SCHEMA_ID = "uav985-rate-control-campaign-input"
CAMPAIGN_INPUT_SCHEMA_VERSION = 1
PRIMARY_CONTROLLERS = (0, 2, 3)
DEFAULT_PROTOCOL_ID = "primary-native-v1"
DEFAULT_SCHEDULE_SEED = 98500
ACCEPTANCE_LOG_PROFILE = study.resolve_logging_profile()["SDLOG_PROFILE"]


@dataclass(frozen=True)
class GridConfig:
    move_s: float
    hold_s: float
    accel_scale: float

    @property
    def tag(self):
        return (
            f"m{self.move_s:.1f}_h{self.hold_s:.1f}_aff{self.accel_scale:.2f}"
            .replace(".", "p")
        )


def parse_config(value):
    parts = value.split(",")

    if len(parts) != 3:
        raise argparse.ArgumentTypeError("config must be move,hold,accel_scale")

    return GridConfig(*(float(part) for part in parts))


def latest_ulog(start_time):
    candidates = [
        path for path in LOG_ROOT.glob("**/*.ulg")
        if path.stat().st_mtime >= start_time
    ]

    if not candidates:
        raise RuntimeError("no new ULog found")

    return max(candidates, key=lambda path: path.stat().st_mtime)


def copy_closed_ulog(source, destination):
    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        raise FileExistsError(
            f"refusing to overwrite existing ULog: {destination}"
        )

    digest = hashlib.sha256()
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp",
        dir=destination.parent,
    )

    try:
        with source.open("rb") as input_stream, os.fdopen(
            descriptor, "wb"
        ) as output_stream:
            for chunk in iter(
                lambda: input_stream.read(1024 * 1024), b""
            ):
                output_stream.write(chunk)
                digest.update(chunk)
            output_stream.flush()
            os.fsync(output_stream.fileno())
        os.link(temporary_name, destination)
    finally:
        Path(temporary_name).unlink(missing_ok=True)

    return digest.hexdigest()


def write_immutable_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing metadata: {path}"
        )

    serialized = json.dumps(
        payload, allow_nan=False, indent=2, sort_keys=True
    ) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )

    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def resolve_controller_card(controller, protocol_id=DEFAULT_PROTOCOL_ID,
                            document=None):
    document = study.load_study_definition() if document is None else document
    protocol = study.resolve_protocol(protocol_id, document)
    cards = [
        study.resolve_card(card_id, document, protocol_id)
        for card_id in protocol["card_ids"]
    ]
    matches = [
        card for card in cards
        if int(card["controller_type"]) == int(controller)
    ]

    if len(matches) != 1:
        raise ValueError(
            f"protocol {protocol_id} does not define exactly one card "
            f"for controller {controller}"
        )

    return matches[0]


def canonical_launch_context(controller, protocol_id=DEFAULT_PROTOCOL_ID,
                             document=None):
    document = study.load_study_definition() if document is None else document
    card = resolve_controller_card(controller, protocol_id, document)
    target = study.resolve_installation_target(
        card["card_id"], protocol_id, document
    )
    parameters = {
        name: entry["value"]
        for name, entry in target["expected_parameters"].items()
    }
    return {
        "protocol": target["protocol"],
        "card": target["card"],
        "shared_platform_policy": target["shared_platform_policy"],
        "study_definition_sha256": target["study_definition_sha256"],
        "expected_parameter_sha256": target["expected_parameter_sha256"],
        "parameters": parameters,
    }


def launch_context(controller, protocol_id=DEFAULT_PROTOCOL_ID,
                   document=None):
    if int(controller) in PRIMARY_CONTROLLERS:
        return canonical_launch_context(
            controller, protocol_id, document
        )

    if int(controller) != 1:
        raise ValueError(f"unsupported controller {controller}")

    return {
        "protocol": {
            "protocol_id": "legacy-development",
            "protocol_sha256": None,
        },
        "card": {"card_id": None, "card_sha256": None},
        "shared_platform_policy": {
            "policy_id": None,
            "policy_sha256": None,
        },
        "study_definition_sha256": None,
        "expected_parameter_sha256": None,
        "parameters": {
            "MC_RATE_CTRL_T": 1,
            "SDLOG_PROFILE": ACCEPTANCE_LOG_PROFILE,
        },
    }


def default_sitl_parameter_overrides(controller,
                                     protocol_id=DEFAULT_PROTOCOL_ID,
                                     document=None):
    return launch_context(
        controller, protocol_id, document
    )["parameters"]


def effective_parameter_overrides(controller, explicit_overrides=None,
                                  protocol_id=DEFAULT_PROTOCOL_ID,
                                  document=None):
    overrides = default_sitl_parameter_overrides(
        controller, protocol_id, document
    )
    overrides.update(explicit_overrides or {})
    return overrides


def remove_persistent_params():
    for name in ("parameters.bson", "parameters_backup.bson"):
        path = ROOTFS / name

        if path.exists():
            path.unlink()


def stop_process_group(process):
    if process.poll() is None:
        try:
            if process.stdin:
                process.stdin.write("shutdown\n")
                process.stdin.flush()
            process.wait(timeout=20)

        except (BrokenPipeError, subprocess.TimeoutExpired):
            pass

    # Gazebo can outlive the make/PX4 process while remaining in its process
    # group, so clean the group even after the foreground process exits.
    for sig, delay in ((signal.SIGTERM, 2.0), (signal.SIGKILL, 0.5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return

        time.sleep(delay)

    if process.poll() is None:
        process.wait(timeout=5)


def run_command(command, **kwargs):
    completed = subprocess.run(command, cwd=ROOT, text=True, **kwargs)

    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed with {completed.returncode}: "
            f"{' '.join(command)}"
        )

    return completed


def git_revision():
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    if completed.returncode != 0:
        raise RuntimeError("unable to resolve the current Git revision")

    return completed.stdout.strip()


def git_context():
    completed = subprocess.run(
        ["git", "status", "--short"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    if completed.returncode != 0:
        raise RuntimeError("unable to resolve the current Git status")

    status = completed.stdout.strip()
    return {
        "git_sha": git_revision(),
        "git_tree_clean": not bool(status),
        "git_status_short": status.splitlines() if status else [],
    }


def firmware_artifact_context(path=None):
    path = BUILD_DIR / "bin/px4" if path is None else Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"SITL firmware artifact is unavailable: {path}"
        )

    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": study.file_sha256(path),
    }


def run_one(config, args):
    remove_persistent_params()
    start_time = time.time()
    document = getattr(args, "study_document", None)
    protocol_id = getattr(args, "protocol", DEFAULT_PROTOCOL_ID)
    launch = launch_context(
        args.controller, protocol_id, document
    )

    env = os.environ.copy()
    env["PX4_GZ_HEADLESS"] = "1"
    env["PX4_PARAM_MC_RATE_CTRL_T"] = str(args.controller)
    parameter_overrides = effective_parameter_overrides(
        args.controller,
        getattr(args, "parameter_overrides", {}),
        protocol_id,
        document,
    )

    for name, value in parameter_overrides.items():
        env[f"PX4_PARAM_{name}"] = str(value)

    print(f"\n== start target={args.sitl_target} controller={args.controller} {config.tag}", flush=True)
    print("parameter_overrides:", flush=True)

    for name, value in sorted(parameter_overrides.items()):
        print(f"  {name}={value}", flush=True)

    sitl = subprocess.Popen(
        ["make", "px4_sitl", args.sitl_target],
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )

    flight_error = None

    try:
        time.sleep(args.startup_wait)
        flight_command = [
            sys.executable,
            "tmp_mpc_logs/offboard_square_smooth.py",
            "--connection",
            args.connection,
            "--takeoff-hold",
            str(args.takeoff_hold),
            "--move",
            str(config.move_s),
            "--hold",
            str(config.hold_s),
            "--side",
            str(args.side),
            "--altitude",
            str(args.altitude),
            "--accel-ff",
            "--accel-scale",
            str(config.accel_scale),
            "--yaw-step-deg",
            str(args.yaw_step_deg),
            "--yaw-hold",
            str(args.yaw_hold),
            "--sitl-ok",
            "--expected-controller",
            str(args.controller),
        ]
        run_command(flight_command, check=True)

    except Exception as error:
        flight_error = error

    finally:
        stop_process_group(sitl)

    destination = None

    try:
        source_log = latest_ulog(start_time)
        model_tag = args.sitl_target.removeprefix("gz_")
        output_dir = Path(getattr(args, "output_dir", OUTPUT_DIR))
        run_id = getattr(args, "run_id", None)
        if run_id is None:
            run_id = (
                f"{model_tag}-ctrl{args.controller}-grid-"
                f"{config.tag}-{source_log.stem}"
            )
        destination = output_dir / f"{run_id}.ulg"
        ulog_sha256 = copy_closed_ulog(source_log, destination)
        print(
            f"log={destination} sha256={ulog_sha256}",
            flush=True,
        )

    except RuntimeError:
        if flight_error is None:
            raise

    if flight_error is not None:
        raise flight_error

    if getattr(args, "analyze", True):
        analyze_command = [
            sys.executable,
            "tmp_mpc_logs/analyze_offboard_square.py",
            "--compact",
            "--takeoff-hold",
            str(args.takeoff_hold),
            "--move",
            str(config.move_s),
            "--hold",
            str(config.hold_s),
            "--side",
            str(args.side),
            "--altitude",
            str(args.altitude),
            "--yaw-step-deg",
            str(args.yaw_step_deg),
            "--yaw-hold",
            str(args.yaw_hold),
            str(destination),
        ]
        run_command(analyze_command, check=True)

    firmware = firmware_artifact_context()
    metadata = {
        "run_id": run_id,
        "controller_type": int(args.controller),
        "protocol_id": launch["protocol"]["protocol_id"],
        "protocol_sha256": launch["protocol"]["protocol_sha256"],
        "card_id": launch["card"]["card_id"],
        "card_sha256": launch["card"]["card_sha256"],
        "shared_platform_policy_id": launch[
            "shared_platform_policy"
        ]["policy_id"],
        "shared_platform_policy_sha256": launch[
            "shared_platform_policy"
        ]["policy_sha256"],
        "study_definition_sha256": launch[
            "study_definition_sha256"
        ],
        "expected_parameter_sha256": launch[
            "expected_parameter_sha256"
        ],
        "git_sha": git_revision(),
        "firmware_artifact_path": firmware["path"],
        "firmware_artifact_sha256": firmware["sha256"],
        "sitl_target": args.sitl_target,
        "ulog_path": destination.name,
        "ulog_sha256": ulog_sha256,
    }

    if getattr(args, "return_metadata", False):
        return metadata

    return destination


def canonical_grid_config(protocol, document):
    scenario = study.resolve_scenario(protocol["scenario_id"], document)
    requirements = scenario["requirements"]
    return GridConfig(
        float(requirements["move_s"]),
        float(requirements["hold_s"]),
        0.75,
    )


def canonical_scenario_args(args, protocol, document):
    scenario = study.resolve_scenario(protocol["scenario_id"], document)
    requirements = scenario["requirements"]
    args.takeoff_hold = float(requirements["takeoff_hold_s"])
    args.side = float(requirements["side_m"])
    args.altitude = float(requirements["altitude_m"])
    args.yaw_step_deg = float(requirements["yaw_step_deg"])
    args.yaw_hold = float(requirements["yaw_hold_s"])
    return canonical_grid_config(protocol, document)


def campaign_attempt_plan(schedule, session_id, plan=None):
    if plan is None:
        return [
            {
                "schedule_block_id": block["block_id"],
                "attempt_id": f"{session_id}-{block['block_id']}-attempt-001",
                "exclusion_reason": None,
                "exclusion_evidence": None,
                "replacement_for": None,
            }
            for block in schedule
        ]

    if not isinstance(plan, list) or not plan:
        raise ValueError("attempt plan must be a nonempty JSON list")

    required = {"schedule_block_id", "attempt_id"}
    block_ids = {block["block_id"] for block in schedule}
    attempt_ids = set()
    normalized = []

    for index, item in enumerate(plan):
        if not isinstance(item, dict) or not required <= set(item):
            raise ValueError(f"attempt plan entry {index} is incomplete")
        if item["schedule_block_id"] not in block_ids:
            raise ValueError(
                f"attempt plan entry {index} references an unknown block"
            )
        if item["attempt_id"] in attempt_ids:
            raise ValueError(
                f"attempt plan entry {index} reuses an attempt ID"
            )
        attempt_ids.add(item["attempt_id"])
        normalized.append({
            "schedule_block_id": item["schedule_block_id"],
            "attempt_id": item["attempt_id"],
            "exclusion_reason": item.get("exclusion_reason"),
            "exclusion_evidence": item.get("exclusion_evidence"),
            "replacement_for": item.get("replacement_for"),
        })

    for item in normalized:
        replacement_for = item["replacement_for"]
        if replacement_for is not None and replacement_for not in attempt_ids:
            raise ValueError(
                f"attempt {item['attempt_id']} replaces an unknown attempt"
            )

    return normalized


def validate_campaign_attempt_plan(attempts, document):
    by_id = {item["attempt_id"]: item for item in attempts}
    replacement_counts = {}

    for item in attempts:
        reason = item["exclusion_reason"]
        evidence = item["exclusion_evidence"]
        replacement_for = item["replacement_for"]

        if reason is not None:
            if reason not in document["exclusions"]["external_only"]:
                raise ValueError(
                    f"attempt {item['attempt_id']} has an unapproved "
                    "exclusion reason"
                )
            if not evidence:
                raise ValueError(
                    f"attempt {item['attempt_id']} exclusion lacks evidence"
                )
            if replacement_for is not None:
                raise ValueError(
                    f"excluded attempt {item['attempt_id']} cannot be a "
                    "replacement"
                )

        elif evidence is not None:
            raise ValueError(
                f"attempt {item['attempt_id']} has exclusion evidence "
                "without a reason"
            )

        if replacement_for is not None:
            original = by_id[replacement_for]
            if original["exclusion_reason"] is None:
                raise ValueError(
                    f"attempt {item['attempt_id']} replaces a nonexcluded "
                    "attempt"
                )
            if original["schedule_block_id"] != item["schedule_block_id"]:
                raise ValueError(
                    f"attempt {item['attempt_id']} does not preserve its "
                    "schedule block"
                )
            replacement_counts[replacement_for] = (
                replacement_counts.get(replacement_for, 0) + 1
            )

    for item in attempts:
        if item["exclusion_reason"] is not None and replacement_counts.get(
            item["attempt_id"], 0
        ) != 1:
            raise ValueError(
                f"excluded attempt {item['attempt_id']} requires exactly "
                "one replacement"
            )

    included_by_block = {}
    for item in attempts:
        if item["exclusion_reason"] is None:
            included_by_block.setdefault(
                item["schedule_block_id"], []
            ).append(item["attempt_id"])

    duplicates = {
        block_id: attempt_ids
        for block_id, attempt_ids in included_by_block.items()
        if len(attempt_ids) != 1
    }
    if duplicates:
        raise ValueError(
            "every schedule block requires exactly one included attempt"
        )

    return True


def campaign_input_payload(args, document, protocol, schedule, records,
                           git=None, firmware=None):
    git = git_context() if git is None else git
    firmware = (
        firmware_artifact_context() if firmware is None else firmware
    )
    payload = {
        "schema_id": CAMPAIGN_INPUT_SCHEMA_ID,
        "schema_version": CAMPAIGN_INPUT_SCHEMA_VERSION,
        "study_id": document["study_id"],
        "study_definition_sha256": study.object_sha256(document),
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol["protocol_sha256"],
        "evidence_class": args.evidence_class,
        "session_id": args.session_id,
        "block_count": args.block_count,
        "schedule_seed": args.schedule_seed,
        "schedule": schedule,
        "firmware_context": {
            **git,
            "firmware_artifact_path": firmware["path"],
            "firmware_artifact_sha256": firmware["sha256"],
            "source_bundle_sha256": study.study_source_bundle_sha256(
                document, ROOT
            ),
            "sitl_target": args.sitl_target,
        },
        "records": records,
    }
    payload["campaign_input_sha256"] = study.object_sha256(payload)
    return payload


def run_campaign(args, document):
    protocol = study.resolve_protocol(args.protocol, document)
    if args.evidence_class == "confirmatory":
        raise ValueError(
            "live confirmatory collection is disabled until a qualified "
            "freeze is available"
        )
    if (
        args.evidence_class in ("pilot", "confirmatory")
        and args.source_evidence_class != args.evidence_class
    ):
        raise ValueError(
            "pilot and confirmatory campaign records must use the same "
            "source evidence class"
        )
    study.classify_evidence(
        args.evidence_class, args.source_evidence_class, legacy=False
    )
    if not protocol["free_flight"]:
        raise ValueError(
            "the SITL campaign launcher requires a free-flight protocol"
        )

    cards = [
        study.resolve_card(card_id, document, protocol["protocol_id"])
        for card_id in protocol["card_ids"]
    ]
    if sorted(int(card["controller_type"]) for card in cards) != list(
        PRIMARY_CONTROLLERS
    ):
        raise ValueError(
            "the SITL campaign protocol must define Mode 0, Mode 2, "
            "and Mode 3 exactly once"
        )

    config = canonical_scenario_args(args, protocol, document)
    schedule = study.balanced_three_arm_schedule(
        args.block_count, args.schedule_seed
    )
    plan_data = None
    if args.attempt_plan is not None:
        plan_data = json.loads(
            args.attempt_plan.read_text(encoding="utf-8")
        )
    attempts = campaign_attempt_plan(schedule, args.session_id, plan_data)
    validate_campaign_attempt_plan(attempts, document)
    blocks = {block["block_id"]: block for block in schedule}
    output_root = args.campaign_input.parent / args.session_id
    records = []

    for attempt in attempts:
        block = blocks[attempt["schedule_block_id"]]
        for period, controller in enumerate(block["controller_order"]):
            run_id = f"{attempt['attempt_id']}-period-{period + 1:02d}-ctrl-{controller}"
            run_args = argparse.Namespace(**vars(args))
            run_args.controller = controller
            run_args.protocol = protocol["protocol_id"]
            run_args.study_document = document
            run_args.parameter_overrides = {}
            run_args.output_dir = output_root
            run_args.run_id = run_id
            run_args.return_metadata = True
            run_args.analyze = False
            metadata = run_one(config, run_args)
            record = {
                "session_id": args.session_id,
                "schedule_block_id": block["block_id"],
                "actual_block_id": attempt["attempt_id"],
                "attempt_id": attempt["attempt_id"],
                "run_id": run_id,
                "period": period,
                "controller_type": controller,
                "path": str(
                    (output_root / metadata["ulog_path"]).relative_to(
                        args.campaign_input.parent
                    )
                ),
                "source_evidence_class": args.source_evidence_class,
                "legacy": False,
                "replacement_for": attempt["replacement_for"],
                "exclusion_reason": attempt["exclusion_reason"],
                "exclusion_evidence": attempt["exclusion_evidence"],
                "card_id": metadata["card_id"],
                "card_sha256": metadata["card_sha256"],
                "study_definition_sha256": metadata[
                    "study_definition_sha256"
                ],
                "firmware_git_sha": metadata["git_sha"],
                "firmware_artifact_sha256": metadata[
                    "firmware_artifact_sha256"
                ],
                "ulog_sha256": metadata["ulog_sha256"],
            }
            records.append(record)
            write_immutable_json(
                output_root / f"{run_id}.json", record
            )

    payload = campaign_input_payload(
        args, document, protocol, schedule, records
    )
    write_immutable_json(args.campaign_input, payload)
    print(
        f"campaign_input={args.campaign_input} "
        f"sha256={payload['campaign_input_sha256']}",
        flush=True,
    )
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        action="append",
        type=parse_config,
        help="move,hold,accel_scale. Can be repeated.",
    )
    parser.add_argument("--connection", default="udp:127.0.0.1:14540")
    parser.add_argument("--takeoff-hold", type=float, default=8.0)
    parser.add_argument("--side", type=float, default=0.6)
    parser.add_argument("--altitude", type=float, default=2.0)
    parser.add_argument("--yaw-step-deg", type=float, default=0.0)
    parser.add_argument("--yaw-hold", type=float, default=3.0)
    parser.add_argument("--startup-wait", type=float, default=35.0)
    parser.add_argument(
        "--controller", type=int, choices=(0, 1, 2, 3), default=1
    )
    parser.add_argument("--protocol", default=DEFAULT_PROTOCOL_ID)
    parser.add_argument(
        "--study-definition", type=Path,
        default=study.DEFAULT_STUDY_PATH,
    )
    parser.add_argument(
        "--campaign-input", type=Path,
        help="collect a balanced canonical Mode 0/2/3 campaign",
    )
    parser.add_argument("--session-id")
    parser.add_argument("--block-count", type=int, default=6)
    parser.add_argument(
        "--schedule-seed", type=int, default=DEFAULT_SCHEDULE_SEED
    )
    parser.add_argument(
        "--evidence-class",
        choices=("development", "pilot", "confirmatory"),
        default="development",
    )
    parser.add_argument(
        "--source-evidence-class",
        choices=tuple(sorted(study.EVIDENCE_CLASSES)),
        default="development",
    )
    parser.add_argument(
        "--attempt-plan", type=Path,
        help="JSON attempt list preserving exclusions and replacements",
    )
    parser.add_argument(
        "--sitl-target",
        choices=("gz_uav985", "gz_uav985_flow"),
        default="gz_uav985",
    )
    args = parser.parse_args()
    document = study.load_study_definition(args.study_definition)
    args.study_document = document
    args.parameter_overrides = {}
    args.output_dir = OUTPUT_DIR
    args.return_metadata = False
    args.analyze = True

    if args.campaign_input is not None:
        if not args.session_id:
            raise ValueError("--campaign-input requires --session-id")
        return run_campaign(args, document)

    configs = args.config or [
        GridConfig(3.0, 2.0, 0.70),
        GridConfig(3.0, 2.0, 0.75),
        GridConfig(3.2, 2.0, 0.70),
        GridConfig(3.2, 2.0, 0.75),
    ]

    logs = []

    for config in configs:
        logs.append(run_one(config, args))

    print("\ncreated logs:")

    for log in logs:
        print(log)

    return 0


if __name__ == "__main__":
    main()
