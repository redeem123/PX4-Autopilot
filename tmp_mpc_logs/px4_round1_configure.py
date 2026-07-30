#!/usr/bin/env python3
"""Compatibility wrapper for the canonical UAV985 Mode 3 study card."""

import argparse
import math
import sys
from pathlib import Path

from px4_rate_control_study_configure import main as installer_main


CARD_ID = "uav985-mode3-allocator-aware-candidate-v1"
PROTOCOL_ID = "primary-native-v1"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--reboot", action="store_true")
    parser.add_argument("--snapshot", "--receipt", dest="receipt", type=Path)
    parser.add_argument("--firmware-artifact", type=Path)
    parser.add_argument("--yaw-extension", type=float, default=0.0)
    return parser


def installer_arguments(args):
    if not math.isfinite(args.yaw_extension) or args.yaw_extension != 0.0:
        raise ValueError(
            "--yaw-extension must be exactly 0; nonzero values require a separately versioned canonical card"
        )
    forwarded = [
        args.port,
        "--card", CARD_ID,
        "--protocol", PROTOCOL_ID,
        "--baud", str(args.baud),
    ]
    if args.apply:
        forwarded.append("--apply")
    if args.reboot:
        forwarded.append("--reboot")
    if args.receipt is not None:
        forwarded.extend(("--receipt", str(args.receipt)))
    if args.firmware_artifact is not None:
        forwarded.extend(("--firmware-artifact", str(args.firmware_artifact)))
    return forwarded


def main(argv=None, connection_factory=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        forwarded = installer_arguments(args)
    except ValueError as error:
        parser.error(str(error))
    kwargs = {"entrypoint": __file__}
    if connection_factory is not None:
        kwargs["connection_factory"] = connection_factory
    return installer_main(forwarded, **kwargs)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
