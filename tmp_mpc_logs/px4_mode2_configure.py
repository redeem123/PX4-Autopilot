#!/usr/bin/env python3
"""Compatibility wrapper for canonical UAV985 Mode 2 study cards."""

import argparse
import math
import sys
from pathlib import Path

from px4_rate_control_study_configure import main as installer_main


CARD_MAPPINGS = {
    "identified": (
        "uav985-mode2-authority-candidate-v1",
        "primary-native-v1",
    ),
    "paper": (
        "uav985-mode2-paper-candidate-v1",
        "mode2-paper-replication-v1",
    ),
    "paper-hover": (
        "uav985-mode2-paper-hover-candidate-v1",
        "mode2-paper-replication-v1",
    ),
    "paper-strict": (
        "uav985-mode2-paper-strict-bench-v1",
        "mode2-paper-replication-v1",
    ),
}
HOVER_LAYER_FRACTION = 0.3
K2_SCALE = 1.0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--reboot", action="store_true")
    parser.add_argument("--snapshot", "--receipt", dest="receipt", type=Path)
    parser.add_argument("--firmware-artifact", type=Path)
    parser.add_argument("--bench-locked", action="store_true")
    cards = parser.add_mutually_exclusive_group()
    cards.add_argument("--paper", action="store_true")
    cards.add_argument("--paper-hover", action="store_true")
    cards.add_argument("--paper-strict", action="store_true")
    parser.add_argument("--layer-fraction", type=float, default=HOVER_LAYER_FRACTION)
    parser.add_argument("--k2-scale", type=float, default=K2_SCALE)
    parser.add_argument("--no-paper-terms", action="store_true")
    parser.add_argument("--no-integral", action="store_true")
    return parser


def selected_mapping(args):
    if args.paper_strict:
        return "paper-strict"
    if args.paper_hover:
        return "paper-hover"
    if args.paper:
        return "paper"
    return "identified"


def installer_arguments(args):
    if not math.isfinite(args.layer_fraction) or args.layer_fraction != HOVER_LAYER_FRACTION:
        raise ValueError(
            f"--layer-fraction must remain {HOVER_LAYER_FRACTION:g}; other values require a versioned canonical card"
        )
    if not math.isfinite(args.k2_scale) or args.k2_scale != K2_SCALE:
        raise ValueError(
            f"--k2-scale must remain {K2_SCALE:g}; other values require a versioned canonical card"
        )
    if args.no_paper_terms:
        raise ValueError("--no-paper-terms changes the card and requires a versioned canonical card")
    if args.no_integral:
        raise ValueError("--no-integral changes the card and requires a versioned canonical card")
    mapping = selected_mapping(args)
    card_id, protocol_id = CARD_MAPPINGS[mapping]
    forwarded = [
        args.port,
        "--card", card_id,
        "--protocol", protocol_id,
        "--baud", str(args.baud),
    ]
    if args.apply:
        forwarded.append("--apply")
    if args.reboot:
        forwarded.append("--reboot")
    if args.bench_locked:
        forwarded.append("--bench-locked")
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
