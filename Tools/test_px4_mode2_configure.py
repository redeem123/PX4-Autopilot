#!/usr/bin/env python3
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPOSITORY_ROOT / "tmp_mpc_logs"
MODULE_PATH = SCRIPT_DIR / "px4_mode2_configure.py"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
SPEC = importlib.util.spec_from_file_location("px4_mode2_configure", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class Px4Mode2ConfigureTest(unittest.TestCase):
    def parse(self, arguments):
        return MODULE.build_parser().parse_args(arguments)

    def test_all_legacy_selectors_map_to_canonical_cards(self):
        cases = (
            ([], "identified"),
            (["--paper"], "paper"),
            (["--paper-hover"], "paper-hover"),
            (["--paper-strict"], "paper-strict"),
        )
        for flags, mapping in cases:
            with self.subTest(mapping=mapping):
                forwarded = MODULE.installer_arguments(self.parse(["serial", *flags]))
                card_id, protocol_id = MODULE.CARD_MAPPINGS[mapping]
                self.assertEqual(forwarded[forwarded.index("--card") + 1], card_id)
                self.assertEqual(forwarded[forwarded.index("--protocol") + 1], protocol_id)

    def test_dynamic_noncanonical_options_are_rejected(self):
        cases = (
            (["--layer-fraction", "0.2"], "layer-fraction"),
            (["--k2-scale", "1.1"], "k2-scale"),
            (["--no-paper-terms"], "no-paper-terms"),
            (["--no-integral"], "no-integral"),
        )
        for flags, message in cases:
            with self.subTest(flags=flags):
                with self.assertRaisesRegex(ValueError, message):
                    MODULE.installer_arguments(self.parse(["serial", *flags]))

    def test_paper_apply_forwards_bench_acknowledgement(self):
        forwarded = MODULE.installer_arguments(self.parse([
            "serial", "--paper", "--apply", "--bench-locked",
        ]))
        self.assertIn("--bench-locked", forwarded)
        self.assertIn("--apply", forwarded)

    def test_receipt_alias_and_delegation(self):
        with mock.patch.object(MODULE, "installer_main", return_value={"status": "inspected"}) as installer:
            result = MODULE.main(["serial", "--paper-hover", "--snapshot", "receipt.json"])
        self.assertEqual(result["status"], "inspected")
        forwarded = installer.call_args.args[0]
        self.assertEqual(forwarded[forwarded.index("--receipt") + 1], "receipt.json")
        self.assertEqual(installer.call_args.kwargs["entrypoint"], MODULE.__file__)


if __name__ == "__main__":
    unittest.main()
