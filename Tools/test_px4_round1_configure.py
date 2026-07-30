#!/usr/bin/env python3
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPOSITORY_ROOT / "tmp_mpc_logs"
MODULE_PATH = SCRIPT_DIR / "px4_round1_configure.py"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
SPEC = importlib.util.spec_from_file_location("px4_round1_configure", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class Px4Round1ConfigureTest(unittest.TestCase):
    def parse(self, arguments):
        return MODULE.build_parser().parse_args(arguments)

    def test_canonical_mapping_and_receipt_alias(self):
        args = self.parse(["serial", "--snapshot", "receipt.json"])
        forwarded = MODULE.installer_arguments(args)
        self.assertEqual(forwarded[:5], [
            "serial", "--card", MODULE.CARD_ID, "--protocol", MODULE.PROTOCOL_ID,
        ])
        self.assertEqual(forwarded[forwarded.index("--receipt") + 1], "receipt.json")

    def test_zero_yaw_extension_is_compatible(self):
        MODULE.installer_arguments(self.parse(["serial", "--yaw-extension", "0"]))

    def test_nonzero_and_nonfinite_yaw_extensions_are_rejected(self):
        for value in ("0.01", "nan", "inf"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "versioned canonical card"):
                    MODULE.installer_arguments(self.parse(["serial", "--yaw-extension", value]))

    def test_main_delegates_to_generic_installer(self):
        with mock.patch.object(MODULE, "installer_main", return_value={"status": "inspected"}) as installer:
            result = MODULE.main(["serial", "--baud", "57600"])
        self.assertEqual(result["status"], "inspected")
        forwarded = installer.call_args.args[0]
        self.assertEqual(forwarded[forwarded.index("--baud") + 1], "57600")
        self.assertEqual(installer.call_args.kwargs["entrypoint"], MODULE.__file__)


if __name__ == "__main__":
    unittest.main()
