"""The experimental profile only changes the selected BaiStudio defaults."""
import itertools
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server


@patch.object(sys, "platform", "linux")
class FlashHalo(unittest.TestCase):
    cfg = dict(model_name="qwen--qwen3.8-flash-next--gguf--ud-iq3-xxs", mtp=False)
    args = ["--prefill", "2048", "--spec", "4", "--suffix-draft", "0"]

    def test_modes(self):
        for mode, batch, suffix in [(None, "2048", "0"), ("edit", "2048", "3"),
                                    ("long", "8192", "0"), ("both", "8192", "3")]:
            args = self.args.copy()
            result = server.flash_halo_args(self.cfg, args, "hip", ["gfx1151"], mode)
            self.assertEqual(result, ["--prefill", batch, "--spec", "4", "--suffix-draft", suffix])
            self.assertEqual(args, self.args)
            self.assertEqual(server.flash_halo_args(self.cfg, result, "hip", ["gfx1151"], mode), result)

    def test_other_configurations(self):
        for backend, archs, overrides in itertools.product(
                ["cuda", "hip"], [[], ["gfx1151"], ["gfx1151", "gfx1151"]],
                [{}, dict(mtp=True), dict(parallel=2), dict(model_name="other"), dict(user_args=["--vision"])]):
            if (backend, archs, overrides) == ("hip", ["gfx1151"], {}):
                continue
            self.assertEqual(server.flash_halo_args(self.cfg | overrides, self.args, backend, archs, "both"), self.args)
        for args in [["--prefill"], ["--suffix-draft", "5"], ["--prefill", "512"], self.args + ["--batch", "2"]]:
            self.assertEqual(server.flash_halo_args(self.cfg, args, "hip", ["gfx1151"], "both"), args)
        with patch.object(sys, "platform", "win32"):
            self.assertEqual(server.flash_halo_args(self.cfg, self.args, "hip", ["gfx1151"], "both"), self.args)
