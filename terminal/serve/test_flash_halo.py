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

    def test_chat_pack_pinned_before_use(self):
        import hashlib
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp) / "test.pack"
            cfg = self.cfg | dict(args=self.args.copy(), drafting="off")
            with patch.dict(server.os.environ, STRATA_FLASH_HALO="chat", STRATA_FLASH_DRAFT_PACK=str(pack),
                            STRATA_DF2_SHORT_CHAIN="0"), \
                    patch.object(server.drafting, "PACK_BYTES", 4), \
                    patch.object(server.drafting, "PACK_SHA256", hashlib.sha256(b"good").hexdigest()):
                for contents in (None, b"", b"bad!", b"truncated"):
                    if contents is not None:
                        pack.write_bytes(contents)
                    with self.assertRaises(ValueError):
                        server.flash_halo_chat(cfg, "hip", ["gfx1151"])
                pack.write_bytes(b"good")
                changed = server.flash_halo_chat(cfg, "hip", ["gfx1151"])
                self.assertEqual(changed, cfg | dict(drafting="dflash2", draft_model=str(pack.resolve()),
                                                     user_args=["--draft-conf", "0.60"]))
                with patch.dict(server.os.environ, STRATA_DF2_SHORT_CHAIN="1"):
                    short = server.flash_halo_chat(cfg, "hip", ["gfx1151"])
                    self.assertEqual(short, changed | dict(user_args=["--draft-conf", "0.50"]))
                self.assertEqual(cfg["drafting"], "off")
                self.assertEqual(cfg["args"], self.args)

    def test_chat_scope(self):
        cfg = self.cfg | dict(args=self.args, drafting="off")
        with patch.dict(server.os.environ, STRATA_FLASH_HALO="chat", STRATA_FLASH_DRAFT_PACK=""):
            with self.assertRaises(ValueError):
                server.flash_halo_chat(cfg, "hip", ["gfx1151"])
            for override in [dict(mtp=True), dict(model_name="other"), dict(parallel=2),
                             dict(user_args=["--spec", "2"]), dict(draft_model="saved.pack"),
                             dict(drafting="auto"), dict(args=["--draft", "mtp"])]:
                other = cfg | override
                self.assertIs(server.flash_halo_chat(other, "hip", ["gfx1151"]), other)
            for backend, archs in [("cuda", ["gfx1151"]), ("hip", []), ("hip", ["gfx1151", "gfx1151"])]:
                self.assertIs(server.flash_halo_chat(cfg, backend, archs), cfg)
        with patch.dict(server.os.environ, STRATA_FLASH_HALO="off"):
            self.assertIs(server.flash_halo_chat(cfg, "hip", ["gfx1151"]), cfg)
