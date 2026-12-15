import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from staging import staging_directory


class StagingTests(unittest.TestCase):
    def test_move_and_cleanup_are_independent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            final = root / "published"
            with staging_directory(root) as stage:
                self.assertEqual(stage.parent, root)
                (stage / "data").write_text("ok")
                with self.assertRaises(RuntimeError), staging_directory(root) as other:
                    self.assertNotEqual(other, stage)
                    (other / "partial").touch()
                    raise RuntimeError("interrupted")
                self.assertFalse(other.exists())
                stage.rename(final)
            self.assertEqual((final / "data").read_text(), "ok")
            self.assertEqual(list(root.iterdir()), [final])
