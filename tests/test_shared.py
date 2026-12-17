"""The release must use the complete locked snapshot, including scripts and docs."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sync_shared


class SharedFilesTest(unittest.TestCase):
    def test_snapshot_matches_lock(self):
        self.assertRegex(sync_shared.check()["commit"], "^[0-9a-f]{40}$")

    def test_introduce_shared_file_without_overwriting_local_edits(self):
        files = {"old.py": b"original", "new.py": b"new"}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            lock = root / "shared.lock.json"
            lock.write_text(json.dumps({"commit": "a" * 40,
                                        "files": sync_shared.hashes({"old.py": files["old.py"]})}))
            (root / "old.py").write_bytes(files["old.py"])
            with patch.multiple(sync_shared, ROOT=root, LOCK=lock, FILES=tuple(files)), \
                 patch.object(sync_shared, "snapshot", return_value=("b" * 40, files)):
                with self.assertRaisesRegex(SystemExit, "new.py"):
                    sync_shared.check()
                (root / "new.py").write_bytes(b"local edits")
                with self.assertRaisesRegex(SystemExit, "new.py"):
                    sync_shared.update(root)
                self.assertEqual((root / "new.py").read_bytes(), b"local edits")
                (root / "new.py").unlink()
                sync_shared.update(root)
                self.assertEqual(sync_shared.check()["files"], sync_shared.hashes(files))
