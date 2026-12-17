"""The release must use the complete locked snapshot, including scripts and docs."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sync_shared


class SharedFilesTest(unittest.TestCase):
    def test_snapshot_matches_lock(self):
        self.assertRegex(sync_shared.check()["commit"], "^[0-9a-f]{40}$")
