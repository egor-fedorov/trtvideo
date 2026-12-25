"""Network-only smoke test for the demo's pinned upstream files."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from trtvideo.demo.config import DemoPaths
from trtvideo.demo.workflow import download_video, download_weights


class DemoAssetsTest(unittest.TestCase):
    def test_upstream_downloads(self):
        with TemporaryDirectory() as root:
            paths = DemoPaths.under(Path(root))
            for download, path in (
                (download_weights, paths.weights),
                (download_video, paths.source_video),
            ):
                with self.subTest(asset=path.name):
                    download(path, force=False)


if __name__ == "__main__":
    unittest.main()
