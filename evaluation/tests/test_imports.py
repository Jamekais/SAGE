"""Entry points must resolve shared code independently of the working directory."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class ImportPathTests(unittest.TestCase):
    def test_evaluation_imports_the_root_implementation_from_another_directory(self):
        root = Path(__file__).resolve().parents[2]
        expected = [str(root / name) for name in (
            'agents/SAGE.py', 'envs/__init__.py', 'utils.py')]
        with TemporaryDirectory() as directory:
            code = (
                'import runpy, json; '
                'runpy.run_path({!r}); '
                'import agents.SAGE, envs, utils; '
                'print(json.dumps([agents.SAGE.__file__, envs.__file__, utils.__file__]))'
            ).format(str(root / 'evaluation/evaluate.py'))
            output = subprocess.check_output(
                [sys.executable, '-c', code], cwd=directory, text=True)
            self.assertEqual(json.loads(output), expected)


if __name__ == '__main__':
    unittest.main()
