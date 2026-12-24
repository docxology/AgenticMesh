import sys
import unittest
from pathlib import Path
from typing import Any, Dict, get_type_hints

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tool_component import ToolComponent


class ToolComponentContractTests(unittest.TestCase):
    def test_execute_parameters_are_runtime_values(self):
        hints = get_type_hints(ToolComponent.execute)
        self.assertEqual(hints["parameters"], Dict[str, Any])


if __name__ == "__main__":
    unittest.main()
