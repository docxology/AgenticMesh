import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTIVE_INFERENCE = ROOT / "active-inference"
VISUALIZER = ACTIVE_INFERENCE / "tool_actinf_visualization.py"
ARCHIVED_LOG = ACTIVE_INFERENCE / "logs" / "active_inference_demo_20250129_165711.json"


def run_process(arguments, cwd=ROOT, timeout=180):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ACTIVE_INFERENCE), str(ROOT)])
    env["MPLBACKEND"] = "Agg"
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class VisualizationCliTests(unittest.TestCase):
    def test_missing_logs_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logs_dir = Path(tmpdir) / "logs"
            logs_dir.mkdir()
            result = run_process([
                str(VISUALIZER),
                "--logs-dir", str(logs_dir),
                "--vis-dir", str(Path(tmpdir) / "vis"),
            ])
        self.assertNotEqual(result.returncode, 0)

    def test_malformed_log_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logs_dir = Path(tmpdir) / "logs"
            logs_dir.mkdir()
            (logs_dir / "active_inference_demo_bad.json").write_text("{not json")
            result = run_process([
                str(VISUALIZER),
                "--logs-dir", str(logs_dir),
                "--vis-dir", str(Path(tmpdir) / "vis"),
            ])
        self.assertNotEqual(result.returncode, 0)

    def test_failed_plot_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logs_dir = Path(tmpdir) / "logs"
            logs_dir.mkdir()
            shutil.copy(ARCHIVED_LOG, logs_dir / ARCHIVED_LOG.name)
            code = (
                "import tool_actinf_visualization as viz\n"
                "viz.ActiveInferenceVisualizer.plot_belief_evolution = "
                "lambda self, save_dir=None: None\n"
                f"raise SystemExit(viz.main(['--logs-dir', {str(logs_dir)!r}, "
                f"'--vis-dir', {str(Path(tmpdir) / 'vis')!r}]))\n"
            )
            result = run_process(["-c", code], cwd=ACTIVE_INFERENCE)
        self.assertNotEqual(result.returncode, 0)

    def test_successful_visualization_exits_zero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logs_dir = Path(tmpdir) / "logs"
            logs_dir.mkdir()
            shutil.copy(ARCHIVED_LOG, logs_dir / ARCHIVED_LOG.name)
            result = run_process([
                str(VISUALIZER),
                "--logs-dir", str(logs_dir),
                "--vis-dir", str(Path(tmpdir) / "vis"),
            ])
        self.assertEqual(result.returncode, 0, result.stderr)


    def test_short_simulation_runs_visualize_all_plots(self):
        for n_steps in (1, 2, 9):
            with self.subTest(n_steps=n_steps):
                with tempfile.TemporaryDirectory() as tmpdir:
                    logs_dir = Path(tmpdir) / "logs"
                    vis_dir = Path(tmpdir) / "vis"
                    sim_code = (
                        "import tool_simulation_active_inference as sim\n"
                        f"raise SystemExit(sim.main({str(logs_dir)!r}, "
                        f"n_steps={n_steps}))\n"
                    )
                    sim_result = run_process(["-c", sim_code], cwd=ACTIVE_INFERENCE)
                    self.assertEqual(sim_result.returncode, 0, sim_result.stderr)

                    result = run_process([
                        str(VISUALIZER),
                        "--logs-dir", str(logs_dir),
                        "--vis-dir", str(vis_dir),
                    ])
                    self.assertEqual(result.returncode, 0, result.stderr)
                    run_dirs = list(vis_dir.glob("run_*"))
                    self.assertEqual(len(run_dirs), 1)
                    self.assertEqual(len(list(run_dirs[0].glob("*.png"))), 9)


class SimulationCliTests(unittest.TestCase):
    def test_successful_simulation_exits_zero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            code = (
                "import tool_simulation_active_inference as sim\n"
                f"raise SystemExit(sim.main({tmpdir!r}, n_steps=2))\n"
            )
            result = run_process(["-c", code], cwd=ACTIVE_INFERENCE)
            log_files = list(Path(tmpdir).glob("active_inference_demo_*.json"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(log_files), 1)

    def test_injected_simulation_failure_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            code = (
                "import tool_simulation_active_inference as sim\n"
                "async def boom(n_steps=50):\n"
                "    raise RuntimeError('injected failure')\n"
                "sim.run_demo = boom\n"
                f"raise SystemExit(sim.main({tmpdir!r}, n_steps=1))\n"
            )
            result = run_process(["-c", code], cwd=ACTIVE_INFERENCE)
        self.assertNotEqual(result.returncode, 0)

    def test_keyboard_interrupt_exits_zero_without_traceback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            code = (
                "import tool_simulation_active_inference as sim\n"
                "async def stop(n_steps=50):\n"
                "    raise KeyboardInterrupt()\n"
                "sim.run_demo = stop\n"
                f"raise SystemExit(sim.main({tmpdir!r}, n_steps=1))\n"
            )
            result = run_process(["-c", code], cwd=ACTIVE_INFERENCE)
        self.assertEqual(result.returncode, 0)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
