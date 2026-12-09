"""Where kuka_infra finds its data records and the robot PC's other software, and where it writes (standard library).

  data(...)       a record shipped in kuka_infra/data: calibration, dynamics, camera settings, placement layouts
  out_dir(name)   $KUKA_OUT/<name> (default: outputs/ in the checkout): controller logs, deployment logs, captures
  ROOT            $KUKA_ROOT: the robot PC's layout root (policy code and weights in kuka_policies/, FluxVLA/,
                  envs/<name>/); default: the directory that holds this checkout
  FRI_ENV         $KUKA_FRI_ENV: the environment with pyfri and kuka_infra whose bin/ the deployment services start
                  fri_imp / fri_move from (default: the running environment, the project's uv .venv)
  RECORD_ROOT     $KUKA_RECORD_ROOT: where `deploy_policy --record` writes the experiment videos
                  (default ROOT/records/benchmark_experiment_record)

    from kuka_infra import paths
    paths.data("calibration", "env_d455.json"); paths.out_dir("imp")
"""
import os
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
DATA = PACKAGE / "data"
ROOT = Path(os.environ.get("KUKA_ROOT") or PACKAGE.parent.parent)
FRI_ENV = Path(os.environ.get("KUKA_FRI_ENV") or sys.prefix)
RECORD_ROOT = Path(os.environ.get("KUKA_RECORD_ROOT") or ROOT / "records" / "benchmark_experiment_record")


def data(*parts):
    """Path of a shipped record, e.g. data("dynamics", "tool_payload.json")."""
    return DATA.joinpath(*parts)


def out_dir(name):
    """Output directory for one kind of output (not created here)."""
    return Path(os.environ.get("KUKA_OUT") or PACKAGE.parent / "outputs") / name
