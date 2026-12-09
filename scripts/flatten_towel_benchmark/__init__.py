"""Fixed-layout blue towel benchmarks."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAYOUTS = ROOT / 'config/experiments/evaluation/flatten_towel_fixed'
OUTPUT = ROOT / 'outputs/flatten_towel_engines'
FOLDERS = {'newton': 'pi05_sync-id', 'newton_vbd': 'pi05_sync-id_newton_vbd',
           'newton_stiffgipc': 'pi05_sync-id_stiffgipc'}
