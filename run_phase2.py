"""
Launcher script for Phase 2 Experiments.
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from research_pipeline.src.experiments import run_experiments

if __name__ == "__main__":
    print("Launching Phase 2 Experiments...", flush=True)
    try:
        res = run_experiments()
        print("Launcher finished successfully.", flush=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)
