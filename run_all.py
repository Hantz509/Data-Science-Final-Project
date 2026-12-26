"""Rebuild everything from the raw downloads in one command:

    python run_all.py

Steps 1-4 build the clean tables in data/, then the notebook is executed and
writes all figures to figures/ and all result tables to results/.
"""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).parent.resolve()
py = sys.executable
steps = [
    [py, "scripts/01_build_tables.py", "raw/cec_village_results_2014_2026.json.gz", "data",
     "raw/cec_chiayi_city_2022.json"],
    [py, "scripts/02_income.py", "."],
    [py, "scripts/03_population.py", "."],
    [py, "scripts/04_master_table.py", "."],
    [py, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
     "--ExecutePreprocessor.timeout=1800", "Taiwan_2026_swing_analysis.ipynb"],
]
for cmd in steps:
    print("\n>>>", " ".join(cmd[1:3]))
    subprocess.run(cmd, cwd=root, check=True)
print("\nDone. See figures/ and results/.")
