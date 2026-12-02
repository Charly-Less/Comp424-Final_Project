import pandas as pd
import subprocess
import sys

for seed in range(1,125):

    subprocess.run(
        [
            sys.executable,
            "simulator.py",
            "--player_1", "student_agent",
            "--player_2", "alphabeta_agent",
            "--seed", str(seed),
        ],
        check=True,
    )

    subprocess.run(
        [
            sys.executable,
            "simulator.py",
            "--player_1", "alphabeta_agent",
            "--player_2", "student_agent",
            "--seed", str(seed),
        ],
        check=True,
    )
