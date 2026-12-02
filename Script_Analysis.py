import subprocess
import sys

# ======================
# Configuration
# ======================
PLAYER_1 = "student_agent"
PLAYER_2 = "alphabeta_agent"

SEED_START = 1
SEED_END = 100  # inclusive

# ======================
# Simulations
# ======================
for seed in range(SEED_START, SEED_END + 1):

    matchups = [
        (PLAYER_1, PLAYER_2),
        (PLAYER_2, PLAYER_1),  # swap sides
    ]

    for p1, p2 in matchups:
        subprocess.run(
            [
                sys.executable,
                "simulator.py",
                "--player_1", p1,
                "--player_2", p2,
                "--seed", str(seed),
            ],
            check=True,
        )