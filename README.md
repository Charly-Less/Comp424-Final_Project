# Quantitative Analysis Branch

This branch adds instrumentation and analysis tools for evaluating the performance of the `StudentAgent`.

## Added Files

### `Script-Analysis.py`
Python script used to run the simulations. It computes summary statistics, win rates, timeout analysis, and evaluates search-related metrics such as depth reached, nodes explored, and pruning effectiveness.

### `results.csv`
Stores per-move statistics collected from simulation runs. This dataset is used as the basis for all quantitative analyses of section 3.3 of the written report.

### `Result-Analysis-Final.ipynb`
Summarizes the dataset statistics stated in the written report.

## StudentAgent Modifications

The `StudentAgent` was extended to record search statistics for every move, including:

- Last completed search depth
- Number of root moves
- Nodes explored
- Leaf nodes evaluated
- Alpha-beta cutoffs
- Preferred-move cutoffs
- Evaluation score
- Computation time
- Timeout status
- Remaining reserves
- Obstacle position

Statistics are stored in `self.stats` and appended after each move.

## World Modifications

To ensure statistics are not lost when the game ends, `world.py` was modified to extract and save the contents of `agent.stats` before the agent is cleared.

The recorded statistics are augmented with the game seed and appended to `results.csv`, allowing data collection across multiple simulated games.
