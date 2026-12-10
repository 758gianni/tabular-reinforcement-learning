# CSCI 3482 - Assignment 3

## Q-Learning: GridWorld

**Author:** Gianni Belizaire  
**Course:** CSCI 3482 - Artificial Intelligence

## Overview

This project implements tabular Q-Learning using a custom 8x8 GridWorld environment. The agent learns to navigate the environment, avoid walls and lava, and find the optimal path to the goal through trial and error.

## Requirements

- Python 3
- Gymnasium
- NumPy
- Matplotlib
- Pygame

## Installation

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate the virtual environment (macOS/Linux):

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the following command:

```bash
python q_learning.py
```

The program will:

1. Train the Q-Learning agent for 5,000 episodes.
2. Generate the training curve.
3. Evaluate the trained agent over 20 episodes.
4. Display the evaluation statistics.
5. Generate the evaluation curve.
6. Demonstrate the learned policy using Pygame.

## Default Hyperparameters

| Parameter               | Value |
| ----------------------- | ----: |
| Training episodes       |  5000 |
| Learning rate (Alpha)   |   0.1 |
| Discount factor (Gamma) |  0.99 |
| Initial epsilon         |   1.0 |
| Minimum epsilon         |  0.05 |
| Epsilon decay           | 0.999 |

## Experimental Results

| Metric             | Result |
| ------------------ | -----: |
| Average reward     |   0.87 |
| Maximum reward     |   0.87 |
| Minimum reward     |   0.87 |
| Standard deviation |   0.00 |
| Steps to goal      |     14 |

## Project Files

- `q_learning.py` - Q-Learning implementation.
- `gridworld_env.py` - Provided GridWorld environment.
- `requirements.txt` - Required Python dependencies.
- `training_curve.png` - Generated training results.
- `evaluation_curve.png` - Generated evaluation results.

## Experiments

Three experiments were conducted to investigate the effects of different hyperparameters:

- Learning rate: 0.1, 0.5 and 0.9.
- Discount factor: 0.5, 0.8 and 0.99.
- Epsilon decay: 0.7, 0.8 and 0.999.

The experimental results and discussion are included in the accompanying assignment report.
