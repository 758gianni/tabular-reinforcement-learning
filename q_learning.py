# Tabular Q-Learning on the GridWorld-v0 environment
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

import gridworld_env

# Hyperparameters
EPISODES = 5000
ALPHA = 0.1             # Learning Rate
GAMMA = 0.5             # Discount Factor
EPS_START = 1.0         # Initial Exploration Rate
EPS_MIN = 0.05          # Minimum exploration rate
EPS_DECAY = 0.999       # Multiplicative Decay / Episode
SEED = 487024           # Last 6 digits of your Student ID

# Select an action using the epsilon-greedy policy
def epsilon_greedy(env, Q: np.ndarray, state, epsilon: float, rng: np.random.Generator) -> int:
    if rng.random() < epsilon:
        return env.action_space.sample()

    return int(np.argmax(Q[state]))

# Q-Learning training function
def train(env, rng: np.random.Generator):
    # Initialize the Q-table
    Q = np.zeros((
        env.observation_space.n,
        env.action_space.n
    ))

    # Initialize the episode rewards
    episodes_reward = []

    # Initialize exploration rate
    epsilon = EPS_START

    for episode in range(EPISODES):
        state, info = env.reset()
        total_reward = 0
        done = False

        while not done:
            # Select action using epsilon-greedy
            action = epsilon_greedy(env, Q, state, epsilon, rng)

            # Perform action
            next_state, reward, terminated, truncated, info = env.step(action)

            # Calculate Q-learning target
            if terminated:
                sample = reward
            else:
                sample = reward + GAMMA * np.max(Q[next_state])

            # Update Q-table
            Q[state, action] += ALPHA * (sample - Q[state, action])

            # Update state
            state = next_state
            total_reward += reward

            done = terminated or truncated

        # Record total episode reward
        episodes_reward.append(total_reward)

        # Reduce exploration
        epsilon = max(EPS_MIN, epsilon * EPS_DECAY)

    # Return q-values and episodes_reward
    return Q, episodes_reward

# Plot learning curve using the rewards from each training episode
def plot_returns(episodes_reward, path='training_curve.png', window=100):
    smooth = np.convolve(episodes_reward, np.ones(window) / window, mode='valid')

    plt.figure(figsize=(8, 4))
    plt.plot(episodes_reward, alpha=0.25, label='episode return')
    plt.plot(np.arange(window - 1, len(episodes_reward)), smooth, label=f'moving avg ({window})')

    plt.xlabel('Episode')
    plt.ylabel('Return')

    plt.title('Q-Learning on GridWorld-v0')
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()

    print(f'Saved training curve to {path}')

# Plot evaluation results
def plot_evaluation(evaluation_rewards, path='evaluation_curve.png'):
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(evaluation_rewards) + 1), evaluation_rewards, marker='o', label='episode return')

    plt.xlabel('Episode')
    plt.ylabel('Return')

    plt.title('Q-Learning Evaluation on GridWorld-v0')
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()

    print(f'Saved evaluation curve to {path}')

# Evaluate the trained agent using a greedy policy
def evaluate(q, episodes=20):
    env = gym.make('GridWorld-v0')
    evaluation_rewards = []

    for episode in range(episodes):
        state, info = env.reset()
        total_reward = 0
        done = False

        while not done:
            action = int(np.argmax(q[state]))

            state, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            done = terminated or truncated

        evaluation_rewards.append(total_reward)

    env.close()

    print(f'Average reward: {np.mean(evaluation_rewards):.4f}')
    print(f'Maximum reward: {np.max(evaluation_rewards):.4f}')
    print(f'Minimum reward: {np.min(evaluation_rewards):.4f}')
    print(f'Standard deviation: {np.std(evaluation_rewards):.4f}')

    return evaluation_rewards


# Write the code for agent selecting action based on q values
def play(q, episodes=3):
    env = gym.make('GridWorld-v0', render_mode='human')

    for episode in range(episodes):
        state, info = env.reset()
        total_reward = 0
        done = False
        steps = 0

        while not done:
            # Select the best learned action
            action = int(np.argmax(q[state]))

            # Perform action
            state, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            steps += 1

            done = terminated or truncated

        print(
            f'Episode {episode + 1}: '
            f'Reward = {total_reward:.2f}, '
            f'Steps = {steps}'
        )

    env.close()


# Main function
if __name__ == '__main__':
    # Create GridWorld-v0 environment
    env = gym.make('GridWorld-v0')

    # File paths
    dir_path = Path(__file__).resolve().parent
    training_curve_path = dir_path / 'training_curve.png'
    evaluation_curve_path = dir_path / 'evaluation_curve.png'

    # Seed random number generators
    rng = np.random.default_rng(seed=SEED)

    env.reset(seed=SEED)
    env.action_space.seed(SEED)

    # Train agent
    Q, episodes_reward = train(env, rng)

    # Close training environment
    env.close()

    # Plot training curve
    plot_returns(episodes_reward, path=training_curve_path, window=100)

    # Evaluate trained agent
    evaluation_rewards = evaluate(Q, episodes=20)

    # Plot evaluation results
    plot_evaluation(evaluation_rewards, path=evaluation_curve_path)

    # Watch the trained agent
    play(q=Q, episodes=3)
