from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .agent_simple import DQN
from .env import MinesweeperEnv, COVERED


def forced_safe_action(env: MinesweeperEnv):
    for row in range(env.rows):
        for col in range(env.cols):
            if env.visible[row, col] == 0:
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == dc == 0:
                            continue
                        nr, nc = row + dr, col + dc
                        if 0 <= nr < env.rows and 0 <= nc < env.cols:
                            if env.visible[nr, nc] == COVERED:
                                return nr * env.cols + nc
    return None


def run_training_episode(env: MinesweeperEnv, agent: DQN, max_steps: int):
    state = env.reset()
    total_reward = 0.0
    won = False
    for _ in range(max_steps):
        legal = env.legal_actions()
        forced = forced_safe_action(env)
        if forced is not None and forced in legal:
            action = forced
        else:
            action = agent.select_action(state, legal, explore=True)
        next_state, reward, done = env.step(action)

        agent.remember(state, action, reward, next_state, done)
        agent.train_step()

        total_reward += reward
        state = next_state
        if done:
            won = reward > 0
            break
    return total_reward, won


def main():
    rows = 5
    cols = 5
    mines = 3
    episodes = 4000
    max_steps = 200
    seed = 0

    env = MinesweeperEnv(rows=rows, cols=cols, mines=mines, seed=seed)
    agent = DQN(state_dim=env.action_space, action_space=env.action_space)

    print("Training agent...")
    wins = 0
    win_history = []
    rolling_window = 25
    for episode in range(1, episodes + 1):
        reward, won = run_training_episode(env, agent, max_steps)
        if won:
            wins += 1
        win_history.append(1 if won else 0)
        
        outcome = "WIN" if won else "LOSS"
        rolling_msg = ""
        if len(win_history) >= rolling_window:
            recent = sum(win_history[-rolling_window:]) / rolling_window * 100
            rolling_msg = f" | rolling_win={recent:4.1f}%"
        print(f"Episode {episode:4d} | reward {reward:+.3f} | epsilon={agent.epsilon:.3f} | {outcome}{rolling_msg}")

    win_pct = wins / episodes * 100
    loss_pct = 100 - win_pct
    print(f"\nSummary: {wins}/{episodes} wins ({win_pct:.1f}%) | {episodes - wins}/{episodes} losses ({loss_pct:.1f}%)")

    plt.figure(figsize=(10, 3))
    episodes_axis = range(1, episodes + 1)
    plt.scatter(
        episodes_axis,
        win_history,
        c=["tab:green" if flag else "tab:red" for flag in win_history],
        s=12,
        alpha=0.6,
        label="Episode outcome",
    )

    plt.title("DQN Win Scatter")
    plt.xlabel("Episode")
    plt.ylabel("Win (1) / Loss (0)")
    plt.yticks([0, 1], ["Loss", "Win"])
    plt.ylim(-0.2, 1.2)
    plt.grid(True, linewidth=0.3, alpha=0.4)
    plt.tight_layout()
    plt.savefig("training_win_scatter.png", dpi=150)
    print("Saved win scatter plot to training_win_scatter.png")

    if len(win_history) >= rolling_window:
        rolling_rates = []
        rolling_episodes = []
        running_total = sum(win_history[:rolling_window])
        rolling_rates.append(running_total / rolling_window * 100)
        rolling_episodes.append(rolling_window)
        for idx in range(rolling_window, len(win_history)):
            running_total += win_history[idx]
            running_total -= win_history[idx - rolling_window]
            rolling_rates.append(running_total / rolling_window * 100)
            rolling_episodes.append(idx + 1)

        plt.figure(figsize=(10, 3))
        plt.plot(rolling_episodes, rolling_rates, color="tab:blue", linewidth=2)
        plt.title(f"{rolling_window}-Episode Rolling Win Rate")
        plt.xlabel("Episode")
        plt.ylabel("Win percentage")
        plt.ylim(0, 100)
        plt.grid(True, linewidth=0.3, alpha=0.4)
        plt.tight_layout()
        plt.savefig("training_win_rolling.png", dpi=150)
        print("Saved rolling win-rate plot to training_win_rolling.png")


if __name__ == "__main__":
    main()
