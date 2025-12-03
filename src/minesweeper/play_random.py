from __future__ import annotations

from .env import MinesweeperEnv, COVERED, MINE


def prompt_action(env: MinesweeperEnv):
    while True:
        raw = input("Enter row and column (e.g., '1 2'): ").strip()
        parts = raw.split()
        if len(parts) != 2:
            print("Please enter two numbers separated by a space.")
            continue
        try:
            row = int(parts[0])
            col = int(parts[1])
        except ValueError:
            print("Row and column must be integers.")
            continue
        if not (0 <= row < env.rows and 0 <= col < env.cols):
            print("Coordinates out of bounds.")
            continue
        if env.visible[row, col] != COVERED:
            print("Tile already revealed. Pick another.")
            continue
        return row * env.cols + col


def run_episode(env: MinesweeperEnv):
    env.reset()
    done = False
    total_reward = 0.0
    steps = 0

    while not done:
        print(f"\nStep {steps + 1}")
        print(format_board(env))
        action = prompt_action(env)
        _, reward, done = env.step(action)
        total_reward += reward
        steps += 1

    outcome = "WIN" if total_reward > 0 else "LOSS"
    print(format_board(env))
    print(f"Episode finished after {steps} steps with reward {total_reward:.2f} ({outcome}).")
    return total_reward


def format_board(env: MinesweeperEnv):
    symbols = {COVERED: "□", MINE: "*"}
    rows = []
    for r in range(env.rows):
        row_vals = []
        for c in range(env.cols):
            value = env.visible[r, c]
            if value in symbols:
                row_vals.append(symbols[value])
            else:
                row_vals.append(str(value))
        rows.append(" ".join(row_vals))
    return "\n".join(rows)


def main():
    rows = 5
    cols = 5
    mines = 2
    seed = 0

    env = MinesweeperEnv(rows=rows, cols=cols, mines=mines, seed=seed)
    print("Starting manual Minesweeper session. Use 0-indexed row/col inputs.")
    run_episode(env)


if __name__ == "__main__":
    main()
