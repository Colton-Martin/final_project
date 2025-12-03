"""Bare-bones Minesweeper environment (flat observation, tuple returns)."""

from __future__ import annotations

import random

import numpy as np


COVERED = -1
MINE = -9


class MinesweeperEnv:

    def __init__(self, rows: int = 5, cols: int = 5, mines: int = 5, seed: int | None = None):
        if mines >= rows * cols:
            raise ValueError("Number of mines must be less than board area")
        self.rows = rows
        self.cols = cols
        self.mines = mines
        self.random = random.Random(seed)

        self.board = np.zeros((rows, cols), dtype=np.int8)
        self.visible = np.full((rows, cols), COVERED, dtype=np.int8)
        self._done = False
        self.action_space = rows * cols
        self._safe_block = set()
        for r in range(min(2, rows)):
            for c in range(min(2, cols)):
                self._safe_block.add((r, c))
        available_cells = rows * cols - len(self._safe_block)
        if mines > available_cells:
            raise ValueError("Too many mines for requested safe block size")

    def reset(self):
        self._done = False
        self.board.fill(0)
        self.visible.fill(COVERED)

        safe_indices = set()
        for r, c in self._safe_block:
            safe_indices.add(r * self.cols + c)

        positions = []
        for idx in range(self.rows * self.cols):
            if idx not in safe_indices:
                positions.append(idx)
        self.random.shuffle(positions)
        for index in positions[: self.mines]:
            row, col = divmod(index, self.cols)
            self.board[row, col] = MINE

        for row in range(self.rows):
            for col in range(self.cols):
                if self.board[row, col] == MINE:
                    continue
                self.board[row, col] = self._count_adjacent(row, col)
        for row, col in self._safe_block:
            self.visible[row, col] = self.board[row, col]
        return self.visible.reshape(-1).astype(np.float32) / 8.0

    def step(self, action: int):
        if self._done:
            raise RuntimeError("Episode is done; call reset().")
        row, col = divmod(int(action), self.cols)
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise ValueError("Action out of range")

        if self.visible[row, col] != COVERED:
            return self.visible.reshape(-1).astype(np.float32) / 8.0, -0.05, False

        tile_value = self.board[row, col]
        self.visible[row, col] = tile_value

        if tile_value == MINE:
            self._done = True
            return self.visible.reshape(-1).astype(np.float32) / 8.0, -1.0, True

        done = int((self.visible == COVERED).sum()) == self.mines
        if tile_value == 0:
            reward = 0.35
        else:
            reward = 0.2 + 0.05 * tile_value
        if done:
            reward += 1.0
        self._done = done
        return self.visible.reshape(-1).astype(np.float32) / 8.0, reward, done

    def legal_actions(self):
        return np.flatnonzero(self.visible.reshape(-1) == COVERED).tolist()

    def _count_adjacent(self, row: int, col: int):
        count = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == dc == 0:
                    continue
                nr, nc = row + dr, col + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    count += self.board[nr, nc] == MINE
        return count