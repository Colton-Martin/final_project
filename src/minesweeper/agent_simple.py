"""Bare-bones Deep Q-Learning agent (single hidden layer)."""

from __future__ import annotations

import copy
import random
from collections import deque
import torch
from torch import nn, optim


class DQN:
    def __init__(self, state_dim: int, action_space: int):
        hidden_units = 64
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, action_space),
        )
        self.target_net = copy.deepcopy(self.net)
        self.target_net.eval()
        self.optim = optim.Adam(self.net.parameters(), lr=1e-3)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.10
        self.epsilon_decay = 0.999
        self.memory = deque(maxlen=5000)
        self.batch_size = 64
        self.update_target_every = 100
        self.learn_steps = 0

    def select_action(self, observation, legal_actions, explore: bool = True):
        if not legal_actions:
            return 0
        if explore and random.random() < self.epsilon:
            return int(random.choice(legal_actions))
        state = torch.from_numpy(observation).float()
        with torch.no_grad():
            q_values = self.net(state).numpy()
        best_action = max(legal_actions, key=lambda a: q_values[a])
        return int(best_action)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append(
            (torch.from_numpy(state).clone().float(), action, reward, torch.from_numpy(next_state).clone().float(), done)
        )

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.stack(states)
        actions = torch.tensor(actions, dtype=torch.long)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        next_states = torch.stack(next_states)
        dones = torch.tensor(dones, dtype=torch.bool)

        current_q = self.net(states)[torch.arange(self.batch_size), actions]
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1).values
            target = rewards + self.gamma * next_q * (~dones)

        loss = nn.functional.mse_loss(current_q, target)
        self.optim.zero_grad()
        loss.backward()
        self.optim.step()
        self.learn_steps += 1
        if self.learn_steps % self.update_target_every == 0:
            self.target_net.load_state_dict(self.net.state_dict())

        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
