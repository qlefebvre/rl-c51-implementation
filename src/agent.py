import torch
import torch.optim as optim
import numpy as np
from src.network import C51Network
import torch.nn as nn
import random

class C51Agent:
    def __init__(self, state_dim, n_actions, device, 
                 lr=1e-4, gamma=0.99, batch_size=32,
                 n_atoms=51, v_min=-10, v_max=10, target_update_freq=1000):
        
        self.device = device
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        
        # Paramètres C51
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.delta_z = (v_max - v_min) / (n_atoms - 1)
        self.target_update_freq = target_update_freq
        self.learn_step_counter = 0

        self.policy_net = C51Network(state_dim, n_actions, n_atoms, v_min, v_max).to(device)
        self.target_net = C51Network(state_dim, n_actions, n_atoms, v_min, v_max).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

    def select_action(self, state, epsilon=0.0):
        """Epsilon-Greedy strategy"""
        if np.random.random() < epsilon:
            return np.random.randint(self.n_actions)
        
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        q_values = self.policy_net.get_q_value(state)
        return q_values.argmax().item()

    def learn(self, replay_buffer):
        if len(replay_buffer) < self.batch_size:
            return None 

        states, actions, rewards, next_states, dones = replay_buffer.sample(self.batch_size)
        
        
        with torch.no_grad():
            next_actions = self.target_net.get_q_value(next_states).argmax(1) 
            
            next_dist = self.target_net(next_states).exp()
            
            next_dist = next_dist[range(self.batch_size), next_actions]

            support = self.target_net.support.unsqueeze(0).expand_as(next_dist)
            
            Tz = rewards + (1 - dones) * self.gamma * support
            Tz = Tz.clamp(min=self.v_min, max=self.v_max)
            
            b = (Tz - self.v_min) / self.delta_z
            l = b.floor().long() 
            u = b.ceil().long()

            m = torch.zeros(self.batch_size, self.n_atoms).to(self.device)
            
            offset = torch.linspace(0, (self.batch_size - 1) * self.n_atoms, self.batch_size).long().unsqueeze(1).expand(self.batch_size, self.n_atoms).to(self.device)

            
            m.view(-1).index_add_(0, (l + offset).view(-1), (next_dist * (u.float() - b)).view(-1))
            m.view(-1).index_add_(0, (u + offset).view(-1), (next_dist * (b - l.float())).view(-1))


        current_log_probs = self.policy_net(states)
        actions = actions.long()
        current_log_probs_action = current_log_probs[range(self.batch_size), actions.squeeze()]

        loss = - (m * current_log_probs_action).sum(1).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.learn_step_counter += 1
        if self.learn_step_counter % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            
        return loss.item()
    

class DQNAgent:
    def __init__(self, state_dim, n_actions, device, lr=1e-3, gamma=0.99, batch_size=64, target_update_freq=200):
        self.device = device
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.steps_done = 0

        self.policy_net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions)
        ).to(device)
        
        self.target_net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions)
        ).to(device)
        
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss() 

    def select_action(self, state, epsilon=0.0):
        if np.random.random() < epsilon:
            return np.random.randint(0, self.n_actions)
        
        with torch.no_grad():
            if isinstance(state, np.ndarray):
                state = torch.FloatTensor(state).to(self.device)
            if state.dim() == 1:
                state = state.unsqueeze(0)
            return self.policy_net(state).argmax().item()

    def learn(self, replay_buffer):
        if len(replay_buffer) < self.batch_size: 
            return
        
        states, actions, rewards, next_states, dones = replay_buffer.sample(self.batch_size)
        actions = actions.long()

        current_q = self.policy_net(states).gather(1, actions)
        
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0].unsqueeze(1)
            target_q = rewards + (self.gamma * next_q_values * (1 - dones))

        loss = self.loss_fn(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()
        
        self.steps_done += 1
        
        if self.steps_done % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())