import numpy as np
import torch
#l'interêt du buffer est de limité l'overfitting local causé par des états très proches
# au lieu de regarder l'état précédent pour l'agent, on pioche un souvenir aléatoirement
# ce qui nous permet d'avoir un apprentissage plus sain
class ReplayBuffer:
    def __init__(self, state_dim, capacity, device):
        self.device = device
        self.capacity = int(capacity)
        self.ptr = 0
        self.size = 0

        self.states = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, 1), dtype=np.int64) 
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)

    def add(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)

        return (
            torch.tensor(self.states[ind]).to(self.device),
            torch.tensor(self.actions[ind]).to(self.device),
            torch.tensor(self.rewards[ind]).to(self.device),
            torch.tensor(self.next_states[ind]).to(self.device),
            torch.tensor(self.dones[ind]).to(self.device)
        )
    
    def __len__(self):
        return self.size