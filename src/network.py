import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class C51Network(nn.Module):
    def __init__(self, state_dim, n_actions, n_atoms=51, v_min=-10, v_max=10):
        """
        Architecture C51 (Categorical DQN).
        
        Args:
            state_dim (int): Dimension de l'entrée (ex: 4 pour CartPole, 8 pour LunarLander)
            n_actions (int): Nombre d'actions possibles
            n_atoms (int): Nombre d'atomes pour discrétiser la distribution (51 par défaut)
            v_min (float): Borne inférieure du support
            v_max (float): Borne supérieure du support
        """
        super(C51Network, self).__init__()
        
        self.n_actions = n_actions
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max
        
        self.register_buffer("support", torch.linspace(v_min, v_max, n_atoms))

        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        
        self.fc_out = nn.Linear(128, n_actions * n_atoms)

    def forward(self, x):
        x = self.feature_layer(x)
        x = self.fc_out(x)
        x = x.view(-1, self.n_actions, self.n_atoms)
        log_probs = F.log_softmax(x, dim=2) 
        probs = F.softmax(x, dim=2)         
        
        return log_probs

    def get_q_value(self, x):
        """
        Calcule la Q-value (espérance de la distribution) pour choisir l'action.
        Q(s, a) = sum(p_i * z_i)
        """
        with torch.no_grad():
            log_probs = self.forward(x)
            probs = torch.exp(log_probs)
            expected_q = (probs * self.support).sum(dim=2)
            
        return expected_q