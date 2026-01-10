import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.agent import C51Agent

ENV_NAME = "LunarLander-v3" 
ATOMS = 51
V_MIN = -300
V_MAX = 300
MODEL_PATH = f"models/{ENV_NAME}_C51_{ATOMS}atoms.pth"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

def plot_agent_mind():
    env = gym.make(ENV_NAME, render_mode="human")
    
    agent = C51Agent(env.observation_space.shape[0], env.action_space.n, DEVICE, 
                     n_atoms=ATOMS, v_min=V_MIN, v_max=V_MAX)
    
    try:
        agent.policy_net.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        agent.policy_net.eval()
    except FileNotFoundError:
        print("Modèle introuvable. Entraîne d'abord !")
        return

    print("Lancement... Appuie sur 'Ctrl+C' dans le terminal pour arrêter et fermer.")
    
    state, _ = env.reset()
    done = False
    
    while not done:
        state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            log_probs = agent.policy_net(state_t)
            probs = log_probs.exp().cpu().numpy()[0]
            q_values = agent.policy_net.get_q_value(state_t).cpu().numpy()[0]
        
        action = q_values.argmax()
        
        
        next_state, reward, term, trunc, _ = env.step(action)
        done = term or trunc
        state = next_state
        
        if "LunarLander" in ENV_NAME and state[1] < 0.2 and abs(state[4]) > 0.1:
            print(">>> MOMENT CRITIQUE DÉTECTÉ : Affichage de la distribution <<<")
            env.close()
            
            support = np.linspace(V_MIN, V_MAX, ATOMS)
            plt.figure(figsize=(12, 6))

            actions_labels = ["Do Nothing", "Left Engine", "Main Engine", "Right Engine"]
            
            for a in range(env.action_space.n):
                plt.plot(support, probs[a], label=f"{actions_labels[a]} (Q={q_values[a]:.1f})", linewidth=2)
                plt.fill_between(support, probs[a], alpha=0.1)
                
            plt.title("Distribution de probabilité des Retours (Ce que voit l'agent)")
            plt.xlabel("Retour (Reward cumulé futur)")
            plt.ylabel("Probabilité")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.show()
            break

    env.close()

if __name__ == "__main__":
    plot_agent_mind()