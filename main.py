import gymnasium as gym
import torch
import numpy as np
import pandas as pd
import os
from src.agent import C51Agent, DQNAgent
from src.replay_buffer import ReplayBuffer

# ENV_NAME = "CartPole-v1"
ENV_NAME = "LunarLander-v3" 

EXPERIMENTS = [
    {"algo": "DQN", "atoms": 1},
    {"algo": "C51", "atoms": 5},
    {"algo": "C51", "atoms": 11},
    {"algo": "C51", "atoms": 51}
]

GLOBAL_CONFIG = {
    "device": "mps" if torch.backends.mps.is_available() else "cpu",
    "seed": 42,
    "gamma": 0.99,
    "epsilon_start": 1.0,
    "epsilon_end": 0.02,
    "epsilon_decay": 0.995,
}

def get_env_config(env_name, algo_type):
    """Renvoie la config optimisée selon le jeu ET l'algo"""
    
    # --- CONFIG CARTPOLE ---
    if env_name == "CartPole-v1":
        base = {
            "total_episodes": 400, 
            "max_steps": 500,
            "buffer_capacity": 20000, 
            "target_update_freq": 200,
            "v_min": 0.0, "v_max": 100.0
        }

        if algo_type == "DQN":
            base.update({"lr": 1e-4, "batch_size": 64})
        else: 
            base.update({"lr": 2e-4, "batch_size": 128})
            
    elif "LunarLander" in env_name:
        base = {
            "total_episodes": 500,
            "max_steps": 1000,
            "buffer_capacity": 50000,
            "target_update_freq": 500,
            "v_min": -300.0, "v_max": 300.0
        }
        if algo_type == "DQN":
            base.update({"lr": 5e-4, "batch_size": 64})
        else: # C51
            base.update({"lr": 5e-4, "batch_size": 128})
            
    return base

def run_experiment(algo_type, n_atoms):
    env_conf = get_env_config(ENV_NAME, algo_type)
    config = {**GLOBAL_CONFIG, **env_conf}
    
    if algo_type == "DQN" and ENV_NAME == "CartPole-v1":
        config["lr"] = 1e-3
        config["batch_size"] = 64
    
    run_name = f"{ENV_NAME}_{algo_type}"
    if algo_type == "C51": run_name += f"_{n_atoms}atoms"
    
    print(f"\n🚀 START: {run_name} | LR: {config['lr']} | Batch: {config['batch_size']}")

    env = gym.make(ENV_NAME)
    state_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    if algo_type == "DQN":
        agent = DQNAgent(state_dim, n_actions, config["device"], 
                         lr=config["lr"], gamma=config["gamma"], 
                         batch_size=config["batch_size"],
                         target_update_freq=config["target_update_freq"]) 
    else:
        agent = C51Agent(state_dim, n_actions, config["device"],
                         lr=config["lr"], gamma=config["gamma"], batch_size=config["batch_size"],
                         n_atoms=n_atoms, v_min=config["v_min"], v_max=config["v_max"],
                         target_update_freq=config["target_update_freq"])

    buffer = ReplayBuffer(state_dim, config["buffer_capacity"], config["device"])
    epsilon = config["epsilon_start"]
    history = []

    for episode in range(1, config["total_episodes"] + 1):
        state, _ = env.reset(seed=config["seed"] + episode)
        score = 0
        done = False
        
        while not done:
            action = agent.select_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            buffer.add(state, action, reward, next_state, float(done))
            state = next_state
            score += reward
            agent.learn(buffer)

        epsilon = max(config["epsilon_end"], epsilon * config["epsilon_decay"])
        history.append({"episode": episode, "score": score})
        
        if episode % 50 == 0:
            avg = np.mean([x["score"] for x in history[-50:]])
            print(f"[{algo_type}-{n_atoms}] Ep {episode} | Score: {score:.0f} | Avg: {avg:.0f} | Eps: {epsilon:.2f}")

    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    pd.DataFrame(history).to_csv(f"results/{run_name}.csv", index=False)
    torch.save(agent.policy_net.state_dict(), f"models/{run_name}.pth")
    env.close()

if __name__ == "__main__":
    for exp in EXPERIMENTS:
        run_experiment(exp["algo"], exp["atoms"])