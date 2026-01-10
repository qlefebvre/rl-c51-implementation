import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_theme(style="darkgrid")
plt.rcParams.update({'font.size': 12})

def plot_all_comparisons(env_name):
    plt.figure(figsize=(12, 7))
    
    experiments = [
        ("DQN", 1, "DQN (Baseline)", "red"),
        ("C51", 11, "C51 (11 atomes)", "blue"),
        ("C51", 51, "C51 (51 atomes)", "orange")
    ]
    
    for algo, atoms, label, color in experiments:
        run_name = f"{env_name}_{algo}"
        if algo == "C51":
            run_name += f"_{atoms}atoms"
        
        filename = f"results/{run_name}.csv"
        
        if not os.path.exists(filename):
            print(f"⚠️ Manquant : {filename} (Passé)")
            continue
            
        df = pd.read_csv(filename)
        
        window = 20 if "CartPole" in env_name else 40
        df["score_smooth"] = df["score"].rolling(window=window, min_periods=1).mean()
        
        plt.plot(df["episode"], df["score"], alpha=0.1, color=color) # Trace brute légère
        plt.plot(df["episode"], df["score_smooth"], linewidth=2, label=label, color=color)

    if "CartPole" in env_name:
        plt.axhline(y=475, color='grey', linestyle='--', label="Résolu (475)")
    elif "LunarLander" in env_name:
        plt.axhline(y=200, color='grey', linestyle='--', label="Résolu (200)")

    plt.title(f"Comparaison DQN vs C51 (Distributional RL) sur {env_name}", fontsize=16)
    plt.xlabel("Épisodes")
    plt.ylabel("Score Moyen")
    plt.legend(loc="lower right")
    plt.tight_layout()
    
    save_name = f"results/comparaison_totale_{env_name}.png"
    plt.savefig(save_name, dpi=300)
    print(f"Graphique généré : {save_name}")
    plt.show()

if __name__ == "__main__":
    ENV_TO_PLOT = "CartPole-v1" 
    # ENV_TO_PLOT = "LunarLander-v3"
    
    plot_all_comparisons(ENV_TO_PLOT)