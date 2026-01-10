# Distributional RL: Categorical DQN (C51) Implementation

A PyTorch implementation of **Categorical DQN (C51)** based on the seminal paper *"A Distributional Perspective on Reinforcement Learning"* (Bellemare et al., 2017).

> 🎓 **Academic Context:** This project was realized as part of the **Reinforcement Learning** course at **Institut Polytechnique de Paris** (IPP).

## 👥 Authors

* Quentin Lefebvre ([@qlefebvre](https://github.com/qlefebvre))
* Thomas Pouponneau ([LinkedIn](https://www.linkedin.com/in/thomas-pouponneau-39977a247/))
* Kwame Mbobda-Kuate ([LinkedIn](https://www.linkedin.com/in/kwame-mbobda-kuate/))

---

This project compares the performance and behavior of traditional **DQN** (Scalar Expectation) versus **C51** (Distributional) on Classic Control environments, with a focus on risk modeling in stochastic environments like *LunarLander-v3*.

## 📂 Project Structure
* `src/`: Source code for agents, models, and training loops.
* `presentation/`: Slides explaining the theory and results ([View PDF](presentation/presentation.pdf)).
* `results/`: Training logs and generated plots.

## 🚀 Key Results & Analysis

### 1. Performance: Sample Efficiency
**Environment:** LunarLander-v3

We observed a distinct trade-off between sample efficiency and expressivity:

- **DQN (Red):**  
  Learns faster on simple dynamics (Occam's razor), showing higher sample efficiency initially.

- **C51 (Orange – 51 Atoms):**  
  Shows a *“diesel effect”*. It starts slower due to higher parameter complexity but demonstrates strong asymptotic learning capabilities.

- **Failure Mode:**  
  Using too few atoms (e.g., 5 atoms) with a wide support range leads to a loss of resolution, causing the agent to fail.

---

### 2. Risk Modeling — *The “Why” of C51*

The main advantage of C51 is not just the score, but what the agent *“sees”*.

![C51 belief distribution before risky landing](results/Distrib.png)

- **Belief State Snapshot:**  
  Snapshot of the agent’s belief state before a risky landing.

- **Bimodality:**  
  Unlike DQN which outputs a single mean scalar (Q ≈ 53), C51 explicitly models two outcomes:
  - A high probability of success (right peak, +70)
  - A non-negligible risk of crashing (left bump, −100)

- **Safety:**  
  This ability to capture aleatoric uncertainty is critical for safety-sensitive applications like robotics.

---

## 🛠️ Installation

### Clone the repository

    git clone https://github.com/ton-username/rl-c51-project.git
    cd rl-c51-project

### Install dependencies

    pip install -r requirements.txt

---

## 💻 Usage

### Training an Agent

You can train both DQN and C51 agents using `main.py`.  
The script automatically handles device selection (MPS for Apple Silicon, CUDA, or CPU).

**Run Standard DQN on CartPole:**

    python main.py --env CartPole-v1 --algo DQN

**Run C51 on LunarLander (51 atoms):**

    python main.py --env LunarLander-v3 --algo C51 --atoms 51

### Visualizing the Distribution

To see what the agent actually predicts (the bimodal graph shown above):

    python visualize_distribution.py

---

## 🧠 Architectures & Implementation Details

We adapted the architecture from the original Atari paper (CNNs) to fit Classic Control inputs (vector observations) suitable for training on consumer hardware (Apple M3).

- **Backbone:**  
  2-layer MLP (128 units, ReLU)

- **DQN Head:**  
  Linear layer outputting 1 scalar per action

- **C51 Head:**  
  Linear layer outputting N logits per action, followed by a Softmax over the atom dimension

- **Loss Functions:**
  - DQN: Huber Loss (Smooth L1)
  - C51: Cross-Entropy between the projected target distribution and the current prediction (KL Divergence)

---

## 📚 References

- Bellemare, M. G., Dabney, W., & Munos, R. (2017).  
  *A Distributional Perspective on Reinforcement Learning.* ICML.

- Kwame Mbobda-Kuate, Quentin Lefebvre, Thomas Pouponneau (2026).  
  *Categorical DQN: Distributional Reinforcement Learning.*  
  Project report / presentation.  
  📄 [`Distributional_RL.pdf`](presentation/presentation.pdf)
