# 🐦 Flappy Bird DQN Agent

A Deep Q-Network (DQN) agent, built from scratch in **PyTorch**, that learns to play Flappy Bird using the [`flappy-bird-gymnasium`](https://github.com/markub3327/flappy-bird-gymnasium) environment.

## Demo
<p align="center">
<img width="350" height="624" alt="FlappybirdGIF-ezgif com-resize" src="https://github.com/user-attachments/assets/75e712af-1b21-487d-a38e-60fc107d93f8" />

</p>

## Features

- DQN implemented from scratch (no RL libraries like Stable-Baselines3)
- Experience replay buffer (FIFO, uniform sampling)
- Separate **policy** and **target** networks
- Epsilon-greedy exploration with exponential decay
- Hyperparameters kept in a YAML file for easy tuning
- Automatically saves the best-performing model during training
- Manual play mode so you can compare yourself against the agent

## Project Structure

```
.
├── agent.py              # Training + evaluation loop (entry point)
├── dqn.py                # Neural network (Q-network) definition
├── experience_replay.py  # Replay memory
├── game_flappy_bird.py   # Play the game yourself with the SPACE key
├── parameters.yaml       # Hyperparameters
├── requirements.txt
├── runs/
│   ├── flappybirdvo.pt   # Trained model weights (best reward)
│   └── flappybirdvo.log  # Log of best-reward milestones
└── assets/               # Screenshots / GIFs used in this README
```

## How It Works

**Environment:** `FlappyBird-v0` from Gymnasium. The observation is a 12-dimensional state vector and there are 2 actions: do nothing or flap.

**Reward:** +0.1 for every frame the bird stays alive, +1 for passing a pipe, and -1 for dying. So the total episode reward is not the same as the number of pipes crossed.

**Network:** a simple MLP.

```
Input (12) → Linear(256) → ReLU → Linear(2)   # Q-value for each action
```

**Learning:** the agent stores `(state, action, next_state, reward, terminated)` transitions in a replay buffer, samples random mini-batches, and minimises the MSE between the current Q-values and the Bellman target:

```
target = r + γ · max_a' Q_target(s', a')    (just r if the episode terminated)
```

The target network is periodically synced with the policy network to stabilise training. An episode is also ended once it reaches the reward threshold (1000).

### Hyperparameters (`parameters.yaml`)

| Parameter | Value | Description |
|---|---|---|
| `epsilon_init` | 1.0 | Starting exploration rate |
| `epsilon_min` | 0.05 | Minimum exploration rate |
| `epsilon_decay` | 0.9995 | Epsilon multiplier applied after each episode |
| `replay_memory_size` | 100000 | Replay buffer capacity |
| `mini_batch_size` | 32 | Batch size per optimisation step |
| `network_sync_rate` | 10 | Steps between policy → target syncs |
| `alpha` | 0.001 | Learning rate (Adam) |
| `gamma` | 0.99 | Discount factor |
| `reward_threshold` | 1000 | Max reward per episode before it is ended |

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

The code automatically uses **Apple MPS**, **CUDA**, or **CPU**, whichever is available.

## Usage

### Watch the trained agent play

```bash
python agent.py flappybirdvo
```

### Train from scratch

```bash
python agent.py flappybirdvo --train
```

Training runs until you stop it manually (`Ctrl + C`). The best model is saved to `runs/flappybirdvo.pt` and progress is appended to `runs/flappybirdvo.log`.

> ⚠️ Training overwrites the existing model in `runs/`. Back it up first if you want to keep it.

### Play it yourself

```bash
python game_flappy_bird.py
```

Press **SPACE** to flap.

## Results

| Metric | Value |
|---|---|
| Best episode reward | ~14.0 |
| Episode where best was reached | 36,518 |

Training log showing the best reward improving over time:

<img width="578" height="455" alt="image" src="https://github.com/user-attachments/assets/4d175ae4-c0a8-46a8-a936-cd2328ae6e24" />


*The log contains multiple training runs appended one after another. The best result, ~14.0, was reached at episode 36,518.*

## Possible Improvements

- Double DQN / Dueling DQN
- Prioritised experience replay
- Plot reward curves with Matplotlib or TensorBoard
- Add a separate evaluation script that reports average score over N episodes

## Tech Stack

Python · PyTorch · Gymnasium · Pygame · PyYAML

## Author 
Daman Dhillon  |
[LinkedIn](https://https://www.linkedin.com/in/daman-jeet-kaur-dhillon-324191312/) | [GitHub](https://github.com/DamanDhillon16)   
Copyright (c) 2026 Daman Dhillon. All rights reserved.
