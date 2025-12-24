Understanding Double DQN Through a Visual Tutorial
French Solitaire Case Study

This repository accompanies the coursework submission
“Understanding Double DQN Through a Visual Tutorial: French Solitaire Case Study”.

The project investigates the learning dynamics of Double Deep Q-Networks (Double DQN) using the deterministic 7×7 French Solitaire environment.
Rather than focusing on final performance, the emphasis is on interpretability, training stability, and visual analysis of intermediate signals such as reward transitions, loss dynamics, and behavioural metrics.

1. Project Overview

This work is based on an existing open-source DQN implementation for French Solitaire, which has been modified and extended to support:

Explicit Double DQN target computation

Action masking for invalid moves

Controlled ablation on target network update frequency

Clear visualisation of training dynamics (reward, loss, ε, behaviour)

The goal is to demonstrate why Double DQN improves stability, not merely that it works.

2. My Contributions (Relative to the Original Project)

Compared to the original implementation, the following changes were made:

Double DQN target formulation

Action selection using the online network

Action evaluation using the target network

Action masking

Invalid actions are masked both during action selection and target computation

Prevents illegal moves from influencing learning

Modified network architecture

Baseline MLP: 128–128 hidden units

Experimental MLP: 256–256–128 hidden units

Architecture kept identical for online and target networks

Ablation study

Target network update frequency:

Baseline: every 100 steps

Slow update: every 1000 steps

Training visualisation

Reward, loss, ε, pegs remaining, episode length, and win rate

Direct comparison between update strategies

These changes are analysed and discussed in detail in the accompanying article.

3. Repository Structure
french-solitaire/
│
├── agent/
│   ├── dqn.py              # DQN / Double DQN agent (action masking, replay buffer)
│   ├── networks.py         # Q-network architectures
│   └── replay_buffer.py
│
├── env/
│   └── french_solitaire_env.py   # 7×7 French Solitaire environment
│
├── scripts/
│   └── train_dqn.py        # Training loop and argument parsing
│
├── figures_compare/        # Comparison figures used in the article
├── compare_plots/          # Additional training curves
├── plot_compare_runs.py    # Script to generate comparison plots
│
├── train.py                # Entry point for training
├── model_config.json       # Model configuration
└── README.md

4. Reproducibility: How to Run
4.1 Environment setup
conda create -n french-solitaire python=3.10
conda activate french-solitaire
pip install -r requirements.txt

4.2 Training (baseline configuration)
python train.py \
  --algo dqn \
  --episodes 10000 \
  --target_update_freq 100

4.3 Training (slow target update ablation)
python train.py \
  --algo dqn \
  --episodes 10000 \
  --target_update_freq 1000

4.4 Plotting comparison results
python plot_compare_runs.py


Generated figures will be saved under figures_compare/ and compare_plots/.

5. Outputs

The experiments generate:

Training curves:

Reward vs steps

Loss vs steps

ε vs steps

Behavioural metrics:

Pegs remaining

Episode length

Win rate

Final evaluation table comparing update strategies

These outputs correspond directly to the figures and tables referenced in the article.

6. Coursework Article

📄 Medium article (final submission):
https://medium.com/@scycf1/understanding-double-dqn-through-a-visual-tutorial-french-solitaire-case-study-92c357a0986d

The article explains:

Why Double DQN reduces overestimation

How action masking affects stability

How target update frequency shapes learning dynamics

7. Academic Integrity & Attribution

This project is based on an existing open-source French Solitaire DQN implementation.
The original codebase provided the initial environment structure and baseline agent.

All modifications, experiments, architectural changes, ablations, visual analysis, and written explanations were implemented by the author for coursework purposes.

This repository is intended solely for academic submission and demonstration.