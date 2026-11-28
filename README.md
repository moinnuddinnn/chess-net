# CHESS-NET

![Status](https://img.shields.io/badge/status-under_development-orange)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/framework-PyTorch-red)
![License](https://img.shields.io/badge/license-MIT-green)

A neural chess position evaluator based on convolutional neural
networks, supervised learning, and historical chess games.

## Overview

CHESS-NET is a machine learning research and engineering project
that investigates how neural networks can learn to evaluate chess
positions from historical game outcomes.

Instead of relying exclusively on handcrafted evaluation functions,
CHESS-NET aims to learn positional features directly from chessboard
representations.

The long-term objective is to develop a playable neural chess engine
combining deep learning, game-tree search, and reinforcement learning.

## Core Objectives

- Represent chess positions as 8 x 8 x 12 binary tensors.
- Parse and replay historical chess games using python-chess.
- Generate supervised learning datasets from PGN files.
- Train convolutional neural networks to predict game outcomes.
- Evaluate model accuracy, loss, and probability calibration.
- Develop an inference interface for arbitrary chess positions.
- Integrate neural evaluation with classical search algorithms.
- Explore self-play and reinforcement learning.

## Architecture

```mermaid
flowchart TD
    A[Historical Chess Games - PGN] --> B[PGN Parser]
    B --> C[Game Replay]
    C --> D[Chessboard Tensor Encoder]
    D --> E[Dataset Generation]
    E --> F[PyTorch DataLoader]
    F --> G[Convolutional Neural Network]
    G --> H[Win Draw Loss Prediction]
    H --> I[Position Evaluation]
    I --> J[Chess Search Engine - Planned]
```

## Mathematical Formulation

### Board Representation

Each chess position is represented by a binary tensor:

$$
X \in \{0,1\}^{8 \times 8 \times 12}
$$

The twelve channels correspond to the six chess piece types
for each of the two opposing sides.

| Channel | Piece |
| --- | --- |
| 0 | White Pawn |
| 1 | White Knight |
| 2 | White Bishop |
| 3 | White Rook |
| 4 | White Queen |
| 5 | White King |
| 6 | Black Pawn |
| 7 | Black Knight |
| 8 | Black Bishop |
| 9 | Black Rook |
| 10 | Black Queen |
| 11 | Black King |

The initial representation may later be extended to include
side to move, castling rights, en passant, and position history.

### Outcome Prediction

The neural network approximates a function:

$$
f_\theta : \{0,1\}^{8 \times 8 \times 12}
\rightarrow \Delta^2
$$

where the output is a probability distribution over three outcomes:

- White wins
- Draw
- Black wins

$$
P(W) + P(D) + P(B) = 1
$$

### Position Evaluation

A scalar evaluation can be derived from the predicted probabilities:

$$
V(s) = P(W \mid s) - P(B \mid s)
$$

where:

$$
V(s) \in [-1,1]
$$

### Training Objective

The network is trained using categorical cross-entropy:

$$
\mathcal{L}(\theta)
=
-\frac{1}{N}
\sum_{i=1}^{N}
\sum_{c=1}^{3}
y_{ic}\log p_{ic}
$$

Training labels are obtained from the final outcomes of historical
chess games.

These labels reflect actual game results rather than guaranteed
outcomes under optimal play.

## Planned Repository Structure

```text
chess-net/
├── src/
│   └── chessnet/
│       ├── encoding/
│       ├── data/
│       ├── models/
│       ├── training/
│       ├── evaluation/
│       ├── search/
│       └── cli/
├── tests/
├── configs/
├── scripts/
├── experiments/
├── docs/
├── data/
├── runs/
├── pyproject.toml
├── LICENSE
└── README.md
```

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Core programming language |
| PyTorch | Deep learning framework |
| NumPy | Numerical computation |
| python-chess | Chess logic and PGN processing |
| Matplotlib | Experiment visualization |
| Pytest | Automated testing |
| GitHub Actions | Continuous integration |
| Lichess | Historical chess datasets |

## Data Sources

The primary planned training data source is the Lichess Open Database.

https://database.lichess.org/

Games will be split at the game level rather than the individual
position level to reduce training and evaluation data leakage.

## Research Questions

1. Can a CNN learn meaningful chess evaluation without handcrafted
   positional features?
2. How does network depth affect position evaluation accuracy?
3. How does the quantity of training data affect generalization?
4. How accurately can historical outcomes predict positional strength?
5. How does a neural evaluation function perform when integrated
   with alpha-beta search?
6. Can self-play improve the learned evaluation function?

## Evaluation Metrics

The project will investigate:

- Training and validation loss
- Win-draw-loss classification accuracy
- Class-specific precision and recall
- Confusion matrices
- Probability calibration
- Inference latency
- Search performance
- Playing strength against baseline chess engines

## Development Roadmap

- [x] Block 0: Repository initialization
- [ ] Block 1: Project infrastructure
- [ ] Block 2: Board tensor encoding
- [ ] Block 3: PGN parsing and game replay
- [ ] Block 4: Dataset generation
- [ ] Block 5: Data loading
- [ ] Block 6: CNN architecture
- [ ] Block 7: Training engine
- [ ] Block 8: Validation and evaluation
- [ ] Block 9: Model checkpointing
- [ ] Block 10: Position inference
- [ ] Block 11: Command-line interface
- [ ] Block 12: Lichess integration
- [ ] Block 13: Training experiments
- [ ] Block 14: Visualization
- [ ] Block 15: Residual networks
- [ ] Block 16: Minimax search
- [ ] Block 17: Alpha-beta pruning
- [ ] Block 18: Move ordering
- [ ] Block 19: UCI interface
- [ ] Block 20: Interactive interface
- [ ] Block 21: Policy and value networks
- [ ] Block 22: Monte Carlo Tree Search
- [ ] Block 23: Self-play and reinforcement learning

## Development Workflow

All major features are implemented in independent feature branches.

Each development block follows this workflow:

1. Create a feature branch.
2. Implement the feature.
3. Write automated tests.
4. Run the test suite.
5. Commit the implementation.
6. Open a pull request.
7. Review and merge into main.

## Installation

Installation instructions will be added when the project
infrastructure is implemented in Block 1.

## Project Status

CHESS-NET is currently under active development.

The initial milestone is a reproducible supervised-learning CNN
capable of predicting chess game outcomes from board positions.

## License

MIT License.
