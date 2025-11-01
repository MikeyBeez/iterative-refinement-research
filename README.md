# Iterative Refinement Research

## Breaking Through Convergence Plateaus in Neural Language Models

This repository explores a novel training technique that achieves 24-28% performance improvement on converged language models by training fresh classifiers on frozen transformer representations.

## Key Discovery

When a transformer language model plateaus during training, the representations in the penultimate layer continue to contain more information than the final classifier can extract. By freezing these representations and training a fresh classifier (Stage 2), we achieve significant performance gains that Stage 1 training alone cannot reach.

### Results on Tiny Shakespeare (7-layer, 6-head transformer)

- **Stage 1 (baseline)**: 1.4744 loss (converged after 10K steps)
- **Stage 2 (refined classifier)**: 1.0688 loss (27.5% improvement)
- **Architecture**: 384-dim embeddings, 21M parameters total

## Research Direction: Adaptive Inference with Learned Routing

Building on the iterative refinement discovery, we're exploring:

1. **Router-based adaptive computation**: Training a lightweight router to decide when Stage 1 is sufficient vs. when Stage 2 refinement is needed
2. **Three-way classification**: Fast path (Stage 1) / Refined path (Stage 2) / Uncertain (refuse to answer)
3. **Hallucination prevention**: Using router uncertainty detection to prevent generating unreliable outputs

### Hypothesis

This approach could:
- Enable 1.5-2x inference speedup by using Stage 1 for easy tokens
- Improve output quality by using Stage 2 for hard tokens
- Reduce hallucinations by refusing when both stages would fail
- Provide a principled approach to uncertainty quantification

## Experimental Setup

### Platform
- **Training**: Pop!_OS system (local execution)
- **Development**: macOS with Claude Brain system
- **Model**: Karpathy's nanoGPT (modified for iterative refinement)

### Datasets
1. **Tiny Shakespeare**: Small-scale validation (~1MB, character-level)
2. **GPT-2 scale**: Scaling experiments (124M-350M parameters)

## Repository Structure

```
iterative-refinement-research/
├── experiments/          # Experimental code and configurations
│   ├── tiny_shakespeare/ # Small-scale experiments
│   ├── gpt2_small/      # 124M parameter experiments
│   └── router/          # Adaptive routing experiments
├── models/              # Saved model checkpoints
├── results/             # Experimental results and plots
├── notebooks/           # Analysis notebooks
└── scripts/             # Utility scripts
```

## Installation

### On Pop!_OS (Training System)

```bash
# Clone nanoGPT (we'll modify it)
git clone https://github.com/karpathy/nanoGPT.git experiments/nanogpt

# Install dependencies
pip install torch numpy transformers datasets tiktoken wandb tqdm

# Prepare Tiny Shakespeare dataset
cd experiments/nanogpt/data/shakespeare
python prepare.py
```

## Quick Start

### 1. Train Stage 1 (Baseline)

```bash
cd experiments/nanogpt
python train.py config/train_shakespeare_char.py
```

### 2. Train Stage 2 (Iterative Refinement)

```bash
# Freeze transformer, train fresh classifier on penultimate representations
python train_stage2.py --checkpoint=ckpt.pt --frozen_layers=all
```

### 3. Train Router (Adaptive Inference)

```bash
# Train router to predict when Stage 2 is needed
python train_router.py --stage1=stage1_ckpt.pt --stage2=stage2_ckpt.pt
```

## Citation

```bibtex
@misc{bonsignore2025iterative,
  title={Iterative Refinement: Breaking Through Convergence Plateaus in Neural Language Models},
  author={Bonsignore, Michael},
  year={2025},
  note={Research in progress}
}
```

## License

MIT License - See LICENSE file for details

## Contact

Michael Bonsignore - mbonsign@gmail.com

**Note**: This is active research. Code and results will be updated as experiments progress.

## Acknowledgments

- Andrej Karpathy for nanoGPT - the perfect foundation for this research
- Claude (Anthropic) for research assistance and architectural guidance
