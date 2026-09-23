# ESC-Net Reimplementation

We are students in the Master of Science in Artificial Intelligence (MSAI) program at Nanyang Technological University (NTU), Singapore.

This repository was created as part of our group project to reimplement and study the ESC-Net paper.

Paper: <https://arxiv.org/abs/2411.14723>

This is an academic group project whose purpose is to understand, reproduce, and reimplement ESC-Net. It is not the official ESC-Net implementation, and the implementation is not complete. Each group member is responsible for studying the relevant portions of the paper and determining how to implement their assigned component.

## Team Responsibilities

| Member | Main Responsibility |
|--------|---------------------|
| Member 1 | Data + CLIP feature pipeline |
| Member 2 | Pseudo-Prompt Generator (PPG) |
| Member 3 | SAM decoder + Vision-Language Fusion (VLF) |
| Member 4 | Training, evaluation, experiments, and integration |

## Repository Structure

- `src/escnet/data`: Dataset and preprocessing work.
- `src/escnet/clip`: CLIP-related components.
- `src/escnet/ppg`: Pseudo-Prompt Generator work.
- `src/escnet/models`: ESC-Net architecture, SAM-related components, VLF, decoder, and related model work.
- `src/escnet/training`: Training-related code.
- `src/escnet/evaluation`: Evaluation and metrics.
- `src/escnet/utils`: Shared utilities created by the team when needed.
- `configs`: Experiment and configuration files created as needed.
- `scripts`: Training, evaluation, and experiment entry points created later by the team.
- `tests`: Unit and integration tests created as implementation progresses.
- `docs`: Project documentation created as needed.
- `data`: Local datasets. Never committed.
- `checkpoints`: Model checkpoints. Never committed.
- `outputs`: Experiment outputs. Never committed.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

The group will select any CLIP- or SAM-specific packages while implementing the paper.

## Development Workflow

Suggested branches are `feat/data-clip`, `feat/ppg`, `feat/sam-vlf`, and `feat/train-eval`.

1. Pull the latest `main` branch.
2. Create or update your feature branch.
3. Work primarily in your assigned component.
4. Commit small, logical changes.
5. Push your branch.
6. Open a pull request.
7. Review the changes before merging into `main`.

## Project Status

- [ ] Read and understand ESC-Net paper
- [ ] Dataset and CLIP pipeline
- [ ] Pseudo-Prompt Generator
- [ ] SAM / ESC architecture
- [ ] Vision-Language Fusion
- [ ] Segmentation output
- [ ] Training pipeline
- [ ] Evaluation pipeline
- [ ] End-to-end reproduction
- [ ] Experiments / ablations
- [ ] Final report and presentation
