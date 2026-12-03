# DeMTS: Denoising Trajectories as Multivariate Time Series for Hallucination Detection in Diffusion Language Models

<p align="center">
  <img src="./figures/framework.png" width="850">
</p>

<p align="center">
  <em>Figure 1: DeMTS converts token-level denoising signals into latent variables, models their temporal evolution and inter-variable interactions, and predicts hallucination from the resulting trajectory representation.</em>
</p>

## Overview

DeMTS is a hallucination detector for diffusion language models. Instead of judging only the final generated answer, DeMTS uses the full denoising trajectory produced during generation. The key observation is that hallucination evidence is often reflected in how token uncertainty evolves, stabilizes, or fluctuates across denoising steps.

Given a token-by-step uncertainty trajectory extracted from a diffusion language model, DeMTS treats hallucination detection as a multivariate temporal modeling problem. The method first converts unstable token-position signals into latent variables with more consistent identities, then jointly models variable-wise temporal dynamics and stage-adaptive inter-variable interactions.

The complete framework contains two main components:

1. **Trajectory-Preserving Token-to-Variable Assignment (T2V)** maps schedule-biased token signals into stable latent variables while preserving fine-grained denoising dynamics.
2. **Dynamic Multivariate Temporal Modeling (DMTM)** models both cross-variable dependencies and the temporal evolution of each latent variable for hallucination prediction.

## Data & Models

### Datasets

[Dataset download links and expected file layout](data/README.md)

The loader looks in the repository's `data/` directory by default. To use another directory, set `DEMTS_DATA_DIR` before preparing the data and running the scripts. Git ignores downloaded and prepared datasets in `data/`.

Run the preparation commands from the repository root.

```bash
export DEMTS_DATA_DIR="${DEMTS_DATA_DIR:-$PWD/data}"
mkdir -p "$DEMTS_DATA_DIR"
```

For TriviaQA, download `triviaqa-unfiltered.tar.gz` and place it in the data directory.

```bash
tar -xzf "$DEMTS_DATA_DIR/triviaqa-unfiltered.tar.gz" -C "$DEMTS_DATA_DIR" \
  triviaqa-unfiltered/unfiltered-web-train.json \
  triviaqa-unfiltered/unfiltered-web-dev.json
```

For HotpotQA or CommonsenseQA, install the Hugging Face `datasets` package and run the matching preparation command. If you already have the prepared ZIP archives, extract them into `DEMTS_DATA_DIR` so the directories match the table.

```bash
# HotpotQA
python - <<'PY'
from datasets import load_dataset
from hallucination_data.resource_paths import dataset_root

dataset = load_dataset("hotpotqa/hotpot_qa", "distractor")
dataset.save_to_disk(str(dataset_root() / "hotpot_qa_distractor"))
PY
```

```bash
# CommonsenseQA
python - <<'PY'
from datasets import load_dataset
from hallucination_data.resource_paths import dataset_root

dataset = load_dataset("tau/commonsense_qa")
dataset.save_to_disk(str(dataset_root() / "commonsense_qa"))
PY
```

### Model checkpoints

| Role | Default Hugging Face checkpoint | Environment variable for a local checkpoint or another model ID |
| --- | --- | --- |
| LLaDA trajectory generation and token embeddings | [GSAI-ML/LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct) | `DEMTS_LLADA_INSTRUCT_MODEL` |
| LLaDA generation with `--model Base` | [GSAI-ML/LLaDA-8B-Base](https://huggingface.co/GSAI-ML/LLaDA-8B-Base) | `DEMTS_LLADA_BASE_MODEL` |
| Dream trajectory generation and token embeddings | [Dream-org/Dream-v0-Instruct-7B](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B) | `DEMTS_DREAM_MODEL` |
| Answer judging | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | `DEMTS_QWEN_MODEL` |

Transformers downloads and caches the default checkpoints on first use. For a local snapshot, set the corresponding variable to its directory. The repository ignores `weights/`, which can hold local snapshots. Use the same LLaDA Instruct checkpoint for generation and training so the saved token IDs match the embedding table.

The table lists public defaults. To reproduce a run that used a local snapshot, point the relevant variable to that snapshot.

## Workflow

Configure the intermediate artifact paths in the generation, judging, packaging, and training scripts before running this workflow on a new machine. The dataset and model settings above control the raw inputs and checkpoints.

### 1. Extract Diffusion Language Model Denoising Trajectories

Generate intermediate denoising outputs and token uncertainty trajectories:

```bash
CUDA_VISIBLE_DEVICES=0 python -m hallucination_data.generate_llada_trajectories \
  --dataset triviaqa \
  --task train \
  --gen_length 64

CUDA_VISIBLE_DEVICES=0 python -m hallucination_data.generate_llada_trajectories \
  --dataset triviaqa \
  --task test \
  --gen_length 64
```

### 2. Build Hallucination Labels

Use the judge model to label generated answers:

```bash
CUDA_VISIBLE_DEVICES=0 python -m hallucination_data.label_generated_answers \
  --dataset triviaqa \
  --gen_length 64
```

The label convention used by the training code is:

```text
0: hallucinated
1: non-hallucinated
```

### 3. Build Training Tensors

Convert generated entropy, token trajectories, and labels into train, validation, and test tensors:

```bash
python -m hallucination_data.build_training_dataset \
  --dataset triviaqa \
  --gen_length 64 \
  --LLM llada
```

### 4. Train DeMTS

Train the hallucination detector:

```bash
CUDA_VISIBLE_DEVICES=0 python train_main.py \
  --dataset triviaqa \
  --gen_length 64 \
  --LLM llada \
  --embedding_dim 4096
```

## Main Arguments

| Argument            | Description                                                                   |
| ------------------- | ----------------------------------------------------------------------------- |
| `--dataset`       | Dataset name:`triviaqa`, `hotpotqa`, or `commonsenseqa`                 |
| `--gen_length`    | Generation length and number of denoising steps used in trajectory extraction |
| `--LLM`           | Diffusion language model backbone, such as `llada` or `dream`             |
| `--embedding_dim` | Token embedding dimension after projection or reduction                       |
| `--num_channels`  | Number of latent variables used by TTA                                        |
| `--traj_weight`   | Weight of the Amplitude Preservation loss                                    |
| `--traj_eta`      | Weight for Direction Consistency Loss            |
| `--batch_size`    | Training batch size                                                           |
| `--num_epochs`    | Maximum number of training epochs                                             |


## Acknowledgements

We gratefully acknowledge [TraceDet](https://github.com/chang-sx/TraceDet). This repository benefits from the released TraceDet codebase, and we thank the authors for making their work publicly available.

We also thank the authors of the following papers for releasing the datasets used in DeMTS.

- **TriviaQA** (Joshi et al., ACL 2017). [TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension](https://aclanthology.org/P17-1147/).
- **HotpotQA** (Yang et al., EMNLP 2018). [HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering](https://aclanthology.org/D18-1259/).
- **CommonsenseQA** (Talmor et al., NAACL 2019). [CommonsenseQA: A Question Answering Challenge Targeting Commonsense Knowledge](https://aclanthology.org/N19-1421/).
