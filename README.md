# ESMFold Inference Script

This repository contains a minimal protein-structure prediction workflow built around Hugging Face's `facebook/esmfold_v1` model. The project is centered on a single script, [folding.py](./folding.py), that:

1. Loads the ESMFold tokenizer and model.
2. Moves the model and tokenized sequence to the GPU.
3. Runs structure inference for a hard-coded amino-acid sequence.
4. Converts model outputs into PDB text.
5. Prepares a `py3Dmol` viewer for 3D visualization.

The codebase is intentionally small, but the runtime behavior is still non-trivial because it depends on PyTorch, Transformers, ESMFold/OpenFold utilities, CUDA, and notebook-style 3D rendering.

## Documentation Map

- [Architecture](./docs/architecture.md)
- [Execution Flow](./docs/execution-flow.md)
- [Usage and Limitations](./docs/usage-and-limitations.md)

## Repository Layout

```text
esmfold/
├── folding.py
├── requirements.txt
└── docs/
    ├── architecture.md
    ├── execution-flow.md
    └── usage-and-limitations.md
```

## What The Script Does

The script performs one forward pass of the ESMFold model on the GNAT1 protein sequence embedded in the file. After inference, it reconstructs atom coordinates from the model output tensors and serializes the prediction into PDB format.

It does not currently provide:

- a command-line interface
- a Python package structure
- configuration files
- batch processing
- PDB file export to disk
- CPU fallback behavior
- tests or benchmarking harnesses

## High-Level Flow

```mermaid
flowchart TD
    A["Load tokenizer<br/>AutoTokenizer.from_pretrained"] --> B["Load model<br/>EsmForProteinFolding.from_pretrained"]
    B --> C["Move model to CUDA<br/>model.cuda()"]
    C --> D["Apply performance tweaks<br/>half precision for ESM, TF32 matmul"]
    D --> E["Tokenize hard-coded protein sequence"]
    E --> F["Move input IDs to CUDA"]
    F --> G["Run inference under torch.no_grad()"]
    G --> H["Convert atom14 coordinates to atom37"]
    H --> I["Build OpenFold Protein objects"]
    I --> J["Serialize prediction to PDB text"]
    J --> K["Create py3Dmol viewer"]
```

## Main Components

### 1. Model and Tokenizer Initialization

The script uses Hugging Face Transformers APIs to load:

- `AutoTokenizer` for protein-sequence tokenization
- `EsmForProteinFolding` for end-to-end structure prediction

Both are initialized from the same pretrained checkpoint: `facebook/esmfold_v1`.

### 2. Runtime Placement and Performance Adjustments

The model is immediately moved to GPU with `.cuda()`. The ESM submodule is then cast to half precision to reduce memory use and improve speed. TF32 matrix multiplication is also enabled for CUDA kernels.

### 3. Inference Input

The current implementation uses a single hard-coded sequence labeled `#GNAT1`. It is tokenized with `add_special_tokens=False`, converted into PyTorch tensors, and moved to GPU before inference.

### 4. Output Conversion

ESMFold produces structured tensor outputs rather than ready-made PDB files. The script therefore:

- converts atom14 positions into atom37 coordinates
- moves tensors to CPU
- iterates over the batch
- creates `OFProtein` objects
- serializes each prediction through `to_pdb(...)`

### 5. Visualization

The final PDB text is loaded into a `py3Dmol` viewer and rendered in cartoon mode with a spectrum color scheme.

## Setup Summary

The checked-in [requirements.txt](./requirements.txt) includes:

- `transformers`
- `py3Dmol`
- `accelerate`

The script also imports `torch`, so PyTorch must be installed separately in a CUDA-compatible variant appropriate for the target machine.

## Recommended Environment

This repository currently assumes:

- Python 3.9+
- NVIDIA GPU access
- CUDA-compatible PyTorch installation
- an execution environment where `py3Dmol` output can actually render, such as Jupyter or another notebook-like frontend

## Current Constraints

The current code is best understood as a proof-of-concept or notebook-derived inference script. It is useful for demonstrating the ESMFold prediction path, but it is not yet structured as a reusable application.

The most important operational constraints are:

- `model.cuda()` and `tokenized_input.cuda()` make GPU access mandatory
- the sequence is hard-coded in the source file
- the generated PDB is kept in memory instead of being written to disk
- `py3Dmol` viewer creation alone does not guarantee visible output outside notebook contexts

## Where To Read Next

- Use [Architecture](./docs/architecture.md) for a component-level explanation.
- Use [Execution Flow](./docs/execution-flow.md) for a line-by-line runtime walkthrough.
- Use [Usage and Limitations](./docs/usage-and-limitations.md) for operational guidance, caveats, and extension ideas.
