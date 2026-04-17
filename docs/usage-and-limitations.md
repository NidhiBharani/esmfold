# Usage and Limitations

This document explains how to run the current repository, what to expect from it, and where the implementation is intentionally incomplete.

## Intended Use

The project is best used as:

- a minimal ESMFold example
- a starting point for protein-folding experiments
- a reference for converting ESMFold outputs into PDB text
- a notebook-oriented demo for 3D visualization

It is not yet a polished command-line tool or library.

## Installation Notes

The checked-in [requirements.txt](../requirements.txt) is necessary but not sufficient for execution because [folding.py](../folding.py) also imports `torch`.

Typical setup steps are:

1. Create and activate a Python virtual environment.
2. Install a CUDA-compatible PyTorch build appropriate for your system.
3. Install the listed repository requirements.

Example shape of the setup:

```bash
pip install torch
pip install -r requirements.txt
```

The exact PyTorch install command may need to change based on CUDA version, platform, and whether CPU-only execution is desired.

## Running The Script

At the repository root:

```bash
python3 folding.py
```

On first execution, Transformers may download the `facebook/esmfold_v1` model artifacts into the local Hugging Face cache.

## Expected Behavior

When the script succeeds, it will:

1. load the pretrained model and tokenizer
2. fold the hard-coded GNAT1 sequence
3. produce a PDB string in memory
4. build a `py3Dmol` viewer object

The current version does not print the PDB, save it to disk, or explicitly display the viewer.

## Operational Caveats

### GPU Requirement

The following lines make GPU access mandatory:

- `model = model.cuda()`
- `tokenized_input = tokenized_input.cuda()`

Without a CUDA-capable environment, the script will fail unless the code is modified.

### Visualization Context

`py3Dmol` is usually most useful in notebook-like environments. In a plain terminal-only run, constructing the viewer object may succeed without producing visible output.

### Model Download Dependency

If the model is not already cached, the first run depends on being able to fetch `facebook/esmfold_v1`.

### Memory Sensitivity

Large protein sequences and limited GPU memory can cause out-of-memory failures. The commented hint:

```python
# model.trunk.set_chunk_size(64)
```

indicates one possible mitigation for lower-memory GPUs.

## Limitations In The Current Code

### Input Handling

- input is hard-coded instead of user-supplied
- no FASTA or file parsing
- no support for multiple sequences from external input
- no validation or sanitization layer

### Output Handling

- no `.pdb` file is written
- no metadata or logging is emitted
- no confidence summary is reported separately
- no export path configuration exists

### Error Handling

- no guard for missing CUDA
- no exception handling around model loading
- no recovery path for download failures
- no handling for visualization failures

### Project Structure

- no README existed before this documentation set
- no package/module split
- no tests
- no lint or format configuration
- no examples beyond the embedded sequence

## Practical Extension Paths

If this repository is meant to evolve beyond a demonstration script, the highest-value improvements would be:

```mermaid
flowchart TD
    A["Current single script"] --> B["Parameterize input sequence"]
    B --> C["Add output file writing"]
    C --> D["Add CPU/GPU device selection"]
    D --> E["Add CLI or notebook wrapper"]
    E --> F["Add tests for PDB conversion helper"]
```

## Suggested Use Cases For The Next Iteration

### Small Research Utility

Turn the script into a CLI that accepts:

- raw amino-acid sequence
- FASTA file path
- output PDB path
- device selection

### Notebook Demo

Wrap the logic in functions so a notebook can:

- load the model once
- fold multiple sequences interactively
- display `py3Dmol` views inline

### Batch Inference Tool

Restructure the code to separate:

- model loading
- tokenization
- batched inference
- serialization
- result persistence

## Reading The Code Alongside This Guide

For the implementation details behind these caveats:

- see [Architecture](./architecture.md)
- see [Execution Flow](./execution-flow.md)
