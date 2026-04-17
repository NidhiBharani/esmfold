# Architecture

This project is a single-script inference pipeline rather than a multi-module application. The architecture is therefore easiest to understand as a set of runtime stages and external dependencies coordinated by [folding.py](../folding.py).

## Architectural Style

The code follows a linear execution model:

- import dependencies
- instantiate model objects
- mutate runtime settings
- define the input sequence
- run inference
- post-process outputs
- prepare visualization

There are no classes, no command abstraction, and no reusable service boundaries inside the repository itself. Almost all heavy lifting is delegated to imported libraries.

## Dependency Roles

| Dependency | Role in the project |
| --- | --- |
| `transformers` | Loads the pretrained ESMFold model and tokenizer. |
| `torch` | Provides tensors, GPU execution, precision control, and inference context management. |
| `transformers.models.esm.openfold_utils` | Converts raw folding outputs into protein structures and PDB text. |
| `py3Dmol` | Creates an interactive 3D viewer from the generated PDB string. |
| `accelerate` | Included in requirements to support model loading/runtime compatibility used by Transformers. |

## Component View

```mermaid
flowchart LR
    A["Protein sequence string"] --> B["Tokenizer<br/>AutoTokenizer"]
    B --> C["Token IDs tensor"]
    C --> D["CUDA device"]
    D --> E["ESMFold model<br/>EsmForProteinFolding"]
    E --> F["Model output tensors"]
    F --> G["atom14_to_atom37"]
    G --> H["OpenFold Protein object"]
    H --> I["to_pdb(...)"]
    I --> J["PDB text"]
    J --> K["py3Dmol viewer"]
```

## Control Ownership

The repository owns only three pieces of domain logic:

1. The top-level orchestration sequence in [folding.py](../folding.py).
2. The hard-coded GNAT1 example sequence.
3. The `convert_outputs_to_pdb(outputs)` helper that transforms model outputs into PDB strings.

Everything else is implemented by third-party libraries.

## Runtime Stages

### Initialization Stage

The tokenizer and model are downloaded or loaded from the local Hugging Face cache using `from_pretrained(...)`.

### Device Preparation Stage

The script moves the model to CUDA and adjusts performance-related settings:

- `model = model.cuda()`
- `model.esm = model.esm.half()`
- `torch.backends.cuda.matmul.allow_tf32 = True`

This stage is tightly coupled to GPU execution. There is no device abstraction layer.

### Input Preparation Stage

The amino-acid sequence is wrapped in a one-item batch and tokenized into `input_ids`. Those IDs are then moved to GPU.

### Inference Stage

The model forward pass is executed inside `torch.no_grad()` to avoid gradient tracking during inference.

### Structure Reconstruction Stage

The model output contains internal coordinate/state tensors. The script converts these to PDB-ready structure data by:

- extracting the final predicted positions
- expanding atom14 coordinates to atom37 coordinates
- mapping residue metadata
- assigning pLDDT values to `b_factors`
- creating `OFProtein` instances

### Presentation Stage

The predicted PDB string is loaded into a `py3Dmol` viewer configured with cartoon rendering and spectrum coloring.

## Sequence Diagram

```mermaid
sequenceDiagram
    participant UserCode as folding.py
    participant HF as Transformers / HF Hub
    participant GPU as CUDA / PyTorch
    participant OF as OpenFold Utils
    participant Viewer as py3Dmol

    UserCode->>HF: Load tokenizer and ESMFold model
    HF-->>UserCode: Tokenizer and model objects
    UserCode->>GPU: Move model to CUDA
    UserCode->>GPU: Tokenize sequence and move inputs to CUDA
    UserCode->>GPU: Execute forward pass
    GPU-->>UserCode: Output tensors
    UserCode->>OF: Convert atom14 to atom37
    UserCode->>OF: Build Protein object and serialize to PDB
    OF-->>UserCode: PDB string
    UserCode->>Viewer: Create 3D viewer and add PDB model
```

## Data Contracts

The model output is treated as a dictionary-like structure with keys such as:

- `positions`
- `aatype`
- `atom37_atom_exists`
- `residue_index`
- `plddt`
- `chain_index` when present

The helper function assumes these keys exist in the expected shapes produced by `EsmForProteinFolding`. That makes the repository strongly coupled to the Transformers ESMFold output schema.

## Design Tradeoffs

### Strengths

- Very small code surface area.
- Easy to read end-to-end.
- Close to the underlying ESMFold APIs.
- Useful as a starting point for notebooks and experiments.

### Weaknesses

- No separation between configuration, runtime setup, inference, and presentation.
- No error handling around model download, CUDA availability, or visualization.
- No reusable function for end-to-end prediction.
- No persistence layer for saving PDB outputs.
- No batch-processing or API surface.

## Suggested Future Structure

If this repository grows beyond a single example script, a cleaner structure would be:

```mermaid
flowchart TD
    A["cli.py or app.py"] --> B["config module"]
    A --> C["inference module"]
    C --> D["model loader"]
    C --> E["sequence preprocessing"]
    C --> F["prediction runner"]
    C --> G["PDB serialization"]
    A --> H["output writer / viewer"]
```

That split would make it easier to support:

- CLI usage
- batch jobs
- test coverage
- CPU/GPU switching
- file output
- notebook and non-notebook frontends
