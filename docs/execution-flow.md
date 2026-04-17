# Execution Flow

This document walks through [folding.py](../folding.py) in execution order and explains what each block contributes to the runtime behavior.

## End-To-End Runtime

```mermaid
flowchart TD
    A["Start script"] --> B["Import Transformers and torch"]
    B --> C["Load tokenizer and ESMFold weights"]
    C --> D["Import OpenFold helper utilities"]
    D --> E["Import py3Dmol"]
    E --> F["Move model to GPU"]
    F --> G["Apply half precision and TF32 settings"]
    G --> H["Define GNAT1 sequence"]
    H --> I["Tokenize sequence"]
    I --> J["Move token IDs to GPU"]
    J --> K["Run inference with no_grad"]
    K --> L["Call convert_outputs_to_pdb"]
    L --> M["Create py3Dmol view"]
```

## Detailed Walkthrough

### Imports and Model Loading

Lines 1-5 load the tokenizer and model from `facebook/esmfold_v1`.

- `AutoTokenizer.from_pretrained(...)` creates the tokenizer used for amino-acid sequence encoding.
- `EsmForProteinFolding.from_pretrained(...)` loads the folding model.
- `low_cpu_mem_usage=True` reduces host-memory pressure during model loading.

This is the point where a first run may trigger remote model downloads through the Hugging Face cache.

### Structure Utility Imports

Lines 7-8 import helpers from the ESM/OpenFold integration inside Transformers:

- `atom14_to_atom37` expands compact atom coordinates into a fuller atom representation.
- `to_pdb` serializes a protein object into PDB text.
- `Protein as OFProtein` is the OpenFold-compatible structure container used during serialization.

### Visualization Import

Line 10 imports `py3Dmol`, which is later used to build an interactive structure view.

### GPU Placement

Line 12 moves the model to the default CUDA device:

```python
model = model.cuda()
```

This is a hard dependency. If CUDA is unavailable, the script will fail here.

### Performance Tweaks

Lines 14-20 apply runtime optimizations:

- `model.esm = model.esm.half()` converts the ESM backbone to half precision.
- `torch.backends.cuda.matmul.allow_tf32 = True` allows TensorFloat-32 math on supported GPUs.
- `model.trunk.set_chunk_size(64)` is suggested in a commented line for smaller-memory GPUs.

These adjustments trade some numerical precision and/or throughput behavior for practical performance benefits on NVIDIA hardware.

### Sequence Definition

Lines 22-23 define a single test sequence labeled `GNAT1`. This is the only input source in the current repository.

There is no validation layer for:

- illegal characters
- empty sequences
- multiple sequences
- FASTA parsing

### Tokenization

Lines 25-26 convert the sequence into model input IDs:

```python
tokenized_input = tokenizer(
    [test_protein],
    return_tensors="pt",
    add_special_tokens=False
)["input_ids"]
tokenized_input = tokenized_input.cuda()
```

Notable behavior:

- the sequence is wrapped in a list, so the model receives a batch of size 1
- tokenization returns PyTorch tensors
- only `input_ids` are used

### Forward Pass

Lines 28-30 run inference:

```python
with torch.no_grad():
    output = model(tokenized_input)
```

Using `torch.no_grad()` prevents gradient allocation and is appropriate for inference-only execution.

### PDB Conversion Helper

Lines 33-53 define the only custom function in the repository: `convert_outputs_to_pdb(outputs)`.

Its job is to bridge the gap between model outputs and PDB serialization.

#### Internal Steps

```mermaid
flowchart TD
    A["Receive ESMFold output tensors"] --> B["Take final predicted positions"]
    B --> C["Convert atom14 to atom37 coordinates"]
    C --> D["Move tensors to CPU and NumPy"]
    D --> E["Read atom masks and residue metadata"]
    E --> F["Construct OFProtein per batch item"]
    F --> G["Serialize each protein with to_pdb"]
    G --> H["Return list of PDB strings"]
```

#### Why This Function Exists

ESMFold does not directly return a finished `.pdb` file. The helper must:

- extract the final structure prediction from the model output stack
- translate the coordinate representation
- attach residue numbering
- attach confidence values through `b_factors`

The function returns a list because the model can support batched inputs, even though the current script only uses one sequence.

### Viewer Construction

Lines 57-60 create a `py3Dmol` viewer:

```python
view = py3Dmol.view(js='https://3dmol.org/build/3Dmol.js', width=800, height=400)
view.addModel("".join(pdb), 'pdb')
view.setStyle({'model': -1}, {"cartoon": {'color': 'spectrum'}})
```

Key details:

- the viewer depends on loading 3Dmol.js from a remote URL
- `"".join(pdb)` flattens the list of PDB strings into a single string
- the selected style is a cartoon representation colored by spectrum

In notebook environments, one would typically also display the `view` object explicitly.

## State Produced By The Script

At the end of execution, the important in-memory objects are:

| Name | Meaning |
| --- | --- |
| `tokenizer` | Protein tokenizer for the ESMFold model. |
| `model` | CUDA-resident ESMFold model with performance tweaks applied. |
| `test_protein` | Hard-coded amino-acid sequence. |
| `tokenized_input` | Batched input ID tensor on GPU. |
| `output` | Raw model prediction outputs. |
| `pdb` | List containing PDB-formatted prediction strings. |
| `view` | `py3Dmol` viewer object. |

## Execution Assumptions

The script assumes all of the following are true at runtime:

- the model checkpoint is available locally or can be downloaded
- CUDA is installed and visible to PyTorch
- GPU memory is sufficient for the selected sequence/model settings
- the environment can render `py3Dmol`

If any of those assumptions fail, the current implementation has no recovery logic.
