# boltzgen_mcp

FastMCP wrapper for BoltzGen generative protein binder design on Modal.

[BoltzGen](https://github.com/HannesStark/boltzgen) is a generative diffusion
model that designs **new** protein sequences and structures binding to a
target. Unlike structure predictors (Boltz, Chai-1), it produces de novo
binders rather than predicting existing complexes.

Wraps `~/biomodals/modal_boltzgen.py` via the Modal Python SDK so calls return
immediately with a job id, and results (CIF structures + sequence FASTA) can
be fetched later.

## Tools

- `boltzgen_design(yaml_str, num_designs, output_dir, ...)` — spawn a binder
  design job on Modal; returns immediately with `job_id`.
- `boltzgen_get_status(job_id)` — poll Modal once, promote pending→running→
  completed/failed.
- `boltzgen_get_result(job_id)` — write outputs to disk (CIF + FASTA per
  design).
- `boltzgen_cancel(job_id)` — cancel via `modal.FunctionCall.cancel()`.
- `boltzgen_list_jobs(status=None, limit=20)` — list persisted jobs, newest
  first.

## Prerequisites

1. `modal` CLI installed and authenticated (`modal token new`).
2. Deploy the BoltzGen app once before using this MCP:
   ```bash
   modal deploy ~/biomodals/modal_boltzgen.py
   ```
   This builds the Docker image with BoltzGen + model weights.

## YAML input format

Protein binder against a target structure:

```yaml
entities:
  - protein:
      id: B
      sequence: 80..140        # length range for the designed binder
  - file:
      path: target.cif         # target structure (uploaded by the server)
      include:
        - chain:
            id: A
```

## Available protocols

| Protocol                | Use case                                    |
| ----------------------- | ------------------------------------------- |
| `protein-anything`      | Design protein binders (default)            |
| `peptide-anything`      | Design peptide binders (shorter)            |
| `protein-small_molecule`| Design proteins binding to small molecules  |
| `nanobody-anything`     | Design nanobody-format binders              |

## Notes

- Requires GPU (L40S recommended). Each run generates `num_designs` structures.
- Outputs: CIF structure files + sequence FASTA per design.
- `additional_file_paths`: list of **absolute** paths to files (e.g. `.cif`)
  referenced in the YAML — the server uploads them to Modal.
