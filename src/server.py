"""FastMCP server for BoltzGen protein binder design on Modal.

BoltzGen (https://github.com/HannesStark/boltzgen) is a generative diffusion
model for protein binder design. Unlike structure predictors (Boltz, Chai-1),
BoltzGen generates NEW protein sequences and structures that bind to a target.

Wraps ~/biomodals/modal_boltzgen.py (deployed once via `modal deploy`) and
exposes 5 tools:
  boltzgen_design     — submit a binder design job (async)
  boltzgen_get_status — poll Modal FunctionCall state
  boltzgen_get_result — fetch output files (CIF + sequences)
  boltzgen_cancel     — cancel a running job
  boltzgen_list_jobs  — list recent jobs (newest first)

Requires:
  modal deploy ~/biomodals/modal_boltzgen.py
once before first use (builds the Docker image with BoltzGen + model weights).

YAML input format (protein binder against a target structure):
  entities:
    - protein:
        id: B
        sequence: 80..140        # length range for the designed binder
    - file:
        path: target.cif         # target structure file (must be uploaded)
        include:
          - chain:
              id: A

Available protocols:
  protein-anything       — design protein binders (default)
  peptide-anything       — design peptide binders (shorter)
  protein-small_molecule — design proteins binding to small molecules
  nanobody-anything      — design nanobody-format binders

Notes:
- BoltzGen requires GPU (L40S recommended). Each run generates num_designs structures.
- Outputs include CIF structure files + sequence FASTA files per design.
- additional_file_paths: list of ABSOLUTE paths to files (e.g. .cif) referenced
  in the YAML. The server reads these and uploads them to Modal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastmcp import FastMCP

from utils import (
    JobStore,
    SchemaError,
    classify_modal_exception,
    ensure_cache_dirs,
    generate_job_id,
    make_error,
    make_success,
    require_absolute_path,
    setup_paths,
    summarize_files,
    utcnow_iso,
    validate_protocol,
    validate_run_name,
    VALID_PROTOCOLS,
)

setup_paths()
ensure_cache_dirs()

mcp = FastMCP("boltzgen_mcp")
store = JobStore()

BOLTZGEN_APP = "boltzgen"
BOLTZGEN_FN = "boltzgen_run"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _lookup_boltzgen_function():
    """Resolve the deployed BoltzGen Modal function."""
    import modal

    try:
        return modal.Function.from_name(BOLTZGEN_APP, BOLTZGEN_FN)
    except AttributeError:
        return modal.Function.lookup(BOLTZGEN_APP, BOLTZGEN_FN)


def _refresh_modal_state(data: Dict[str, Any]) -> Dict[str, Any]:
    """Poll Modal once for pending/running jobs and update state if done."""
    if data.get("status") not in ("pending", "running"):
        return data

    call_id = data.get("modal_call_id")
    if not call_id:
        return data

    try:
        import modal

        call = modal.FunctionCall.from_id(call_id)
        try:
            call.get(timeout=0)
        except TimeoutError:
            if data.get("status") == "pending":
                return store.update(data["job_id"], status="running")
            return data
        except Exception as exc:
            err = classify_modal_exception(exc)
            return store.update(
                data["job_id"],
                status="failed",
                error=err,
                finished_at=utcnow_iso(),
            )

        return store.update(
            data["job_id"],
            status="completed",
            finished_at=utcnow_iso(),
        )
    except ImportError:
        return store.update(
            data["job_id"],
            status="failed",
            error=make_error("MODAL_NOT_INSTALLED",
                              "modal python package not available in MCP env"),
            finished_at=utcnow_iso(),
        )


def _resolve_run_dir(output_dir: str, run_name: Optional[str]) -> Dict[str, Any]:
    out_abs = require_absolute_path(output_dir, "output_dir")
    out_abs.mkdir(parents=True, exist_ok=True)
    if run_name is None:
        from datetime import datetime
        run_name = datetime.now().strftime("%y%m%d%H%M")
    else:
        validate_run_name(run_name)
    run_dir = (out_abs / run_name).resolve()
    return {"output_dir": str(out_abs), "run_name": run_name, "run_dir": str(run_dir)}


# ---------------------------------------------------------------------------
# Tool: boltzgen_design
# ---------------------------------------------------------------------------

@mcp.tool()
def boltzgen_design(
    yaml_str: str,
    output_dir: str,
    protocol: str = "protein-anything",
    num_designs: int = 10,
    run_name: Optional[str] = None,
    additional_file_paths: Optional[List[str]] = None,
    steps: Optional[str] = None,
    gpu: Optional[str] = None,
    timeout_min: Optional[int] = None,
) -> dict:
    """Submit a BoltzGen protein binder design job (detached, async).

    BoltzGen generates NEW protein sequences/structures that bind to a target.
    This is a generative design tool (like RFdiffusion), NOT a structure predictor.

    YAML format (design a binder against chain A of a target structure):
        entities:
          - protein:
              id: B
              sequence: 80..140        # designed binder length range
          - file:
              path: target.cif         # target (use basename, upload via additional_file_paths)
              include:
                - chain:
                    id: A

    YAML format (design a nanobody with epitope hotspot constraint):
        entities:
          - protein:
              id: B
              sequence: 120..130
          - file:
              path: antigen.cif        # basename only; upload via additional_file_paths
              include:
                - chain:
                    id: A
              binding_types:           # ⚠️ REQUIRED for epitope-targeted design; omitting = random binding site
                - chain:
                    id: A
                    binding: RES1,RES2,RES3      # hotspot residue numbers — SEQUENTIAL 1-based from chain start
                                                  # ⚠️ NOT auth_seq_id: if PDB chain A starts at residue 103,
                                                  # auth_seq_id 298 → sequential 196 (298-103+1)
                                                  # BoltzGen renumbers all chains from 1 internally; output CIF also uses 1-based

    All referenced .cif files must be provided via additional_file_paths as ABSOLUTE paths.

    Args:
        yaml_str: BoltzGen YAML specification string.
        output_dir: Absolute directory where results will be saved.
        protocol: Design protocol — one of:
            "protein-anything"       (default) general protein binder
            "peptide-anything"       short peptide binder
            "protein-small_molecule" protein binding a small molecule
            "nanobody-anything"      nanobody-format binder
        num_designs: Number of designs to generate (default 10; max 500; use 5-20 for screening, 100-125 for production).
        run_name: Sub-folder name inside output_dir (default: timestamp).
        additional_file_paths: List of ABSOLUTE local paths to files referenced in
            the YAML (e.g. target .cif files). Files are read and uploaded to Modal.
            The YAML should reference these by basename only (e.g. "target.cif").
        steps: Specific pipeline steps to run (e.g. "design inverse_folding folding").
            Default runs all steps. Options: design, inverse_folding, folding.
        gpu: GPU type override: "L40S" | "A100" | "H100". Default: L40S.
        timeout_min: Modal timeout in minutes (default: 120).

    Returns:
        On success: {"status": "ok", "job_id", "run_dir", "modal_call_id", "next_step"}.
        On error: {"status": "error", "error_code", "message"}.
    """
    warnings: List[str] = []

    try:
        if not yaml_str or not yaml_str.strip():
            raise SchemaError("INVALID_PARAM", "yaml_str cannot be empty")
        if "entities" not in yaml_str:
            warnings.append(
                "yaml_str may not be valid BoltzGen YAML. "
                "Expected format contains 'entities:' with protein and file entries."
            )

        validate_protocol(protocol)

        run_info = _resolve_run_dir(output_dir, run_name)
        run_name = run_info["run_name"]
        output_dir = run_info["output_dir"]

        if gpu is not None and gpu not in {"L40S", "A100", "H100"}:
            raise SchemaError("INVALID_PARAM",
                               f"gpu must be 'L40S'|'A100'|'H100', got {gpu!r}")
        if num_designs < 1 or num_designs > 500:
            raise SchemaError("INVALID_PARAM",
                               f"num_designs must be 1-500, got {num_designs}")
    except SchemaError as e:
        return e.as_response()

    # Read additional files from local disk
    additional_files: Dict[str, bytes] = {}
    if additional_file_paths:
        for abs_path_str in additional_file_paths:
            try:
                p = require_absolute_path(abs_path_str, "additional_file_paths[*]")
                if not p.exists():
                    return make_error(
                        "FILE_NOT_FOUND",
                        f"Additional file not found: {abs_path_str}",
                    )
                additional_files[p.name] = p.read_bytes()
            except SchemaError as e:
                return e.as_response()

    job_id = generate_job_id()

    try:
        fn = _lookup_boltzgen_function()
    except Exception as e:
        return make_error(
            "MODAL_LOOKUP_FAILED",
            f"Could not resolve modal function '{BOLTZGEN_APP}.{BOLTZGEN_FN}'. "
            f"Did you run 'modal deploy ~/biomodals/modal_boltzgen.py'? "
            f"Error: {type(e).__name__}: {e}",
        )

    # Apply runtime overrides if requested
    if gpu is not None or timeout_min is not None:
        kwargs: Dict[str, Any] = {}
        if gpu is not None:
            kwargs["gpu"] = gpu
        if timeout_min is not None:
            kwargs["timeout"] = timeout_min * 60
        with_options = getattr(fn, "with_options", None)
        if with_options is not None:
            try:
                fn = with_options(**kwargs)
            except Exception as e:
                warnings.append(
                    f"with_options({kwargs}) failed: {type(e).__name__}: {e}. "
                    "Falling back to deploy-time settings."
                )

    try:
        call = fn.spawn(
            yaml_str=yaml_str,
            yaml_name="design.yaml",
            additional_files=additional_files,
            protocol=protocol,
            num_designs=num_designs,
            steps=steps,
        )
    except Exception as e:
        return classify_modal_exception(e)

    modal_call_id = getattr(call, "object_id", None) or str(call)
    created_at = utcnow_iso()

    data = {
        "job_id": job_id,
        "created_at": created_at,
        "updated_at": created_at,
        "status": "pending",
        "modal_call_id": modal_call_id,
        "protocol": protocol,
        "num_designs": num_designs,
        "steps": steps,
        "output_dir": output_dir,
        "run_name": run_name,
        "run_dir": str(Path(output_dir) / run_name),
        "warnings": warnings,
    }
    store.create(job_id, data)

    return {
        "status": "ok",
        "job_id": job_id,
        "modal_call_id": modal_call_id,
        "protocol": protocol,
        "num_designs": num_designs,
        "run_dir": data["run_dir"],
        "warnings": warnings,
        "next_step": (
            f"Poll: boltzgen_get_status(job_id='{job_id}')\n"
            f"Result: boltzgen_get_result(job_id='{job_id}', output_dir='{output_dir}')"
        ),
    }


# ---------------------------------------------------------------------------
# Tool: boltzgen_get_status
# ---------------------------------------------------------------------------

@mcp.tool()
def boltzgen_get_status(job_id: str) -> dict:
    """Get the current status of a BoltzGen design job.

    Args:
        job_id: Job ID returned by boltzgen_design.

    Returns:
        Dict with status ("pending" | "running" | "completed" | "failed" | "cancelled"),
        timestamps, protocol, num_designs, and any warnings/errors.
    """
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id={job_id!r}")

    data = _refresh_modal_state(data)
    return {
        "job_id": job_id,
        "status": data.get("status"),
        "protocol": data.get("protocol"),
        "num_designs": data.get("num_designs"),
        "created_at": data.get("created_at"),
        "updated_at": data.get("updated_at"),
        "finished_at": data.get("finished_at"),
        "modal_call_id": data.get("modal_call_id"),
        "run_dir": data.get("run_dir"),
        "warnings": data.get("warnings", []),
        "error": data.get("error"),
    }


# ---------------------------------------------------------------------------
# Tool: boltzgen_get_result
# ---------------------------------------------------------------------------

@mcp.tool()
def boltzgen_get_result(job_id: str, output_dir: str) -> dict:
    """Fetch results of a completed BoltzGen design job.

    Writes all output files (CIF structures, FASTA sequences, scores) to
    output_dir/run_name/. Returns a summary of output files.

    Args:
        job_id: Job ID of a completed job.
        output_dir: Absolute directory to write results into.

    Returns:
        On success: {"status": "ok", "run_dir", "files", "file_count"}.
        On error: {"status": "error", "error_code", "message"}.
    """
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id={job_id!r}")

    data = _refresh_modal_state(data)
    status = data.get("status")

    if status == "failed":
        return make_error("JOB_FAILED", "Job failed", detail=data.get("error"))
    if status == "cancelled":
        return make_error("JOB_CANCELLED", "Job was cancelled")
    if status in ("pending", "running"):
        return make_error("JOB_NOT_DONE",
                           f"Job is still {status}. Poll again with boltzgen_get_status.")

    call_id = data.get("modal_call_id")
    if not call_id:
        return make_error("MISSING_CALL_ID", "No modal_call_id stored for this job")

    try:
        import modal

        call = modal.FunctionCall.from_id(call_id)
        output_files = call.get(timeout=10)
    except Exception as e:
        return classify_modal_exception(e)

    out_abs = require_absolute_path(output_dir, "output_dir")
    run_name = data.get("run_name", job_id)
    run_dir = (out_abs / run_name).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    # BoltzGen returns list of (relative_path, file_bytes) tuples
    try:
        for rel_path, content in output_files:
            dest = run_dir / str(rel_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
    except Exception as e:
        return make_error("WRITE_FAILED", f"Failed to write output files: {e}")

    file_summary = summarize_files(run_dir)

    return make_success(
        run_dir=str(run_dir),
        protocol=data.get("protocol"),
        num_designs=data.get("num_designs"),
        files=file_summary,
        file_count=len(file_summary),
    )


# ---------------------------------------------------------------------------
# Tool: boltzgen_cancel
# ---------------------------------------------------------------------------

@mcp.tool()
def boltzgen_cancel(job_id: str) -> dict:
    """Cancel a pending or running BoltzGen design job.

    Args:
        job_id: Job ID to cancel.

    Returns:
        {"status": "ok"} if cancelled, or error if job not found/already done.
    """
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id={job_id!r}")

    if data.get("status") not in ("pending", "running"):
        return make_error(
            "ALREADY_DONE",
            f"Job is already {data['status']}; cannot cancel."
        )

    call_id = data.get("modal_call_id")
    if call_id:
        try:
            import modal

            call = modal.FunctionCall.from_id(call_id)
            call.cancel()
        except Exception as e:
            return make_error("CANCEL_FAILED", f"Modal cancel failed: {e}")

    store.update(job_id, status="cancelled", finished_at=utcnow_iso())
    return make_success(job_id=job_id, message="Job cancelled.")


# ---------------------------------------------------------------------------
# Tool: boltzgen_list_jobs
# ---------------------------------------------------------------------------

@mcp.tool()
def boltzgen_list_jobs(limit: int = 20) -> dict:
    """List recent BoltzGen design jobs (newest first).

    Args:
        limit: Maximum number of jobs to return (default 20).

    Returns:
        {"jobs": [...]} with job summaries sorted by created_at descending.
    """
    all_jobs = store.list_all()
    jobs = all_jobs[:limit]

    return {
        "total": len(all_jobs),
        "showing": len(jobs),
        "jobs": [
            {
                "job_id": j.get("job_id"),
                "status": j.get("status"),
                "protocol": j.get("protocol"),
                "num_designs": j.get("num_designs"),
                "created_at": j.get("created_at"),
                "finished_at": j.get("finished_at"),
                "run_dir": j.get("run_dir"),
            }
            for j in jobs
        ],
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from loguru import logger
    logger.info("Starting BoltzGen MCP Server (Modal backend)")
    mcp.run()
