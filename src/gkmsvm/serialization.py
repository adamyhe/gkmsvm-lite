"""Model serialization: npz (native) and LS-GKM text (interop) formats."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from gkmsvm.backend import to_cpu
from gkmsvm.codec import decode_codes, pack_2bit, unpack_2bit


def save_npz(model, path: str | Path) -> None:
    """Save a GkmSVM model in native npz format (2-bit packed support sequences)."""
    svs = to_cpu(model.support_sequences)
    metadata = {
        "bias": float(model.bias),
        "svm_type": getattr(model, "svm_type", "c_svc"),
        "kernel_type": model.kernel_type,
        "kernel_params": model._kernel_params,
        "sv_encoding": "2bit",
        "sv_seq_length": int(svs.shape[1]),
    }
    if model.sv_chunk_size is not None:
        metadata["sv_chunk_size"] = model.sv_chunk_size

    extra = {} if model.sv_lengths is None else {"sv_lengths": model.sv_lengths}
    np.savez(
        path,
        support_sequences_2bit=pack_2bit(svs),
        coefficients=to_cpu(model.coefficients),
        metadata=np.void(json.dumps(metadata).encode("utf-8")),
        **extra,
    )


def save_deltasvm_npz(model, path: str | Path) -> None:
    """Save a DeltaSVM model in npz format."""
    metadata = {
        "model_type": "deltasvm",
        "l": model.l,
        "k": model.k,
        "include_rc": model.include_rc,
        "bias": float(model.bias),
    }
    np.savez(
        path,
        weights=to_cpu(model.weights),
        metadata=np.void(json.dumps(metadata).encode("utf-8")),
    )


def _read_npz(path):
    """(the npz file, its metadata dict)."""
    data = np.load(path, allow_pickle=False)
    return data, json.loads(bytes(data["metadata"]))


def load_deltasvm_npz(path: str | Path, *, device: str = "cpu"):
    """Load a DeltaSVM model from npz format."""
    from gkmsvm.deltasvm import DeltaSVM

    data, metadata = _read_npz(path)

    return DeltaSVM(
        weights=data["weights"],
        l=metadata["l"],
        k=metadata["k"],
        include_rc=metadata["include_rc"],
        bias=metadata.get("bias", 0.0),
        device=device,
    )


def load_npz(path: str | Path, *, device: str = "cpu"):
    """Load a GkmSVM model from native npz format (2-bit or legacy uint8/OHE)."""
    from gkmsvm.svm import GkmSVM

    data, metadata = _read_npz(path)
    if "support_sequences_2bit" in data.files:
        svs = unpack_2bit(data["support_sequences_2bit"], metadata["sv_seq_length"])
    else:
        svs = data["support_sequences"]

    return GkmSVM(
        support_sequences=svs,
        # Files from before SVs of different lengths have none: uniform
        sv_lengths=data["sv_lengths"] if "sv_lengths" in data.files else None,
        coefficients=data["coefficients"],
        bias=metadata["bias"],
        svm_type=metadata.get("svm_type", "c_svc"),
        kernel_type=metadata["kernel_type"],
        kernel_params=metadata["kernel_params"],
        sv_chunk_size=metadata.get("sv_chunk_size"),
        device=device,
    )


def save_lsgkm(model, path: str | Path) -> None:
    """Save a GkmSVM model in LS-GKM text format."""
    path = Path(path)
    params = model._kernel_params
    coefs = to_cpu(model.coefficients)
    svs = to_cpu(model.support_sequences)

    n_pos = int((coefs > 0).sum())
    n_neg = int((coefs <= 0).sum())

    svm_type = getattr(model, "svm_type", "c_svc")
    lines = []
    lines.append(f"svm_type {svm_type}")
    lines.append(f"kernel_type {model.kernel_type}")
    lines.append(f"L {params['L']}")
    lines.append(f"k {params['k']}")
    if "d" in params:
        lines.append(f"d {params['d']}")
    if "gamma" in params:
        lines.append(f"gamma {params['gamma']}")
    if "M" in params:
        lines.append(f"M {params['M']}")
    if "H" in params:
        lines.append(f"H {params['H']}")

    # Only builds that can turn RC off know the norc key (kundajelab's lsgkm
    # rejects it), so write it only when RC is off
    if not params.get("include_rc", True):
        lines.append("norc 1")
    lines.append("nr_class 2")
    lines.append(f"total_sv {len(coefs)}")
    lines.append(f"rho {-model.bias}")
    if svm_type != "epsilon_svr":
        lines.append("label 1 -1")
        lines.append(f"nr_sv {n_pos} {n_neg}")
    lines.append("SV")

    lengths = model.sv_lengths
    for i in range(len(coefs)):
        sv = svs[i] if lengths is None else svs[i][: lengths[i]]  # drop the padding
        seq_str = decode_codes(sv)
        lines.append(f"{coefs[i]} {seq_str}")

    text = "\n".join(lines) + "\n"

    if str(path).endswith(".gz"):
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)


def load_model(path: str | Path, *, device: str = "cpu"):
    """Load a GkmSVM model, auto-detecting format from extension.

    Supports:
        - ``.npz`` — native format
        - ``.txt``, ``.txt.gz``, ``.model`` — LS-GKM text format

    Args:
        path: Path to model file.
        device: ``"cpu"`` (default), ``"cuda"``, ``"mlx"``, or ``"auto"``
            (CuPy if available, else MLX, else CPU).
    """
    path = Path(path)
    name = path.name.lower()

    if name.endswith(".npz"):
        data, metadata = _read_npz(path)
        data.close()
        if metadata.get("model_type") == "deltasvm":
            return load_deltasvm_npz(path, device=device)
        return load_npz(path, device=device)

    from gkmsvm.importers.lsgkm import load_lsgkm_model

    return load_lsgkm_model(str(path), device=device)
