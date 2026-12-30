#!/usr/bin/env python3
"""Exportador oficial de modelos secuenciales de PyTorch al formato binario .myelin v1.

Uso como librería:
    from export_pytorch_to_myelin import StandardScalerParams, save_pytorch_to_myelin
    save_pytorch_to_myelin(model, "modelo.myelin", dtype="float32", scaler=scaler)

Uso por CLI para regenerar los fixtures de CTest:
    python3 scripts/export_pytorch_to_myelin.py --generate-fixtures
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Iterable, Sequence
import zlib

import torch
import torch.nn as nn

# --- Constantes exactas de include/myelin/io/myelin_format.hpp (.myelin v1) ---

MAGIC = b"MYELIN\x00\x00"
FORMAT_VERSION_MAJOR = 1
FORMAT_VERSION_MINOR = 0
MODEL_KIND_SEQUENTIAL_NN = 0x0001

DTYPE_FLOAT32 = 1
DTYPE_FLOAT64 = 2

SECTION_FLAG_NONE = 0
SECTION_FLAG_OPTIONAL = 1 << 0

TAG_METADATA = 0x0001
TAG_STANDARD_SCALER = 0x0002
TAG_SEQUENTIAL_ARCH = 0x0100
TAG_TENSOR_TABLE = 0x0101

LAYER_LINEAR = 0x0101
LAYER_RELU = 0x0102
LAYER_LEAKY_RELU = 0x0103
LAYER_SIGMOID = 0x0104
LAYER_TANH = 0x0105
LAYER_SOFTMAX = 0x0106
LAYER_DROPOUT = 0x0107
LAYER_BATCHNORM1D = 0x0108
LAYER_LAYERNORM = 0x0109


@dataclass(frozen=True)
class StandardScalerParams:
    """Parámetros de StandardScaler compatibles con myelin::data::StandardScalerT."""

    mean: Sequence[float]
    std_dev: Sequence[float]
    eps: float = 1e-8


def _resolve_dtype(dtype: str | torch.dtype) -> tuple[int, torch.dtype, str]:
    if dtype in ("float32", "f32", torch.float32):
        return DTYPE_FLOAT32, torch.float32, "f"
    if dtype in ("float64", "f64", torch.float64):
        return DTYPE_FLOAT64, torch.float64, "d"
    raise ValueError(f"dtype no soportado: {dtype!r} (usa 'float32' o 'float64').")


def _encode_str_u16(text: str) -> bytes:
    raw = text.encode("utf-8")
    if len(raw) > 0xFFFF:
        raise ValueError(f"Cadena demasiado larga (> 65535 bytes): {text[:32]!r}...")
    return struct.pack("<H", len(raw)) + raw


def _pack_tensor_values(tensor: torch.Tensor, target_torch_dtype: torch.dtype, fmt: str) -> bytes:
    t = tensor.detach().cpu().to(target_torch_dtype).contiguous()
    if not torch.isfinite(t).all():
        raise ValueError("El tensor contiene valores NaN o Inf.")
    flat = t.reshape(-1).tolist()
    return struct.pack(f"<{len(flat)}{fmt}", *flat)


def _encode_metadata_section(metadata: Sequence[tuple[str, str]]) -> bytes:
    parts = [struct.pack("<I", len(metadata))]
    for key, val in metadata:
        parts.append(_encode_str_u16(key))
        parts.append(_encode_str_u16(val))
    return b"".join(parts)


def _encode_scaler_section(
    scaler: StandardScalerParams,
    dtype_code: int,
    target_torch_dtype: torch.dtype,
    fmt: str,
) -> bytes:
    mean_t = torch.tensor(scaler.mean, dtype=target_torch_dtype).reshape(-1)
    std_t = torch.tensor(scaler.std_dev, dtype=target_torch_dtype).reshape(-1)
    if mean_t.numel() == 0 or mean_t.numel() != std_t.numel():
        raise ValueError("StandardScaler: mean y std_dev deben tener la misma longitud > 0.")
    if not (torch.isfinite(mean_t).all() and torch.isfinite(std_t).all()) or (std_t < 0).any():
        raise ValueError("StandardScaler: mean debe ser finito y std_dev finito y >= 0.")
    if scaler.eps <= 0.0:
        raise ValueError("StandardScaler: eps debe ser > 0.")

    header = struct.pack("<BQd", dtype_code, mean_t.numel(), float(scaler.eps))
    return (
        header
        + _pack_tensor_values(mean_t, target_torch_dtype, fmt)
        + _pack_tensor_values(std_t, target_torch_dtype, fmt)
    )


def _encode_sequential_arch_section(
    descriptors: Sequence[tuple[int, int, bytes]],
) -> bytes:
    parts = [struct.pack("<I", len(descriptors))]
    for layer_type, flags, hp_bytes in descriptors:
        parts.append(struct.pack("<HHI", layer_type, flags, len(hp_bytes)))
        parts.append(hp_bytes)
    return b"".join(parts)


def _encode_tensor_table_section(
    tensors: Sequence[tuple[str, int, tuple[int, ...], bytes]],
) -> bytes:
    parts = [struct.pack("<I", len(tensors))]
    for name, dtype_code, shape, raw_data in tensors:
        parts.append(_encode_str_u16(name))
        parts.append(struct.pack("<BB", dtype_code, len(shape)))
        for dim in shape:
            parts.append(struct.pack("<Q", dim))
        parts.append(struct.pack("<Q", len(raw_data)))
        parts.append(raw_data)
    return b"".join(parts)


def _encode_container(
    default_dtype: int,
    sections: Sequence[tuple[int, int, bytes]],
) -> bytes:
    section_blobs = []
    for tag, flags, payload in sections:
        section_blobs.append(struct.pack("<IIQ", tag, flags, len(payload)) + payload)
    payload_all = b"".join(section_blobs)

    header = struct.pack(
        "<8sHHHBBIQI",
        MAGIC,
        FORMAT_VERSION_MAJOR,
        FORMAT_VERSION_MINOR,
        MODEL_KIND_SEQUENTIAL_NN,
        default_dtype,
        0,  # flags
        len(sections),
        len(payload_all),
        0,  # reserved
    )
    body = header + payload_all
    checksum = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", checksum)


def _flatten_modules(module: nn.Module | Sequence[nn.Module]) -> list[nn.Module]:
    layers: list[nn.Module] = []
    items: Iterable[nn.Module]
    if isinstance(module, nn.Sequential):
        items = module.children()
    elif isinstance(module, nn.Module):
        items = (module,)
    else:
        items = module

    for item in items:
        if isinstance(item, nn.Sequential):
            layers.extend(_flatten_modules(item))
        elif isinstance(item, nn.Identity):
            continue
        else:
            layers.append(item)
    return layers


def export_sequential_to_myelin(
    model: nn.Module | Sequence[nn.Module],
    dtype: str | torch.dtype = "float32",
    scaler: StandardScalerParams | None = None,
    metadata: Sequence[tuple[str, str]] | None = None,
) -> bytes:
    """Serializa un modelo secuencial de PyTorch a bytes en formato .myelin v1."""
    dtype_code, target_torch_dtype, fmt = _resolve_dtype(dtype)
    layers = _flatten_modules(model)
    if not layers:
        raise ValueError("No se puede exportar un modelo vacío.")

    descriptors: list[tuple[int, int, bytes]] = []
    tensors: list[tuple[str, int, tuple[int, ...], bytes]] = []

    def add_matrix(name: str, tensor: torch.Tensor) -> None:
        t2d = tensor.detach().cpu()
        if t2d.ndim == 1:
            t2d = t2d.unsqueeze(0)
        if t2d.ndim != 2:
            raise ValueError(f"Tensor '{name}' debe ser 1D o 2D, recibido shape={tuple(t2d.shape)}.")
        raw = _pack_tensor_values(t2d, target_torch_dtype, fmt)
        tensors.append((name, dtype_code, (int(t2d.shape[0]), int(t2d.shape[1])), raw))

    for idx, layer in enumerate(layers):
        prefix = f"layer.{idx}."

        if isinstance(layer, nn.Linear):
            has_bias = layer.bias is not None
            hp = struct.pack("<QQB", int(layer.in_features), int(layer.out_features), 1 if has_bias else 0)
            descriptors.append((LAYER_LINEAR, 0, hp))

            # Verificado contra include/myelin/nn/linear.hpp:
            # myelin::nn::LinearT usa y = x * W + b con W de forma (in, out) RowMajor,
            # mientras PyTorch almacena Linear.weight como (out, in).
            add_matrix(prefix + "weight", layer.weight.T.contiguous())
            if has_bias:
                add_matrix(prefix + "bias", layer.bias.reshape(1, -1))

        elif isinstance(layer, nn.ReLU):
            descriptors.append((LAYER_RELU, 0, b""))

        elif isinstance(layer, nn.LeakyReLU):
            hp = struct.pack("<d", float(layer.negative_slope))
            descriptors.append((LAYER_LEAKY_RELU, 0, hp))

        elif isinstance(layer, nn.Sigmoid):
            descriptors.append((LAYER_SIGMOID, 0, b""))

        elif isinstance(layer, nn.Tanh):
            descriptors.append((LAYER_TANH, 0, b""))

        elif isinstance(layer, nn.Softmax):
            if layer.dim not in (1, -1):
                raise ValueError(
                    f"nn.Softmax en índice {idx}: myElin solo soporta Softmax por filas (dim=1 o -1), "
                    f"recibido dim={layer.dim}."
                )
            descriptors.append((LAYER_SOFTMAX, 0, b""))

        elif isinstance(layer, nn.Dropout):
            hp = struct.pack("<d", float(layer.p))
            descriptors.append((LAYER_DROPOUT, 0, hp))

        elif isinstance(layer, nn.BatchNorm1d):
            momentum = 0.1 if layer.momentum is None else float(layer.momentum)
            hp = struct.pack(
                "<QddBB",
                int(layer.num_features),
                float(layer.eps),
                momentum,
                1 if layer.affine else 0,
                1 if layer.track_running_stats else 0,
            )
            descriptors.append((LAYER_BATCHNORM1D, 0, hp))

            if layer.affine:
                add_matrix(prefix + "weight", layer.weight.reshape(1, -1))
                add_matrix(prefix + "bias", layer.bias.reshape(1, -1))
            if layer.track_running_stats:
                if layer.running_mean is None or layer.running_var is None:
                    raise ValueError(f"BatchNorm1d en índice {idx} no tiene running_mean/running_var.")
                add_matrix(prefix + "running_mean", layer.running_mean.reshape(1, -1))
                add_matrix(prefix + "running_var", layer.running_var.reshape(1, -1))

        elif isinstance(layer, nn.LayerNorm):
            if len(layer.normalized_shape) != 1:
                raise ValueError(
                    f"nn.LayerNorm en índice {idx}: myElin solo soporta normalized_shape 1D, "
                    f"recibido {layer.normalized_shape}."
                )
            num_features = int(layer.normalized_shape[0])
            hp = struct.pack(
                "<QdB",
                num_features,
                float(layer.eps),
                1 if layer.elementwise_affine else 0,
            )
            descriptors.append((LAYER_LAYERNORM, 0, hp))

            if layer.elementwise_affine:
                add_matrix(prefix + "weight", layer.weight.reshape(1, -1))
                add_matrix(prefix + "bias", layer.bias.reshape(1, -1))

        else:
            raise TypeError(
                f"Capa no soportada por .myelin v1 en índice {idx}: {type(layer).__name__}."
            )

    sections: list[tuple[int, int, bytes]] = []
    if metadata:
        sections.append((TAG_METADATA, SECTION_FLAG_OPTIONAL, _encode_metadata_section(metadata)))
    if scaler is not None:
        sections.append(
            (
                TAG_STANDARD_SCALER,
                SECTION_FLAG_NONE,
                _encode_scaler_section(scaler, dtype_code, target_torch_dtype, fmt),
            )
        )
    sections.append((TAG_SEQUENTIAL_ARCH, SECTION_FLAG_NONE, _encode_sequential_arch_section(descriptors)))
    sections.append((TAG_TENSOR_TABLE, SECTION_FLAG_NONE, _encode_tensor_table_section(tensors)))

    return _encode_container(dtype_code, sections)


def save_pytorch_to_myelin(
    model: nn.Module | Sequence[nn.Module],
    filepath: str | Path,
    dtype: str | torch.dtype = "float32",
    scaler: StandardScalerParams | None = None,
    metadata: Sequence[tuple[str, str]] | None = None,
) -> Path:
    """Exporta un modelo secuencial de PyTorch a un archivo .myelin en disco."""
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob = export_sequential_to_myelin(model, dtype=dtype, scaler=scaler, metadata=metadata)
    out_path.write_bytes(blob)
    return out_path


# --- Generación de fixtures deterministas para test_pytorch_import.cpp ---


def _format_matrix_block(name: str, tensor: torch.Tensor) -> list[str]:
    t = tensor.detach().cpu().to(torch.float64).contiguous()
    if t.ndim == 1:
        t = t.unsqueeze(0)
    rows, cols = t.shape
    flat = " ".join(f"{v:.17g}" for v in t.reshape(-1).tolist())
    return [f"MATRIX {name} {rows} {cols}", flat]


def _build_reference_model(torch_dtype: torch.dtype) -> nn.Sequential:
    torch.manual_seed(2026)
    model = nn.Sequential(
        nn.Linear(4, 8, bias=False),
        nn.BatchNorm1d(8, eps=1e-4, momentum=0.2, affine=True, track_running_stats=True),
        nn.LeakyReLU(negative_slope=0.15),
        nn.Dropout(p=0.25),
        nn.Linear(8, 6, bias=True),
        nn.LayerNorm(6, eps=1e-4, elementwise_affine=True),
        nn.ReLU(),
        nn.Linear(6, 5, bias=False),
        nn.BatchNorm1d(5, eps=1e-3, momentum=0.1, affine=False, track_running_stats=True),
        nn.Tanh(),
        nn.Linear(5, 3, bias=True),
    ).to(torch_dtype)

    # Pesos no triviales en BatchNorm1d y LayerNorm para comprobar que se exportan bien
    with torch.no_grad():
        bn0 = model[1]
        assert isinstance(bn0, nn.BatchNorm1d)
        bn0.weight.copy_(torch.tensor([1.2, 0.8, 1.4, 0.7, 1.1, 0.9, 1.3, 0.6], dtype=torch_dtype))
        bn0.bias.copy_(torch.tensor([0.1, -0.2, 0.3, -0.1, 0.05, -0.15, 0.2, -0.05], dtype=torch_dtype))

        ln0 = model[5]
        assert isinstance(ln0, nn.LayerNorm)
        ln0.weight.copy_(torch.tensor([1.15, 0.85, 1.35, 0.75, 1.05, 0.95], dtype=torch_dtype))
        ln0.bias.copy_(torch.tensor([-0.1, 0.2, -0.05, 0.15, 0.0, -0.25], dtype=torch_dtype))

    # 3 pasos en train() para poblar running_mean y running_var reales
    gen = torch.Generator().manual_seed(777)
    model.train()
    with torch.no_grad():
        for _ in range(3):
            batch = torch.randn((16, 4), generator=gen, dtype=torch_dtype) * 1.3 + 0.4
            _ = model(batch)

    model.eval()
    return model


def generate_fixtures(fixtures_dir: Path) -> None:
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    # Entradas crudas (columna 3 constante para verificar StandardScaler sin NaN)
    x_raw_f64 = torch.tensor(
        [
            [12.5, -0.04, 3.2, 5.0],
            [8.0, 0.02, -1.7, 5.0],
            [15.2, 0.07, 0.5, 5.0],
            [9.8, -0.01, 2.1, 5.0],
        ],
        dtype=torch.float64,
    )
    x_single_f64 = torch.tensor([[11.1, 0.03, -0.8, 5.0]], dtype=torch.float64)

    scaler = StandardScalerParams(
        mean=[10.5, 0.01, 0.8, 5.0],
        std_dev=[2.5, 0.04, 1.6, 0.0],
        eps=1e-6,
    )

    io_lines = [
        "# myElin PyTorch -> .myelin import parity fixture",
        f"# Generated with PyTorch {torch.__version__}",
    ]
    io_lines.extend(_format_matrix_block("X_raw", x_raw_f64))
    io_lines.extend(_format_matrix_block("X_single_raw", x_single_f64))

    for tag, torch_dtype in (("f32", torch.float32), ("f64", torch.float64)):
        model = _build_reference_model(torch_dtype)
        metadata = [
            ("producer", "pytorch"),
            ("pytorch_version", torch.__version__),
            ("precision", tag),
        ]
        out_myelin = fixtures_dir / f"pytorch_model_{tag}.myelin"
        save_pytorch_to_myelin(
            model,
            out_myelin,
            dtype=torch_dtype,
            scaler=scaler,
            metadata=metadata,
        )

        # Aplicar exactamente la misma lógica de StandardScalerT<Scalar>
        mean_t = torch.tensor(scaler.mean, dtype=torch_dtype)
        std_t = torch.tensor(scaler.std_dev, dtype=torch_dtype)
        eps_t = torch.tensor(scaler.eps, dtype=torch_dtype)
        scale_t = torch.where(std_t > eps_t, std_t, torch.ones_like(std_t))

        x_in = x_raw_f64.to(torch_dtype)
        x_s_in = x_single_f64.to(torch_dtype)
        x_scaled = (x_in - mean_t) / scale_t
        x_s_scaled = (x_s_in - mean_t) / scale_t

        with torch.no_grad():
            y_batch = model(x_scaled)
            y_single = model(x_s_scaled)

        io_lines.extend(_format_matrix_block(f"X_scaled_{tag}", x_scaled))
        io_lines.extend(_format_matrix_block(f"Y_batch_{tag}", y_batch))
        io_lines.extend(_format_matrix_block(f"Y_single_{tag}", y_single))

    io_path = fixtures_dir / "pytorch_model_io.txt"
    io_path.write_text("\n".join(io_lines) + "\n", encoding="utf-8")
    print(
        f"Fixtures PyTorch ({torch.__version__}) generados en {fixtures_dir}:\n"
        f"  - pytorch_model_f32.myelin\n"
        f"  - pytorch_model_f64.myelin\n"
        f"  - pytorch_model_io.txt"
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    default_fixtures_dir = repo_root / "test" / "fixtures"

    parser = argparse.ArgumentParser(
        description="Exporta modelos secuenciales de PyTorch al formato binario .myelin v1."
    )
    parser.add_argument(
        "--generate-fixtures",
        action="store_true",
        help="Genera pytorch_model_f32.myelin, pytorch_model_f64.myelin y pytorch_model_io.txt.",
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=default_fixtures_dir,
        help="Directorio destino para los fixtures generados.",
    )
    args = parser.parse_args()

    if args.generate_fixtures:
        generate_fixtures(args.fixtures_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
