"""Read unquantized tensors from GGUF files, without llama.cpp."""

from __future__ import annotations

import re
import struct
from pathlib import Path

import numpy as np
import torch

# GGML tensor types this reader returns, with their torch dtypes.
_TYPES = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16}
# Sizes of the GGUF metadata value types; 8 is a string, 9 an array.
_VALUE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def split_files(gguf: Path) -> list[Path]:
    """All parts of a split GGUF (``*-00001-of-00002.gguf``), or the file itself."""
    gguf = Path(gguf)
    match = re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf", gguf.name)
    if not match:
        return [gguf]
    prefix, count = match.group(1), int(match.group(3))
    return [gguf.with_name(f"{prefix}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]


class _Header:
    def __init__(self, file):
        self.file = file

    def read(self, fmt: str):
        fmt = "<" + fmt
        return struct.unpack(fmt, self.file.read(struct.calcsize(fmt)))

    def string(self) -> str:
        (length,) = self.read("Q")
        return self.file.read(length).decode()

    def value(self, kind: int):
        if kind == 8:
            return self.string()
        if kind == 9:
            item, count = self.read("IQ")
            if item in _VALUE_SIZES:
                self.file.seek(_VALUE_SIZES[item] * count, 1)
            else:
                for _ in range(count):
                    self.value(item)
            return None
        data = self.file.read(_VALUE_SIZES[kind])
        return int.from_bytes(data, "little") if kind in (4, 10) else None


def _tensor_infos(path: Path) -> dict[str, tuple[list[int], int, int]]:
    """Name -> (shape in torch order, GGML type, offset in the file)."""
    with open(path, "rb") as file:
        header = _Header(file)
        magic, _version, tensors, values = header.read("4sIQQ")
        if magic != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        alignment = 32
        for _ in range(values):
            key = header.string()
            (kind,) = header.read("I")
            value = header.value(kind)
            if key == "general.alignment":
                alignment = value
        infos = {}
        for _ in range(tensors):
            name = header.string()
            (dims,) = header.read("I")
            shape = list(header.read(f"{dims}Q"))[::-1]
            kind, offset = header.read("IQ")
            infos[name] = (shape, kind, offset)
        start = -(-file.tell() // alignment) * alignment
    return {name: (shape, kind, start + offset) for name, (shape, kind, offset) in infos.items()}


def read_tensors(gguf: Path, names: list[str]) -> dict[str, torch.Tensor]:
    """The tensors ``names`` that the GGUF (all its parts) holds, as torch tensors; missing ones are left out."""
    found = {}
    for path in split_files(gguf):
        infos = _tensor_infos(path)
        for name in names:
            if name not in infos or name in found:
                continue
            shape, kind, offset = infos[name]
            if kind not in _TYPES:
                raise ValueError(f"{name} in {path} has GGML type {kind}; only float32, float16 and bfloat16 are read")
            dtype = _TYPES[kind]
            count = int(np.prod(shape))
            data = np.fromfile(path, dtype=np.uint8, count=count * dtype.itemsize, offset=offset)
            found[name] = torch.from_numpy(data).view(dtype).reshape(shape)
    return found
