"""Generate the constant lookup tables of exacto (little-endian). Run once; the output is committed in tables/ and its
Blake2b-256 is checked against golden/trace.json by tests/golden.rs."""
import math
import struct
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "tables"
# GELU (exact erf): index i -> x = (i - 2048) / 256, value in units of 1/2048
gelu = [round(0.5 * x * (1 + math.erf(x / math.sqrt(2))) * 2048) for x in ((i - 2048) / 256 for i in range(4096))]
(OUT / "gelu.bin").write_bytes(struct.pack("<4096h", *gelu))
# exp: index i -> round(16383 * exp(-i / 256))
(OUT / "exp.bin").write_bytes(struct.pack("<4096H", *(round(16383 * math.exp(-i / 256)) for i in range(4096))))
