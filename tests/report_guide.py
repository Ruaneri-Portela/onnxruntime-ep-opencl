"""Validate a strict YOLO ABBA log and plot each block, without dependencies."""
import math
import re
import statistics
import sys
from pathlib import Path


def read_blocks(path):
    raw = path.read_bytes()
    text = raw.decode("utf-16" if raw.startswith(b"\xff\xfe") else "utf-8-sig")
    blocks = re.split(r"(?m)^Testing ", text)[1:]
    if len(blocks) != 8:
        raise ValueError("Expected two GPUs per block in ABBA order")
    for index, block in enumerate(blocks):
        gpu = ("10de", "8086")[index % 2]
        backend = ("OpenCL", "WebGPU", "WebGPU", "OpenCL")[index // 2]
        if (not block.splitlines()[0].endswith(f"best.onnx vendor={gpu}") or
                f"PASS GPU-only {backend} inference vendor_id=0x{gpu} " not in block or
                "graph_optimization=disabled outputs=4 output_elements=638400" not in block or
                "ORT=1.32.0 " not in block or "warmups=20" not in block or
                block.count("outside_1e-4_atol_rtol=0") != 4):
            raise ValueError(f"Invalid YOLO result for {backend} {gpu}")
        samples = next(line for line in block.splitlines() if line.startswith("samples_ms,"))
        values = sorted(map(float, samples.split(",")[1:]))
        if len(values) != 100 or not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError("Expected 100 positive timings")
        yield backend, gpu, values


def report(path):
    blocks = list(read_blocks(path))
    scale = 550 / max(v[98] for _, _, v in blocks)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="495">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Segoe UI,sans-serif" font-size="15" fill="#233044">',
           '<text x="22" y="32" font-size="21">YOLO FP32 · ORT 1.32.0 · 20 aquecimentos + 100 medições por bloco</text>',
           '<text x="22" y="60">Latência em ms · barra até p50, linha até p95 e ponto no p99</text>',
           '<text x="785" y="60">p50 / p95 / p99</text>']
    for i, (backend, gpu, values) in enumerate(blocks):
        name = "RTX 3050" if gpu == "10de" else "Iris Xe"
        label = f"{('A1','B1','B2','A2')[i//2]} · {backend} · {name}"
        pct = [values[j] for j in (49, 94, 98)]
        metrics = " / ".join(f"{v:.2f}" for v in pct)
        print(label, metrics, f"mean={statistics.mean(values):.2f}")
        color = "#00766c" if backend == "OpenCL" else "#3b5bbd"
        a, b, c = (scale * x for x in pct)
        svg.append(f'<g transform="translate(220 {90+52*i})">'
                   f'<text x="-198" y="5">{label}</text>'
                   f'<rect y="-9" width="{a:.2f}" height="18" fill="{color}"/>'
                   f'<path d="M{a:.2f} 0H{b:.2f}m0 -6v12" stroke="{color}" stroke-width="2"/>'
                   f'<circle cx="{c:.2f}" r="3" fill="{color}"/>'
                   f'<text x="565" y="5">{metrics}</text></g>')
    for gpu in ("10de", "8086"):
        for backend in ("OpenCL", "WebGPU"):
            values = sorted(x for p, g, samples in blocks if (p,g)==(backend,gpu) for x in samples)
            print(gpu, backend, "pooled p50/p95/p99, mean:",
                  *(round(values[j], 2) for j in (99,189,197)), round(statistics.mean(values), 2))
    path.with_suffix(".svg").write_text("\n".join(svg + ["</g></svg>"]), encoding="utf-8")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
