"""Compile standalone OpenCL C sources with clang (syntax only, not a GPU benchmark)."""
from pathlib import Path
import argparse
import subprocess
import sys

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clang", default="clang")
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    paths = sorted(root.rglob("*.c"))
    if not paths:
        raise SystemExit("No kernel sources found")
    failures = []
    for path in paths:
        for target in ("spir", "spir64"):
            r = subprocess.run([args.clang, "-x", "cl", "-cl-std=CL1.2",
                                "-target", target, "-fsyntax-only", str(path)],
                               capture_output=True, text=True)
            if r.returncode:
                failures.append((path.relative_to(root), target))
                print(r.stderr, file=sys.stderr)
    print(f"{len(paths)*2-len(failures)}/{len(paths)*2} syntax checks passed")
    for path, target in failures:
        print(f"FAIL {target} {path}", file=sys.stderr)
    return bool(failures)

if __name__ == "__main__":
    sys.exit(main())
