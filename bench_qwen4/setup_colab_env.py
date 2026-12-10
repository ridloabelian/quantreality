#!/usr/bin/env python3
"""Install lookatmyquant, verify runtime_cuda imports, install llama.cpp b13097 CUDA binary, and test posix_fadvise + /proc/self/io."""

import os
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def read_proc_io() -> dict[str, int]:
    out = {}
    for line in Path("/proc/self/io").read_text().splitlines():
        k, v = line.split(":", 1)
        out[k.strip()] = int(v.strip())
    return out


def main() -> None:
    # 1. Install lookatmyquant (keeping Colab's preinstalled torch 2.14.1+cu130 & datasets & pyarrow)
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/ShinMegamiBoson/lookatmyquant.git"])
    # Ensure psutil or any lightweight helper is installed if useful (optional)
    run([sys.executable, "-m", "pip", "install", "-q", "huggingface-hub", "datasets", "pyarrow", "safetensors"])

    # Verify runtime_cuda import
    from runtime_cuda import eos_ids, open_model, stream_tokens
    print("runtime_cuda imported OK:", open_model, stream_tokens, eos_ids, flush=True)

    # 2. Install llama.cpp b13097 CUDA 12.8 binaries + cudart (Driver 580.82 supports CUDA 12.8 & 13.0)
    llama_dir = Path("/content/llama-bin")
    if not (llama_dir / "llama-server").exists():
        llama_dir.mkdir(parents=True, exist_ok=True)
        for url in [
            "https://github.com/ggml-org/llama.cpp/releases/download/b13097/llama-b13097-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "https://github.com/ggml-org/llama.cpp/releases/download/b13097/cudart-llama-b13097-bin-ubuntu-cuda-12.8-x64.tar.gz",
        ]:
            fname = Path("/content") / url.split("/")[-1]
            print(f"Downloading {url}...", flush=True)
            urllib.request.urlretrieve(url, fname)
            with tarfile.open(fname, "r:gz") as tf:
                tf.extractall(llama_dir)
            fname.unlink()

    # Locate llama-server and llama-completion
    for name in ("llama-server", "llama-completion", "llama-cli"):
        matches = list(llama_dir.rglob(name))
        print(f"Found {name}: {[str(m) for m in matches]}", flush=True)

    # Test llama-server --version with LD_LIBRARY_PATH
    srv = next(llama_dir.rglob("llama-server"))
    os.chmod(srv, 0o755)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{srv.parent}:{env.get('LD_LIBRARY_PATH', '')}"
    out = subprocess.check_output([str(srv), "--version"], env=env, stderr=subprocess.STDOUT, text=True)
    print("llama-server --version:\n" + out.strip(), flush=True)

    # 3. Micro-test os.posix_fadvise + /proc/self/io on /content and /root
    for base in ["/content", "/root"]:
        test_f = Path(base) / "_fadvise_probe.bin"
        test_f.write_bytes(os.urandom(8 * 1024 * 1024))
        fd = os.open(str(test_f), os.O_RDONLY)
        try:
            # Warm read
            io0 = read_proc_io()
            _ = os.pread(fd, 8 * 1024 * 1024, 0)
            io1 = read_proc_io()
            # Evict page cache
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            io2 = read_proc_io()
            _ = os.pread(fd, 8 * 1024 * 1024, 0)
            io3 = read_proc_io()
            print(
                f"[fadvise probe {base}] warm rchar={io1['rchar']-io0['rchar']} read_bytes={io1['read_bytes']-io0['read_bytes']} | "
                f"cold rchar={io3['rchar']-io2['rchar']} read_bytes={io3['read_bytes']-io2['read_bytes']}",
                flush=True,
            )
        finally:
            os.close(fd)
            test_f.unlink()


if __name__ == "__main__":
    main()
