import os, shutil, subprocess, sys
print("Python:", sys.version)
print("nvidia-smi:")
print(subprocess.check_output(["nvidia-smi"]).decode())
print("df -h / /content:")
print(subprocess.check_output(["df", "-h", "/", "/content"]).decode())
print("free -h:")
print(subprocess.check_output(["free", "-h"]).decode())
print("lscpu / nproc:", os.cpu_count())
for mod in ["torch", "transformers", "safetensors", "datasets", "pyarrow", "triton", "llama_cpp"]:
    try:
        m = __import__(mod)
        print(f"  {mod}: {getattr(m, '__version__', 'ok')}")
    except Exception as e:
        print(f"  {mod}: NOT INSTALLED ({e})")
