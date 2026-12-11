"""Run candidate code against asserts in a subprocess with a timeout. Run inside a sandbox (Colab/container):
model-generated code is untrusted."""
import os
import subprocess
import sys
import tempfile


def run_tests(code, tests, setup="", timeout=10):
    src = "\n".join([setup or "", code, *tests])
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "t.py")
        with open(f, "w", encoding="utf-8") as fh:
            fh.write(src)
        try:
            r = subprocess.run([sys.executable, f], cwd=d, capture_output=True, timeout=timeout)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False
