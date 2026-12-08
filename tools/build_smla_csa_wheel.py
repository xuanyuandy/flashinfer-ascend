"""Build the optional single-operator CSA wheel against a FlashInfer installation."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


PROJECT = """[build-system]
requires = ["setuptools>=61", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "flashinfer-smla-csa"
version = "0.1.0.dev1"
description = "Single-operator CATLASS DSL SMLA CSA for Ascend950"
requires-python = ">=3.9"
dependencies = ["ascend-catlass-dsl==2.2.1"]
license = {file = "LICENSE"}
"""

ENTRY = '''"""Standalone Python entry for the Ascend950 CSA kernel."""

from flashinfer.operators.runtime import allocate_output

from .operator import infer
from .runner import run


def smla_csa(q, ori_kv, cmp_kv, cmp_sparse_indices, cmp_topk_length,
             q_rope, ori_kv_rope, cmp_kv_rope, *, cmp_mask_mode=3,
             cmp_ratio=1, softmax_scale=1 / 24, sinks=None, return_softmax_lse=False,
             cu_seqlens_q=None, cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None):
    """Run CSA on Ascend950 using caller-provided valid CMP counts."""
    invocation = infer(locals(), None)
    out, lse = (allocate_output(spec) for spec in invocation.outputs)
    run(*invocation.inputs, out, lse, **invocation.attributes)
    return out, lse
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    repository = Path(__file__).resolve().parents[1]
    source = repository / "flashinfer/catlass_dsl/attention/smla_csa"
    with tempfile.TemporaryDirectory(prefix="flashinfer-smla-csa-") as temporary:
        root = Path(temporary)
        module = root / "flashinfer_smla_csa"
        module.mkdir()
        for name in ("_csa.py", "kernels.py", "runner.py"):
            shutil.copyfile(source / name, module / name)
        shutil.copyfile(repository / "flashinfer/operators/attention/smla_csa/operator.py",
                        module / "operator.py")
        shutil.copyfile(repository / "LICENSE", root / "LICENSE")
        (module / "__init__.py").write_text(ENTRY, encoding="utf-8")
        (root / "pyproject.toml").write_text(PROJECT, encoding="utf-8")
        subprocess.run(
            [sys.executable, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps",
             "--wheel-dir", str(out), str(root)],
            check=True,
        )


if __name__ == "__main__":
    main()
