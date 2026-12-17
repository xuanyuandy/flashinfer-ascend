"""Device/build setup stays outside public-API numerical tests."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.fixture(scope="session")
def device_runtime():
    import torch
    import torch_npu

    if not torch.npu.is_available():
        pytest.fail("operator accuracy tests require an available NPU")
    torch.npu.set_device(int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    return torch, torch_npu


@pytest.fixture
def npu_runtime(device_runtime):
    torch, torch_npu = device_runtime
    # TorchNPU exposes a setter here; its option API supplies the previous value.
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    assert previous in (b"enable", b"disable"), "cannot preserve the NPU internal-format option"
    torch.npu.config.allow_internal_format = True
    try:
        yield torch, torch_npu
    finally:
        torch.npu.set_option({"ALLOW_INTERNAL_FORMAT": previous.decode("ascii")})


def _probe_soc_out_of_process():
    """Discover the SoC before the main process snapshots its CANN OPP paths."""
    from flashinfer.runtime.targets import GENERAL_ASCEND_SOCS

    code = (
        "import os, torch, torch_npu; "
        "from flashinfer.runtime.hardware import _normalize_soc_model; "
        "device = int(os.environ.get('FLASHINFER_TEST_NPU_DEVICE', '0')); "
        "print('FLASHINFER_TEST_SOC=' + _normalize_soc_model(torch.npu.get_device_name(device)))"
    )
    result = subprocess.run([sys.executable, "-B", "-c", code],
                            capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise RuntimeError("isolated SoC probe failed: " + result.stdout + result.stderr)
    models = [line.split("=", 1)[1] for line in result.stdout.splitlines()
              if line.startswith("FLASHINFER_TEST_SOC=")]
    if len(models) != 1 or models[0] not in GENERAL_ASCEND_SOCS:
        raise RuntimeError("isolated SoC probe returned no supported model: " + result.stdout)
    return models[0]


def _prepare_local_aot(root, target):
    from flashinfer.aclnn.build import build_adapter
    from flashinfer.aot.build import build_production_packages
    from flashinfer.runtime import Backend, get_global_registry

    release = os.environ.get("FLASHINFER_OPERATOR_TEST_RELEASE")
    adapter = os.environ.get("FLASHINFER_OPERATOR_TEST_ADAPTER")
    if release is None:
        release = root / "release"
        kernel_ids = tuple(d.kernel_id for d in get_global_registry().descriptors()
                           if d.backend == Backend.ASCENDC and d.target_soc == target)
        assert kernel_ids, "the local SoC has no registered production AOT implementation"
        build_production_packages(kernel_ids=kernel_ids, output_dir=release,
                                  cache_dir=os.environ.get("FLASHINFER_AOT_CACHE_DIR", root / "cache"))
    if adapter is None:
        adapter = root / "adapter"
        build_adapter(adapter)
    return {"FLASHINFER_AOT_PATHS": str(release), "FLASHINFER_ACLNN_ADAPTER_PATH": str(adapter)}


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(session, items):
    if session.testsfailed or session.config.option.collectonly or not any(
        "aot_runtime" in item.fixturenames or item.get_closest_marker("operator_aot") is not None
        for item in items
    ):
        return
    from flashinfer.ascendc import load_contract
    from flashinfer.jit.discovery import AotMissingError, AotPackageIndex
    from flashinfer.jit._wheel_vendors import vendor_temporary_directory
    from flashinfer.operators.implementation import implementations
    from flashinfer.operators.testing import vendor_directory, vendor_search_path
    # The root collection hooks probe the SoC and can initialize CANN. Run first
    # and set vendor paths before device setup in the pytest process.
    temporary = vendor_temporary_directory("flashinfer-operator-tests-")
    session.config.add_cleanup(temporary.cleanup)
    root = Path(temporary.name)
    soc = _probe_soc_out_of_process()
    release = _prepare_local_aot(root, soc)
    session.config._flashinfer_operator_release = release
    index = AotPackageIndex(roots=release["FLASHINFER_AOT_PATHS"].split(os.pathsep))
    vendors = []
    for impl in implementations(backend="ascendc"):
        if impl.native.target_soc != soc:
            continue
        descriptor, _, spec = load_contract(impl.kernel_id)
        try:
            match = index.find(spec, descriptor=descriptor, target_soc=soc)
        except AotMissingError:
            continue  # A supplied subset is valid. Its requested kernels must still load.
        vendors.append(vendor_directory(match, root))
    environment = pytest.MonkeyPatch()
    session.config.add_cleanup(environment.undo)
    environment.setenv("ASCEND_CUSTOM_OPP_PATH", vendor_search_path(vendors, replace={Path(p).name for p in vendors}))


@pytest.fixture(scope="session")
def local_aot_release(device_runtime, request, tmp_path_factory):
    release = getattr(request.config, "_flashinfer_operator_release", None)
    if release is None:
        from flashinfer.runtime import current_hardware

        release = _prepare_local_aot(tmp_path_factory.mktemp("operator-accuracy-aot"),
                                     current_hardware().soc_model)
    return release


@pytest.fixture
def aot_runtime(local_aot_release, monkeypatch):
    for name, value in local_aot_release.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")
    monkeypatch.setenv("FLASHINFER_NPU_TUNING_DB", "")


@pytest.fixture(params=[
    "cann",
    pytest.param("ascendc", marks=[pytest.mark.real_compile, pytest.mark.requires_soc("Ascend950"),
                                  pytest.mark.operator_aot]),
    pytest.param("triton", marks=[pytest.mark.real_compile, pytest.mark.requires_soc("Ascend950")]),
])
def matmul_backend(request):
    if request.param == "ascendc":
        request.getfixturevalue("aot_runtime")
    return request.param
