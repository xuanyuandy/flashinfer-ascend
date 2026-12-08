"""Launch the A5 prolog stages on the caller's TorchNPU stream."""

from math import ceil
from threading import Lock

from flashinfer import config
from flashinfer.catlass_dsl._launcher import PreparedLaunch


class GlmImage2MlaPrologRunner:
    def __init__(self, _descriptor):
        self._compiled = {}
        self._lock = Lock()

    def _launch(self, kernel, tensors, runtime, specialization, block_num):
        from catlass import tla
        from catlass.tla.runtime import from_dlpack

        device = tensors[0].device.index
        key = (device, id(kernel), specialization)
        buffers = tuple(
            from_dlpack(tensor, layout_tag=tla.arch.RowMajor, origin_shape=(tensor.numel(),))
            .mark_layout_dynamic(leading_dim=0)
            for tensor in tensors
        )
        arguments = (*buffers, *runtime)
        launch = self._compiled.get(key)
        if launch is None:
            with self._lock:
                launch = self._compiled.get(key)
                if launch is None:
                    compiled = tla.compile(kernel, *arguments, *specialization, options="--npu-arch 3510")
                    launch = self._compiled[key] = PreparedLaunch(compiled)
        launch(arguments, tensors, block_num=block_num)

    def __call__(
        self, hidden, weight_a, weight_q_b, weight_kv_b, gamma_q, gamma_kv, cos, sin,
        prefix_k, prefix_v, residual, gamma_input, q, k, v, *, eps_input, eps_q, eps_kv,
    ):
        import torch

        if config.jit_disabled():
            raise RuntimeError("CATLASS DSL requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
        try:
            from catlass import tla  # noqa: F401
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError(
                "CATLASS DSL requires ascend-catlass-dsl. Install the 'catlass-dsl' extra."
            ) from error

        from .kernels import M_TILE, N_TILE, assemble, project, rms_norm

        tokens, heads, _ = q.shape
        prefix = prefix_k.shape[0]
        q_width, kv_width = gamma_q.numel(), gamma_kv.numel()

        with torch.npu.device(hidden.device):
            properties = torch.npu.get_device_properties(hidden.device)
            cube_cores = properties.cube_core_num
            vector_cores = properties.vector_core_num

            def project_into(activations, weight, output):
                channels, reduction = weight.shape
                tiles = ceil(tokens / M_TILE) * ceil(channels / N_TILE)
                self._launch(project, (activations, weight, output), (tokens,),
                             (reduction, channels), min(cube_cores, tiles))

            def normalize_into(values, other, gamma, output, eps, stride, offset, raw=False):
                self._launch(rms_norm, (values, other, gamma, output), (tokens, eps),
                             (stride, offset, gamma.numel(), raw), min(vector_cores, tokens))

            if residual is not None:
                normalized = hidden.new_empty(hidden.shape)
                normalize_into(hidden, residual, gamma_input, normalized, eps_input, hidden.shape[1], 0, raw=True)
                hidden = normalized

            a_width = weight_a.shape[0]
            packed_a = hidden.new_empty((tokens, a_width))
            project_into(hidden, weight_a, packed_a)
            q_latent = hidden.new_empty((tokens, q_width))
            kv_latent = hidden.new_empty((tokens, kv_width))
            normalize_into(packed_a, packed_a, gamma_q, q_latent, eps_q, a_width, 0)
            normalize_into(packed_a, packed_a, gamma_kv, kv_latent, eps_kv, a_width, q_width)

            project_into(q_latent, weight_q_b, q)
            packed_kv = hidden.new_empty((tokens, weight_kv_b.shape[0]))
            project_into(kv_latent, weight_kv_b, packed_kv)

            # Empty DLPack buffers have no device address. The epilogue never
            # reads the prefix arguments when prefix == 0.
            history_k = prefix_k if prefix else k
            history_v = prefix_v if prefix else v
            self._launch(
                assemble, (packed_a, packed_kv, cos, sin, history_k, history_v, q, k, v),
                (tokens, prefix, heads, cos.shape[1]), (),
                min(vector_cores, (tokens + prefix) * heads),
            )
