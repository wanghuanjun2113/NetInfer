"""Optional, fixed-layout W8 projections for the prefill pipeline's main stream."""

import ctypes as ct
from pathlib import Path

import torch
import torch_npu as npu

LIBRARY = Path(__file__).with_name("w8.so")


def prefill_backend(weights):
    if not LIBRARY.is_file():
        return None
    lib = ct.CDLL(str(LIBRARY))
    gemm = lib.netinfer_w8_v2
    gemm.argtypes = [ct.c_int] + [ct.c_uint32]*3 + [ct.c_void_p]*6 + [ct.c_size_t, ct.c_uint64, ct.c_void_p]
    gemm.restype = ct.c_int
    sync = ct.c_void_p()
    lib.aclrtGetHardwareSyncAddr.argtypes = [ct.POINTER(ct.c_void_p)]
    if torch.npu.get_device_properties(torch.npu.current_device()).cube_core_num != 20:
        raise RuntimeError("expected 20 Cube cores on 910B4")
    if lib.aclrtGetHardwareSyncAddr(ct.byref(sync)) or not sync.value:
        raise RuntimeError("no Cube/vector synchronization address")
    # Two int32 output tiles per core. Only one matrix product uses the workspace at a time.
    workspace = torch.empty(2 * 20 * 128 * 256 * 4, dtype=torch.uint8, device="npu")
    scales = {}
    for layer in weights.layers:
        for matrix in (layer.project, layer.output, layer.gate_up, layer.down):
            w = matrix.w
            if npu.get_npu_format(w) != 29 or w.storage_offset() or w.dtype != torch.int8:
                raise ValueError("expected an aligned NZ W8 weight")
            scales[id(matrix)] = matrix.scale.float()

    def apply(q, scale, matrix, *, gate=False):
        w = matrix.w
        m, k = q.shape
        if (q.dtype != torch.int8 or k != w.shape[0] or not q.is_contiguous() or not scale.is_contiguous()
                or scale.dtype != torch.float32 or scale.numel() != m):
            raise ValueError("invalid W8A8 activation layout")
        if gate != matrix.paired or (gate and (w.shape != (5120, 8704) or w.stride(0) != 1)):
            raise ValueError("incompatible gate projection layout")
        layout = 2 if gate else int(w.stride(0) == 1)
        out = q.new_empty((m, 4352 if gate else w.shape[1]), dtype=torch.bfloat16)
        rc = gemm(layout, m, w.shape[1], k, q.data_ptr(), w.data_ptr(),
                  scales[id(matrix)].data_ptr(), scale.data_ptr(), out.data_ptr(), workspace.data_ptr(),
                  workspace.numel(), sync.value, torch.npu.current_stream()._as_parameter_)
        if rc:
            raise RuntimeError(f"W8 prefill launch rejected ({rc})")
        return out
    return apply
