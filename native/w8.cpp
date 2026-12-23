// TP4 W8A8 prefill for the 20-core Ascend 910B4. Build with CATLASS 4de8fe570a.
#define K_MAX_SHAPE_DIM 0
#include <acl/acl.h>
#include <catlass/arch/arch.hpp>
#include <catlass/epilogue/block/block_epilogue.hpp>
#include <catlass/epilogue/dispatch_policy.hpp>
#include <catlass/epilogue/tile/tile_broadcast_mul.hpp>
#include <catlass/epilogue/tile/tile_broadcast_one_blk.hpp>
#include <catlass/epilogue/tile/tile_swizzle.hpp>
#include <catlass/gemm/block/block_mmad.hpp>
#include <catlass/gemm/block/block_swizzle.hpp>
#include <catlass/gemm/device/device_gemm.hpp>
#include <catlass/gemm/dispatch_policy.hpp>
#include <catlass/gemm/gemm_type.hpp>
#include <catlass/gemm/kernel/quant_matmul_multistage_workspace.hpp>

#include "gate.hpp"

namespace {
using namespace Catlass;
using A2 = Arch::AtlasA2;
template<class T>
using Rows = Gemm::GemmType<T, layout::RowMajor>;
using Scale = Gemm::GemmType<float, layout::VectorLayout>;
using Convert = Epilogue::Tile::TileCopy<A2, Rows<int32_t>, Scale, Scale, Rows<bfloat16_t>>;
using Vectors = MatrixShape<32, 256>;
using EpilogueOp = Epilogue::Block::BlockEpilogue<
    Epilogue::EpilogueAtlasA2PerTokenDequant<2>, Rows<int32_t>, Scale, Scale, Rows<bfloat16_t>,
    Epilogue::Tile::TileRowBroadcastMul<A2, Rows<float>, Vectors>,
    Epilogue::Tile::TileBroadcastOneBlk<A2, Rows<float>, Vectors::ROW>,
    Epilogue::Tile::TileOneBlkColumnBroadcastMul<A2, Rows<float>, Vectors>,
    Convert, Epilogue::Tile::EpilogueHorizontalTileSwizzle>;

template<typename Storage, bool Rotate, int Major, class Epilogue = EpilogueOp>
int launch(uint32_t m, uint32_t n, uint32_t k, uint32_t cores, uint8_t* x, uint8_t* w, uint8_t* sw,
           uint8_t* sx, uint8_t* out, uint8_t* scratch, size_t capacity, uint64_t sync, aclrtStream stream) {
    using Pipeline = Gemm::MmadAtlasA2PreloadAsyncWithCallback<1, 2, 2, 2, 1, false, Rotate>;
    using Weights = Gemm::GemmType<int8_t, Storage>;
    using Dot = Gemm::Block::BlockMmad<Pipeline, GemmShape<128, 256, 512>, GemmShape<128, 256, 128>,
                                       Rows<int8_t>, Weights, Rows<int32_t>>;
    using Map = Gemm::Block::GemmIdentityBlockSwizzle<3, Major>;
    using Product = Gemm::Kernel::QuantMatmulMultiStageWorkspace<Dot, Epilogue, Map, 2>;
    using Op = Gemm::Device::DeviceGemm<Product>;
    typename Op::Arguments args{GemmCoord(m, n, k), cores, x, w, sw, sx, out};
    if (!sync || Op::CanImplement(args) != Status::kSuccess || Op::GetWorkspaceSize(args) > capacity) return -1;
    Op op;
    if (op.Initialize(args, scratch) != Status::kSuccess) return -2;
    return op(stream, cores, sync) == Status::kSuccess ? 0 : -3;
}
}

extern "C" int netinfer_w8_v2(int layout_id, uint32_t m, uint32_t n, uint32_t k, uint8_t* x, uint8_t* w,
                          uint8_t* sw, uint8_t* sx, uint8_t* out, uint8_t* scratch, size_t capacity,
                          uint64_t sync, aclrtStream stream) {
    if (!m || !n || !k || m%128 || n%32 || k%256) return -4;
    if (layout_id == 2) {
        if (m < 1024 || m > 8192 || n != 8704 || k != 5120) return -5;
        return launch<layout::nZ, true, 0, gate::GateEpilogue>(
            m, n, k, 20, x, w, sw, sx, out, scratch, capacity, sync, stream);
    }
    if (layout_id != 0 && layout_id != 1) return -6;
    auto fn = layout_id ? &launch<layout::nZ, true, 0> : &launch<layout::zN, false, 1>;
    return fn(m, n, k, 20, x, w, sw, sx, out, scratch, capacity, sync, stream);
}
