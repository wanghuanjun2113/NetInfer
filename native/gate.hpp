// Fused W8 gate and up projection. The caller supplies full 128x256 tiles.
// One tile produces 128 BF16 channels. Two vector cores split the rows.
#pragma once

namespace gate {
using namespace Catlass;
using A2 = Arch::AtlasA2;
using namespace AscendC;
class GateEpilogue {
    static constexpr unsigned R = 32;
public:
    using ElementScale = float;
    using ElementPerTokenScale = float;
    using LayoutScale = layout::VectorLayout;
    using LayoutPerTokenScale = layout::VectorLayout;
    using LayoutD = layout::RowMajor;
    using ElementD = bfloat16_t;
    struct Params {
        __gm__ float* sw;
        LayoutScale weight;
        __gm__ float* sx;
        LayoutPerTokenScale rows;
        __gm__ bfloat16_t* output;
        LayoutD layout;
    };
    CATLASS_DEVICE explicit GateEpilogue(Arch::Resource<A2> const& resource)
    {
        unsigned p = 0;
        for (int i=0;i<2;++i) {
            raw[i] = resource.ubBuf.template GetBufferByByte<int32_t>(p); p += 4*MN;
            sw[i] = resource.ubBuf.template GetBufferByByte<float>(p); p += 256*4;
            sx[i] = resource.ubBuf.template GetBufferByByte<float>(p); p += R*4;
            y[i] = resource.ubBuf.template GetBufferByByte<bfloat16_t>(p); p += 2*H;
            SetFlag<HardEvent::V_MTE2>(i);
            SetFlag<HardEvent::MTE3_V>(i);
        }
        v = resource.ubBuf.template GetBufferByByte<float>(p); p += 4*MN;
        rounded = resource.ubBuf.template GetBufferByByte<bfloat16_t>(p); p += 2*MN;
        act = resource.ubBuf.template GetBufferByByte<float>(p); p += 4*H;
        bc = resource.ubBuf.template GetBufferByByte<float>(p);
        static_assert(2*(4*MN+1024+R*4+2*H)+6*MN+4*H+R*32 <= A2::UB_SIZE);
    }

    CATLASS_DEVICE ~GateEpilogue()
    {
        for(int i=0;i<2;++i) {
            WaitFlag<HardEvent::V_MTE2>(i);
            WaitFlag<HardEvent::MTE3_V>(i);
        }
    }
    CATLASS_DEVICE void UpdateParams(Params const& p) { params=p; }

    CATLASS_DEVICE void operator()(GemmCoord const&, GemmCoord const& coord, GemmCoord const&,
                                    GlobalTensor<int32_t> const& tile, Catlass::layout::RowMajor const&)
    {
        GlobalTensor<float> weights, scales;
        GlobalTensor<bfloat16_t> output;
        weights.SetGlobalBuffer(params.sw);
        scales.SetGlobalBuffer(params.sx);
        output.SetGlobalBuffer(params.output);
        uint32_t row = coord.m()*128;
        uint32_t col = coord.n()*256;
        for (uint32_t j=GetSubBlockIdx()*R; j<128; j+=2*R) {
            uint32_t i=stage;
            WaitFlag<HardEvent::V_MTE2>(i);
            DataCopy(raw[i],tile[j*256],MN);
            DataCopy(sw[i],weights[col],256);
            DataCopy(sx[i],scales[row+j],R);
            SetFlag<HardEvent::MTE2_V>(i);
            WaitFlag<HardEvent::MTE2_V>(i);
            Cast(v,raw[i],RoundMode::CAST_RINT,MN);
            Brcb(bc,sx[i],R/8,{1,8});
            PipeBarrier<PIPE_V>();
            for (uint32_t c=0;c<256;c+=64)
                Mul(v[c],v[c],sw[i][c],64,R,{1,1,1,32,32,0});
            SetFlag<HardEvent::V_MTE2>(i);
            PipeBarrier<PIPE_V>();
            for(uint32_t c=0;c<256;c+=64)
                Mul(v[c],v[c],bc,64,R,{1,1,0,32,32,1});
            PipeBarrier<PIPE_V>();
            // Preserve the BF16 gate/up rounding point before the activation.
            Cast(rounded,v,RoundMode::CAST_RINT,MN);
            PipeBarrier<PIPE_V>();
            for (uint32_t c=0;c<128;c+=64) {
                Cast(v[c],rounded[c],RoundMode::CAST_NONE,64,R,{1,1,16,16});
                Cast(v[H+c],rounded[128+c],RoundMode::CAST_NONE,64,R,{1,1,16,16});
            }
            PipeBarrier<PIPE_V>();
            Muls(act,v,-1.f,H);
            PipeBarrier<PIPE_V>();
            Exp(act,act,H);
            PipeBarrier<PIPE_V>();
            Adds(act,act,1.f,H);
            PipeBarrier<PIPE_V>();
            Div(act,v,act,H);
            PipeBarrier<PIPE_V>();
            Mul(act,act,v[H],H);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(i);
            Cast(y[i],act,RoundMode::CAST_RINT,H);
            SetFlag<HardEvent::V_MTE3>(i);
            WaitFlag<HardEvent::V_MTE3>(i);
            // 128 values per row, then advance past 4224 more BF16 values.
            DataCopyParams move{R,8,0,264};
            DataCopy(output[(row+j)*4352+col/2],y[i],move);
            SetFlag<HardEvent::MTE3_V>(i);
            stage=1-i;
        }
    }
private:
    static constexpr unsigned MN=R*256;
    static constexpr unsigned H=R*128;
    LocalTensor<int32_t> raw[2];
    LocalTensor<float> sw[2],sx[2],v,act,bc;
    LocalTensor<bfloat16_t> y[2],rounded;
    unsigned stage=0;
    Params params;
};

} // namespace gate
