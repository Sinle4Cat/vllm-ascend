/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#ifndef CATLASS_ARCH
#define CATLASS_ARCH 2201
#endif

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/detail/alignment.hpp"
#include "catlass/epilogue/tile/copy_gm_to_ub.hpp"
#include "catlass/epilogue/tile/copy_ub_to_gm.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/copy_l0c_to_gm.hpp"
#include "catlass/gemm/tile/copy_l1_to_bt.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/matrix_coord.hpp"
#include "types.h"

namespace {

using ArchTag = Catlass::Arch::AtlasA2;

// CATLASS C++ CV-MIX (1 AIC + 2 AIV) kernel for DFlash2 candidate edge scoring on Atlas A2 / A3.
// Key architecture & performance features (verified via msprof & llvm-objdump):
//   1. Successor rows never touch AIV or GM workspace: AIC gathers succ_table[cand_ids] directly
//      from GM into L1B in exact nZ fractal layout via interval DataCopy, prefetched 2 tiles ahead.
//   2. Unary logits are fused directly into the Cube hardware Bias Table (BT -> L0C), and Fixpipe
//      writes L0C -> final output GM directly (zero edges GM workspace, zero AIV epilogue).
//   3. Zero UB scalar reads on AIV (direct GM scalar ID reads after single-entry DCache invalidation),
//      preventing --cce-auto-sync from inserting per-row WAIT_FLAG.MTE2.S stalls.
//   4. 4-stage CrossCore ring (all 8 hardware FFTS+ flags 0..3 / 4..7) + 4-stage L1A/L1B ring +
//      2-stage L0A/L0B/L0C/BT + single-instruction ND2NZ & LoadData + division-free fast loop.
//   5. Step 0 gathers and weights only 1 anchor row instead of K redundant rows.
constexpr uint32_t kCubeKTile = 32;
constexpr uint32_t kCubeHalfKTile = kCubeKTile / 2;  // 16 (max rows per AIV subcore)
constexpr uint32_t kCubeRTile = 256;
constexpr uint32_t kCubeStages = 4;                  // Uses all 8 hardware FFTS+ flags (0..3, 4..7)
constexpr uint32_t kCubeL0Stages = 2;
constexpr uint32_t kCubeVecFp32 = 64;
constexpr uint32_t kCubeElemPerC0 = 16;              // 32B / 2B for fp16/bf16
constexpr uint32_t kCubeWsTileElems = kCubeKTile * kCubeRTile;          // 8192 elems (16 KiB per stage)
constexpr uint32_t kCubeWsCoreElems = kCubeStages * kCubeWsTileElems;   // 32768 elems (64 KiB per AIC)
constexpr uint32_t kCubeUnarySlotFloats = kCubeKTile;                   // 32 floats (128 B per stage)
constexpr uint32_t kCubeUnaryCoreFloats = kCubeStages * kCubeUnarySlotFloats;

// AIC local buffer byte offsets (AtlasA2: L1=512 KiB, L0A=64 KiB, L0B=64 KiB, L0C=128 KiB, BT=1 KiB).
constexpr uint32_t kL1ASize = kCubeKTile * kCubeRTile * sizeof(uint16_t);     // 16 KiB
constexpr uint32_t kL1BSize = kCubeKTile * kCubeRTile * sizeof(uint16_t);     // 16 KiB
constexpr uint32_t kL1BiasSize = 256;                                         // >= 32 * 4B, 64B aligned
constexpr uint32_t kL1OffABase = 0;
constexpr uint32_t kL1OffBBase = kL1OffABase + kCubeStages * kL1ASize;        // 64 KiB
constexpr uint32_t kL1OffBiasBase = kL1OffBBase + kCubeStages * kL1BSize;     // 128 KiB
constexpr uint32_t kL1TotalBytes = kL1OffBiasBase + kCubeStages * kL1BiasSize;
static_assert(kL1TotalBytes <= ArchTag::L1_SIZE, "Cube L1 layout exceeds L1_SIZE");

constexpr uint32_t kL0ASize = kCubeKTile * kCubeRTile * sizeof(uint16_t);     // 16 KiB
constexpr uint32_t kL0BSize = kCubeKTile * kCubeRTile * sizeof(uint16_t);     // 16 KiB
constexpr uint32_t kL0CSize = kCubeKTile * kCubeKTile * sizeof(float);        // 4 KiB
constexpr uint32_t kBtSize = 128;                                             // 32 floats = 128B (2x64B)
static_assert(kCubeL0Stages * kL0ASize <= ArchTag::L0A_SIZE, "Cube L0A exceeds L0A_SIZE");
static_assert(kCubeL0Stages * kL0BSize <= ArchTag::L0B_SIZE, "Cube L0B exceeds L0B_SIZE");
static_assert(kCubeL0Stages * kL0CSize <= ArchTag::L0C_SIZE, "Cube L0C exceeds L0C_SIZE");

// AIV 2-stage UB byte offsets (AtlasA2: UB=192 KiB, total here = 50.5 KiB).
constexpr uint32_t kAivPredStageBytes = kCubeHalfKTile * kCubeRTile * sizeof(uint16_t);  // 8 KiB
constexpr uint32_t kAivUbPredRaw0 = 0;
constexpr uint32_t kAivUbPredRaw1 = kAivUbPredRaw0 + kAivPredStageBytes;                 // 8 KiB
constexpr uint32_t kAivUbPredOut0 = kAivUbPredRaw1 + kAivPredStageBytes;                 // 8 KiB
constexpr uint32_t kAivUbPredOut1 = kAivUbPredOut0 + kAivPredStageBytes;                 // 8 KiB
constexpr uint32_t kAivUbPredFp32 = kAivUbPredOut1 + kAivPredStageBytes;
constexpr uint32_t kAivSizePredFp32 = kCubeHalfKTile * kCubeRTile * sizeof(float);       // 16 KiB
constexpr uint32_t kAivUbHiddenRaw0 = kAivUbPredFp32 + kAivSizePredFp32;
constexpr uint32_t kAivSizeHiddenRaw = kCubeRTile * sizeof(uint16_t);                    // 512 B
constexpr uint32_t kAivUbHiddenRaw1 = kAivUbHiddenRaw0 + kAivSizeHiddenRaw;              // 512 B
constexpr uint32_t kAivUbHiddenFp32 = kAivUbHiddenRaw1 + kAivSizeHiddenRaw;
constexpr uint32_t kAivSizeHiddenFp32 = kCubeRTile * sizeof(float);                      // 1 KiB
constexpr uint32_t kAivUbUnaryRaw0 = kAivUbHiddenFp32 + kAivSizeHiddenFp32;
constexpr uint32_t kAivSizeUnaryRaw = kCubeKTile * sizeof(float);                        // 128 B
constexpr uint32_t kAivUbUnaryRaw1 = kAivUbUnaryRaw0 + kAivSizeUnaryRaw;                 // 128 B
constexpr uint32_t kAivUbUnaryFp32_0 = kAivUbUnaryRaw1 + kAivSizeUnaryRaw;               // 128 B
constexpr uint32_t kAivUbUnaryFp32_1 = kAivUbUnaryFp32_0 + kAivSizeUnaryRaw;             // 128 B
constexpr uint32_t kAivUbTotalBytes = kAivUbUnaryFp32_1 + kAivSizeUnaryRaw;              // 50.5 KiB
static_assert(kAivUbTotalBytes <= ArchTag::UB_SIZE, "Cube AIV UB exceeds UB_SIZE");

enum CubeUnaryDtypeTag : uint32_t {
    kCubeUnaryFp32 = 0,
    kCubeUnaryFp16 = 1,
    kCubeUnaryBf16 = 2,
};

struct CubeTileDesc {
    uint32_t pos;
    uint32_t reqIdx;
    uint32_t step;
    uint32_t cStart;
    uint32_t cLen;
    uint32_t pStart;
    uint32_t pLen;
    uint32_t rStart;
    uint32_t rLen;
    uint32_t outIdx;
    bool isFirstR;
    bool isLastR;
};

template <typename ElementT>
class DFlash2ScoreEdgesCubeKernel {
public:
    using L1BiasType = Catlass::Gemm::GemmType<float, Catlass::layout::VectorLayout, AscendC::TPosition::A1>;
    using BtBiasType = Catlass::Gemm::GemmType<float, Catlass::layout::VectorLayout, AscendC::TPosition::C2>;
    using GmAType = Catlass::Gemm::GemmType<ElementT, Catlass::layout::RowMajor>;
    using GmBType = Catlass::Gemm::GemmType<ElementT, Catlass::layout::ColumnMajor>;
    using GmCType = Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>;
    using GmBiasType = Catlass::Gemm::GemmType<float, Catlass::layout::VectorLayout>;

    using CopyL1ToBT = Catlass::Gemm::Tile::CopyL1ToBT<ArchTag, L1BiasType, BtBiasType>;
    using TileMmad = Catlass::Gemm::Tile::TileMmad<ArchTag, GmAType, GmBType, GmBiasType>;
    using CopyL0CToGm = Catlass::Gemm::Tile::CopyL0CToGm<ArchTag, float, GmCType>;

    using CopyGm2UbHalf = Catlass::Epilogue::Tile::CopyGm2Ub<
        ArchTag, Catlass::Gemm::GemmType<half, Catlass::layout::VectorLayout>>;
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    using CopyGm2UbBf16 = Catlass::Epilogue::Tile::CopyGm2Ub<
        ArchTag, Catlass::Gemm::GemmType<bfloat16_t, Catlass::layout::VectorLayout>>;
#endif

    CATLASS_DEVICE
    explicit DFlash2ScoreEdgesCubeKernel(Catlass::Arch::Resource<ArchTag> &resource)
        : resource_(resource)
    {
        for (uint32_t s = 0; s < kCubeStages; ++s) {
            flagAiv2Aic_[s] = Catlass::Arch::CrossCoreFlag(static_cast<uint16_t>(s));
            flagAic2Aiv_[s] = Catlass::Arch::CrossCoreFlag(static_cast<uint16_t>(kCubeStages + s));
        }
    }

    CATLASS_DEVICE
    void Process(
        __gm__ void* predTablePtr,
        __gm__ void* succTablePtr,
        __gm__ void* candIdsPtr,
        __gm__ void* unaryPtr,
        __gm__ void* hiddenPtr,
        __gm__ void* anchorPtr,
        __gm__ void* outPtr,
        __gm__ void* wsAPtr,
        __gm__ void* wsUnaryPtr,
        uint64_t anchorStride,
        uint64_t vocabSize,
        uint32_t batch,
        uint32_t numSteps,
        uint32_t topK,
        uint32_t rank,
        uint32_t unaryDtypeTag,
        uint32_t candIsInt32,
        uint32_t anchorIsInt32)
    {
        const uint32_t totalPositions = batch * numSteps;
        if (totalPositions == 0 || topK == 0 || rank == 0 || vocabSize == 0) {
            return;
        }

        predTableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementT*>(predTablePtr));
        succTableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementT*>(succTablePtr));
        candI64Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(candIdsPtr));
        candI64Raw_ = reinterpret_cast<const __gm__ int64_t*>(candIdsPtr);
        candI32Raw_ = reinterpret_cast<const __gm__ int32_t*>(candIdsPtr);
        unaryFp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(unaryPtr));
        unaryHalfGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(unaryPtr));
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
        unaryBf16Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(unaryPtr));
#endif
        hiddenGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementT*>(hiddenPtr));
        anchorI64Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(anchorPtr));
        anchorI64Raw_ = reinterpret_cast<const __gm__ int64_t*>(anchorPtr);
        anchorI32Raw_ = reinterpret_cast<const __gm__ int32_t*>(anchorPtr);
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outPtr));
        wsAGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementT*>(wsAPtr));
        wsUnaryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsUnaryPtr));

        anchorStride_ = anchorStride;
        maxVocabId_ = static_cast<int64_t>(vocabSize - 1);
        numSteps_ = numSteps;
        topK_ = topK;
        rank_ = rank;
        unaryDtypeTag_ = unaryDtypeTag;
        candIsInt32_ = candIsInt32;
        anchorIsInt32_ = anchorIsInt32;

        numCTiles_ = (topK_ + kCubeKTile - 1) / kCubeKTile;
        numPTiles_ = (topK_ + kCubeKTile - 1) / kCubeKTile;
        numRTiles_ = (rank_ + kCubeRTile - 1) / kCubeRTile;
        singleTilePerPos_ = (numCTiles_ == 1 && numPTiles_ == 1 && numRTiles_ == 1);

        if ASCEND_IS_AIV {
            ProcessAiv(totalPositions);
        } else if ASCEND_IS_AIC {
            ProcessAic(totalPositions);
        }
    }

private:
    CATLASS_DEVICE
    int64_t ClampTokenId(int64_t id) const
    {
        if (id < 0) {
            return 0;
        }
        return (id > maxVocabId_) ? maxVocabId_ : id;
    }

    CATLASS_DEVICE
    int64_t ReadAnchorIdRaw(uint32_t reqIdx) const
    {
        const uint64_t off = static_cast<uint64_t>(reqIdx) * anchorStride_;
        int64_t raw = (anchorIsInt32_ != 0) ? static_cast<int64_t>(anchorI32Raw_[off]) : anchorI64Raw_[off];
        return ClampTokenId(raw);
    }

    CATLASS_DEVICE
    void AdvanceSingleTileDesc(CubeTileDesc &d) const
    {
        ++d.pos;
        ++d.outIdx;
        ++d.step;
        if (d.step == numSteps_) {
            d.step = 0;
            ++d.reqIdx;
        }
    }

    CATLASS_DEVICE
    CubeTileDesc MakeInitSingleTileDesc(uint32_t pos) const
    {
        CubeTileDesc d;
        d.pos = pos;
        d.reqIdx = pos / numSteps_;
        d.step = pos % numSteps_;
        d.cStart = 0;
        d.cLen = topK_;
        d.pStart = 0;
        d.pLen = topK_;
        d.rStart = 0;
        d.rLen = rank_;
        d.outIdx = 0;
        d.isFirstR = true;
        d.isLastR = true;
        return d;
    }

    CATLASS_DEVICE
    CubeTileDesc MakeGenericTileDesc(uint32_t posStart, uint32_t tileIter) const
    {
        CubeTileDesc d;
        const uint32_t rTile = tileIter % numRTiles_;
        const uint32_t outIdx = tileIter / numRTiles_;
        const uint32_t pTile = outIdx % numPTiles_;
        const uint32_t tmp = outIdx / numPTiles_;
        const uint32_t cTile = tmp % numCTiles_;
        const uint32_t posOff = tmp / numCTiles_;

        d.pos = posStart + posOff;
        d.reqIdx = d.pos / numSteps_;
        d.step = d.pos % numSteps_;
        d.cStart = cTile * kCubeKTile;
        d.cLen = (topK_ - d.cStart < kCubeKTile) ? (topK_ - d.cStart) : kCubeKTile;
        d.pStart = pTile * kCubeKTile;
        d.pLen = (topK_ - d.pStart < kCubeKTile) ? (topK_ - d.pStart) : kCubeKTile;
        d.rStart = rTile * kCubeRTile;
        d.rLen = (rank_ - d.rStart < kCubeRTile) ? (rank_ - d.rStart) : kCubeRTile;
        d.outIdx = outIdx;
        d.isFirstR = (rTile == 0);
        d.isLastR = (rTile + 1 == numRTiles_);
        return d;
    }

    // Zero UB scalar reads: reads candidate/anchor IDs directly from GM into pids[] before issuing
    // back-to-back MTE2 DataCopy calls, ensuring zero --cce-auto-sync WAIT_FLAG.MTE2.S #7 stalls.
    CATLASS_DEVICE
    void IssueAivGather(
        uint32_t subIdx,
        uint32_t ubStage,
        CubeTileDesc const &d,
        AscendC::LocalTensor<ElementT> *ubPredRaw,
        AscendC::LocalTensor<ElementT> *ubHiddenRaw,
        AscendC::LocalTensor<half> *ubUnaryRawHalf,
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
        AscendC::LocalTensor<bfloat16_t> *ubUnaryRawBf16,
#endif
        int32_t *evMte2V,
        uint32_t &myPStart,
        uint32_t &myPCount)
    {
        if (d.step == 0) {
            myPStart = 0;
            myPCount = (subIdx == 0) ? 1U : 0U;
        } else {
            const uint32_t halfP = d.pLen >> 1;
            myPStart = (subIdx == 0) ? 0U : halfP;
            myPCount = (subIdx == 0) ? halfP : (d.pLen - halfP);
        }

        if (myPCount > 0) {
            int64_t pids[kCubeHalfKTile];
            if (d.step == 0) {
                pids[0] = ReadAnchorIdRaw(d.reqIdx);
            } else {
                const uint64_t pIdBase = static_cast<uint64_t>(d.pos - 1) * topK_ + d.pStart + myPStart;
                if (candIsInt32_ == 0) {
                    const __gm__ int64_t* src = candI64Raw_ + pIdBase;
                    for (uint32_t i = 0; i < myPCount; ++i) {
                        pids[i] = ClampTokenId(src[i]);
                    }
                } else {
                    const __gm__ int32_t* src = candI32Raw_ + pIdBase;
                    for (uint32_t i = 0; i < myPCount; ++i) {
                        pids[i] = ClampTokenId(static_cast<int64_t>(src[i]));
                    }
                }
            }

            const AscendC::DataCopyParams rowCopyParams(1, static_cast<uint16_t>(d.rLen / kCubeElemPerC0), 0, 0);
            AscendC::DataCopy(
                ubHiddenRaw[ubStage], hiddenGm_[static_cast<uint64_t>(d.pos) * rank_ + d.rStart], rowCopyParams);
            for (uint32_t i = 0; i < myPCount; ++i) {
                const uint64_t predOff = static_cast<uint64_t>(pids[i]) * rank_ + d.rStart;
                AscendC::DataCopy(ubPredRaw[ubStage][i * d.rLen], predTableGm_[predOff], rowCopyParams);
            }
        }

        if (d.isFirstR && unaryDtypeTag_ != kCubeUnaryFp32 && subIdx == 0) {
            const uint64_t uOff = static_cast<uint64_t>(d.pos) * topK_ + d.cStart;
            Catlass::layout::VectorLayout uLayout(d.cLen);
            if (unaryDtypeTag_ == kCubeUnaryFp16) {
                copyGm2UbHalf_(ubUnaryRawHalf[ubStage], unaryHalfGm_[uOff], uLayout, uLayout);
            } else {
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
                copyGm2UbBf16_(ubUnaryRawBf16[ubStage], unaryBf16Gm_[uOff], uLayout, uLayout);
#endif
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMte2V[ubStage]);
    }

    CATLASS_DEVICE
    void IssueAicSuccAndBias(
        uint32_t l1Stage,
        CubeTileDesc const &d,
        AscendC::LocalTensor<ElementT> *l1B,
        AscendC::LocalTensor<float> *l1Bias)
    {
        const uint32_t nRound = ((d.cLen + kCubeElemPerC0 - 1) / kCubeElemPerC0) * kCubeElemPerC0;
        const uint64_t candBase = static_cast<uint64_t>(d.pos) * topK_ + d.cStart;

        int64_t cids[kCubeKTile];
        if (candIsInt32_ == 0) {
            const __gm__ int64_t* src = candI64Raw_ + candBase;
            for (uint32_t c = 0; c < d.cLen; ++c) {
                cids[c] = ClampTokenId(src[c]);
            }
        } else {
            const __gm__ int32_t* src = candI32Raw_ + candBase;
            for (uint32_t c = 0; c < d.cLen; ++c) {
                cids[c] = ClampTokenId(static_cast<int64_t>(src[c]));
            }
        }

        const AscendC::DataCopyParams succCopyParams(
            static_cast<uint16_t>(d.rLen / kCubeElemPerC0),
            1,
            0,
            static_cast<uint16_t>(nRound - 1));
        for (uint32_t c = 0; c < d.cLen; ++c) {
            const uint64_t succOff = static_cast<uint64_t>(cids[c]) * rank_ + d.rStart;
            AscendC::DataCopy(l1B[l1Stage][c * kCubeElemPerC0], succTableGm_[succOff], succCopyParams);
        }
        if (d.isFirstR && unaryDtypeTag_ == kCubeUnaryFp32) {
            const uint64_t uOff = static_cast<uint64_t>(d.pos) * topK_ + d.cStart;
            AscendC::DataCopyParams biasParams(1, static_cast<uint16_t>((d.cLen + 7U) / 8U), 0, 0);
            AscendC::DataCopy(l1Bias[l1Stage], unaryFp32Gm_[uOff], biasParams);
        }
    }

    CATLASS_DEVICE
    void FastLoadL1ToL0(
        AscendC::LocalTensor<ElementT> const &l0A,
        AscendC::LocalTensor<ElementT> const &l1A,
        AscendC::LocalTensor<ElementT> const &l0B,
        AscendC::LocalTensor<ElementT> const &l1B,
        uint32_t mRound,
        uint32_t nRound,
        uint32_t rLen)
    {
        const uint16_t mFracs = static_cast<uint16_t>(mRound / kCubeElemPerC0);  // 1 or 2
        const uint16_t nFracs = static_cast<uint16_t>(nRound / kCubeElemPerC0);  // 1 or 2
        const uint16_t kFracs = static_cast<uint16_t>(rLen / kCubeElemPerC0);    // 1..16

        AscendC::LoadData2DParams loadAParams;
        loadAParams.startIndex = 0;
        loadAParams.repeatTimes = kFracs;
        loadAParams.srcStride = mFracs;
        loadAParams.sid = 0;
        loadAParams.dstGap = 0;
        loadAParams.ifTranspose = false;
        loadAParams.addrMode = 0;
        if (mFracs == 1) {
            AscendC::LoadData(l0A, l1A, loadAParams);
        } else {
            AscendC::LoadData(l0A, l1A, loadAParams);
            AscendC::LoadData(l0A[static_cast<uint32_t>(kFracs) * 256U], l1A[256U], loadAParams);
        }

        // L1B (nZ) -> L0B (nZ): identical contiguous fractal layout -> 1 single LoadData instruction!
        AscendC::LoadData2DParams loadBParams;
        loadBParams.startIndex = 0;
        loadBParams.repeatTimes = static_cast<uint16_t>(kFracs * nFracs);
        loadBParams.srcStride = 1;
        loadBParams.sid = 0;
        loadBParams.dstGap = 0;
        loadBParams.ifTranspose = false;
        loadBParams.addrMode = 0;
        AscendC::LoadData(l0B, l1B, loadBParams);
    }

    CATLASS_DEVICE
    void ProcessAiv(uint32_t totalPositions)
    {
        const uint32_t aicIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        const uint32_t subIdx = AscendC::GetSubBlockIdx();
        const uint32_t blockNum = AscendC::GetBlockNum();

        const uint32_t basePerCore = totalPositions / blockNum;
        const uint32_t rem = totalPositions % blockNum;
        const uint32_t posStart = aicIdx * basePerCore + ((aicIdx < rem) ? aicIdx : rem);
        const uint32_t posCount = basePerCore + ((aicIdx < rem) ? 1U : 0U);
        if (posCount == 0) {
            return;
        }

        // Invalidate scalar data cache once per launch for fresh cand/anchor reads across ACLGraph replays.
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(anchorI64Gm_);

        AscendC::LocalTensor<ElementT> ubPredRaw[2];
        AscendC::LocalTensor<ElementT> ubPredOut[2];
        AscendC::LocalTensor<ElementT> ubHiddenRaw[2];
        AscendC::LocalTensor<half> ubUnaryRawHalf[2];
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
        AscendC::LocalTensor<bfloat16_t> ubUnaryRawBf16[2];
#endif
        AscendC::LocalTensor<float> ubUnaryFp32[2];

        ubPredRaw[0] = resource_.ubBuf.template GetBufferByByte<ElementT>(kAivUbPredRaw0);
        ubPredRaw[1] = resource_.ubBuf.template GetBufferByByte<ElementT>(kAivUbPredRaw1);
        ubPredOut[0] = resource_.ubBuf.template GetBufferByByte<ElementT>(kAivUbPredOut0);
        ubPredOut[1] = resource_.ubBuf.template GetBufferByByte<ElementT>(kAivUbPredOut1);
        auto ubPredFp32 = resource_.ubBuf.template GetBufferByByte<float>(kAivUbPredFp32);
        ubHiddenRaw[0] = resource_.ubBuf.template GetBufferByByte<ElementT>(kAivUbHiddenRaw0);
        ubHiddenRaw[1] = resource_.ubBuf.template GetBufferByByte<ElementT>(kAivUbHiddenRaw1);
        auto ubHiddenFp32 = resource_.ubBuf.template GetBufferByByte<float>(kAivUbHiddenFp32);
        ubUnaryRawHalf[0] = resource_.ubBuf.template GetBufferByByte<half>(kAivUbUnaryRaw0);
        ubUnaryRawHalf[1] = resource_.ubBuf.template GetBufferByByte<half>(kAivUbUnaryRaw1);
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
        ubUnaryRawBf16[0] = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(kAivUbUnaryRaw0);
        ubUnaryRawBf16[1] = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(kAivUbUnaryRaw1);
#endif
        ubUnaryFp32[0] = resource_.ubBuf.template GetBufferByByte<float>(kAivUbUnaryFp32_0);
        ubUnaryFp32[1] = resource_.ubBuf.template GetBufferByByte<float>(kAivUbUnaryFp32_1);

        auto *pipe = GetTPipePtr();
        int32_t evMte2V[2] = {
            pipe->AllocEventID<AscendC::HardEvent::MTE2_V>(),
            pipe->AllocEventID<AscendC::HardEvent::MTE2_V>(),
        };
        int32_t evVMte2[2] = {
            pipe->AllocEventID<AscendC::HardEvent::V_MTE2>(),
            pipe->AllocEventID<AscendC::HardEvent::V_MTE2>(),
        };
        int32_t evVMte3[2] = {
            pipe->AllocEventID<AscendC::HardEvent::V_MTE3>(),
            pipe->AllocEventID<AscendC::HardEvent::V_MTE3>(),
        };
        int32_t evMte3V[2] = {
            pipe->AllocEventID<AscendC::HardEvent::MTE3_V>(),
            pipe->AllocEventID<AscendC::HardEvent::MTE3_V>(),
        };

        bool inBusy[2] = {false, false};
        bool outBusy[2] = {false, false};

        const uint32_t totalTiles = posCount * numCTiles_ * numPTiles_ * numRTiles_;
        const uint64_t wsCoreBase = static_cast<uint64_t>(aicIdx) * kCubeWsCoreElems;
        const uint64_t unaryCoreBase = static_cast<uint64_t>(aicIdx) * kCubeUnaryCoreFloats;

        uint32_t stagePStart[2] = {0, 0};
        uint32_t stagePCount[2] = {0, 0};
        CubeTileDesc currDesc =
            singleTilePerPos_ ? MakeInitSingleTileDesc(posStart) : MakeGenericTileDesc(posStart, 0);
        IssueAivGather(
            subIdx, 0, currDesc, ubPredRaw, ubHiddenRaw, ubUnaryRawHalf,
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
            ubUnaryRawBf16,
#endif
            evMte2V, stagePStart[0], stagePCount[0]);

        for (uint32_t tileIter = 0; tileIter < totalTiles; ++tileIter) {
            const uint32_t ubS = tileIter & 1U;
            const uint32_t nextUbS = ubS ^ 1U;
            const uint32_t wsS = tileIter & (kCubeStages - 1U);

            CubeTileDesc nextDesc;
            if (tileIter + 1 < totalTiles) {
                if (singleTilePerPos_) {
                    nextDesc = currDesc;
                    AdvanceSingleTileDesc(nextDesc);
                } else {
                    nextDesc = MakeGenericTileDesc(posStart, tileIter + 1);
                }
                if (inBusy[nextUbS]) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVMte2[nextUbS]);
                    inBusy[nextUbS] = false;
                }
                IssueAivGather(
                    subIdx, nextUbS, nextDesc, ubPredRaw, ubHiddenRaw, ubUnaryRawHalf,
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
                    ubUnaryRawBf16,
#endif
                    evMte2V, stagePStart[nextUbS], stagePCount[nextUbS]);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMte2V[ubS]);
            if (outBusy[ubS]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMte3V[ubS]);
                outBusy[ubS] = false;
            }

            const uint32_t myPStart = stagePStart[ubS];
            const uint32_t myPCount = stagePCount[ubS];
            const bool needUnary = (currDesc.isFirstR && unaryDtypeTag_ != kCubeUnaryFp32 && subIdx == 0);

            if (myPCount > 0) {
                const uint32_t totalElems = myPCount * currDesc.rLen;
                AscendC::Cast(ubHiddenFp32, ubHiddenRaw[ubS], AscendC::RoundMode::CAST_NONE, currDesc.rLen);
                AscendC::Cast(ubPredFp32, ubPredRaw[ubS], AscendC::RoundMode::CAST_NONE, totalElems);
                AscendC::PipeBarrier<PIPE_V>();

                if (myPCount == 1) {
                    AscendC::Mul(ubPredFp32, ubPredFp32, ubHiddenFp32, currDesc.rLen);
                } else {
                    const uint32_t numChunks = (currDesc.rLen + kCubeVecFp32 - 1) / kCubeVecFp32;
                    const uint16_t rowBlkStride = static_cast<uint16_t>((currDesc.rLen * sizeof(float)) / 32);
                    const AscendC::BinaryRepeatParams mulParams(1, 1, 1, rowBlkStride, rowBlkStride, 0);
                    for (uint32_t ch = 0; ch < numChunks; ++ch) {
                        const uint32_t chOff = ch * kCubeVecFp32;
                        const uint32_t chLen =
                            (currDesc.rLen - chOff < kCubeVecFp32) ? (currDesc.rLen - chOff) : kCubeVecFp32;
                        AscendC::Mul(
                            ubPredFp32[chOff], ubPredFp32[chOff], ubHiddenFp32[chOff],
                            static_cast<uint64_t>(chLen), static_cast<uint8_t>(myPCount), mulParams);
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(ubPredOut[ubS], ubPredFp32, AscendC::RoundMode::CAST_RINT, totalElems);
            }

            if (needUnary) {
                if (unaryDtypeTag_ == kCubeUnaryFp16) {
                    AscendC::Cast(ubUnaryFp32[ubS], ubUnaryRawHalf[ubS], AscendC::RoundMode::CAST_NONE, currDesc.cLen);
                } else {
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
                    AscendC::Cast(ubUnaryFp32[ubS], ubUnaryRawBf16[ubS], AscendC::RoundMode::CAST_NONE, currDesc.cLen);
#endif
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVMte2[ubS]);
            inBusy[ubS] = true;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVMte3[ubS]);

            if (tileIter >= kCubeStages) {
                Catlass::Arch::CrossCoreWaitFlag(flagAic2Aiv_[wsS]);
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVMte3[ubS]);

            if (myPCount > 0) {
                const uint64_t wsStageOff = wsCoreBase + static_cast<uint64_t>(wsS) * kCubeWsTileElems;
                const AscendC::DataCopyParams wsOutParams(
                    1, static_cast<uint16_t>((myPCount * currDesc.rLen) / kCubeElemPerC0), 0, 0);
                AscendC::DataCopy(
                    wsAGm_[wsStageOff + static_cast<uint64_t>(myPStart) * currDesc.rLen],
                    ubPredOut[ubS],
                    wsOutParams);
            }
            if (needUnary) {
                const AscendC::DataCopyParams uOutParams(1, static_cast<uint16_t>((currDesc.cLen + 7U) / 8U), 0, 0);
                AscendC::DataCopy(
                    wsUnaryGm_[unaryCoreBase + static_cast<uint64_t>(wsS) * kCubeUnarySlotFloats],
                    ubUnaryFp32[ubS],
                    uOutParams);
            }

            Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(flagAiv2Aic_[wsS]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMte3V[ubS]);
            outBusy[ubS] = true;

            currDesc = nextDesc;
        }

        for (uint32_t s = 0; s < 2; ++s) {
            if (inBusy[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVMte2[s]);
            }
            if (outBusy[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMte3V[s]);
            }
        }

        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evMte2V[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evMte2V[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evVMte2[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evVMte2[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evVMte3[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evVMte3[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evMte3V[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evMte3V[1]);
    }

    CATLASS_DEVICE
    void ProcessAic(uint32_t totalPositions)
    {
        const uint32_t aicIdx = AscendC::GetBlockIdx();
        const uint32_t blockNum = AscendC::GetBlockNum();

        const uint32_t basePerCore = totalPositions / blockNum;
        const uint32_t rem = totalPositions % blockNum;
        const uint32_t posStart = aicIdx * basePerCore + ((aicIdx < rem) ? aicIdx : rem);
        const uint32_t posCount = basePerCore + ((aicIdx < rem) ? 1U : 0U);
        if (posCount == 0) {
            return;
        }

        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(candI64Gm_);

        AscendC::LocalTensor<ElementT> l1A[kCubeStages];
        AscendC::LocalTensor<ElementT> l1B[kCubeStages];
        AscendC::LocalTensor<float> l1Bias[kCubeStages];
        for (uint32_t s = 0; s < kCubeStages; ++s) {
            l1A[s] = resource_.l1Buf.template GetBufferByByte<ElementT>(kL1OffABase + s * kL1ASize);
            l1B[s] = resource_.l1Buf.template GetBufferByByte<ElementT>(kL1OffBBase + s * kL1BSize);
            l1Bias[s] = resource_.l1Buf.template GetBufferByByte<float>(kL1OffBiasBase + s * kL1BiasSize);
        }

        AscendC::LocalTensor<ElementT> l0A[kCubeL0Stages];
        AscendC::LocalTensor<ElementT> l0B[kCubeL0Stages];
        AscendC::LocalTensor<float> l0C[kCubeL0Stages];
        AscendC::LocalTensor<float> bt[kCubeL0Stages];
        for (uint32_t s = 0; s < kCubeL0Stages; ++s) {
            l0A[s] = resource_.l0ABuf.template GetBufferByByte<ElementT>(s * kL0ASize);
            l0B[s] = resource_.l0BBuf.template GetBufferByByte<ElementT>(s * kL0BSize);
            l0C[s] = resource_.l0CBuf.template GetBufferByByte<float>(s * kL0CSize);
            bt[s] = resource_.btBuf.template GetBufferByByte<float>(s * kBtSize);
        }

        auto *pipe = GetTPipePtr();
        int32_t evMte2Mte1[kCubeStages];
        int32_t evMte1Mte2[kCubeStages];
        for (uint32_t s = 0; s < kCubeStages; ++s) {
            evMte2Mte1[s] = pipe->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
            evMte1Mte2[s] = pipe->AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
        }
        int32_t evMte1M[kCubeL0Stages] = {
            pipe->AllocEventID<AscendC::HardEvent::MTE1_M>(),
            pipe->AllocEventID<AscendC::HardEvent::MTE1_M>(),
        };
        int32_t evMMte1[kCubeL0Stages] = {
            pipe->AllocEventID<AscendC::HardEvent::M_MTE1>(),
            pipe->AllocEventID<AscendC::HardEvent::M_MTE1>(),
        };
        int32_t evMFix[kCubeL0Stages] = {
            pipe->AllocEventID<AscendC::HardEvent::M_FIX>(),
            pipe->AllocEventID<AscendC::HardEvent::M_FIX>(),
        };
        int32_t evFixM[kCubeL0Stages] = {
            pipe->AllocEventID<AscendC::HardEvent::FIX_M>(),
            pipe->AllocEventID<AscendC::HardEvent::FIX_M>(),
        };

        bool l1Busy[kCubeStages] = {false, false, false, false};
        bool l0Busy[kCubeL0Stages] = {false, false};
        bool l0CBusy[kCubeL0Stages] = {false, false};

        const uint32_t totalTiles = posCount * numCTiles_ * numPTiles_ * numRTiles_;
        const uint64_t wsCoreBase = static_cast<uint64_t>(aicIdx) * kCubeWsCoreElems;
        const uint64_t unaryCoreBase = static_cast<uint64_t>(aicIdx) * kCubeUnaryCoreFloats;

        constexpr uint32_t kPrefetchDepth = 2;
        CubeTileDesc currDesc =
            singleTilePerPos_ ? MakeInitSingleTileDesc(posStart) : MakeGenericTileDesc(posStart, 0);
        CubeTileDesc pfDesc = currDesc;

        const uint32_t initPrefetch = (totalTiles < kPrefetchDepth) ? totalTiles : kPrefetchDepth;
        for (uint32_t pf = 0; pf < initPrefetch; ++pf) {
            if (!singleTilePerPos_) {
                pfDesc = MakeGenericTileDesc(posStart, pf);
            }
            IssueAicSuccAndBias(pf & (kCubeStages - 1U), pfDesc, l1B, l1Bias);
            if (singleTilePerPos_) {
                AdvanceSingleTileDesc(pfDesc);
            }
        }

        for (uint32_t tileIter = 0; tileIter < totalTiles; ++tileIter) {
            if (!singleTilePerPos_) {
                currDesc = MakeGenericTileDesc(posStart, tileIter);
            }
            const uint32_t l1S = tileIter & (kCubeStages - 1U);
            const uint32_t l0S = tileIter & (kCubeL0Stages - 1U);
            const uint32_t outStage = currDesc.outIdx & 1U;
            const uint32_t mRound = ((currDesc.pLen + kCubeElemPerC0 - 1) / kCubeElemPerC0) * kCubeElemPerC0;
            const uint32_t nRound = ((currDesc.cLen + kCubeElemPerC0 - 1) / kCubeElemPerC0) * kCubeElemPerC0;

            Catlass::Arch::CrossCoreWaitFlag(flagAiv2Aic_[l1S]);

            const uint64_t wsStageOff = wsCoreBase + static_cast<uint64_t>(l1S) * kCubeWsTileElems;
            if (currDesc.step == 0) {
                const AscendC::DataCopyParams anchor2Zn(
                    static_cast<uint16_t>(currDesc.rLen / kCubeElemPerC0),
                    1,
                    0,
                    static_cast<uint16_t>(mRound - 1));
                for (uint32_t p = 0; p < currDesc.pLen; ++p) {
                    AscendC::DataCopy(l1A[l1S][p * kCubeElemPerC0], wsAGm_[wsStageOff], anchor2Zn);
                }
            } else {
                AscendC::Nd2NzParams nd2nz;
                nd2nz.ndNum = 1;
                nd2nz.nValue = currDesc.pLen;
                nd2nz.dValue = currDesc.rLen;
                nd2nz.srcNdMatrixStride = 0;
                nd2nz.srcDValue = currDesc.rLen;
                nd2nz.dstNzC0Stride = mRound;
                nd2nz.dstNzNStride = 1;
                nd2nz.dstNzMatrixStride = 0;
                AscendC::DataCopy(l1A[l1S], wsAGm_[wsStageOff], nd2nz);
            }

            if (currDesc.isFirstR && unaryDtypeTag_ != kCubeUnaryFp32) {
                const uint64_t wsUOff = unaryCoreBase + static_cast<uint64_t>(l1S) * kCubeUnarySlotFloats;
                AscendC::DataCopyParams biasParams(1, static_cast<uint16_t>((currDesc.cLen + 7U) / 8U), 0, 0);
                AscendC::DataCopy(l1Bias[l1S], wsUnaryGm_[wsUOff], biasParams);
            }

            if (tileIter + kCubeStages < totalTiles) {
                Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(flagAic2Aiv_[l1S]);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evMte2Mte1[l1S]);

            const uint32_t pfIter = tileIter + kPrefetchDepth;
            if (pfIter < totalTiles) {
                const uint32_t pfS = pfIter & (kCubeStages - 1U);
                if (l1Busy[pfS]) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evMte1Mte2[pfS]);
                    l1Busy[pfS] = false;
                }
                if (!singleTilePerPos_) {
                    pfDesc = MakeGenericTileDesc(posStart, pfIter);
                }
                IssueAicSuccAndBias(pfS, pfDesc, l1B, l1Bias);
                if (singleTilePerPos_) {
                    AdvanceSingleTileDesc(pfDesc);
                }
            }

            if (l0Busy[l0S]) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evMMte1[l0S]);
                l0Busy[l0S] = false;
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evMte2Mte1[l1S]);

            FastLoadL1ToL0(l0A[l0S], l1A[l1S], l0B[l0S], l1B[l1S], mRound, nRound, currDesc.rLen);
            if (currDesc.isFirstR) {
                Catlass::layout::VectorLayout biasLayout(nRound);
                copyL1ToBT_(bt[l0S], l1Bias[l1S], biasLayout, biasLayout);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evMte1Mte2[l1S]);
            l1Busy[l1S] = true;
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(evMte1M[l0S]);

            if (currDesc.isFirstR && l0CBusy[outStage]) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(evFixM[outStage]);
                l0CBusy[outStage] = false;
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(evMte1M[l0S]);
            if (currDesc.isFirstR) {
                tileMmad_(l0C[outStage], l0A[l0S], l0B[l0S], bt[l0S], mRound, nRound, currDesc.rLen, true, 0);
            } else {
                tileMmad_(l0C[outStage], l0A[l0S], l0B[l0S], mRound, nRound, currDesc.rLen, false, 0);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evMMte1[l0S]);
            l0Busy[l0S] = true;

            if (currDesc.isLastR) {
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(evMFix[outStage]);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(evMFix[outStage]);
                const uint64_t outOff =
                    (static_cast<uint64_t>(currDesc.pos) * topK_ + currDesc.pStart) * topK_ + currDesc.cStart;
                Catlass::layout::RowMajor layoutOut(currDesc.pLen, currDesc.cLen, topK_);
                auto layoutInL0C = Catlass::layout::zN::MakeLayoutInL0C(Catlass::MakeCoord(mRound, nRound));
                copyL0CToGm_(outGm_[outOff], l0C[outStage], layoutOut, layoutInL0C, 0);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(evFixM[outStage]);
                l0CBusy[outStage] = true;
            }

            if (singleTilePerPos_) {
                AdvanceSingleTileDesc(currDesc);
            }
        }

        for (uint32_t s = 0; s < kCubeStages; ++s) {
            if (l1Busy[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evMte1Mte2[s]);
            }
        }
        for (uint32_t s = 0; s < kCubeL0Stages; ++s) {
            if (l0Busy[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evMMte1[s]);
            }
            if (l0CBusy[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(evFixM[s]);
            }
        }

        for (uint32_t s = 0; s < kCubeStages; ++s) {
            pipe->ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(evMte2Mte1[s]);
            pipe->ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(evMte1Mte2[s]);
        }
        pipe->ReleaseEventID<AscendC::HardEvent::MTE1_M>(evMte1M[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE1_M>(evMte1M[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::M_MTE1>(evMMte1[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::M_MTE1>(evMMte1[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::M_FIX>(evMFix[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::M_FIX>(evMFix[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::FIX_M>(evFixM[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::FIX_M>(evFixM[1]);
    }

private:
    Catlass::Arch::Resource<ArchTag> &resource_;

    CopyL1ToBT copyL1ToBT_;
    TileMmad tileMmad_;
    CopyL0CToGm copyL0CToGm_;

    CopyGm2UbHalf copyGm2UbHalf_;
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    CopyGm2UbBf16 copyGm2UbBf16_;
#endif

    AscendC::GlobalTensor<ElementT> predTableGm_;
    AscendC::GlobalTensor<ElementT> succTableGm_;
    AscendC::GlobalTensor<int64_t> candI64Gm_;
    const __gm__ int64_t* candI64Raw_{nullptr};
    const __gm__ int32_t* candI32Raw_{nullptr};
    AscendC::GlobalTensor<float> unaryFp32Gm_;
    AscendC::GlobalTensor<half> unaryHalfGm_;
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    AscendC::GlobalTensor<bfloat16_t> unaryBf16Gm_;
#endif
    AscendC::GlobalTensor<ElementT> hiddenGm_;
    AscendC::GlobalTensor<int64_t> anchorI64Gm_;
    const __gm__ int64_t* anchorI64Raw_{nullptr};
    const __gm__ int32_t* anchorI32Raw_{nullptr};
    AscendC::GlobalTensor<float> outGm_;
    AscendC::GlobalTensor<ElementT> wsAGm_;
    AscendC::GlobalTensor<float> wsUnaryGm_;

    Catlass::Arch::CrossCoreFlag flagAiv2Aic_[kCubeStages];
    Catlass::Arch::CrossCoreFlag flagAic2Aiv_[kCubeStages];

    uint64_t anchorStride_{1};
    int64_t maxVocabId_{0};
    uint32_t numSteps_{0};
    uint32_t topK_{0};
    uint32_t rank_{0};
    uint32_t unaryDtypeTag_{0};
    uint32_t candIsInt32_{0};
    uint32_t anchorIsInt32_{0};
    uint32_t numCTiles_{1};
    uint32_t numPTiles_{1};
    uint32_t numRTiles_{1};
    bool singleTilePerPos_{true};
};

}  // namespace

#define DFLASH2_SCORE_EDGES_CUBE_ENTRY(SUFFIX, TYPE)                                                       \
    extern "C" __global__ __aicore__ void dflash2_score_edges_cube_##SUFFIX(                               \
        __gm__ void* predTable, __gm__ void* succTable, __gm__ void* candIds, __gm__ void* unary,          \
        __gm__ void* hidden, __gm__ void* anchor, __gm__ void* out, __gm__ void* wsA,                      \
        __gm__ void* wsUnary, uint64_t anchorStride, uint64_t vocabSize, uint32_t batch,                   \
        uint32_t numSteps, uint32_t topK, uint32_t rank, uint32_t unaryDtypeTag,                           \
        uint32_t candIsInt32, uint32_t anchorIsInt32)                                                      \
    {                                                                                                      \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);                                                 \
        Catlass::Arch::Resource<ArchTag> resource;                                                         \
        DFlash2ScoreEdgesCubeKernel<TYPE> kernel(resource);                                                \
        kernel.Process(                                                                                    \
            predTable, succTable, candIds, unary, hidden, anchor, out, wsA, wsUnary,                       \
            anchorStride, vocabSize, batch, numSteps, topK, rank, unaryDtypeTag,                           \
            candIsInt32, anchorIsInt32);                                                                   \
    }

DFLASH2_SCORE_EDGES_CUBE_ENTRY(half, half)
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
DFLASH2_SCORE_EDGES_CUBE_ENTRY(bfloat16_t, bfloat16_t)
#endif

namespace vllm_ascend {

extern void dflash2_score_edges_cube_impl(
    AscendType codebookType,
    void *stream,
    uint32_t aicNum,
    void *predTable,
    void *succTable,
    void *candIds,
    void *unary,
    void *hidden,
    void *anchor,
    void *out,
    void *wsA,
    void *wsUnary,
    uint64_t anchorStride,
    uint64_t vocabSize,
    uint32_t batch,
    uint32_t numSteps,
    uint32_t topK,
    uint32_t rank,
    uint32_t unaryDtypeTag,
    uint32_t candIsInt32,
    uint32_t anchorIsInt32)
{
    const uint32_t totalPositions = batch * numSteps;
    if (totalPositions == 0 || topK == 0 || rank == 0 || vocabSize == 0) {
        return;
    }

    const uint32_t blockDim = (totalPositions < aicNum) ? totalPositions : aicNum;
    if (codebookType == AscendType::FP16) {
        dflash2_score_edges_cube_half<<<blockDim, nullptr, stream>>>(
            predTable, succTable, candIds, unary, hidden, anchor, out, wsA, wsUnary,
            anchorStride, vocabSize, batch, numSteps, topK, rank, unaryDtypeTag,
            candIsInt32, anchorIsInt32);
    } else if (codebookType == AscendType::BF16) {
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
        dflash2_score_edges_cube_bfloat16_t<<<blockDim, nullptr, stream>>>(
            predTable, succTable, candIds, unary, hidden, anchor, out, wsA, wsUnary,
            anchorStride, vocabSize, batch, numSteps, topK, rank, unaryDtypeTag,
            candIsInt32, anchorIsInt32);
#endif
    }
}

}  // namespace vllm_ascend
