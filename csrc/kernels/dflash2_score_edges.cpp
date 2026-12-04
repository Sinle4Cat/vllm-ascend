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

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/detail/alignment.hpp"
#include "catlass/epilogue/tile/copy_gm_to_ub.hpp"
#include "catlass/epilogue/tile/copy_ub_to_gm.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/matrix_coord.hpp"
#include "types.h"

namespace {

using ArchTag = Catlass::Arch::AtlasA2;

// Pure-AIV CATLASS V2 tiling for Atlas A2 / A3 (192 KiB UB, zero GM workspace, zero CrossCore sync).
// Vectorized Mul + MulAddDst + WholeReduceSum across 64-element FP32 chunks eliminates ALL
// inner-loop V_S / S_V scalar stalls, while separate pred/succ raw buffers and double-buffered
// output overlap MTE2 gather, PIPE_V compute, and MTE3 store.
constexpr uint32_t kScoreKTile = 32;
constexpr uint32_t kScoreRTile = 256;
constexpr uint32_t kVecFp32 = 64;                           // 256 B = 1 vector repeat for FP32
constexpr uint32_t kMaxRChunks = kScoreRTile / kVecFp32;    // 4
constexpr uint32_t kChunkElems = kScoreKTile * kVecFp32;    // 2048 floats (8 KiB)
constexpr uint32_t kElemPerBlk = Catlass::BYTE_PER_BLK / sizeof(uint16_t);  // 16 for fp16/bf16
constexpr uint32_t kFp32PerBlk = Catlass::BYTE_PER_BLK / sizeof(float);     // 8

// Static UB byte offsets (32-byte aligned, total = 123.75 KiB <= 192 KiB AtlasA2::UB_SIZE).
constexpr uint32_t kScoreUbSuccChunk = 0;
constexpr uint32_t kScoreSizeSuccChunk = kScoreKTile * kScoreRTile * sizeof(float);          // 32 KiB
constexpr uint32_t kScoreUbPredFp32 = kScoreUbSuccChunk + kScoreSizeSuccChunk;
constexpr uint32_t kScoreSizePredFp32 = kScoreKTile * kScoreRTile * sizeof(float);           // 32 KiB
constexpr uint32_t kScoreUbPredRaw = kScoreUbPredFp32 + kScoreSizePredFp32;
constexpr uint32_t kScoreSizePredRaw = kScoreKTile * kScoreRTile * sizeof(uint16_t);         // 16 KiB
constexpr uint32_t kScoreUbSuccRaw = kScoreUbPredRaw + kScoreSizePredRaw;
constexpr uint32_t kScoreSizeSuccRaw = kScoreKTile * kScoreRTile * sizeof(uint16_t);         // 16 KiB
constexpr uint32_t kScoreUbAcc0 = kScoreUbSuccRaw + kScoreSizeSuccRaw;
constexpr uint32_t kScoreSizeAcc = kChunkElems * sizeof(float);                              // 8 KiB
constexpr uint32_t kScoreUbAcc1 = kScoreUbAcc0 + kScoreSizeAcc;                              // 8 KiB
constexpr uint32_t kScoreUbOutMat0 = kScoreUbAcc1 + kScoreSizeAcc;
constexpr uint32_t kScoreSizeOutMat = kScoreKTile * kScoreKTile * sizeof(float);             // 4 KiB
constexpr uint32_t kScoreUbOutMat1 = kScoreUbOutMat0 + kScoreSizeOutMat;                     // 4 KiB
constexpr uint32_t kScoreUbRowSum0 = kScoreUbOutMat1 + kScoreSizeOutMat;
constexpr uint32_t kScoreSizeRowSum = kScoreKTile * sizeof(float);                           // 128 B
constexpr uint32_t kScoreUbRowSum1 = kScoreUbRowSum0 + kScoreSizeRowSum;                     // 128 B
constexpr uint32_t kScoreUbHiddenRaw = kScoreUbRowSum1 + kScoreSizeRowSum;
constexpr uint32_t kScoreSizeHiddenRaw = kScoreRTile * sizeof(uint16_t);                     // 512 B
constexpr uint32_t kScoreUbHiddenFp32 = kScoreUbHiddenRaw + kScoreSizeHiddenRaw;
constexpr uint32_t kScoreSizeHiddenFp32 = kScoreRTile * sizeof(float);                       // 1 KiB
constexpr uint32_t kScoreUbUnaryRaw = kScoreUbHiddenFp32 + kScoreSizeHiddenFp32;
constexpr uint32_t kScoreSizeUnaryRaw = kScoreKTile * sizeof(float);                         // 128 B
constexpr uint32_t kScoreUbUnaryFp32 = kScoreUbUnaryRaw + kScoreSizeUnaryRaw;
constexpr uint32_t kScoreSizeUnaryFp32 = kScoreKTile * sizeof(float);                        // 128 B
constexpr uint32_t kScoreUbCandIds = kScoreUbUnaryFp32 + kScoreSizeUnaryFp32;
constexpr uint32_t kScoreSizeCandIds = kScoreKTile * sizeof(int64_t);                        // 256 B
constexpr uint32_t kScoreUbPredIds = kScoreUbCandIds + kScoreSizeCandIds;
constexpr uint32_t kScoreSizePredIds = kScoreKTile * sizeof(int64_t);                        // 256 B
constexpr uint32_t kScoreUbAnchorId = kScoreUbPredIds + kScoreSizePredIds;
constexpr uint32_t kScoreSizeAnchorId = 256;                                                 // 256 B
constexpr uint32_t kScoreUbTotalBytes = kScoreUbAnchorId + kScoreSizeAnchorId;

static_assert(kScoreUbTotalBytes <= ArchTag::UB_SIZE, "DFlash2ScoreEdges UB layout exceeds AtlasA2 UB_SIZE");

enum UnaryDtypeTag : uint32_t {
    kUnaryFp32 = 0,
    kUnaryFp16 = 1,
    kUnaryBf16 = 2,
};

template <typename ElementT>
class DFlash2ScoreEdgesKernel {
public:
    using ElemVecGm = Catlass::Gemm::GemmType<ElementT, Catlass::layout::VectorLayout>;
    using CopyGm2UbElem = Catlass::Epilogue::Tile::CopyGm2Ub<ArchTag, ElemVecGm>;
    using CopyGm2UbFp32 = Catlass::Epilogue::Tile::CopyGm2Ub<
        ArchTag, Catlass::Gemm::GemmType<float, Catlass::layout::VectorLayout>>;
    using CopyGm2UbHalf = Catlass::Epilogue::Tile::CopyGm2Ub<
        ArchTag, Catlass::Gemm::GemmType<half, Catlass::layout::VectorLayout>>;
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    using CopyGm2UbBf16 = Catlass::Epilogue::Tile::CopyGm2Ub<
        ArchTag, Catlass::Gemm::GemmType<bfloat16_t, Catlass::layout::VectorLayout>>;
#endif
    using CopyGm2UbI64 = Catlass::Epilogue::Tile::CopyGm2Ub<
        ArchTag, Catlass::Gemm::GemmType<int64_t, Catlass::layout::VectorLayout>>;
    using CopyGm2UbI32 = Catlass::Epilogue::Tile::CopyGm2Ub<
        ArchTag, Catlass::Gemm::GemmType<int32_t, Catlass::layout::VectorLayout>>;
    using CopyUb2GmMatFp32 = Catlass::Epilogue::Tile::CopyUb2Gm<
        ArchTag, Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>>;

    CATLASS_DEVICE
    explicit DFlash2ScoreEdgesKernel(Catlass::Arch::Resource<ArchTag> &resource)
        : ubSuccChunk_(resource.ubBuf.template GetBufferByByte<float>(kScoreUbSuccChunk)),
          ubPredFp32_(resource.ubBuf.template GetBufferByByte<float>(kScoreUbPredFp32)),
          ubPredRaw_(resource.ubBuf.template GetBufferByByte<ElementT>(kScoreUbPredRaw)),
          ubSuccRaw_(resource.ubBuf.template GetBufferByByte<ElementT>(kScoreUbSuccRaw)),
          ubHiddenRaw_(resource.ubBuf.template GetBufferByByte<ElementT>(kScoreUbHiddenRaw)),
          ubHiddenFp32_(resource.ubBuf.template GetBufferByByte<float>(kScoreUbHiddenFp32)),
          ubUnaryFp32_(resource.ubBuf.template GetBufferByByte<float>(kScoreUbUnaryFp32)),
          ubUnaryRawHalf_(resource.ubBuf.template GetBufferByByte<half>(kScoreUbUnaryRaw)),
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
          ubUnaryRawBf16_(resource.ubBuf.template GetBufferByByte<bfloat16_t>(kScoreUbUnaryRaw)),
#endif
          ubCandI64_(resource.ubBuf.template GetBufferByByte<int64_t>(kScoreUbCandIds)),
          ubCandI32_(resource.ubBuf.template GetBufferByByte<int32_t>(kScoreUbCandIds)),
          ubPredI64_(resource.ubBuf.template GetBufferByByte<int64_t>(kScoreUbPredIds)),
          ubPredI32_(resource.ubBuf.template GetBufferByByte<int32_t>(kScoreUbPredIds)),
          ubAnchorI64_(resource.ubBuf.template GetBufferByByte<int64_t>(kScoreUbAnchorId)),
          ubAnchorI32_(resource.ubBuf.template GetBufferByByte<int32_t>(kScoreUbAnchorId))
    {
        ubAcc_[0] = resource.ubBuf.template GetBufferByByte<float>(kScoreUbAcc0);
        ubAcc_[1] = resource.ubBuf.template GetBufferByByte<float>(kScoreUbAcc1);
        ubOutMat_[0] = resource.ubBuf.template GetBufferByByte<float>(kScoreUbOutMat0);
        ubOutMat_[1] = resource.ubBuf.template GetBufferByByte<float>(kScoreUbOutMat1);
        ubRowSum_[0] = resource.ubBuf.template GetBufferByByte<float>(kScoreUbRowSum0);
        ubRowSum_[1] = resource.ubBuf.template GetBufferByByte<float>(kScoreUbRowSum1);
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
        candI32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(candIdsPtr));
        unaryFp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(unaryPtr));
        unaryHalfGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(unaryPtr));
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
        unaryBf16Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(unaryPtr));
#endif
        hiddenGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementT*>(hiddenPtr));
        anchorI64Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(anchorPtr));
        anchorI32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(anchorPtr));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outPtr));

        anchorStride_ = anchorStride;
        vocabSize_ = vocabSize;
        numSteps_ = numSteps;
        topK_ = topK;
        rank_ = rank;
        unaryDtypeTag_ = unaryDtypeTag;
        candIsInt32_ = candIsInt32;
        anchorIsInt32_ = anchorIsInt32;
        rankAligned_ = ((rank_ % kElemPerBlk) == 0);

        auto *pipe = GetTPipePtr();
        evPredMte2V_ = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
        evPredVMte2_ = pipe->AllocEventID<AscendC::HardEvent::V_MTE2>();
        evSuccMte2V_ = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
        evSuccVMte2_ = pipe->AllocEventID<AscendC::HardEvent::V_MTE2>();
        evUnaryMte2V_ = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
        evUnaryVMte2_ = pipe->AllocEventID<AscendC::HardEvent::V_MTE2>();
        evIdMte2S_ = pipe->AllocEventID<AscendC::HardEvent::MTE2_S>();
        evIdSMte2_ = pipe->AllocEventID<AscendC::HardEvent::S_MTE2>();
        evOutVMte3_[0] = pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
        evOutVMte3_[1] = pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
        evOutMte3V_[0] = pipe->AllocEventID<AscendC::HardEvent::MTE3_V>();
        evOutMte3V_[1] = pipe->AllocEventID<AscendC::HardEvent::MTE3_V>();

        outStage_ = 0;
        outBusy_[0] = false;
        outBusy_[1] = false;
        predRawBusy_ = false;
        succRawBusy_ = false;
        unaryBusy_ = false;
        idBusy_ = false;

        // Contiguous chunk partitioning keeps adjacent decode steps on the same core
        // to improve L2 reuse between candidate_ids[pos] and predecessor_ids[pos+1].
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t basePerCore = totalPositions / blockNum;
        const uint32_t rem = totalPositions % blockNum;
        const uint32_t posStart = blockIdx * basePerCore + ((blockIdx < rem) ? blockIdx : rem);
        const uint32_t posCount = basePerCore + ((blockIdx < rem) ? 1U : 0U);
        const uint32_t posEnd = posStart + posCount;

        for (uint32_t pos = posStart; pos < posEnd; ++pos) {
            ProcessPosition(pos);
        }

        // Drain all deferred hazard flags before exiting.
        if (predRawBusy_) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evPredVMte2_);
        }
        if (succRawBusy_) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evSuccVMte2_);
        }
        if (unaryBusy_) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evUnaryVMte2_);
        }
        if (idBusy_) {
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evIdSMte2_);
        }
        for (uint32_t s = 0; s < 2; ++s) {
            if (outBusy_[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evOutMte3V_[s]);
            }
        }

        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evPredMte2V_);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evPredVMte2_);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evSuccMte2V_);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evSuccVMte2_);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evUnaryMte2V_);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evUnaryVMte2_);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_S>(evIdMte2S_);
        pipe->ReleaseEventID<AscendC::HardEvent::S_MTE2>(evIdSMte2_);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evOutVMte3_[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evOutVMte3_[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evOutMte3V_[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evOutMte3V_[1]);
    }

private:
    CATLASS_DEVICE
    int64_t ClampTokenId(int64_t id) const
    {
        if (id < 0) {
            return 0;
        }
        const int64_t maxId = static_cast<int64_t>(vocabSize_ - 1);
        return (id > maxId) ? maxId : id;
    }

    CATLASS_DEVICE
    void CopyRowGm2Ub(
        AscendC::LocalTensor<ElementT> const &dst,
        AscendC::GlobalTensor<ElementT> const &srcGm,
        uint64_t offset,
        uint32_t rLen,
        bool alignedRow)
    {
        if (alignedRow) {
            AscendC::DataCopy(dst, srcGm[offset], rLen);
        } else {
            Catlass::layout::VectorLayout rLayout(rLen);
            copyGm2UbElem_(dst, srcGm[offset], rLayout, rLayout);
        }
    }

    CATLASS_DEVICE
    void IssueTokenIdLoad(uint64_t baseOff, uint32_t count, bool isPred)
    {
        Catlass::layout::VectorLayout vecLayout(count);
        if (candIsInt32_ != 0) {
            auto &dst = isPred ? ubPredI32_ : ubCandI32_;
            copyGm2UbI32_(dst, candI32Gm_[baseOff], vecLayout, vecLayout);
        } else {
            auto &dst = isPred ? ubPredI64_ : ubCandI64_;
            copyGm2UbI64_(dst, candI64Gm_[baseOff], vecLayout, vecLayout);
        }
    }

    CATLASS_DEVICE
    void IssueAnchorIdLoad(uint32_t reqIdx)
    {
        const uint64_t off = static_cast<uint64_t>(reqIdx) * anchorStride_;
        Catlass::layout::VectorLayout oneLayout(1);
        if (anchorIsInt32_ != 0) {
            copyGm2UbI32_(ubAnchorI32_, anchorI32Gm_[off], oneLayout, oneLayout);
        } else {
            copyGm2UbI64_(ubAnchorI64_, anchorI64Gm_[off], oneLayout, oneLayout);
        }
    }

    CATLASS_DEVICE
    void IssueUnaryLoad(uint64_t baseOff, uint32_t count)
    {
        if (unaryBusy_) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evUnaryVMte2_);
            unaryBusy_ = false;
        }
        Catlass::layout::VectorLayout vecLayout(count);
        if (unaryDtypeTag_ == kUnaryFp32) {
            copyGm2UbFp32_(ubUnaryFp32_, unaryFp32Gm_[baseOff], vecLayout, vecLayout);
        } else if (unaryDtypeTag_ == kUnaryFp16) {
            copyGm2UbHalf_(ubUnaryRawHalf_, unaryHalfGm_[baseOff], vecLayout, vecLayout);
        } else {
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
            copyGm2UbBf16_(ubUnaryRawBf16_, unaryBf16Gm_[baseOff], vecLayout, vecLayout);
#endif
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evUnaryMte2V_);
    }

    CATLASS_DEVICE
    void FinishUnaryToFp32(uint32_t count)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evUnaryMte2V_);
        if (unaryDtypeTag_ == kUnaryFp16) {
            AscendC::Cast(ubUnaryFp32_, ubUnaryRawHalf_, AscendC::RoundMode::CAST_NONE, count);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (unaryDtypeTag_ == kUnaryBf16) {
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
            AscendC::Cast(ubUnaryFp32_, ubUnaryRawBf16_, AscendC::RoundMode::CAST_NONE, count);
            AscendC::PipeBarrier<PIPE_V>();
#endif
        }
    }

    CATLASS_DEVICE
    int64_t ReadUbTokenId(uint32_t idx, bool isPred) const
    {
        if (candIsInt32_ != 0) {
            return static_cast<int64_t>(isPred ? ubPredI32_.GetValue(idx) : ubCandI32_.GetValue(idx));
        }
        return isPred ? ubPredI64_.GetValue(idx) : ubCandI64_.GetValue(idx);
    }

    CATLASS_DEVICE
    int64_t ReadUbAnchorId() const
    {
        int64_t raw = (anchorIsInt32_ != 0) ? static_cast<int64_t>(ubAnchorI32_.GetValue(0))
                                            : ubAnchorI64_.GetValue(0);
        return ClampTokenId(raw);
    }

    // Cast [numRows, rLen] ElementT in ubSuccRaw_ into chunk-major ubSuccChunk_[ch][c][0..63].
    CATLASS_DEVICE
    void UpcastSuccToChunks(uint32_t cLen, uint32_t rLen)
    {
        const uint32_t numChunks = (rLen + kVecFp32 - 1) / kVecFp32;
        const AscendC::UnaryRepeatParams castParams(1, 1, 8, 16);
        for (uint32_t ch = 0; ch < numChunks; ++ch) {
            const uint32_t chOff = ch * kVecFp32;
            const uint32_t chLen = (rLen - chOff < kVecFp32) ? (rLen - chOff) : kVecFp32;
            AscendC::Cast(
                ubSuccChunk_[ch * kChunkElems],
                ubSuccRaw_[chOff],
                AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(chLen),
                static_cast<uint8_t>(cLen),
                castParams);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evSuccVMte2_);
        succRawBusy_ = true;
    }

    // Weight all pLen predecessor rows:
    //   weighted = to_fp32(to_ElementT(pred.fp32 * hidden.fp32))  (exact vLLM #64916 rounding)
    // Uses Level-0 strided vector ops (4 instructions per pass, zero p loop!).
    CATLASS_DEVICE
    void WeightPredRows(uint32_t pLen, uint32_t rLen)
    {
        const uint32_t numChunks = (rLen + kVecFp32 - 1) / kVecFp32;
        const AscendC::UnaryRepeatParams upParams(1, 1, 32, 16);
        const AscendC::UnaryRepeatParams downParams(1, 1, 16, 32);
        const AscendC::BinaryRepeatParams mulParams(1, 1, 1, 32, 32, 0);

        AscendC::Cast(ubHiddenFp32_, ubHiddenRaw_, AscendC::RoundMode::CAST_NONE, rLen);
        for (uint32_t ch = 0; ch < numChunks; ++ch) {
            const uint32_t chOff = ch * kVecFp32;
            const uint32_t chLen = (rLen - chOff < kVecFp32) ? (rLen - chOff) : kVecFp32;
            AscendC::Cast(
                ubPredFp32_[chOff], ubPredRaw_[chOff], AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(chLen), static_cast<uint8_t>(pLen), upParams);
        }
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t ch = 0; ch < numChunks; ++ch) {
            const uint32_t chOff = ch * kVecFp32;
            const uint32_t chLen = (rLen - chOff < kVecFp32) ? (rLen - chOff) : kVecFp32;
            AscendC::Mul(
                ubPredFp32_[chOff], ubPredFp32_[chOff], ubHiddenFp32_[chOff],
                static_cast<uint64_t>(chLen), static_cast<uint8_t>(pLen), mulParams);
        }
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t ch = 0; ch < numChunks; ++ch) {
            const uint32_t chOff = ch * kVecFp32;
            const uint32_t chLen = (rLen - chOff < kVecFp32) ? (rLen - chOff) : kVecFp32;
            AscendC::Cast(
                ubPredRaw_[chOff], ubPredFp32_[chOff], AscendC::RoundMode::CAST_RINT,
                static_cast<uint64_t>(chLen), static_cast<uint8_t>(pLen), downParams);
        }
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t ch = 0; ch < numChunks; ++ch) {
            const uint32_t chOff = ch * kVecFp32;
            const uint32_t chLen = (rLen - chOff < kVecFp32) ? (rLen - chOff) : kVecFp32;
            AscendC::Cast(
                ubPredFp32_[chOff], ubPredRaw_[chOff], AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(chLen), static_cast<uint8_t>(pLen), upParams);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evPredVMte2_);
        predRawBusy_ = true;
    }

    // Vectorized [pLen, rLen] x [cLen, rLen]^T -> [pLen, cLen] in UB:
    // Zero V_S/S_V scalar round-trips, zero c loop!
    // Uses 2-way unrolled Mul + MulAddDst across 64-wide chunks + single WholeReduceSum per row.
    CATLASS_DEVICE
    void MatMulAccumTile(
        AscendC::LocalTensor<float> const &outMat,
        uint32_t pLen,
        uint32_t cLen,
        uint32_t rLen,
        bool accumulate)
    {
        const uint32_t numChunks = (rLen + kVecFp32 - 1) / kVecFp32;
        const uint32_t ch0Len = (rLen < kVecFp32) ? rLen : kVecFp32;
        const AscendC::BinaryRepeatParams dotParams(1, 1, 1, 8, 0, 8);

        uint32_t p = 0;
        for (; p + 1 < pLen; p += 2) {
            const uint32_t predBase0 = p * kScoreRTile;
            const uint32_t predBase1 = (p + 1) * kScoreRTile;

            AscendC::Mul(
                ubAcc_[0], ubPredFp32_[predBase0], ubSuccChunk_[0],
                static_cast<uint64_t>(ch0Len), static_cast<uint8_t>(cLen), dotParams);
            AscendC::Mul(
                ubAcc_[1], ubPredFp32_[predBase1], ubSuccChunk_[0],
                static_cast<uint64_t>(ch0Len), static_cast<uint8_t>(cLen), dotParams);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t ch = 1; ch < numChunks; ++ch) {
                const uint32_t chOff = ch * kVecFp32;
                const uint32_t chLen = (rLen - chOff < kVecFp32) ? (rLen - chOff) : kVecFp32;
                AscendC::MulAddDst<float, float>(
                    ubAcc_[0], ubPredFp32_[predBase0 + chOff], ubSuccChunk_[ch * kChunkElems],
                    static_cast<uint64_t>(chLen), static_cast<uint8_t>(cLen), dotParams);
                AscendC::MulAddDst<float, float>(
                    ubAcc_[1], ubPredFp32_[predBase1 + chOff], ubSuccChunk_[ch * kChunkElems],
                    static_cast<uint64_t>(chLen), static_cast<uint8_t>(cLen), dotParams);
                AscendC::PipeBarrier<PIPE_V>();
            }

            if (!accumulate) {
                AscendC::WholeReduceSum(
                    outMat[p * kScoreKTile], ubAcc_[0],
                    static_cast<int32_t>(ch0Len), static_cast<int32_t>(cLen), 1, 1, 8);
                AscendC::WholeReduceSum(
                    outMat[(p + 1) * kScoreKTile], ubAcc_[1],
                    static_cast<int32_t>(ch0Len), static_cast<int32_t>(cLen), 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::WholeReduceSum(
                    ubRowSum_[0], ubAcc_[0],
                    static_cast<int32_t>(ch0Len), static_cast<int32_t>(cLen), 1, 1, 8);
                AscendC::WholeReduceSum(
                    ubRowSum_[1], ubAcc_[1],
                    static_cast<int32_t>(ch0Len), static_cast<int32_t>(cLen), 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(outMat[p * kScoreKTile], outMat[p * kScoreKTile], ubRowSum_[0], cLen);
                AscendC::Add(outMat[(p + 1) * kScoreKTile], outMat[(p + 1) * kScoreKTile], ubRowSum_[1], cLen);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        if (p < pLen) {
            const uint32_t predBase0 = p * kScoreRTile;
            AscendC::Mul(
                ubAcc_[0], ubPredFp32_[predBase0], ubSuccChunk_[0],
                static_cast<uint64_t>(ch0Len), static_cast<uint8_t>(cLen), dotParams);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t ch = 1; ch < numChunks; ++ch) {
                const uint32_t chOff = ch * kVecFp32;
                const uint32_t chLen = (rLen - chOff < kVecFp32) ? (rLen - chOff) : kVecFp32;
                AscendC::MulAddDst<float, float>(
                    ubAcc_[0], ubPredFp32_[predBase0 + chOff], ubSuccChunk_[ch * kChunkElems],
                    static_cast<uint64_t>(chLen), static_cast<uint8_t>(cLen), dotParams);
                AscendC::PipeBarrier<PIPE_V>();
            }

            if (!accumulate) {
                AscendC::WholeReduceSum(
                    outMat[p * kScoreKTile], ubAcc_[0],
                    static_cast<int32_t>(ch0Len), static_cast<int32_t>(cLen), 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::WholeReduceSum(
                    ubRowSum_[0], ubAcc_[0],
                    static_cast<int32_t>(ch0Len), static_cast<int32_t>(cLen), 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(outMat[p * kScoreKTile], outMat[p * kScoreKTile], ubRowSum_[0], cLen);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
    }

    CATLASS_DEVICE
    void ProcessPosition(uint32_t pos)
    {
        const uint32_t reqIdx = pos / numSteps_;
        const uint32_t step = pos % numSteps_;

        for (uint32_t cStart = 0; cStart < topK_; cStart += kScoreKTile) {
            const uint32_t cLen = (topK_ - cStart < kScoreKTile) ? (topK_ - cStart) : kScoreKTile;
            const uint64_t candBaseOff = static_cast<uint64_t>(pos) * topK_ + cStart;

            if (step == 0) {
                // Batch-load candIds, anchorId, and unary_logits back-to-back in ONE round-trip!
                if (idBusy_) {
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evIdSMte2_);
                    idBusy_ = false;
                }
                IssueTokenIdLoad(candBaseOff, cLen, false);
                IssueAnchorIdLoad(reqIdx);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evIdMte2S_);
                IssueUnaryLoad(candBaseOff, cLen);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evIdMte2S_);
                const int64_t anchorId = ReadUbAnchorId();
                int64_t candIdsReg[kScoreKTile];
                for (uint32_t c = 0; c < cLen; ++c) {
                    candIdsReg[c] = ClampTokenId(ReadUbTokenId(c, false));
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evIdSMte2_);
                idBusy_ = true;

                ComputeStep0ColumnTile(pos, anchorId, candIdsReg, cStart, cLen);
            } else {
                // Load candIds + unary once for this cStart; for fast common case (topK <= 32),
                // batch predIds into the EXACT SAME MTE2 round-trip!
                if (topK_ <= kScoreKTile) {
                    if (idBusy_) {
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evIdSMte2_);
                        idBusy_ = false;
                    }
                    IssueTokenIdLoad(candBaseOff, cLen, false);
                    IssueTokenIdLoad(static_cast<uint64_t>(pos - 1) * topK_, topK_, true);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evIdMte2S_);
                    IssueUnaryLoad(candBaseOff, cLen);

                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evIdMte2S_);
                    int64_t candIdsReg[kScoreKTile];
                    int64_t predIdsReg[kScoreKTile];
                    for (uint32_t c = 0; c < cLen; ++c) {
                        candIdsReg[c] = ClampTokenId(ReadUbTokenId(c, false));
                    }
                    for (uint32_t p = 0; p < topK_; ++p) {
                        predIdsReg[p] = ClampTokenId(ReadUbTokenId(p, true));
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evIdSMte2_);
                    idBusy_ = true;

                    ComputeGeneralTile(pos, predIdsReg, candIdsReg, 0, topK_, cStart, cLen, true);
                } else {
                    if (idBusy_) {
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evIdSMte2_);
                        idBusy_ = false;
                    }
                    IssueTokenIdLoad(candBaseOff, cLen, false);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evIdMte2S_);
                    IssueUnaryLoad(candBaseOff, cLen);

                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evIdMte2S_);
                    int64_t candIdsReg[kScoreKTile];
                    for (uint32_t c = 0; c < cLen; ++c) {
                        candIdsReg[c] = ClampTokenId(ReadUbTokenId(c, false));
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evIdSMte2_);
                    idBusy_ = true;

                    bool needFinishUnary = true;
                    for (uint32_t pStart = 0; pStart < topK_; pStart += kScoreKTile) {
                        const uint32_t pLen = (topK_ - pStart < kScoreKTile) ? (topK_ - pStart) : kScoreKTile;
                        if (idBusy_) {
                            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evIdSMte2_);
                            idBusy_ = false;
                        }
                        IssueTokenIdLoad(static_cast<uint64_t>(pos - 1) * topK_ + pStart, pLen, true);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evIdMte2S_);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evIdMte2S_);
                        int64_t predIdsReg[kScoreKTile];
                        for (uint32_t p = 0; p < pLen; ++p) {
                            predIdsReg[p] = ClampTokenId(ReadUbTokenId(p, true));
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evIdSMte2_);
                        idBusy_ = true;

                        ComputeGeneralTile(pos, predIdsReg, candIdsReg, pStart, pLen, cStart, cLen, needFinishUnary);
                        needFinishUnary = false;
                    }
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evUnaryVMte2_);
            unaryBusy_ = true;
        }
    }

    CATLASS_DEVICE
    void ComputeStep0ColumnTile(
        uint32_t pos,
        int64_t anchorId,
        const int64_t *candIdsReg,
        uint32_t cStart,
        uint32_t cLen)
    {
        const uint32_t s = outStage_;
        if (outBusy_[s]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evOutMte3V_[s]);
            outBusy_[s] = false;
        }
        auto &outMat = ubOutMat_[s];

        for (uint32_t rStart = 0; rStart < rank_; rStart += kScoreRTile) {
            const uint32_t rLen = (rank_ - rStart < kScoreRTile) ? (rank_ - rStart) : kScoreRTile;
            const bool alignedRow = rankAligned_ && ((rLen % kElemPerBlk) == 0);

            if (predRawBusy_) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evPredVMte2_);
                predRawBusy_ = false;
            }
            CopyRowGm2Ub(ubHiddenRaw_, hiddenGm_, static_cast<uint64_t>(pos) * rank_ + rStart, rLen, alignedRow);
            CopyRowGm2Ub(ubPredRaw_, predTableGm_, static_cast<uint64_t>(anchorId) * rank_ + rStart, rLen, alignedRow);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evPredMte2V_);

            if (succRawBusy_) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evSuccVMte2_);
                succRawBusy_ = false;
            }
            for (uint32_t c = 0; c < cLen; ++c) {
                const uint64_t succOff = static_cast<uint64_t>(candIdsReg[c]) * rank_ + rStart;
                CopyRowGm2Ub(ubSuccRaw_[c * kScoreRTile], succTableGm_, succOff, rLen, alignedRow);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evSuccMte2V_);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evPredMte2V_);
            WeightPredRows(1, rLen);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evSuccMte2V_);
            UpcastSuccToChunks(cLen, rLen);

            MatMulAccumTile(outMat, 1, cLen, rLen, (rStart > 0));
        }

        FinishUnaryToFp32(cLen);
        AscendC::Add(outMat, outMat, ubUnaryFp32_, cLen);
        AscendC::PipeBarrier<PIPE_V>();

        const uint32_t maxRep = (topK_ < kScoreKTile) ? topK_ : kScoreKTile;
        if (maxRep > 1) {
            const AscendC::UnaryRepeatParams repParams(1, 1, 4, 0);
            AscendC::Adds(
                outMat[kScoreKTile], outMat, 0.0f,
                static_cast<uint64_t>(cLen), static_cast<uint8_t>(maxRep - 1), repParams);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evOutVMte3_[s]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evOutVMte3_[s]);

        for (uint32_t pStart = 0; pStart < topK_; pStart += kScoreKTile) {
            const uint32_t pLen = (topK_ - pStart < kScoreKTile) ? (topK_ - pStart) : kScoreKTile;
            const uint64_t outOff = (static_cast<uint64_t>(pos) * topK_ + pStart) * topK_ + cStart;
            Catlass::layout::RowMajor layoutDst(pLen, cLen, topK_);
            Catlass::layout::RowMajor layoutSrc(pLen, cLen, kScoreKTile);
            copyUb2GmMat_(outGm_[outOff], outMat, layoutDst, layoutSrc);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evOutMte3V_[s]);
        outBusy_[s] = true;
        outStage_ ^= 1U;
    }

    CATLASS_DEVICE
    void ComputeGeneralTile(
        uint32_t pos,
        const int64_t *predIdsReg,
        const int64_t *candIdsReg,
        uint32_t pStart,
        uint32_t pLen,
        uint32_t cStart,
        uint32_t cLen,
        bool finishUnary)
    {
        const uint32_t s = outStage_;
        if (outBusy_[s]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evOutMte3V_[s]);
            outBusy_[s] = false;
        }
        auto &outMat = ubOutMat_[s];

        for (uint32_t rStart = 0; rStart < rank_; rStart += kScoreRTile) {
            const uint32_t rLen = (rank_ - rStart < kScoreRTile) ? (rank_ - rStart) : kScoreRTile;
            const bool alignedRow = rankAligned_ && ((rLen % kElemPerBlk) == 0);

            // 1. Issue hidden + pred gathers into ubPredRaw_.
            if (predRawBusy_) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evPredVMte2_);
                predRawBusy_ = false;
            }
            CopyRowGm2Ub(ubHiddenRaw_, hiddenGm_, static_cast<uint64_t>(pos) * rank_ + rStart, rLen, alignedRow);
            for (uint32_t p = 0; p < pLen; ++p) {
                const uint64_t predOff = static_cast<uint64_t>(predIdsReg[p]) * rank_ + rStart;
                CopyRowGm2Ub(ubPredRaw_[p * kScoreRTile], predTableGm_, predOff, rLen, alignedRow);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evPredMte2V_);

            // 2. Immediately issue succ gathers into ubSuccRaw_ (overlapped with pred PIPE_V!).
            if (succRawBusy_) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evSuccVMte2_);
                succRawBusy_ = false;
            }
            for (uint32_t c = 0; c < cLen; ++c) {
                const uint64_t succOff = static_cast<uint64_t>(candIdsReg[c]) * rank_ + rStart;
                CopyRowGm2Ub(ubSuccRaw_[c * kScoreRTile], succTableGm_, succOff, rLen, alignedRow);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evSuccMte2V_);

            // 3. Weight pred rows while succ MTE2 is in flight.
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evPredMte2V_);
            WeightPredRows(pLen, rLen);

            // 4. Upcast succ rows directly into chunk-major [ch][c][64] layout.
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evSuccMte2V_);
            UpcastSuccToChunks(cLen, rLen);

            // 5. Vectorized Mul + MulAddDst + WholeReduceSum matmul (zero V_S/S_V!).
            MatMulAccumTile(outMat, pLen, cLen, rLen, (rStart > 0));
        }

        if (finishUnary) {
            FinishUnaryToFp32(cLen);
        }

        // Single-instruction broadcast add of unary_logits[pos, cStart:cStart+cLen] to all pLen rows.
        const AscendC::BinaryRepeatParams addUnaryParams(1, 1, 1, 4, 4, 0);
        AscendC::Add(
            outMat, outMat, ubUnaryFp32_,
            static_cast<uint64_t>(cLen), static_cast<uint8_t>(pLen), addUnaryParams);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evOutVMte3_[s]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evOutVMte3_[s]);

        const uint64_t outOff = (static_cast<uint64_t>(pos) * topK_ + pStart) * topK_ + cStart;
        Catlass::layout::RowMajor layoutDst(pLen, cLen, topK_);
        Catlass::layout::RowMajor layoutSrc(pLen, cLen, kScoreKTile);
        copyUb2GmMat_(outGm_[outOff], outMat, layoutDst, layoutSrc);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evOutMte3V_[s]);
        outBusy_[s] = true;
        outStage_ ^= 1U;
    }

private:
    CopyGm2UbElem copyGm2UbElem_;
    CopyGm2UbFp32 copyGm2UbFp32_;
    CopyGm2UbHalf copyGm2UbHalf_;
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    CopyGm2UbBf16 copyGm2UbBf16_;
#endif
    CopyGm2UbI64 copyGm2UbI64_;
    CopyGm2UbI32 copyGm2UbI32_;
    CopyUb2GmMatFp32 copyUb2GmMat_;

    AscendC::GlobalTensor<ElementT> predTableGm_;
    AscendC::GlobalTensor<ElementT> succTableGm_;
    AscendC::GlobalTensor<int64_t> candI64Gm_;
    AscendC::GlobalTensor<int32_t> candI32Gm_;
    AscendC::GlobalTensor<float> unaryFp32Gm_;
    AscendC::GlobalTensor<half> unaryHalfGm_;
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    AscendC::GlobalTensor<bfloat16_t> unaryBf16Gm_;
#endif
    AscendC::GlobalTensor<ElementT> hiddenGm_;
    AscendC::GlobalTensor<int64_t> anchorI64Gm_;
    AscendC::GlobalTensor<int32_t> anchorI32Gm_;
    AscendC::GlobalTensor<float> outGm_;

    AscendC::LocalTensor<float> ubSuccChunk_;
    AscendC::LocalTensor<float> ubPredFp32_;
    AscendC::LocalTensor<ElementT> ubPredRaw_;
    AscendC::LocalTensor<ElementT> ubSuccRaw_;
    AscendC::LocalTensor<float> ubAcc_[2];
    AscendC::LocalTensor<float> ubOutMat_[2];
    AscendC::LocalTensor<float> ubRowSum_[2];
    AscendC::LocalTensor<ElementT> ubHiddenRaw_;
    AscendC::LocalTensor<float> ubHiddenFp32_;
    AscendC::LocalTensor<float> ubUnaryFp32_;
    AscendC::LocalTensor<half> ubUnaryRawHalf_;
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    AscendC::LocalTensor<bfloat16_t> ubUnaryRawBf16_;
#endif
    AscendC::LocalTensor<int64_t> ubCandI64_;
    AscendC::LocalTensor<int32_t> ubCandI32_;
    AscendC::LocalTensor<int64_t> ubPredI64_;
    AscendC::LocalTensor<int32_t> ubPredI32_;
    AscendC::LocalTensor<int64_t> ubAnchorI64_;
    AscendC::LocalTensor<int32_t> ubAnchorI32_;

    uint64_t anchorStride_{1};
    uint64_t vocabSize_{0};
    uint32_t numSteps_{0};
    uint32_t topK_{0};
    uint32_t rank_{0};
    uint32_t unaryDtypeTag_{0};
    uint32_t candIsInt32_{0};
    uint32_t anchorIsInt32_{0};
    bool rankAligned_{false};

    uint32_t outStage_{0};
    bool outBusy_[2]{false, false};
    bool predRawBusy_{false};
    bool succRawBusy_{false};
    bool unaryBusy_{false};
    bool idBusy_{false};

    int32_t evPredMte2V_{0};
    int32_t evPredVMte2_{0};
    int32_t evSuccMte2V_{0};
    int32_t evSuccVMte2_{0};
    int32_t evUnaryMte2V_{0};
    int32_t evUnaryVMte2_{0};
    int32_t evIdMte2S_{0};
    int32_t evIdSMte2_{0};
    int32_t evOutVMte3_[2]{0, 0};
    int32_t evOutMte3V_[2]{0, 0};
};

}  // namespace

#define DFLASH2_SCORE_EDGES_ENTRY(SUFFIX, TYPE)                                                            \
    extern "C" __global__ __aicore__ void dflash2_score_edges_##SUFFIX(                                    \
        __gm__ void* predTable, __gm__ void* succTable, __gm__ void* candIds, __gm__ void* unary,          \
        __gm__ void* hidden, __gm__ void* anchor, __gm__ void* out, uint64_t anchorStride,                 \
        uint64_t vocabSize, uint32_t batch, uint32_t numSteps, uint32_t topK, uint32_t rank,               \
        uint32_t unaryDtypeTag, uint32_t candIsInt32, uint32_t anchorIsInt32)                              \
    {                                                                                                      \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                                    \
        Catlass::Arch::Resource<ArchTag> resource;                                                         \
        DFlash2ScoreEdgesKernel<TYPE> kernel(resource);                                                    \
        kernel.Process(                                                                                    \
            predTable, succTable, candIds, unary, hidden, anchor, out, anchorStride, vocabSize,            \
            batch, numSteps, topK, rank, unaryDtypeTag, candIsInt32, anchorIsInt32);                       \
    }

DFLASH2_SCORE_EDGES_ENTRY(half, half)
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
DFLASH2_SCORE_EDGES_ENTRY(bfloat16_t, bfloat16_t)
#endif

namespace vllm_ascend {

extern void dflash2_score_edges_impl(
    AscendType codebookType,
    void *stream,
    uint32_t aivNum,
    void *predTable,
    void *succTable,
    void *candIds,
    void *unary,
    void *hidden,
    void *anchor,
    void *out,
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

    const uint32_t blockDim = (totalPositions < aivNum) ? totalPositions : aivNum;
    if (codebookType == AscendType::FP16) {
        dflash2_score_edges_half<<<blockDim, nullptr, stream>>>(
            predTable, succTable, candIds, unary, hidden, anchor, out, anchorStride, vocabSize,
            batch, numSteps, topK, rank, unaryDtypeTag, candIsInt32, anchorIsInt32);
    } else if (codebookType == AscendType::BF16) {
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
        dflash2_score_edges_bfloat16_t<<<blockDim, nullptr, stream>>>(
            predTable, succTable, candIds, unary, hidden, anchor, out, anchorStride, vocabSize,
            batch, numSteps, topK, rank, unaryDtypeTag, candIsInt32, anchorIsInt32);
#endif
    }
}

}  // namespace vllm_ascend
