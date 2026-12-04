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
#include "types.h"

namespace {

using ArchTag = Catlass::Arch::AtlasA2;

// UB tile geometry (fits comfortably inside AtlasA2 192 KiB UB).
// V2: 1024-channel tile + 2-stage ping-pong for x/delta/out + batched delta DMA + MulAddDst FMA.
constexpr uint32_t kGroupedConvMaxTileCh = 1024;
constexpr uint32_t kGroupedConvSmallTileCh = 512;
constexpr uint32_t kGroupedConvMaxCachedTaps = 8;
constexpr uint32_t kGroupedConvMaxBrcbGroup = 64;
constexpr uint32_t kGroupedConvMaxDeltaSlot = 128;  // >= CeilDiv(1024, 8)
constexpr uint32_t kGroupedConvExpCap = 2048;
constexpr uint32_t kFp32PerBlk = Catlass::BYTE_PER_BLK / sizeof(float);  // 8

// Static UB byte offsets (32-byte aligned, total = 124 KiB <= 192 KiB AtlasA2::UB_SIZE).
constexpr uint32_t kUbOffBaseCache = 0;
constexpr uint32_t kUbSizeBaseCache = kGroupedConvMaxCachedTaps * kGroupedConvMaxTileCh * sizeof(float);  // 32 KiB
constexpr uint32_t kUbOffXRing = kUbOffBaseCache + kUbSizeBaseCache;
constexpr uint32_t kUbSizeXRing = kGroupedConvMaxCachedTaps * kGroupedConvMaxTileCh * sizeof(float);       // 32 KiB
constexpr uint32_t kUbOffXIn0 = kUbOffXRing + kUbSizeXRing;
constexpr uint32_t kUbSizeXIn = kGroupedConvMaxTileCh * sizeof(float);                                     // 4 KiB
constexpr uint32_t kUbOffXIn1 = kUbOffXIn0 + kUbSizeXIn;                                                   // 4 KiB
constexpr uint32_t kUbOffDeltaIn0 = kUbOffXIn1 + kUbSizeXIn;
constexpr uint32_t kUbSizeDeltaIn = kGroupedConvMaxCachedTaps * kGroupedConvMaxDeltaSlot * sizeof(float);  // 4 KiB
constexpr uint32_t kUbOffDeltaIn1 = kUbOffDeltaIn0 + kUbSizeDeltaIn;                                       // 4 KiB
constexpr uint32_t kUbOffDeltaFp32 = kUbOffDeltaIn1 + kUbSizeDeltaIn;
constexpr uint32_t kUbSizeDeltaFp32 = kGroupedConvMaxCachedTaps * kGroupedConvMaxDeltaSlot * sizeof(float);// 4 KiB
constexpr uint32_t kUbOffDeltaExp = kUbOffDeltaFp32 + kUbSizeDeltaFp32;
constexpr uint32_t kUbSizeDeltaExp = kGroupedConvExpCap * sizeof(float);                                   // 8 KiB
constexpr uint32_t kUbOffCoeffFp32 = kUbOffDeltaExp + kUbSizeDeltaExp;
constexpr uint32_t kUbSizeCoeffFp32 = kGroupedConvMaxTileCh * sizeof(float);                               // 4 KiB
constexpr uint32_t kUbOffAccFp32 = kUbOffCoeffFp32 + kUbSizeCoeffFp32;
constexpr uint32_t kUbSizeAccFp32 = kGroupedConvMaxTileCh * sizeof(float);                                 // 4 KiB
constexpr uint32_t kUbOffOutRaw0 = kUbOffAccFp32 + kUbSizeAccFp32;
constexpr uint32_t kUbSizeOutRaw = kGroupedConvMaxTileCh * sizeof(float);                                  // 4 KiB
constexpr uint32_t kUbOffOutRaw1 = kUbOffOutRaw0 + kUbSizeOutRaw;                                          // 4 KiB
constexpr uint32_t kUbTotalBytes = kUbOffOutRaw1 + kUbSizeOutRaw;                                          // 108 KiB

static_assert(kUbTotalBytes <= ArchTag::UB_SIZE, "DFlash2GroupedConv UB layout exceeds AtlasA2 UB_SIZE");

template <typename ElementT>
class DFlash2GroupedConvKernel {
public:
    static constexpr uint32_t kElemPerBlk = Catlass::BYTE_PER_BLK / sizeof(ElementT);

    using VectorGmType = Catlass::Gemm::GemmType<ElementT, Catlass::layout::VectorLayout>;
    using CopyGm2UbVec = Catlass::Epilogue::Tile::CopyGm2Ub<ArchTag, VectorGmType>;
    using CopyUb2GmVec = Catlass::Epilogue::Tile::CopyUb2Gm<ArchTag, VectorGmType>;

    CATLASS_DEVICE
    explicit DFlash2GroupedConvKernel(Catlass::Arch::Resource<ArchTag> &resource)
        : ubDeltaFp32_(resource.ubBuf.template GetBufferByByte<float>(kUbOffDeltaFp32)),
          ubDeltaExp_(resource.ubBuf.template GetBufferByByte<float>(kUbOffDeltaExp)),
          ubCoeffFp32_(resource.ubBuf.template GetBufferByByte<float>(kUbOffCoeffFp32)),
          ubAccFp32_(resource.ubBuf.template GetBufferByByte<float>(kUbOffAccFp32))
    {
        for (uint32_t t = 0; t < kGroupedConvMaxCachedTaps; ++t) {
            ubBaseCache_[t] = resource.ubBuf.template GetBufferByByte<float>(
                kUbOffBaseCache + t * kGroupedConvMaxTileCh * sizeof(float));
            ubXRing_[t] = resource.ubBuf.template GetBufferByByte<float>(
                kUbOffXRing + t * kGroupedConvMaxTileCh * sizeof(float));
        }
        ubXIn_[0] = resource.ubBuf.template GetBufferByByte<ElementT>(kUbOffXIn0);
        ubXIn_[1] = resource.ubBuf.template GetBufferByByte<ElementT>(kUbOffXIn1);
        ubDeltaIn_[0] = resource.ubBuf.template GetBufferByByte<ElementT>(kUbOffDeltaIn0);
        ubDeltaIn_[1] = resource.ubBuf.template GetBufferByByte<ElementT>(kUbOffDeltaIn1);
        ubOutRaw_[0] = resource.ubBuf.template GetBufferByByte<ElementT>(kUbOffOutRaw0);
        ubOutRaw_[1] = resource.ubBuf.template GetBufferByByte<ElementT>(kUbOffOutRaw1);
        ubOutFp32_[0] = resource.ubBuf.template GetBufferByByte<float>(kUbOffOutRaw0);
        ubOutFp32_[1] = resource.ubBuf.template GetBufferByByte<float>(kUbOffOutRaw1);
    }

    CATLASS_DEVICE
    void Process(
        __gm__ void* xPtr,
        __gm__ void* deltaPtr,
        __gm__ void* basePtr,
        __gm__ void* outPtr,
        uint64_t xStrideRow,
        uint64_t deltaStrideRow,
        uint64_t deltaStrideTap,
        uint64_t baseStrideTap,
        uint64_t outStrideRow,
        uint32_t numRows,
        uint32_t numChannels,
        uint32_t blockSize,
        uint32_t groupSize,
        uint32_t taps,
        uint32_t useBlockCache,
        uint32_t tileCh)
    {
        if (numRows == 0 || numChannels == 0 || taps == 0 || blockSize == 0 || groupSize == 0) {
            return;
        }

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementT*>(xPtr));
        deltaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementT*>(deltaPtr));
        baseGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementT*>(basePtr));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementT*>(outPtr));

        xStrideRow_ = xStrideRow;
        deltaStrideRow_ = deltaStrideRow;
        deltaStrideTap_ = deltaStrideTap;
        baseStrideTap_ = baseStrideTap;
        outStrideRow_ = outStrideRow;
        numRows_ = numRows;
        numChannels_ = numChannels;
        blockSize_ = blockSize;
        groupSize_ = groupSize;
        taps_ = taps;
        effTaps_ = (taps < blockSize) ? taps : blockSize;
        tileCh_ = tileCh;
        xAligned_ = ((xStrideRow_ % kElemPerBlk) == 0);
        baseAligned_ = ((baseStrideTap_ % kElemPerBlk) == 0);
        outAligned_ = ((outStrideRow_ % kElemPerBlk) == 0);

        auto *pipe = GetTPipePtr();
        evInMte2V_[0] = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
        evInMte2V_[1] = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
        evInVMte2_[0] = pipe->AllocEventID<AscendC::HardEvent::V_MTE2>();
        evInVMte2_[1] = pipe->AllocEventID<AscendC::HardEvent::V_MTE2>();
        evOutVMte3_[0] = pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
        evOutVMte3_[1] = pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
        evOutMte3V_[0] = pipe->AllocEventID<AscendC::HardEvent::MTE3_V>();
        evOutMte3V_[1] = pipe->AllocEventID<AscendC::HardEvent::MTE3_V>();
        evVS_ = pipe->AllocEventID<AscendC::HardEvent::V_S>();
        evSV_ = pipe->AllocEventID<AscendC::HardEvent::S_V>();
        evSMte2_ = pipe->AllocEventID<AscendC::HardEvent::S_MTE2>();

        outStage_ = 0;
        outBusy_[0] = false;
        outBusy_[1] = false;

        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t numChTiles = (numChannels_ + tileCh_ - 1) / tileCh_;

        const bool canBrcbFast =
            ((groupSize_ % kFp32PerBlk) == 0) &&
            (groupSize_ <= kGroupedConvMaxBrcbGroup) &&
            ((tileCh_ % groupSize_) == 0);

        if (useBlockCache != 0 && effTaps_ <= kGroupedConvMaxCachedTaps && canBrcbFast) {
            const uint32_t numBlocks = (numRows_ + blockSize_ - 1) / blockSize_;
            const uint32_t totalTasks = numBlocks * numChTiles;
            for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
                const uint32_t blkId = task / numChTiles;
                const uint32_t chTile = task % numChTiles;
                ProcessBlockCachedFast(blkId, chTile);
            }
        } else if (useBlockCache != 0 && effTaps_ <= kGroupedConvMaxCachedTaps) {
            const uint32_t numBlocks = (numRows_ + blockSize_ - 1) / blockSize_;
            const uint32_t totalTasks = numBlocks * numChTiles;
            for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
                const uint32_t blkId = task / numChTiles;
                const uint32_t chTile = task % numChTiles;
                ProcessBlockCachedGeneric(blkId, chTile);
            }
        } else {
            const uint32_t totalTasks = numRows_ * numChTiles;
            for (uint32_t task = blockIdx; task < totalTasks; task += blockNum) {
                const uint32_t row = task / numChTiles;
                const uint32_t chTile = task % numChTiles;
                ProcessSingleRow(row, chTile);
            }
        }

        for (uint32_t s = 0; s < 2; ++s) {
            if (outBusy_[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evOutMte3V_[s]);
            }
        }

        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evInMte2V_[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evInMte2V_[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evInVMte2_[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evInVMte2_[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evOutVMte3_[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evOutVMte3_[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evOutMte3V_[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evOutMte3V_[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_S>(evVS_);
        pipe->ReleaseEventID<AscendC::HardEvent::S_V>(evSV_);
        pipe->ReleaseEventID<AscendC::HardEvent::S_MTE2>(evSMte2_);
    }

private:
    CATLASS_DEVICE
    void CopyVecGm2Ub(
        AscendC::LocalTensor<ElementT> const &dst,
        AscendC::GlobalTensor<ElementT> const &srcGm,
        uint64_t offset,
        uint32_t count,
        bool aligned)
    {
        if (aligned) {
            AscendC::DataCopy(dst, srcGm[offset], count);
        } else {
            Catlass::layout::VectorLayout vecLayout(count);
            copyGm2Ub_(dst, srcGm[offset], vecLayout, vecLayout);
        }
    }

    CATLASS_DEVICE
    void CopyVecUb2Gm(
        AscendC::GlobalTensor<ElementT> const &dstGm,
        uint64_t offset,
        AscendC::LocalTensor<ElementT> const &src,
        uint32_t count,
        bool aligned)
    {
        if (aligned) {
            AscendC::DataCopy(dstGm[offset], src, count);
        } else {
            Catlass::layout::VectorLayout vecLayout(count);
            copyUb2Gm_(dstGm[offset], src, vecLayout, vecLayout);
        }
    }

    CATLASS_DEVICE
    void StoreOutputAsync(uint32_t row, uint32_t chStart, uint32_t tileLen, bool outAligned)
    {
        const uint32_t s = outStage_;
        if (outBusy_[s]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evOutMte3V_[s]);
            outBusy_[s] = false;
        }
        const uint64_t outOff = static_cast<uint64_t>(row) * outStrideRow_ + chStart;
        if constexpr (std::is_same_v<ElementT, float>) {
            AscendC::DataCopy(ubOutFp32_[s], ubAccFp32_, ((tileLen + kFp32PerBlk - 1) / kFp32PerBlk) * kFp32PerBlk);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evOutVMte3_[s]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evOutVMte3_[s]);
            CopyVecUb2Gm(outGm_, outOff, ubOutRaw_[s], tileLen, outAligned);
        } else {
            AscendC::Cast(ubOutRaw_[s], ubAccFp32_, AscendC::RoundMode::CAST_RINT, tileLen);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evOutVMte3_[s]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evOutVMte3_[s]);
            CopyVecUb2Gm(outGm_, outOff, ubOutRaw_[s], tileLen, outAligned);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evOutMte3V_[s]);
        outBusy_[s] = true;
        outStage_ ^= 1U;
    }

    CATLASS_DEVICE
    void ExpandDeltaBrcb(
        AscendC::LocalTensor<float> const &srcDeltaFp32,
        uint32_t gCount)
    {
        const uint32_t blksPerGroup = groupSize_ / kFp32PerBlk;
        const uint8_t repeatTimes = static_cast<uint8_t>((gCount + kFp32PerBlk - 1) / kFp32PerBlk);
        AscendC::BrcbRepeatParams brcbParams(
            static_cast<uint16_t>(blksPerGroup),
            static_cast<uint16_t>(blksPerGroup * kFp32PerBlk));
        for (uint32_t blk = 0; blk < blksPerGroup; ++blk) {
            AscendC::Brcb(ubDeltaExp_[blk * kFp32PerBlk], srcDeltaFp32, repeatTimes, brcbParams);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    CATLASS_DEVICE
    void IssueRowInputs(
        uint32_t stage,
        uint32_t row,
        uint32_t pos,
        uint32_t chStart,
        uint32_t tileLen,
        uint32_t gStart,
        uint32_t gCount,
        bool xCopyAligned)
    {
        const uint64_t xOff = static_cast<uint64_t>(row) * xStrideRow_ + chStart;
        CopyVecGm2Ub(ubXIn_[stage], xGm_, xOff, tileLen, xCopyAligned);

        const uint32_t maxTap = (pos + 1 < effTaps_) ? (pos + 1) : effTaps_;
        const uint64_t deltaRowBase = static_cast<uint64_t>(row) * deltaStrideRow_ + gStart;
        Catlass::layout::VectorLayout gLayout(gCount);
        for (uint32_t tap = 0; tap < maxTap; ++tap) {
            const uint64_t dOff = deltaRowBase + static_cast<uint64_t>(tap) * deltaStrideTap_;
            copyGm2Ub_(ubDeltaIn_[stage][tap * kGroupedConvMaxDeltaSlot], deltaGm_[dOff], gLayout, gLayout);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evInMte2V_[stage]);
    }

    // Ultra-fast double-buffered block-ring-cached path for 8-aligned groupSize <= 64.
    CATLASS_DEVICE
    void ProcessBlockCachedFast(uint32_t blkId, uint32_t chTile)
    {
        const uint32_t chStart = chTile * tileCh_;
        const uint32_t tileLen = (numChannels_ - chStart < tileCh_) ? (numChannels_ - chStart) : tileCh_;
        const uint32_t rowBase = blkId * blockSize_;
        const uint32_t rowsInBlock = (numRows_ - rowBase < blockSize_) ? (numRows_ - rowBase) : blockSize_;
        const uint32_t gStart = chStart / groupSize_;
        const uint32_t gCount = (tileLen + groupSize_ - 1) / groupSize_;
        const bool chAligned = ((chStart % kElemPerBlk) == 0) && ((tileLen % kElemPerBlk) == 0);
        const bool xCopyAligned = xAligned_ && chAligned;
        const bool baseCopyAligned = baseAligned_ && chAligned;
        const bool outCopyAligned = outAligned_ && chAligned;

        // 1. Load all effective base taps back-to-back (using ubXIn_[0..1] or directly for fp32).
        // For fp32, MTE2 writes ubBaseCache_ directly; wait for any prior task's PIPE_V reads of ubBaseCache_.
        if constexpr (std::is_same_v<ElementT, float>) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[0]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[0]);
        }
        for (uint32_t tap = 0; tap < effTaps_; ++tap) {
            const uint64_t baseOff = static_cast<uint64_t>(tap) * baseStrideTap_ + chStart;
            if constexpr (std::is_same_v<ElementT, float>) {
                CopyVecGm2Ub(ubBaseCache_[tap], baseGm_, baseOff, tileLen, baseCopyAligned);
            } else {
                const uint32_t s = tap & 1U;
                if (tap >= 2) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[s]);
                }
                CopyVecGm2Ub(ubXIn_[s], baseGm_, baseOff, tileLen, baseCopyAligned);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evInMte2V_[s]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evInMte2V_[s]);
                AscendC::Cast(ubBaseCache_[tap], ubXIn_[s], AscendC::RoundMode::CAST_NONE, tileLen);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[s]);
            }
        }
        if constexpr (std::is_same_v<ElementT, float>) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evInMte2V_[0]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evInMte2V_[0]);
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[0]);
            if (effTaps_ >= 2) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[1]);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        // 2. Prefetch pos = 0 into stage 0.
        bool inBusy[2] = {false, false};
        IssueRowInputs(0, rowBase, 0, chStart, tileLen, gStart, gCount, xCopyAligned);

        for (uint32_t pos = 0; pos < rowsInBlock; ++pos) {
            const uint32_t s = pos & 1U;
            const uint32_t nextS = s ^ 1U;
            const uint32_t row = rowBase + pos;
            const uint32_t currSlot = pos % effTaps_;
            const uint32_t maxTap = (pos + 1 < effTaps_) ? (pos + 1) : effTaps_;

            // Prefetch pos + 1 into nextS BEFORE running PIPE_V on pos!
            if (pos + 1 < rowsInBlock) {
                if (inBusy[nextS]) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[nextS]);
                    inBusy[nextS] = false;
                }
                IssueRowInputs(nextS, row + 1, pos + 1, chStart, tileLen, gStart, gCount, xCopyAligned);
            }

            // Wait for current row's x + all delta taps.
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evInMte2V_[s]);

            // Upcast x[row] into ubXRing_[currSlot] and all delta taps into ubDeltaFp32_.
            if constexpr (std::is_same_v<ElementT, float>) {
                const uint32_t copyAlignedLen = ((tileLen + kFp32PerBlk - 1) / kFp32PerBlk) * kFp32PerBlk;
                AscendC::DataCopy(ubXRing_[currSlot], ubXIn_[s], copyAlignedLen);
                const uint32_t gAligned = ((gCount + kFp32PerBlk - 1) / kFp32PerBlk) * kFp32PerBlk;
                for (uint32_t tap = 0; tap < maxTap; ++tap) {
                    AscendC::DataCopy(
                        ubDeltaFp32_[tap * kGroupedConvMaxDeltaSlot],
                        ubDeltaIn_[s][tap * kGroupedConvMaxDeltaSlot],
                        gAligned);
                }
            } else {
                AscendC::Cast(ubXRing_[currSlot], ubXIn_[s], AscendC::RoundMode::CAST_NONE, tileLen);
                for (uint32_t tap = 0; tap < maxTap; ++tap) {
                    AscendC::Cast(
                        ubDeltaFp32_[tap * kGroupedConvMaxDeltaSlot],
                        ubDeltaIn_[s][tap * kGroupedConvMaxDeltaSlot],
                        AscendC::RoundMode::CAST_NONE,
                        gCount);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[s]);
            inBusy[s] = true;

            // Tap 0: acc = (base[0] + delta[row, 0]) * x[row]
            ExpandDeltaBrcb(ubDeltaFp32_[0], gCount);
            AscendC::Add(ubCoeffFp32_, ubBaseCache_[0], ubDeltaExp_, tileLen);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubAccFp32_, ubCoeffFp32_, ubXRing_[currSlot], tileLen);
            AscendC::PipeBarrier<PIPE_V>();

            // Causal taps 1 .. maxTap - 1 using fused MulAddDst (acc += coeff * x[row - tap]).
            for (uint32_t tap = 1; tap < maxTap; ++tap) {
                const uint32_t xSlot = (pos - tap) % effTaps_;
                ExpandDeltaBrcb(ubDeltaFp32_[tap * kGroupedConvMaxDeltaSlot], gCount);
                AscendC::Add(ubCoeffFp32_, ubBaseCache_[tap], ubDeltaExp_, tileLen);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst<float, float>(
                    ubAccFp32_, ubCoeffFp32_, ubXRing_[xSlot], static_cast<int32_t>(tileLen));
                AscendC::PipeBarrier<PIPE_V>();
            }

            StoreOutputAsync(row, chStart, tileLen, outCopyAligned);
        }

        for (uint32_t s = 0; s < 2; ++s) {
            if (inBusy[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[s]);
            }
        }
    }

    CATLASS_DEVICE
    void LoadToFp32Generic(
        AscendC::LocalTensor<float> const &dstFp32,
        AscendC::GlobalTensor<ElementT> const &srcGm,
        uint64_t offset,
        uint32_t count)
    {
        Catlass::layout::VectorLayout vecLayout(count);
        if constexpr (std::is_same_v<ElementT, float>) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[0]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[0]);
            copyGm2Ub_(dstFp32, srcGm[offset], vecLayout, vecLayout);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evInMte2V_[0]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evInMte2V_[0]);
        } else {
            copyGm2Ub_(ubXIn_[0], srcGm[offset], vecLayout, vecLayout);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evInMte2V_[0]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evInMte2V_[0]);
            AscendC::Cast(dstFp32, ubXIn_[0], AscendC::RoundMode::CAST_NONE, count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[0]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[0]);
        }
    }

    CATLASS_DEVICE
    void LoadAndExpandDeltaGeneric(uint32_t row, uint32_t tap, uint32_t chStart, uint32_t tileLen)
    {
        const uint32_t gStart = chStart / groupSize_;
        const uint32_t gEnd = (chStart + tileLen - 1) / groupSize_;
        const uint32_t gCount = gEnd - gStart + 1;
        const uint64_t deltaOff = static_cast<uint64_t>(row) * deltaStrideRow_ +
                                  static_cast<uint64_t>(tap) * deltaStrideTap_ +
                                  static_cast<uint64_t>(gStart);

        Catlass::layout::VectorLayout vecLayout(gCount);
        if constexpr (std::is_same_v<ElementT, float>) {
            copyGm2Ub_(ubDeltaFp32_, deltaGm_[deltaOff], vecLayout, vecLayout);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evInMte2V_[0]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evInMte2V_[0]);
        } else {
            copyGm2Ub_(ubDeltaIn_[0], deltaGm_[deltaOff], vecLayout, vecLayout);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evInMte2V_[0]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evInMte2V_[0]);
            AscendC::Cast(ubDeltaFp32_, ubDeltaIn_[0], AscendC::RoundMode::CAST_NONE, gCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[0]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[0]);
        }

        if ((groupSize_ % kFp32PerBlk == 0) &&
            (groupSize_ <= kGroupedConvMaxBrcbGroup) &&
            (chStart % groupSize_ == 0)) {
            ExpandDeltaBrcb(ubDeltaFp32_, gCount);
            if constexpr (std::is_same_v<ElementT, float>) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[0]);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evInVMte2_[0]);
            }
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(evVS_);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(evVS_);
            uint32_t c = 0;
            const uint32_t firstRem = groupSize_ - (chStart % groupSize_);
            for (uint32_t gi = 0; c < tileLen; ++gi) {
                const float val = ubDeltaFp32_.GetValue(gi);
                const uint32_t span = (gi == 0) ? firstRem : groupSize_;
                const uint32_t end = (c + span < tileLen) ? (c + span) : tileLen;
                for (; c < end; ++c) {
                    ubDeltaExp_.SetValue(c, val);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV_);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV_);
            if constexpr (std::is_same_v<ElementT, float>) {
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evSMte2_);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evSMte2_);
            }
        }
    }

    CATLASS_DEVICE
    void ProcessBlockCachedGeneric(uint32_t blkId, uint32_t chTile)
    {
        const uint32_t chStart = chTile * tileCh_;
        const uint32_t tileLen = (numChannels_ - chStart < tileCh_) ? (numChannels_ - chStart) : tileCh_;
        const uint32_t rowBase = blkId * blockSize_;
        const uint32_t rowsInBlock = (numRows_ - rowBase < blockSize_) ? (numRows_ - rowBase) : blockSize_;
        const bool outCopyAligned = outAligned_ && ((chStart % kElemPerBlk) == 0) && ((tileLen % kElemPerBlk) == 0);

        for (uint32_t tap = 0; tap < effTaps_; ++tap) {
            LoadToFp32Generic(ubBaseCache_[tap], baseGm_, static_cast<uint64_t>(tap) * baseStrideTap_ + chStart, tileLen);
        }

        for (uint32_t pos = 0; pos < rowsInBlock; ++pos) {
            const uint32_t row = rowBase + pos;
            const uint32_t currSlot = pos % effTaps_;
            LoadToFp32Generic(ubXRing_[currSlot], xGm_, static_cast<uint64_t>(row) * xStrideRow_ + chStart, tileLen);

            LoadAndExpandDeltaGeneric(row, 0, chStart, tileLen);
            AscendC::Add(ubCoeffFp32_, ubBaseCache_[0], ubDeltaExp_, tileLen);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(ubAccFp32_, ubCoeffFp32_, ubXRing_[currSlot], tileLen);
            AscendC::PipeBarrier<PIPE_V>();

            const uint32_t maxTap = (pos + 1 < effTaps_) ? (pos + 1) : effTaps_;
            for (uint32_t tap = 1; tap < maxTap; ++tap) {
                const uint32_t xSlot = (pos - tap) % effTaps_;
                LoadAndExpandDeltaGeneric(row, tap, chStart, tileLen);
                AscendC::Add(ubCoeffFp32_, ubBaseCache_[tap], ubDeltaExp_, tileLen);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst<float, float>(
                    ubAccFp32_, ubCoeffFp32_, ubXRing_[xSlot], static_cast<int32_t>(tileLen));
                AscendC::PipeBarrier<PIPE_V>();
            }

            StoreOutputAsync(row, chStart, tileLen, outCopyAligned);
        }
    }

    CATLASS_DEVICE
    void ProcessSingleRow(uint32_t row, uint32_t chTile)
    {
        const uint32_t chStart = chTile * tileCh_;
        const uint32_t tileLen = (numChannels_ - chStart < tileCh_) ? (numChannels_ - chStart) : tileCh_;
        const uint32_t pos = row % blockSize_;
        const uint32_t maxTap = (pos + 1 < effTaps_) ? (pos + 1) : effTaps_;
        const bool outCopyAligned = outAligned_ && ((chStart % kElemPerBlk) == 0) && ((tileLen % kElemPerBlk) == 0);

        LoadToFp32Generic(ubBaseCache_[0], baseGm_, chStart, tileLen);
        LoadToFp32Generic(ubXRing_[0], xGm_, static_cast<uint64_t>(row) * xStrideRow_ + chStart, tileLen);
        LoadAndExpandDeltaGeneric(row, 0, chStart, tileLen);
        AscendC::Add(ubCoeffFp32_, ubBaseCache_[0], ubDeltaExp_, tileLen);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(ubAccFp32_, ubCoeffFp32_, ubXRing_[0], tileLen);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t tap = 1; tap < maxTap; ++tap) {
            const uint64_t baseOff = static_cast<uint64_t>(tap) * baseStrideTap_ + chStart;
            const uint64_t xOff = static_cast<uint64_t>(row - tap) * xStrideRow_ + chStart;
            LoadToFp32Generic(ubBaseCache_[0], baseGm_, baseOff, tileLen);
            LoadToFp32Generic(ubXRing_[0], xGm_, xOff, tileLen);
            LoadAndExpandDeltaGeneric(row, tap, chStart, tileLen);
            AscendC::Add(ubCoeffFp32_, ubBaseCache_[0], ubDeltaExp_, tileLen);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::MulAddDst<float, float>(
                ubAccFp32_, ubCoeffFp32_, ubXRing_[0], static_cast<int32_t>(tileLen));
            AscendC::PipeBarrier<PIPE_V>();
        }

        StoreOutputAsync(row, chStart, tileLen, outCopyAligned);
    }

private:
    CopyGm2UbVec copyGm2Ub_;
    CopyUb2GmVec copyUb2Gm_;

    AscendC::GlobalTensor<ElementT> xGm_;
    AscendC::GlobalTensor<ElementT> deltaGm_;
    AscendC::GlobalTensor<ElementT> baseGm_;
    AscendC::GlobalTensor<ElementT> outGm_;

    AscendC::LocalTensor<float> ubBaseCache_[kGroupedConvMaxCachedTaps];
    AscendC::LocalTensor<float> ubXRing_[kGroupedConvMaxCachedTaps];
    AscendC::LocalTensor<ElementT> ubXIn_[2];
    AscendC::LocalTensor<ElementT> ubDeltaIn_[2];
    AscendC::LocalTensor<float> ubDeltaFp32_;
    AscendC::LocalTensor<float> ubDeltaExp_;
    AscendC::LocalTensor<float> ubCoeffFp32_;
    AscendC::LocalTensor<float> ubAccFp32_;
    AscendC::LocalTensor<ElementT> ubOutRaw_[2];
    AscendC::LocalTensor<float> ubOutFp32_[2];

    uint64_t xStrideRow_{0};
    uint64_t deltaStrideRow_{0};
    uint64_t deltaStrideTap_{0};
    uint64_t baseStrideTap_{0};
    uint64_t outStrideRow_{0};
    uint32_t numRows_{0};
    uint32_t numChannels_{0};
    uint32_t blockSize_{0};
    uint32_t groupSize_{0};
    uint32_t taps_{0};
    uint32_t effTaps_{0};
    uint32_t tileCh_{kGroupedConvSmallTileCh};
    bool xAligned_{false};
    bool baseAligned_{false};
    bool outAligned_{false};

    uint32_t outStage_{0};
    bool outBusy_[2]{false, false};

    int32_t evInMte2V_[2]{0, 0};
    int32_t evInVMte2_[2]{0, 0};
    int32_t evOutVMte3_[2]{0, 0};
    int32_t evOutMte3V_[2]{0, 0};
    int32_t evVS_{0};
    int32_t evSV_{0};
    int32_t evSMte2_{0};
};

}  // namespace

#define DFLASH2_GROUPED_CONV_ENTRY(SUFFIX, TYPE)                                                            \
    extern "C" __global__ __aicore__ void dflash2_grouped_conv_##SUFFIX(                                    \
        __gm__ void* x, __gm__ void* delta, __gm__ void* base, __gm__ void* out,                            \
        uint64_t xStrideRow, uint64_t deltaStrideRow, uint64_t deltaStrideTap, uint64_t baseStrideTap,      \
        uint64_t outStrideRow, uint32_t numRows, uint32_t numChannels, uint32_t blockSize,                  \
        uint32_t groupSize, uint32_t taps, uint32_t useBlockCache, uint32_t tileCh)                         \
    {                                                                                                       \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                                     \
        Catlass::Arch::Resource<ArchTag> resource;                                                          \
        DFlash2GroupedConvKernel<TYPE> kernel(resource);                                                    \
        kernel.Process(                                                                                     \
            x, delta, base, out, xStrideRow, deltaStrideRow, deltaStrideTap, baseStrideTap, outStrideRow,   \
            numRows, numChannels, blockSize, groupSize, taps, useBlockCache, tileCh);                       \
    }

DFLASH2_GROUPED_CONV_ENTRY(half, half)
DFLASH2_GROUPED_CONV_ENTRY(float, float)
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
DFLASH2_GROUPED_CONV_ENTRY(bfloat16_t, bfloat16_t)
#endif

namespace vllm_ascend {

extern void dflash2_grouped_conv_impl(
    AscendType type,
    void *stream,
    uint32_t aivNum,
    void *x,
    void *delta,
    void *base,
    void *out,
    uint64_t xStrideRow,
    uint64_t deltaStrideRow,
    uint64_t deltaStrideTap,
    uint64_t baseStrideTap,
    uint64_t outStrideRow,
    uint32_t numRows,
    uint32_t numChannels,
    uint32_t blockSize,
    uint32_t groupSize,
    uint32_t taps)
{
    if (numRows == 0 || numChannels == 0 || taps == 0 || blockSize == 0 || groupSize == 0) {
        return;
    }

    const uint32_t effTaps = (taps < blockSize) ? taps : blockSize;
    const uint32_t numBlocks = (numRows + blockSize - 1) / blockSize;

    // Choose 1024-channel tile when block-cached mode already fills all AIV cores,
    // otherwise 512-channel tile to keep all cores busy at small batches.
    const uint32_t chTilesLarge = (numChannels + kGroupedConvMaxTileCh - 1) / kGroupedConvMaxTileCh;
    const uint32_t chTilesSmall = (numChannels + kGroupedConvSmallTileCh - 1) / kGroupedConvSmallTileCh;
    const bool canBlockLarge =
        (effTaps <= kGroupedConvMaxCachedTaps) && (numBlocks * chTilesLarge >= aivNum);
    const bool canBlockSmall =
        (effTaps <= kGroupedConvMaxCachedTaps) && (numBlocks * chTilesSmall >= aivNum);

    uint32_t tileCh = kGroupedConvSmallTileCh;
    uint32_t useBlockCache = 0;
    uint32_t totalTasks = numRows * chTilesSmall;
    if (canBlockLarge) {
        tileCh = kGroupedConvMaxTileCh;
        useBlockCache = 1;
        totalTasks = numBlocks * chTilesLarge;
    } else if (canBlockSmall) {
        tileCh = kGroupedConvSmallTileCh;
        useBlockCache = 1;
        totalTasks = numBlocks * chTilesSmall;
    } else if (numRows * chTilesLarge >= aivNum) {
        tileCh = kGroupedConvMaxTileCh;
        totalTasks = numRows * chTilesLarge;
    }

    const uint32_t blockDim = (totalTasks < aivNum) ? totalTasks : aivNum;

    if (type == AscendType::FP16) {
        dflash2_grouped_conv_half<<<blockDim, nullptr, stream>>>(
            x, delta, base, out, xStrideRow, deltaStrideRow, deltaStrideTap, baseStrideTap, outStrideRow,
            numRows, numChannels, blockSize, groupSize, taps, useBlockCache, tileCh);
    } else if (type == AscendType::BF16) {
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
        dflash2_grouped_conv_bfloat16_t<<<blockDim, nullptr, stream>>>(
            x, delta, base, out, xStrideRow, deltaStrideRow, deltaStrideTap, baseStrideTap, outStrideRow,
            numRows, numChannels, blockSize, groupSize, taps, useBlockCache, tileCh);
#endif
    } else if (type == AscendType::FP32) {
        dflash2_grouped_conv_float<<<blockDim, nullptr, stream>>>(
            x, delta, base, out, xStrideRow, deltaStrideRow, deltaStrideTap, baseStrideTap, outStrideRow,
            numRows, numChannels, blockSize, groupSize, taps, useBlockCache, tileCh);
    }
}

}  // namespace vllm_ascend
