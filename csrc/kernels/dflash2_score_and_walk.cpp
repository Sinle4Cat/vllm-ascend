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

// Fused DFlash2 CandidateSelector score + sequential path walk (Atlas A2 / A3 Pure-AIV V2).
// Exploits the key algorithmic structure of DFlash2 sequential path walk:
// at each step s = 0..L-1, only the SINGLE realized predecessor token (anchor at s=0,
// chosen token_{s-1} at s>0) contributes to the score row of length K.
// Eliminates:
//   - (K - 1) / K = 93.75% redundant predecessor gathers and dot products (at K=16)
//   - [B, L, K, K] intermediate HBM tensor allocation, write, and read
//   - Separate _selector_walk_kernel Triton launch
//   - All compute/gathers on padded ACLGraph request slots (req_state < 0)
// V2 fast-path optimizations (L <= 16, K <= 32 & 8-aligned, 0 < R <= 256 & 16-aligned):
//   - Bulk 1-DMA load of all L steps of hidden[req] and unary[req] per request
//   - Issue step s's PIPE_V GEMV BEFORE prefetching step (s+1)'s K succ rows, hiding
//     scalar ID loads + MTE2 command issue behind PIPE_V execution
//   - Single bulk MTE3 write of realized_scores[req, 0..L-1, :] and draft_tokens[req, 0..L-1]
constexpr uint32_t kWalkKTile = 32;
constexpr uint32_t kWalkRTile = 256;
constexpr uint32_t kWalkBulkSteps = 16;
constexpr uint32_t kWalkMaxK = 256;
constexpr uint32_t kWalkTokChunk = 64;
constexpr uint32_t kWalkVecFp32 = 64;                           // 256 B = 1 vector repeat for FP32
constexpr uint32_t kWalkChunkElems = kWalkKTile * kWalkVecFp32; // 2048 floats (8 KiB)
constexpr uint32_t kWalkElemPerBlk = Catlass::BYTE_PER_BLK / sizeof(uint16_t);  // 16 for fp16/bf16
constexpr uint32_t kWalkFp32PerBlk = Catlass::BYTE_PER_BLK / sizeof(float);     // 8
constexpr uint32_t kWalkScoresOutElems = kWalkBulkSteps * kWalkKTile;           // 512 floats (>= kWalkMaxK)
constexpr int64_t kDraftNoiseSalt = (1LL << 30);

// Static UB byte offsets (all 32-byte aligned, total = 97.25 KiB <= 192 KiB AtlasA2::UB_SIZE).
constexpr uint32_t kWalkUbSuccChunk = 0;
constexpr uint32_t kWalkSizeSuccChunk = kWalkKTile * kWalkRTile * sizeof(float);             // 32 KiB
constexpr uint32_t kWalkUbSuccRaw0 = kWalkUbSuccChunk + kWalkSizeSuccChunk;
constexpr uint32_t kWalkSizeSuccRaw = kWalkKTile * kWalkRTile * sizeof(uint16_t);            // 16 KiB
constexpr uint32_t kWalkUbSuccRaw1 = kWalkUbSuccRaw0 + kWalkSizeSuccRaw;                     // 16 KiB
constexpr uint32_t kWalkUbAcc = kWalkUbSuccRaw1 + kWalkSizeSuccRaw;
constexpr uint32_t kWalkSizeAcc = kWalkChunkElems * sizeof(float);                           // 8 KiB
constexpr uint32_t kWalkUbHiddenBulk = kWalkUbAcc + kWalkSizeAcc;
constexpr uint32_t kWalkSizeHiddenBulk = kWalkBulkSteps * kWalkRTile * sizeof(uint16_t);     // 8 KiB
constexpr uint32_t kWalkUbUnaryBulkRaw = kWalkUbHiddenBulk + kWalkSizeHiddenBulk;
constexpr uint32_t kWalkSizeUnaryBulk = kWalkBulkSteps * kWalkKTile * sizeof(float);         // 2 KiB
constexpr uint32_t kWalkUbUnaryBulkFp32 = kWalkUbUnaryBulkRaw + kWalkSizeUnaryBulk;          // 2 KiB
constexpr uint32_t kWalkUbPredRaw = kWalkUbUnaryBulkFp32 + kWalkSizeUnaryBulk;
constexpr uint32_t kWalkSizePredRaw = kWalkRTile * sizeof(uint16_t);                         // 512 B
constexpr uint32_t kWalkUbPredFp32 = kWalkUbPredRaw + kWalkSizePredRaw;
constexpr uint32_t kWalkSizePredFp32 = kWalkRTile * sizeof(float);                           // 1 KiB
constexpr uint32_t kWalkUbWeightedRaw = kWalkUbPredFp32 + kWalkSizePredFp32;
constexpr uint32_t kWalkSizeWeightedRaw = kWalkRTile * sizeof(uint16_t);                     // 512 B
constexpr uint32_t kWalkUbHiddenFp32 = kWalkUbWeightedRaw + kWalkSizeWeightedRaw;
constexpr uint32_t kWalkSizeHiddenFp32 = kWalkRTile * sizeof(float);                         // 1 KiB
constexpr uint32_t kWalkUbDots = kWalkUbHiddenFp32 + kWalkSizeHiddenFp32;
constexpr uint32_t kWalkSizeDots = kWalkKTile * sizeof(float);                               // 128 B
constexpr uint32_t kWalkUbRowSum = kWalkUbDots + kWalkSizeDots;
constexpr uint32_t kWalkSizeRowSum = kWalkKTile * sizeof(float);                             // 128 B
constexpr uint32_t kWalkUbScoresOut0 = kWalkUbRowSum + kWalkSizeRowSum;
constexpr uint32_t kWalkSizeScoresOut = kWalkScoresOutElems * sizeof(float);                 // 2 KiB
constexpr uint32_t kWalkUbScoresOut1 = kWalkUbScoresOut0 + kWalkSizeScoresOut;               // 2 KiB
constexpr uint32_t kWalkUbChoiceScores = kWalkUbScoresOut1 + kWalkSizeScoresOut;
constexpr uint32_t kWalkSizeChoiceScores = kWalkMaxK * sizeof(float);                        // 1 KiB
constexpr uint32_t kWalkUbGumbelTmp1 = kWalkUbChoiceScores + kWalkSizeChoiceScores;
constexpr uint32_t kWalkSizeGumbel = kWalkMaxK * sizeof(float);                              // 1 KiB
constexpr uint32_t kWalkUbGumbelTmp2 = kWalkUbGumbelTmp1 + kWalkSizeGumbel;                  // 1 KiB
constexpr uint32_t kWalkUbGumbelNoise = kWalkUbGumbelTmp2 + kWalkSizeGumbel;                 // 1 KiB
constexpr uint32_t kWalkUbTokensOut = kWalkUbGumbelNoise + kWalkSizeGumbel;
constexpr uint32_t kWalkSizeTokensOut = kWalkTokChunk * sizeof(int64_t);                     // 512 B
constexpr uint32_t kWalkUbTotalBytes = kWalkUbTokensOut + kWalkSizeTokensOut;

static_assert(kWalkUbTotalBytes <= ArchTag::UB_SIZE, "DFlash2ScoreAndWalk UB layout exceeds AtlasA2 UB_SIZE");

enum WalkUnaryDtypeTag : uint32_t {
    kWalkUnaryFp32 = 0,
    kWalkUnaryFp16 = 1,
    kWalkUnaryBf16 = 2,
};

CATLASS_DEVICE
uint32_t Murmur3Rotl32(uint32_t value, uint32_t shift)
{
    return (value << shift) | (value >> (32U - shift));
}

CATLASS_DEVICE
uint32_t Murmur3Mix(uint32_t h, uint32_t key)
{
    key *= 0xCC9E2D51U;
    key = Murmur3Rotl32(key, 15U);
    key *= 0x1B873593U;
    h ^= key;
    h = Murmur3Rotl32(h, 13U);
    return h * 5U + 0xE6546B64U;
}

CATLASS_DEVICE
uint32_t Murmur3Fmix32(uint32_t h)
{
    h ^= h >> 16U;
    h *= 0x85EBCA6BU;
    h ^= h >> 13U;
    h *= 0xC2B2AE35U;
    return h ^ (h >> 16U);
}

// Bit-exact port of vllm.v1.worker.gpu.sample.gumbel.murmur3_uniform32.
CATLASS_DEVICE
float Murmur3Uniform32(int64_t seed, int64_t pos, uint32_t offset)
{
    uint64_t useed = static_cast<uint64_t>(seed);
    uint64_t upos = static_cast<uint64_t>(pos);
    uint32_t h = 0U;
    h = Murmur3Mix(h, static_cast<uint32_t>(useed & 0xFFFFFFFFULL));
    h = Murmur3Mix(h, static_cast<uint32_t>((useed >> 32U) & 0xFFFFFFFFULL));
    h = Murmur3Mix(h, static_cast<uint32_t>(upos & 0xFFFFFFFFULL));
    h = Murmur3Mix(h, offset);
    uint32_t random32 = Murmur3Fmix32(h ^ 16U);
    int32_t hi16 = static_cast<int32_t>(random32 >> 16U);
    int32_t lo16 = static_cast<int32_t>(random32 & 0xFFFFU);
    return static_cast<float>(hi16) * 1.52587890625e-05f +
           (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
}

template <typename ElementT>
class DFlash2ScoreAndWalkKernel {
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
    using CopyUb2GmFp32 = Catlass::Epilogue::Tile::CopyUb2Gm<
        ArchTag, Catlass::Gemm::GemmType<float, Catlass::layout::VectorLayout>>;
    using CopyUb2GmI64 = Catlass::Epilogue::Tile::CopyUb2Gm<
        ArchTag, Catlass::Gemm::GemmType<int64_t, Catlass::layout::VectorLayout>>;

    CATLASS_DEVICE
    explicit DFlash2ScoreAndWalkKernel(Catlass::Arch::Resource<ArchTag> &resource)
        : ubSuccChunk_(resource.ubBuf.template GetBufferByByte<float>(kWalkUbSuccChunk)),
          ubAcc_(resource.ubBuf.template GetBufferByByte<float>(kWalkUbAcc)),
          ubHiddenBulk_(resource.ubBuf.template GetBufferByByte<ElementT>(kWalkUbHiddenBulk)),
          ubUnaryBulkFp32Raw_(resource.ubBuf.template GetBufferByByte<float>(kWalkUbUnaryBulkRaw)),
          ubUnaryBulkHalfRaw_(resource.ubBuf.template GetBufferByByte<half>(kWalkUbUnaryBulkRaw)),
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
          ubUnaryBulkBf16Raw_(resource.ubBuf.template GetBufferByByte<bfloat16_t>(kWalkUbUnaryBulkRaw)),
#endif
          ubUnaryBulkFp32_(resource.ubBuf.template GetBufferByByte<float>(kWalkUbUnaryBulkFp32)),
          ubPredRaw_(resource.ubBuf.template GetBufferByByte<ElementT>(kWalkUbPredRaw)),
          ubPredFp32_(resource.ubBuf.template GetBufferByByte<float>(kWalkUbPredFp32)),
          ubWeightedRaw_(resource.ubBuf.template GetBufferByByte<ElementT>(kWalkUbWeightedRaw)),
          ubHiddenFp32_(resource.ubBuf.template GetBufferByByte<float>(kWalkUbHiddenFp32)),
          ubDots_(resource.ubBuf.template GetBufferByByte<float>(kWalkUbDots)),
          ubRowSum_(resource.ubBuf.template GetBufferByByte<float>(kWalkUbRowSum)),
          ubChoiceScores_(resource.ubBuf.template GetBufferByByte<float>(kWalkUbChoiceScores)),
          ubGumbelTmp1_(resource.ubBuf.template GetBufferByByte<float>(kWalkUbGumbelTmp1)),
          ubGumbelTmp2_(resource.ubBuf.template GetBufferByByte<float>(kWalkUbGumbelTmp2)),
          ubGumbelNoise_(resource.ubBuf.template GetBufferByByte<float>(kWalkUbGumbelNoise)),
          ubTokensOut_(resource.ubBuf.template GetBufferByByte<int64_t>(kWalkUbTokensOut))
    {
        ubSuccRaw_[0] = resource.ubBuf.template GetBufferByByte<ElementT>(kWalkUbSuccRaw0);
        ubSuccRaw_[1] = resource.ubBuf.template GetBufferByByte<ElementT>(kWalkUbSuccRaw1);
        ubScoresOut_[0] = resource.ubBuf.template GetBufferByByte<float>(kWalkUbScoresOut0);
        ubScoresOut_[1] = resource.ubBuf.template GetBufferByByte<float>(kWalkUbScoresOut1);
    }

    CATLASS_DEVICE
    void Process(
        __gm__ void* predTablePtr,
        __gm__ void* succTablePtr,
        __gm__ void* candIdsPtr,
        __gm__ void* unaryPtr,
        __gm__ void* hiddenPtr,
        __gm__ void* anchorPtr,
        __gm__ void* samplePosPtr,
        __gm__ void* reqStatePtr,
        __gm__ void* tempPtr,
        __gm__ void* seedsPtr,
        __gm__ void* draftTokensPtr,
        __gm__ void* realizedScoresPtr,
        uint64_t anchorStride,
        uint64_t vocabSize,
        uint32_t batch,
        uint32_t numSteps,
        uint32_t topK,
        uint32_t rank,
        uint32_t unaryDtypeTag,
        uint32_t candIsInt32,
        uint32_t anchorIsInt32,
        uint32_t samplePosIsInt32,
        uint32_t reqStateIsInt32,
        uint32_t sampleProbabilistic)
    {
        if (batch == 0 || numSteps == 0 || topK == 0 || topK > kWalkMaxK) {
            return;
        }

        predTableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementT*>(predTablePtr));
        succTableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementT*>(succTablePtr));
        hiddenGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementT*>(hiddenPtr));
        unaryFp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(unaryPtr));
        unaryHalfGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(unaryPtr));
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
        unaryBf16Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(unaryPtr));
#endif
        draftTokensGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(draftTokensPtr));
        realizedScoresGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(realizedScoresPtr));

        // Invalidate scalar L1 DCache once per kernel so ACLGraph replays never read stale
        // metadata/token IDs when buffer addresses remain fixed across steps.
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(draftTokensGm_);

        candI64Raw_ = reinterpret_cast<__gm__ int64_t*>(candIdsPtr);
        candI32Raw_ = reinterpret_cast<__gm__ int32_t*>(candIdsPtr);
        anchorI64Raw_ = reinterpret_cast<__gm__ int64_t*>(anchorPtr);
        anchorI32Raw_ = reinterpret_cast<__gm__ int32_t*>(anchorPtr);
        samplePosI64Raw_ = reinterpret_cast<__gm__ int64_t*>(samplePosPtr);
        samplePosI32Raw_ = reinterpret_cast<__gm__ int32_t*>(samplePosPtr);
        reqStateI64Raw_ = reinterpret_cast<__gm__ int64_t*>(reqStatePtr);
        reqStateI32Raw_ = reinterpret_cast<__gm__ int32_t*>(reqStatePtr);
        tempRaw_ = reinterpret_cast<__gm__ float*>(tempPtr);
        seedsRaw_ = reinterpret_cast<__gm__ int64_t*>(seedsPtr);

        anchorStride_ = anchorStride;
        vocabSize_ = vocabSize;
        batch_ = batch;
        numSteps_ = numSteps;
        topK_ = topK;
        rank_ = rank;
        unaryDtypeTag_ = unaryDtypeTag;
        candIsInt32_ = candIsInt32;
        anchorIsInt32_ = anchorIsInt32;
        samplePosIsInt32_ = samplePosIsInt32;
        reqStateIsInt32_ = reqStateIsInt32;
        sampleProbabilistic_ = sampleProbabilistic;

        auto *pipe = GetTPipePtr();
        evSuccMte2V_[0] = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
        evSuccMte2V_[1] = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
        evSuccVMte2_[0] = pipe->AllocEventID<AscendC::HardEvent::V_MTE2>();
        evSuccVMte2_[1] = pipe->AllocEventID<AscendC::HardEvent::V_MTE2>();
        evBulkMte2V_ = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
        evBulkVMte2_ = pipe->AllocEventID<AscendC::HardEvent::V_MTE2>();
        evPredMte2V_ = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
        evPredVMte2_ = pipe->AllocEventID<AscendC::HardEvent::V_MTE2>();
        evOutVMte3_[0] = pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
        evOutVMte3_[1] = pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
        evOutMte3V_[0] = pipe->AllocEventID<AscendC::HardEvent::MTE3_V>();
        evOutMte3V_[1] = pipe->AllocEventID<AscendC::HardEvent::MTE3_V>();
        evChoiceVS_ = pipe->AllocEventID<AscendC::HardEvent::V_S>();
        evChoiceSV_ = pipe->AllocEventID<AscendC::HardEvent::S_V>();
        evTokSMte3_ = pipe->AllocEventID<AscendC::HardEvent::S_MTE3>();
        evTokMte3S_ = pipe->AllocEventID<AscendC::HardEvent::MTE3_S>();

        succBusy_[0] = false;
        succBusy_[1] = false;
        bulkBusy_ = false;
        predBusy_ = false;
        outBusy_[0] = false;
        outBusy_[1] = false;
        choiceBusy_ = false;
        tokBusy_ = false;
        reqOutStage_ = 0;

        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t blockNum = AscendC::GetBlockNum();
        const bool fastPath = (numSteps_ <= kWalkBulkSteps) &&
                              (topK_ <= kWalkKTile) && ((topK_ % kWalkFp32PerBlk) == 0) &&
                              (rank_ > 0) && (rank_ <= kWalkRTile) && ((rank_ % kWalkElemPerBlk) == 0);

        for (uint32_t req = blockIdx; req < batch_; req += blockNum) {
            const int64_t reqState = ReadReqStateRaw(static_cast<uint64_t>(req) * numSteps_);
            if (reqState < 0) {
                continue;
            }
            const float effTemp = (sampleProbabilistic_ != 0) ? tempRaw_[reqState] : 0.0f;
            const int64_t seed = (effTemp != 0.0f) ? seedsRaw_[reqState] : 0LL;
            const int64_t initPredTid = ReadAnchorIdRaw(req);

            if (fastPath) {
                ProcessRequestFast(req, initPredTid, effTemp, seed);
            } else {
                ProcessRequestGeneral(req, initPredTid, effTemp, seed);
            }
        }

        DrainAllBusyFlags();

        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evSuccMte2V_[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evSuccMte2V_[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evSuccVMte2_[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evSuccVMte2_[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evBulkMte2V_);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evBulkVMte2_);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evPredMte2V_);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evPredVMte2_);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evOutVMte3_[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evOutVMte3_[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evOutMte3V_[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evOutMte3V_[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_S>(evChoiceVS_);
        pipe->ReleaseEventID<AscendC::HardEvent::S_V>(evChoiceSV_);
        pipe->ReleaseEventID<AscendC::HardEvent::S_MTE3>(evTokSMte3_);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_S>(evTokMte3S_);
    }

private:
    CATLASS_DEVICE
    int64_t ClampTokenId(int64_t id) const
    {
        if (id < 0) {
            return 0;
        }
        const int64_t maxId = static_cast<int64_t>(vocabSize_ - 1ULL);
        return (id > maxId) ? maxId : id;
    }

    CATLASS_DEVICE
    int64_t ReadAnchorIdRaw(uint32_t reqIdx) const
    {
        const uint64_t off = static_cast<uint64_t>(reqIdx) * anchorStride_;
        const int64_t raw = (anchorIsInt32_ == 0)
            ? anchorI64Raw_[off]
            : static_cast<int64_t>(anchorI32Raw_[off]);
        return ClampTokenId(raw);
    }

    CATLASS_DEVICE
    int64_t ReadReqStateRaw(uint64_t flatIdx) const
    {
        return (reqStateIsInt32_ == 0)
            ? reqStateI64Raw_[flatIdx]
            : static_cast<int64_t>(reqStateI32Raw_[flatIdx]);
    }

    CATLASS_DEVICE
    int64_t ReadSamplePosRaw(uint64_t flatIdx) const
    {
        return (samplePosIsInt32_ == 0)
            ? samplePosI64Raw_[flatIdx]
            : static_cast<int64_t>(samplePosI32Raw_[flatIdx]);
    }

    CATLASS_DEVICE
    void ReadCandidateIdsRaw(uint64_t baseOff, uint32_t count, int64_t *dstRaw) const
    {
        if (candIsInt32_ == 0) {
            const __gm__ int64_t* src = candI64Raw_ + baseOff;
            for (uint32_t i = 0; i < count; ++i) {
                dstRaw[i] = src[i];
            }
        } else {
            const __gm__ int32_t* src = candI32Raw_ + baseOff;
            for (uint32_t i = 0; i < count; ++i) {
                dstRaw[i] = static_cast<int64_t>(src[i]);
            }
        }
    }

    CATLASS_DEVICE
    void DrainAllBusyFlags()
    {
        for (uint32_t s = 0; s < 2; ++s) {
            if (succBusy_[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evSuccVMte2_[s]);
                succBusy_[s] = false;
            }
            if (outBusy_[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evOutMte3V_[s]);
                outBusy_[s] = false;
            }
        }
        if (bulkBusy_) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evBulkVMte2_);
            bulkBusy_ = false;
        }
        if (predBusy_) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evPredVMte2_);
            predBusy_ = false;
        }
        if (choiceBusy_) {
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(evChoiceSV_);
            choiceBusy_ = false;
        }
        if (tokBusy_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evTokMte3S_);
            tokBusy_ = false;
        }
    }

    CATLASS_DEVICE
    void CopyElemRowGm2Ub(
        AscendC::LocalTensor<ElementT> const &dst,
        AscendC::GlobalTensor<ElementT> const &srcGm,
        uint64_t offset,
        uint32_t count)
    {
        if ((count % kWalkElemPerBlk) == 0 && (offset % kWalkElemPerBlk) == 0) {
            AscendC::DataCopy(dst, srcGm[offset], count);
        } else {
            Catlass::layout::VectorLayout vecLayout(count);
            copyGm2UbElem_(dst, srcGm[offset], vecLayout, vecLayout);
        }
    }

    CATLASS_DEVICE
    void IssuePredLoad(int64_t predTid, uint32_t rStart, uint32_t rLen)
    {
        if (predBusy_) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evPredVMte2_);
            predBusy_ = false;
        }
        const uint64_t predOff = static_cast<uint64_t>(predTid) * rank_ + rStart;
        CopyElemRowGm2Ub(ubPredRaw_, predTableGm_, predOff, rLen);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evPredMte2V_);
    }

    CATLASS_DEVICE
    void IssueUnaryBulkLoad(uint64_t uOff, uint32_t count)
    {
        Catlass::layout::VectorLayout uLayout(count);
        if (unaryDtypeTag_ == kWalkUnaryFp32) {
            if ((count % kWalkFp32PerBlk) == 0 && (uOff % kWalkFp32PerBlk) == 0) {
                AscendC::DataCopy(ubUnaryBulkFp32Raw_, unaryFp32Gm_[uOff], count);
            } else {
                copyGm2UbFp32_(ubUnaryBulkFp32Raw_, unaryFp32Gm_[uOff], uLayout, uLayout);
            }
        } else if (unaryDtypeTag_ == kWalkUnaryFp16) {
            if ((count % kWalkElemPerBlk) == 0 && (uOff % kWalkElemPerBlk) == 0) {
                AscendC::DataCopy(ubUnaryBulkHalfRaw_, unaryHalfGm_[uOff], count);
            } else {
                copyGm2UbHalf_(ubUnaryBulkHalfRaw_, unaryHalfGm_[uOff], uLayout, uLayout);
            }
        } else {
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
            if ((count % kWalkElemPerBlk) == 0 && (uOff % kWalkElemPerBlk) == 0) {
                AscendC::DataCopy(ubUnaryBulkBf16Raw_, unaryBf16Gm_[uOff], count);
            } else {
                copyGm2UbBf16_(ubUnaryBulkBf16Raw_, unaryBf16Gm_[uOff], uLayout, uLayout);
            }
#endif
        }
    }

    CATLASS_DEVICE
    void CastUnaryBulkToFp32(uint32_t count)
    {
        if (unaryDtypeTag_ == kWalkUnaryFp32) {
            const uint32_t copyLen = ((count + kWalkFp32PerBlk - 1) / kWalkFp32PerBlk) * kWalkFp32PerBlk;
            AscendC::DataCopy(ubUnaryBulkFp32_, ubUnaryBulkFp32Raw_, copyLen);
        } else if (unaryDtypeTag_ == kWalkUnaryFp16) {
            AscendC::Cast(ubUnaryBulkFp32_, ubUnaryBulkHalfRaw_, AscendC::RoundMode::CAST_NONE, count);
        } else {
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
            AscendC::Cast(ubUnaryBulkFp32_, ubUnaryBulkBf16Raw_, AscendC::RoundMode::CAST_NONE, count);
#endif
        }
    }

    CATLASS_DEVICE
    void IssueSuccPrefetchFast(uint32_t stage, uint32_t req, uint32_t step, int64_t *candIdsOut)
    {
        if (succBusy_[stage]) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evSuccVMte2_[stage]);
            succBusy_[stage] = false;
        }
        const uint64_t candBase = (static_cast<uint64_t>(req) * numSteps_ + step) * topK_;
        ReadCandidateIdsRaw(candBase, topK_, candIdsOut);

        for (uint32_t c = 0; c < topK_; ++c) {
            const uint64_t succOff = static_cast<uint64_t>(ClampTokenId(candIdsOut[c])) * rank_;
            AscendC::DataCopy(ubSuccRaw_[stage][c * kWalkRTile], succTableGm_[succOff], rank_);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evSuccMte2V_[stage]);
    }

    // Cast ubSuccRaw_[stage] [cLen, rLen] -> chunk-major ubSuccChunk_ [numChunks, cLen, 64]
    CATLASS_DEVICE
    void CastSuccToChunks(uint32_t stage, uint32_t cLen, uint32_t rLen)
    {
        const uint32_t numChunks = (rLen + kWalkVecFp32 - 1) / kWalkVecFp32;
        const AscendC::UnaryRepeatParams succUpParams(
            1, 1, 8, static_cast<uint8_t>(kWalkRTile / kWalkElemPerBlk));
        for (uint32_t ch = 0; ch < numChunks; ++ch) {
            const uint32_t chOff = ch * kWalkVecFp32;
            const uint32_t chLen = (rLen - chOff < kWalkVecFp32) ? (rLen - chOff) : kWalkVecFp32;
            AscendC::Cast(
                ubSuccChunk_[ch * kWalkChunkElems],
                ubSuccRaw_[stage][chOff],
                AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(chLen),
                static_cast<uint8_t>(cLen),
                succUpParams);
        }
    }

    // Vectorized [1, rLen] x [cLen, rLen]^T -> ubDots_[0..cLen-1] (or accumulate into ubDots_)
    CATLASS_DEVICE
    void ComputeSinglePredDots(uint32_t cLen, uint32_t rLen, bool accumulate)
    {
        const uint32_t numChunks = (rLen + kWalkVecFp32 - 1) / kWalkVecFp32;
        const uint32_t ch0Len = (rLen < kWalkVecFp32) ? rLen : kWalkVecFp32;
        const AscendC::BinaryRepeatParams dotParams(1, 1, 1, 8, 0, 8);

        AscendC::Mul(
            ubAcc_,
            ubPredFp32_[0],
            ubSuccChunk_[0],
            static_cast<uint64_t>(ch0Len),
            static_cast<uint8_t>(cLen),
            dotParams);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t ch = 1; ch < numChunks; ++ch) {
            const uint32_t chOff = ch * kWalkVecFp32;
            const uint32_t chLen = (rLen - chOff < kWalkVecFp32) ? (rLen - chOff) : kWalkVecFp32;
            AscendC::MulAddDst<float, float>(
                ubAcc_,
                ubPredFp32_[chOff],
                ubSuccChunk_[ch * kWalkChunkElems],
                static_cast<uint64_t>(chLen),
                static_cast<uint8_t>(cLen),
                dotParams);
            AscendC::PipeBarrier<PIPE_V>();
        }

        if (!accumulate) {
            AscendC::WholeReduceSum(
                ubDots_, ubAcc_, static_cast<int32_t>(ch0Len), static_cast<int32_t>(cLen), 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::WholeReduceSum(
                ubRowSum_, ubAcc_, static_cast<int32_t>(ch0Len), static_cast<int32_t>(cLen), 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubDots_, ubDots_, ubRowSum_, cLen);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    CATLASS_DEVICE
    void StoreScoresBlock(
        uint64_t dstOff,
        uint32_t count,
        AscendC::LocalTensor<float> const &src)
    {
        if ((count % kWalkFp32PerBlk) == 0 && (dstOff % kWalkFp32PerBlk) == 0) {
            AscendC::DataCopy(realizedScoresGm_[dstOff], src, count);
        } else {
            Catlass::layout::VectorLayout outLayout(count);
            copyUb2GmFp32_(realizedScoresGm_[dstOff], src, outLayout, outLayout);
        }
    }

    CATLASS_DEVICE
    void FlushTokensChunk(uint32_t req, uint32_t chunkStart, uint32_t chunkLen)
    {
        if (chunkLen == 0) {
            return;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evTokSMte3_);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evTokSMte3_);
        const uint64_t dstOff = static_cast<uint64_t>(req) * numSteps_ + chunkStart;
        if ((chunkLen % 4U) == 0 && (dstOff % 4U) == 0) {
            AscendC::DataCopy(draftTokensGm_[dstOff], ubTokensOut_, chunkLen);
        } else {
            Catlass::layout::VectorLayout tokLayout(chunkLen);
            copyUb2GmI64_(draftTokensGm_[dstOff], ubTokensOut_, tokLayout, tokLayout);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evTokMte3S_);
        tokBusy_ = true;
    }

    // Given realized scores already sitting in ubChoiceScores_[0..topK_-1] (owned by PIPE_V,
    // NOT shared with MTE3), optionally add Gumbel noise and select argmax index on PIPE_S.
    // Leaves choiceBusy_ = true (S_V pending).
    CATLASS_DEVICE
    uint32_t SelectCandidateIndex(
        uint32_t req,
        uint32_t step,
        float effTemp,
        int64_t seed,
        int64_t const *candIds)
    {
        if (effTemp != 0.0f) {
            const uint64_t flat = static_cast<uint64_t>(req) * numSteps_ + step;
            const int64_t noisePos = ReadSamplePosRaw(flat) - 1LL + kDraftNoiseSalt;

            float uBuf[kWalkMaxK];
            for (uint32_t c = 0; c < topK_; ++c) {
                const float u = Murmur3Uniform32(seed, noisePos, static_cast<uint32_t>(candIds[c]));
                uBuf[c] = u;
                const float om = 1.0f - u;
                const float clampedOm = (om > 5.960464477539063e-08f) ? om : 5.960464477539063e-08f;
                ubGumbelTmp1_.SetValue(c, clampedOm);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(evChoiceSV_);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(evChoiceSV_);

            AscendC::Ln(ubGumbelTmp2_, ubGumbelTmp1_, topK_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_S>(evChoiceVS_);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(evChoiceVS_);

            for (uint32_t c = 0; c < topK_; ++c) {
                const float u = uBuf[c];
                float negLog1p;
                if (u < 0.25f) {
                    float poly = 1.0f / 8.0f;
                    poly = 1.0f / 7.0f + u * poly;
                    poly = 1.0f / 6.0f + u * poly;
                    poly = 1.0f / 5.0f + u * poly;
                    poly = 1.0f / 4.0f + u * poly;
                    poly = 1.0f / 3.0f + u * poly;
                    poly = 1.0f / 2.0f + u * poly;
                    poly = 1.0f + u * poly;
                    negLog1p = u * poly;
                } else {
                    negLog1p = -ubGumbelTmp2_.GetValue(c);
                }
                ubGumbelTmp1_.SetValue(c, negLog1p);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(evChoiceSV_);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(evChoiceSV_);

            AscendC::Ln(ubGumbelNoise_, ubGumbelTmp1_, topK_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(ubGumbelNoise_, ubGumbelNoise_, -1.0f, topK_);
            AscendC::Duplicate(ubGumbelTmp2_, effTemp, topK_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Div(ubChoiceScores_, ubChoiceScores_, ubGumbelTmp2_, topK_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(ubChoiceScores_, ubChoiceScores_, ubGumbelNoise_, topK_);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::SetFlag<AscendC::HardEvent::V_S>(evChoiceVS_);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(evChoiceVS_);

        uint32_t bestIdx = 0;
        if (effTemp == 0.0f) {
            float bestVal = 0.0f;
            bool hasBest = false;
            for (uint32_t c = 0; c < topK_; ++c) {
                const float v = ubChoiceScores_.GetValue(c);
                if (v != v) {
                    bestIdx = c;
                    break;
                }
                if (!hasBest || v > bestVal) {
                    bestVal = v;
                    bestIdx = c;
                    hasBest = true;
                }
            }
        } else {
            float bestVal = -3.402823466e+38f;
            bool hasNonNegInf = false;
            for (uint32_t c = 0; c < topK_; ++c) {
                const float v = ubChoiceScores_.GetValue(c);
                if (v != v) {
                    continue;
                }
                if (!hasNonNegInf) {
                    if (v > -3.402823466e+38f || (v == -3.402823466e+38f)) {
                        bestVal = v;
                        bestIdx = c;
                        hasNonNegInf = true;
                    }
                } else if (v > bestVal) {
                    bestVal = v;
                    bestIdx = c;
                }
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::S_V>(evChoiceSV_);
        choiceBusy_ = true;
        return bestIdx;
    }

    // V2 Ultra-fast path: L <= 16, K <= 32 (8-aligned), 0 < R <= 256 (16-aligned).
    // 1 bulk DMA load for all L hidden + unary rows, PIPE_V issued BEFORE step+1 succ prefetch,
    // and 1 bulk MTE3 write per request for realized_scores and draft_tokens.
    CATLASS_DEVICE
    void ProcessRequestFast(uint32_t req, int64_t prevTid, float effTemp, int64_t seed)
    {
        int64_t candIdsBuf[2][kWalkKTile];
        const uint32_t outS = reqOutStage_;
        const uint32_t totalUnaryElems = numSteps_ * topK_;
        const uint32_t totalHiddenElems = numSteps_ * rank_;
        const uint64_t reqPosBase = static_cast<uint64_t>(req) * numSteps_;

        // 1. Bulk-load all L steps of hidden & unary, plus step 0's pred & K succ rows.
        if (bulkBusy_) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evBulkVMte2_);
            bulkBusy_ = false;
        }
        AscendC::DataCopy(ubHiddenBulk_, hiddenGm_[reqPosBase * rank_], totalHiddenElems);
        IssueUnaryBulkLoad(reqPosBase * topK_, totalUnaryElems);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evBulkMte2V_);

        IssuePredLoad(prevTid, 0, rank_);
        IssueSuccPrefetchFast(0, req, 0, candIdsBuf[0]);

        // Wait bulk hidden+unary and upcast all L*K unary logits ONCE per request.
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evBulkMte2V_);
        CastUnaryBulkToFp32(totalUnaryElems);
        AscendC::PipeBarrier<PIPE_V>();

        if (outBusy_[outS]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evOutMte3V_[outS]);
            outBusy_[outS] = false;
        }
        if (tokBusy_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evTokMte3S_);
            tokBusy_ = false;
        }

        for (uint32_t step = 0; step < numSteps_; ++step) {
            const uint32_t s = step & 1U;
            const uint32_t nextS = s ^ 1U;
            const uint32_t unaryOff = step * topK_;

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evPredMte2V_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evSuccMte2V_[s]);

            if (choiceBusy_) {
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(evChoiceSV_);
                choiceBusy_ = false;
            }

            // Issue ALL PIPE_V work for `step` IMMEDIATELY before prefetching `step + 1`!
            AscendC::Cast(ubPredFp32_, ubPredRaw_, AscendC::RoundMode::CAST_NONE, rank_);
            AscendC::Cast(ubHiddenFp32_, ubHiddenBulk_[step * rank_], AscendC::RoundMode::CAST_NONE, rank_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evPredVMte2_);
            predBusy_ = true;

            AscendC::Mul(ubPredFp32_, ubPredFp32_, ubHiddenFp32_, rank_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubWeightedRaw_, ubPredFp32_, AscendC::RoundMode::CAST_RINT, rank_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ubPredFp32_, ubWeightedRaw_, AscendC::RoundMode::CAST_NONE, rank_);

            CastSuccToChunks(s, topK_, rank_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evSuccVMte2_[s]);
            succBusy_[s] = true;

            ComputeSinglePredDots(topK_, rank_, false);
            AscendC::Add(ubScoresOut_[outS][unaryOff], ubDots_, ubUnaryBulkFp32_[unaryOff], topK_);
            AscendC::Add(ubChoiceScores_, ubDots_, ubUnaryBulkFp32_[unaryOff], topK_);
            AscendC::PipeBarrier<PIPE_V>();

            // While PIPE_V executes `step` in hardware, PIPE_S prefetches `step + 1`'s K succ rows!
            if (step + 1 < numSteps_) {
                IssueSuccPrefetchFast(nextS, req, step + 1, candIdsBuf[nextS]);
            }

            const uint32_t bestIdx = SelectCandidateIndex(req, step, effTemp, seed, candIdsBuf[s]);
            const int64_t chosenTok = candIdsBuf[s][bestIdx];
            ubTokensOut_.SetValue(step, chosenTok);

            if (step + 1 < numSteps_) {
                prevTid = ClampTokenId(chosenTok);
                IssuePredLoad(prevTid, 0, rank_);
            }
        }

        // Release ubHiddenBulk_ / ubUnaryBulkRaw_ after last step's PIPE_V Cast finished.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evBulkVMte2_);
        bulkBusy_ = true;

        // Single bulk MTE3 write of all L*K realized scores and all L draft tokens.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evOutVMte3_[outS]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evOutVMte3_[outS]);
        StoreScoresBlock(reqPosBase * topK_, totalUnaryElems, ubScoresOut_[outS]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evOutMte3V_[outS]);
        outBusy_[outS] = true;
        reqOutStage_ ^= 1U;

        FlushTokensChunk(req, 0, numSteps_);
    }

    // General path: handles arbitrary L, R == 0, R > 256, non-aligned K/R, or 32 < K <= 256.
    CATLASS_DEVICE
    void ProcessRequestGeneral(uint32_t req, int64_t prevTid, float effTemp, int64_t seed)
    {
        int64_t candIdsAll[kWalkMaxK];
        uint32_t tokChunkStart = 0;
        uint32_t tokChunkPos = 0;

        for (uint32_t step = 0; step < numSteps_; ++step) {
            const uint64_t pos = static_cast<uint64_t>(req) * numSteps_ + step;
            const uint64_t candBase = pos * topK_;
            ReadCandidateIdsRaw(candBase, topK_, candIdsAll);

            const uint32_t outS = reqOutStage_;
            if (outBusy_[outS]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evOutMte3V_[outS]);
                outBusy_[outS] = false;
            }
            if (choiceBusy_) {
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(evChoiceSV_);
                choiceBusy_ = false;
            }

            for (uint32_t cStart = 0; cStart < topK_; cStart += kWalkKTile) {
                const uint32_t cLen = (topK_ - cStart < kWalkKTile) ? (topK_ - cStart) : kWalkKTile;

                if (rank_ == 0) {
                    if (bulkBusy_) {
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evBulkVMte2_);
                        bulkBusy_ = false;
                    }
                    IssueUnaryBulkLoad(candBase + cStart, cLen);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evBulkMte2V_);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evBulkMte2V_);
                    CastUnaryBulkToFp32(cLen);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evBulkVMte2_);
                    bulkBusy_ = true;

                    const uint32_t copyLen = ((cLen + kWalkFp32PerBlk - 1) / kWalkFp32PerBlk) * kWalkFp32PerBlk;
                    AscendC::DataCopy(ubScoresOut_[outS][cStart], ubUnaryBulkFp32_, copyLen);
                    AscendC::DataCopy(ubChoiceScores_[cStart], ubUnaryBulkFp32_, copyLen);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    for (uint32_t rStart = 0; rStart < rank_; rStart += kWalkRTile) {
                        const uint32_t rLen = (rank_ - rStart < kWalkRTile) ? (rank_ - rStart) : kWalkRTile;
                        if (bulkBusy_) {
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evBulkVMte2_);
                            bulkBusy_ = false;
                        }
                        if (succBusy_[0]) {
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evSuccVMte2_[0]);
                            succBusy_[0] = false;
                        }

                        IssuePredLoad(prevTid, rStart, rLen);
                        CopyElemRowGm2Ub(ubHiddenBulk_, hiddenGm_, pos * rank_ + rStart, rLen);
                        if (rStart == 0) {
                            IssueUnaryBulkLoad(candBase + cStart, cLen);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evBulkMte2V_);

                        for (uint32_t c = 0; c < cLen; ++c) {
                            const uint64_t succOff =
                                static_cast<uint64_t>(ClampTokenId(candIdsAll[cStart + c])) * rank_ + rStart;
                            CopyElemRowGm2Ub(ubSuccRaw_[0][c * kWalkRTile], succTableGm_, succOff, rLen);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evSuccMte2V_[0]);

                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evPredMte2V_);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evBulkMte2V_);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evSuccMte2V_[0]);

                        AscendC::Cast(ubPredFp32_, ubPredRaw_, AscendC::RoundMode::CAST_NONE, rLen);
                        AscendC::Cast(ubHiddenFp32_, ubHiddenBulk_, AscendC::RoundMode::CAST_NONE, rLen);
                        if (rStart == 0) {
                            CastUnaryBulkToFp32(cLen);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evPredVMte2_);
                        predBusy_ = true;
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evBulkVMte2_);
                        bulkBusy_ = true;

                        AscendC::Mul(ubPredFp32_, ubPredFp32_, ubHiddenFp32_, rLen);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(ubWeightedRaw_, ubPredFp32_, AscendC::RoundMode::CAST_RINT, rLen);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(ubPredFp32_, ubWeightedRaw_, AscendC::RoundMode::CAST_NONE, rLen);

                        CastSuccToChunks(0, cLen, rLen);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evSuccVMte2_[0]);
                        succBusy_[0] = true;

                        ComputeSinglePredDots(cLen, rLen, rStart > 0);
                    }

                    AscendC::Add(ubScoresOut_[outS][cStart], ubDots_, ubUnaryBulkFp32_, cLen);
                    AscendC::Add(ubChoiceScores_[cStart], ubDots_, ubUnaryBulkFp32_, cLen);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evOutVMte3_[outS]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evOutVMte3_[outS]);
            StoreScoresBlock(candBase, topK_, ubScoresOut_[outS]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evOutMte3V_[outS]);
            outBusy_[outS] = true;
            reqOutStage_ ^= 1U;

            const uint32_t bestIdx = SelectCandidateIndex(req, step, effTemp, seed, candIdsAll);
            const int64_t chosenTok = candIdsAll[bestIdx];

            if (tokBusy_) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evTokMte3S_);
                tokBusy_ = false;
            }
            ubTokensOut_.SetValue(tokChunkPos, chosenTok);
            ++tokChunkPos;
            if (tokChunkPos == kWalkTokChunk) {
                FlushTokensChunk(req, tokChunkStart, tokChunkPos);
                tokChunkStart += tokChunkPos;
                tokChunkPos = 0;
            }
            if (step + 1 < numSteps_) {
                prevTid = ClampTokenId(chosenTok);
            }
        }

        if (tokChunkPos > 0) {
            FlushTokensChunk(req, tokChunkStart, tokChunkPos);
        }
    }

    AscendC::GlobalTensor<ElementT> predTableGm_;
    AscendC::GlobalTensor<ElementT> succTableGm_;
    AscendC::GlobalTensor<ElementT> hiddenGm_;
    AscendC::GlobalTensor<float> unaryFp32Gm_;
    AscendC::GlobalTensor<half> unaryHalfGm_;
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    AscendC::GlobalTensor<bfloat16_t> unaryBf16Gm_;
#endif
    AscendC::GlobalTensor<int64_t> draftTokensGm_;
    AscendC::GlobalTensor<float> realizedScoresGm_;

    const __gm__ int64_t* candI64Raw_{nullptr};
    const __gm__ int32_t* candI32Raw_{nullptr};
    const __gm__ int64_t* anchorI64Raw_{nullptr};
    const __gm__ int32_t* anchorI32Raw_{nullptr};
    const __gm__ int64_t* samplePosI64Raw_{nullptr};
    const __gm__ int32_t* samplePosI32Raw_{nullptr};
    const __gm__ int64_t* reqStateI64Raw_{nullptr};
    const __gm__ int32_t* reqStateI32Raw_{nullptr};
    const __gm__ float* tempRaw_{nullptr};
    const __gm__ int64_t* seedsRaw_{nullptr};

    AscendC::LocalTensor<float> ubSuccChunk_;
    AscendC::LocalTensor<float> ubAcc_;
    AscendC::LocalTensor<ElementT> ubHiddenBulk_;
    AscendC::LocalTensor<float> ubUnaryBulkFp32Raw_;
    AscendC::LocalTensor<half> ubUnaryBulkHalfRaw_;
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    AscendC::LocalTensor<bfloat16_t> ubUnaryBulkBf16Raw_;
#endif
    AscendC::LocalTensor<float> ubUnaryBulkFp32_;
    AscendC::LocalTensor<ElementT> ubPredRaw_;
    AscendC::LocalTensor<float> ubPredFp32_;
    AscendC::LocalTensor<ElementT> ubWeightedRaw_;
    AscendC::LocalTensor<ElementT> ubSuccRaw_[2];
    AscendC::LocalTensor<float> ubHiddenFp32_;
    AscendC::LocalTensor<float> ubDots_;
    AscendC::LocalTensor<float> ubRowSum_;
    AscendC::LocalTensor<float> ubScoresOut_[2];
    AscendC::LocalTensor<float> ubChoiceScores_;
    AscendC::LocalTensor<float> ubGumbelTmp1_;
    AscendC::LocalTensor<float> ubGumbelTmp2_;
    AscendC::LocalTensor<float> ubGumbelNoise_;
    AscendC::LocalTensor<int64_t> ubTokensOut_;

    CopyGm2UbElem copyGm2UbElem_;
    CopyGm2UbFp32 copyGm2UbFp32_;
    CopyGm2UbHalf copyGm2UbHalf_;
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    CopyGm2UbBf16 copyGm2UbBf16_;
#endif
    CopyUb2GmFp32 copyUb2GmFp32_;
    CopyUb2GmI64 copyUb2GmI64_;

    int32_t evSuccMte2V_[2]{0, 0};
    int32_t evSuccVMte2_[2]{0, 0};
    int32_t evBulkMte2V_{0};
    int32_t evBulkVMte2_{0};
    int32_t evPredMte2V_{0};
    int32_t evPredVMte2_{0};
    int32_t evOutVMte3_[2]{0, 0};
    int32_t evOutMte3V_[2]{0, 0};
    int32_t evChoiceVS_{0};
    int32_t evChoiceSV_{0};
    int32_t evTokSMte3_{0};
    int32_t evTokMte3S_{0};

    bool succBusy_[2]{false, false};
    bool bulkBusy_{false};
    bool predBusy_{false};
    bool outBusy_[2]{false, false};
    bool choiceBusy_{false};
    bool tokBusy_{false};
    uint32_t reqOutStage_{0};

    uint64_t anchorStride_{1};
    uint64_t vocabSize_{0};
    uint32_t batch_{0};
    uint32_t numSteps_{0};
    uint32_t topK_{0};
    uint32_t rank_{0};
    uint32_t unaryDtypeTag_{0};
    uint32_t candIsInt32_{0};
    uint32_t anchorIsInt32_{0};
    uint32_t samplePosIsInt32_{0};
    uint32_t reqStateIsInt32_{0};
    uint32_t sampleProbabilistic_{0};
};

}  // namespace

#define DFLASH2_SCORE_AND_WALK_ENTRY(SUFFIX, TYPE)                                                            \
    extern "C" __global__ __aicore__ void dflash2_score_and_walk_##SUFFIX(                                    \
        __gm__ void* predTable, __gm__ void* succTable, __gm__ void* candIds, __gm__ void* unary,             \
        __gm__ void* hidden, __gm__ void* anchor, __gm__ void* samplePos, __gm__ void* reqState,              \
        __gm__ void* temperature, __gm__ void* seeds, __gm__ void* draftTokens, __gm__ void* realizedScores,  \
        uint64_t anchorStride, uint64_t vocabSize, uint32_t batch, uint32_t numSteps, uint32_t topK,          \
        uint32_t rank, uint32_t unaryDtypeTag, uint32_t candIsInt32, uint32_t anchorIsInt32,                  \
        uint32_t samplePosIsInt32, uint32_t reqStateIsInt32, uint32_t sampleProbabilistic)                    \
    {                                                                                                         \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                                       \
        Catlass::Arch::Resource<ArchTag> resource;                                                            \
        DFlash2ScoreAndWalkKernel<TYPE> kernel(resource);                                                     \
        kernel.Process(                                                                                       \
            predTable, succTable, candIds, unary, hidden, anchor, samplePos, reqState,                        \
            temperature, seeds, draftTokens, realizedScores, anchorStride, vocabSize,                         \
            batch, numSteps, topK, rank, unaryDtypeTag, candIsInt32, anchorIsInt32,                           \
            samplePosIsInt32, reqStateIsInt32, sampleProbabilistic);                                          \
    }

DFLASH2_SCORE_AND_WALK_ENTRY(half, half)
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
DFLASH2_SCORE_AND_WALK_ENTRY(bfloat16_t, bfloat16_t)
#endif

namespace vllm_ascend {

extern void dflash2_score_and_walk_impl(
    AscendType codebookType,
    void *stream,
    uint32_t aivNum,
    void *predTable,
    void *succTable,
    void *candIds,
    void *unary,
    void *hidden,
    void *anchor,
    void *samplePos,
    void *reqState,
    void *temperature,
    void *seeds,
    void *draftTokens,
    void *realizedScores,
    uint64_t anchorStride,
    uint64_t vocabSize,
    uint32_t batch,
    uint32_t numSteps,
    uint32_t topK,
    uint32_t rank,
    uint32_t unaryDtypeTag,
    uint32_t candIsInt32,
    uint32_t anchorIsInt32,
    uint32_t samplePosIsInt32,
    uint32_t reqStateIsInt32,
    uint32_t sampleProbabilistic)
{
    if (batch == 0 || numSteps == 0 || topK == 0 || aivNum == 0) {
        return;
    }
    uint32_t launchBlocks = (batch < aivNum) ? batch : aivNum;
    if (launchBlocks == 0) {
        launchBlocks = 1;
    }

    if (codebookType == AscendType::FP16) {
        dflash2_score_and_walk_half<<<launchBlocks, nullptr, stream>>>(
            predTable, succTable, candIds, unary, hidden, anchor,
            samplePos, reqState, temperature, seeds, draftTokens, realizedScores,
            anchorStride, vocabSize, batch, numSteps, topK, rank,
            unaryDtypeTag, candIsInt32, anchorIsInt32, samplePosIsInt32,
            reqStateIsInt32, sampleProbabilistic);
    }
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    else if (codebookType == AscendType::BF16) {
        dflash2_score_and_walk_bfloat16_t<<<launchBlocks, nullptr, stream>>>(
            predTable, succTable, candIds, unary, hidden, anchor,
            samplePos, reqState, temperature, seeds, draftTokens, realizedScores,
            anchorStride, vocabSize, batch, numSteps, topK, rank,
            unaryDtypeTag, candIsInt32, anchorIsInt32, samplePosIsInt32,
            reqStateIsInt32, sampleProbabilistic);
    }
#endif
}

}  // namespace vllm_ascend
