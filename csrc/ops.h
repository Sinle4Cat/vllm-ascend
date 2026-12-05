/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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

#pragma once

#include <optional>
#include <torch/library.h>

#include <vector>
#include "kernels/types.h"
#include "torch_npu/csrc/aten/common/from_blob.h"

namespace vllm_ascend {
  extern void bgmv_shrink_impl(
        AscendType type,
        void *stream,
        void *x,
        void *weight,
        void *indices,
        uint32_t indicesSize,
        void *y, 
        uint32_t batch_size,
        uint32_t num_tokens_per_core,
        uint32_t input_hidden_dim,
        uint32_t lora_rank,
        float scale);

    extern void bgmv_expand_impl(
        AscendType type,
        void *stream,
        void *x,
        void *weight,
        void *indices,
        uint32_t indicesSize,
        void *y,
        void *y_out,
        uint32_t batch_size,
        uint32_t num_tokens_per_core,
        uint32_t lora_rank,
        uint32_t output_hidden_dim,
        uint32_t slice_offset,
        uint32_t output_full_dim);

    extern void sgmv_shrink_impl(
        AscendType type,
        void *stream,
        void *x,
        void *weight,
        void *loraIndices,
        uint32_t loraIndicesSize,
        void *seqLen,
        uint32_t seqLenSize,
        void *y,
        uint32_t batch_size,
        uint32_t num_tokens_per_core,
        uint32_t input_hidden_dim,
        uint32_t lora_rank,
        float scale);

    extern void sgmv_expand_impl(
        AscendType type,
        void *stream,
        void *x,
        void *weight,
        void *loraIndices,
        uint32_t loraIndicesSize,
        void *seqLen,
        uint32_t seqLenSize,
        void *y,
        void *y_out,
        uint32_t batch_size,
        uint32_t num_tokens_per_core,
        uint32_t lora_rank,
        uint32_t output_hidden_dim,
        uint32_t slice_offset,
        uint32_t output_full_dim);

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
        uint32_t taps);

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
        uint32_t anchorIsInt32);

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
        uint32_t anchorIsInt32);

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
        uint32_t sampleProbabilistic);

}
