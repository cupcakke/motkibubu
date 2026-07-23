#ifndef JAIDE_GRAPH_BRIDGE_H
#define JAIDE_GRAPH_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct futhark_context;

#define JAIDE_GRAPH_OUTPUT_COUNT 7
#define JAIDE_GRAPH_ERROR_BUFFER_LENGTH 512

#define JAIDE_GRAPH_OUTPUT_HASHES_INDEX 0
#define JAIDE_GRAPH_OUTPUT_RE_A_INDEX 1
#define JAIDE_GRAPH_OUTPUT_IM_A_INDEX 2
#define JAIDE_GRAPH_OUTPUT_RE_B_INDEX 3
#define JAIDE_GRAPH_OUTPUT_IM_B_INDEX 4
#define JAIDE_GRAPH_OUTPUT_EDGE_SRCS_INDEX 5
#define JAIDE_GRAPH_OUTPUT_EDGE_TGTS_INDEX 6

#define JAIDE_GRAPH_EDGE_SLOTS_PER_NODE 3

enum JaideGraphStatus {
    JAIDE_GRAPH_OK = 0,
    JAIDE_GRAPH_INVALID_ARGUMENT = 1,
    JAIDE_GRAPH_LENGTH_OVERFLOW = 2,
    JAIDE_GRAPH_BYTE_COUNT_OVERFLOW = 3,
    JAIDE_GRAPH_HOST_ALLOCATION_FAILED = 4,
    JAIDE_GRAPH_INPUT_ARRAY_CREATION_FAILED = 5,
    JAIDE_GRAPH_ENTRY_INVOCATION_FAILED = 6,
    JAIDE_GRAPH_CONTEXT_SYNC_FAILED = 7,
    JAIDE_GRAPH_NULL_HASHES_OUTPUT = 8,
    JAIDE_GRAPH_NULL_RE_A_OUTPUT = 9,
    JAIDE_GRAPH_NULL_IM_A_OUTPUT = 10,
    JAIDE_GRAPH_NULL_RE_B_OUTPUT = 11,
    JAIDE_GRAPH_NULL_IM_B_OUTPUT = 12,
    JAIDE_GRAPH_NULL_EDGE_SRCS_OUTPUT = 13,
    JAIDE_GRAPH_NULL_EDGE_TGTS_OUTPUT = 14,
    JAIDE_GRAPH_HASHES_SHAPE_MISMATCH = 15,
    JAIDE_GRAPH_RE_A_SHAPE_MISMATCH = 16,
    JAIDE_GRAPH_IM_A_SHAPE_MISMATCH = 17,
    JAIDE_GRAPH_RE_B_SHAPE_MISMATCH = 18,
    JAIDE_GRAPH_IM_B_SHAPE_MISMATCH = 19,
    JAIDE_GRAPH_EDGE_SRCS_SHAPE_MISMATCH = 20,
    JAIDE_GRAPH_EDGE_TGTS_SHAPE_MISMATCH = 21,
    JAIDE_GRAPH_HASHES_TRANSFER_FAILED = 22,
    JAIDE_GRAPH_RE_A_TRANSFER_FAILED = 23,
    JAIDE_GRAPH_IM_A_TRANSFER_FAILED = 24,
    JAIDE_GRAPH_RE_B_TRANSFER_FAILED = 25,
    JAIDE_GRAPH_IM_B_TRANSFER_FAILED = 26,
    JAIDE_GRAPH_EDGE_SRCS_TRANSFER_FAILED = 27,
    JAIDE_GRAPH_EDGE_TGTS_TRANSFER_FAILED = 28,
    JAIDE_GRAPH_RUNTIME_ERROR = 29
};

struct JaideGraphOutput {
    uint64_t* hashes;
    float* re_a;
    float* im_a;
    float* re_b;
    float* im_b;
    int64_t* edge_srcs;
    int64_t* edge_tgts;
    uint64_t node_count;
    uint64_t edge_slot_count;
};

struct JaideGraphDiagnostics {
    int32_t status;
    int32_t entry_returncode;
    int32_t sync_returncode;
    uint8_t context_valid;
    uint8_t input_valid;
    uint32_t output_valid_mask;
    uint64_t sample_count;
    int64_t expected_shape[JAIDE_GRAPH_OUTPUT_COUNT];
    int64_t actual_shape[JAIDE_GRAPH_OUTPUT_COUNT];
    char futhark_error[JAIDE_GRAPH_ERROR_BUFFER_LENGTH];
};

int32_t jaide_graph_batch_encode(
    struct futhark_context* ctx,
    const uint64_t* hashes,
    uint64_t hash_count,
    uint64_t seed,
    struct JaideGraphOutput* out,
    struct JaideGraphDiagnostics* diag
);

void jaide_graph_output_release(struct JaideGraphOutput* out);

const char* jaide_graph_status_name(int32_t status);

#ifdef __cplusplus
}
#endif

#endif
