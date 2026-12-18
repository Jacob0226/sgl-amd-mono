# SPDX-License-Identifier: Apache-2.0
"""Amazon Ergo on one MI355X node. The launcher selects monokernels on or off."""

import os

MODEL = os.environ.get("ERGO_MODEL_PATH", "Amazon-FMR/Ergo")
DRAFT = os.environ.get("ERGO_DRAFT_MODEL_PATH", "Amazon-FMR/Ergo-dspark")
ENV = {
    "SGLANG_USE_AITER": "1",
    "ROCM_QUICK_REDUCE_QUANTIZATION": "NONE",
    "ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16": "0",
    "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
}
ARGS = [
    "--trust-remote-code",
    "--tp-size",
    "8",
    "--ep-size",
    "8",
    "--shared-experts-tp-size",
    "8",
    "--attention-backend",
    "triton",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--enable-fp32-lm-head",
    "--speculative-algorithm",
    "DSPARK",
    "--speculative-draft-model-path",
    DRAFT,
    "--speculative-dspark-block-size",
    "6",
    "--speculative-draft-kv-cache-dtype",
    "bf16",
    "--swa-full-tokens-ratio",
    "0.04",
    "--mem-fraction-static",
    "0.81",
    "--chunked-prefill-size",
    "8192",
    "--max-prefill-tokens",
    "16384",
    "--max-running-requests",
    "16",
    "--cuda-graph-max-bs-decode",
    "8",
    "--watchdog-timeout",
    "1200",
]
