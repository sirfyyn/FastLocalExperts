#pragma once

// Qwen4 chat encoder: C++ port of Qwen's reference (encoding_qwen4.py, class Qwen4ChatEncoder).
//
// Input : OpenAI messages (+ tools, reasoning_effort, enable_thinking, add_generation_prompt)
// Output: token ids. Protocol delimiters (<|im_start|>, <think>, <tool_call> ...) are recognized as
//         control tokens (parse_special=true); all data (contents, tool results, arguments,
//         tool schemas, reasoning content) is tokenized as plain text
//         (parse_special=false) - segment by segment, never the whole string at once.
//
// Difference to the Jinja compatibility template: there the rendered full text is tokenized, so that
// special-token texts in data become control tokens. Not here.
//
// Not covered: image/video/audio are emitted as one placeholder token triple, as in the reference
// (<|vision_start|><|image_pad|><|vision_end|> etc.); the caller (mtmd) expands them to the real
// patch count. preserve_thinking is fixed to "true" (the reference default).

#include "llama.h"

#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <vector>

struct qwen4_encode_opts {
    bool add_generation_prompt = true;
    // like encode(enable_thinking=...): nullopt = not set
    std::optional<bool> enable_thinking;
    // "xhigh" | "high" | "low" | "off" | "" (empty = not set)
    std::string reasoning_effort;
};

struct qwen4_segment {
    std::string text;
    bool        allow_special; // true = protocol (recognize control tokens), false = data
};

// Segment list (like Qwen4ChatEncoder.encode); throws std::runtime_error on invalid input
std::vector<qwen4_segment> qwen4_encode_segments(
        const nlohmann::ordered_json & messages,
        const nlohmann::ordered_json & tools,
        const qwen4_encode_opts      & opts);

// Token ids (without BOS); throws std::runtime_error on invalid input
std::vector<llama_token> qwen4_encode(
        const llama_vocab            * vocab,
        const nlohmann::ordered_json & messages,
        const nlohmann::ordered_json & tools,
        const qwen4_encode_opts      & opts);

// Python-compatible json.dumps(v, ensure_ascii=False) (separators ", " and ": ")
std::string qwen4_json_dumps(const nlohmann::ordered_json & v);
