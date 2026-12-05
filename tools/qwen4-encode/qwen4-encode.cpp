// qwen4-encode: Qwen4 chat encoder test (loads only the vocabulary).
//
//   qwen4-encode MODEL.gguf INPUT.jsonl [OUTPUT.jsonl]
//
// Input per line:  {"id", "messages", "tools"?, "reasoning_effort"?, "enable_thinking"?, "add_generation_prompt"?}
// Output per line: {"id", "ids": [...]}   or   {"id", "fehler": "..."}   ("fehler" = error)
// Without OUTPUT, output goes to stdout.

#include "chat-qwen4.h"

#include "llama.h"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

using ordered_json = nlohmann::ordered_json;

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s MODEL.gguf INPUT.jsonl [OUTPUT.jsonl]\n", argv[0]);
        return 2;
    }
    llama_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        std::fprintf(stderr, "cannot load model/vocabulary: %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::ifstream in(argv[2]);
    if (!in) {
        std::fprintf(stderr, "input not readable: %s\n", argv[2]);
        return 1;
    }
    std::ofstream fout;
    if (argc > 3) fout.open(argv[3]);
    std::ostream & out = argc > 3 ? static_cast<std::ostream &>(fout) : std::cout;

    std::string line;
    while (std::getline(in, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        ordered_json res = ordered_json::object();
        try {
            const ordered_json j = ordered_json::parse(line);
            res["id"] = j.contains("id") ? j["id"] : ordered_json();
            qwen4_encode_opts o;
            if (j.contains("add_generation_prompt") && j["add_generation_prompt"].is_boolean()) {
                o.add_generation_prompt = j["add_generation_prompt"].get<bool>();
            }
            if (j.contains("enable_thinking") && j["enable_thinking"].is_boolean()) {
                o.enable_thinking = j["enable_thinking"].get<bool>();
            }
            if (j.contains("reasoning_effort") && j["reasoning_effort"].is_string()) {
                o.reasoning_effort = j["reasoning_effort"].get<std::string>();
            }
            const ordered_json tools = j.contains("tools") ? j["tools"] : ordered_json();
            const auto ids = qwen4_encode(vocab, j.at("messages"), tools, o);
            res["ids"] = ids;
        } catch (const std::exception & e) {
            res["fehler"] = e.what();
        }
        out << res.dump(-1, ' ', false, ordered_json::error_handler_t::replace) << "\n";
    }
    out.flush();
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
