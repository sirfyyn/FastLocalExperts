#pragma once

// Qwen4-Chat-Encoder: C++-Nachbau von Qwens Referenz (encoding_qwen4.py, Klasse Qwen4ChatEncoder).
//
// Eingabe : OpenAI-Nachrichten (+ tools, reasoning_effort, enable_thinking, add_generation_prompt)
// Ausgabe : Token-IDs. Protokoll-Trennzeichen (<|im_start|>, <think>, <tool_call> ...) werden als
//           Steuer-Token erkannt (parse_special=true); alle Daten (Inhalte, Werkzeugergebnisse,
//           Argumente, Tool-Schemata, Denkinhalt) werden als reiner Text tokenisiert
//           (parse_special=false) - Segment fuer Segment, nie der ganze String auf einmal.
//
// Abweichung zur Jinja-Kompatibilitaetsvorlage: dort wird der gerenderte Gesamttext tokenisiert, so dass
// Sonder-Token-Texte in Daten zu Steuer-Token werden. Hier nicht.
//
// Nicht abgedeckt: Bild/Video/Audio werden wie in der Referenz als ein Platzhalter-Token-Tripel
// (<|vision_start|><|image_pad|><|vision_end|> usw.) ausgegeben; die Expansion auf die echte
// Patch-Zahl macht der Aufrufer (mtmd). preserve_thinking ist fest "true" (Standard der Referenz).

#include "llama.h"

#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <vector>

struct qwen4_encode_opts {
    bool add_generation_prompt = true;
    // wie encode(enable_thinking=...): nullopt = nicht gesetzt
    std::optional<bool> enable_thinking;
    // "xhigh" | "high" | "low" | "off" | "" (leer = nicht gesetzt)
    std::string reasoning_effort;
};

struct qwen4_segment {
    std::string text;
    bool        allow_special; // true = Protokoll (Steuer-Token erkennen), false = Daten
};

// Segmentliste (wie Qwen4ChatEncoder.encode); wirft std::runtime_error bei ungueltiger Eingabe
std::vector<qwen4_segment> qwen4_encode_segments(
        const nlohmann::ordered_json & messages,
        const nlohmann::ordered_json & tools,
        const qwen4_encode_opts      & opts);

// Token-IDs (ohne BOS); wirft std::runtime_error bei ungueltiger Eingabe
std::vector<llama_token> qwen4_encode(
        const llama_vocab            * vocab,
        const nlohmann::ordered_json & messages,
        const nlohmann::ordered_json & tools,
        const qwen4_encode_opts      & opts);

// Python-kompatibles json.dumps(v, ensure_ascii=False) (Trenner ", " und ": ")
std::string qwen4_json_dumps(const nlohmann::ordered_json & v);
