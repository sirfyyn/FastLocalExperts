#include "chat-qwen4.h"

#include "common.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <utility>

using ordered_json = nlohmann::ordered_json;

namespace {

const char * const IM_START = "<|im_start|>";
const char * const IM_END   = "<|im_end|>";
const char * const TOOL_CALL_O = "<tool_call>";
const char * const TOOL_CALL_C = "</tool_call>";
const char * const THINK_O = "<think>";
const char * const THINK_C = "</think>";

[[noreturn]] void fail(const std::string & msg) {
    throw std::runtime_error("qwen4: " + msg);
}

// ---- Python-compatible strip() on UTF-8 --------------------------------------------------------

bool py_is_space(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0d) || (cp >= 0x1c && cp <= 0x20) || cp == 0x85 || cp == 0xa0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202f || cp == 0x205f || cp == 0x3000;
}

// reads one character at position i; returns its length in bytes (invalid: 1 byte, cp = 0xFFFFFFFF)
size_t utf8_at(const std::string & s, size_t i, uint32_t & cp) {
    const unsigned char c = (unsigned char) s[i];
    size_t n = 1;
    if (c < 0x80)                    { cp = c; return 1; }
    else if ((c & 0xe0) == 0xc0)     { n = 2; cp = c & 0x1f; }
    else if ((c & 0xf0) == 0xe0)     { n = 3; cp = c & 0x0f; }
    else if ((c & 0xf8) == 0xf0)     { n = 4; cp = c & 0x07; }
    else                             { cp = 0xFFFFFFFFu; return 1; }
    if (i + n > s.size()) { cp = 0xFFFFFFFFu; return 1; }
    for (size_t k = 1; k < n; k++) {
        const unsigned char cc = (unsigned char) s[i + k];
        if ((cc & 0xc0) != 0x80) { cp = 0xFFFFFFFFu; return 1; }
        cp = (cp << 6) | (cc & 0x3f);
    }
    return n;
}

std::string py_lstrip(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        uint32_t cp;
        const size_t n = utf8_at(s, i, cp);
        if (cp == 0xFFFFFFFFu || !py_is_space(cp)) break;
        i += n;
    }
    return s.substr(i);
}

std::string py_rstrip(const std::string & s) {
    size_t e = s.size();
    while (e > 0) {
        size_t b = e - 1;
        while (b > 0 && ((unsigned char) s[b] & 0xc0) == 0x80 && e - b < 4) b--;
        uint32_t cp;
        const size_t n = utf8_at(s, b, cp);
        if (b + n != e || cp == 0xFFFFFFFFu || !py_is_space(cp)) break;
        e = b;
    }
    return s.substr(0, e);
}

std::string py_strip(const std::string & s) {
    return py_rstrip(py_lstrip(s));
}

// ---- json.dumps(ensure_ascii=False) -------------------------------------------------------------

void dumps_into(const ordered_json & v, std::string & out) {
    if (v.is_object()) {
        out += '{';
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first) out += ", ";
            first = false;
            out += ordered_json(it.key()).dump(-1, ' ', false, ordered_json::error_handler_t::replace);
            out += ": ";
            dumps_into(it.value(), out);
        }
        out += '}';
    } else if (v.is_array()) {
        out += '[';
        bool first = true;
        for (const auto & e : v) {
            if (!first) out += ", ";
            first = false;
            dumps_into(e, out);
        }
        out += ']';
    } else {
        out += v.dump(-1, ' ', false, ordered_json::error_handler_t::replace);
    }
}

// _as_text: strings unchanged, everything else as JSON text
std::string as_text(const ordered_json & v) {
    if (v.is_string()) return v.get<std::string>();
    return qwen4_json_dumps(v);
}

// ---- Segments -----------------------------------------------------------------------------------

struct seg_t {
    std::string text;
    bool special;
};

using segs_t = std::vector<seg_t>;

void sp(segs_t & segs, const std::string & text) {
    if (text.empty()) return;
    segs.push_back({text, true});
}

void dt(segs_t & segs, const std::string & text) {
    if (text.empty()) return;
    segs.push_back({text, false});
}

// Python: part.get(key, "") with None -> empty
std::string text_of(const ordered_json & part, const char * key) {
    auto it = part.find(key);
    if (it == part.end() || it->is_null()) return "";
    if (!it->is_string()) fail(std::string("field ") + key + " is not a string");
    return it->get<std::string>();
}

void render_content(segs_t & segs, const ordered_json & content) {
    if (content.is_null()) return;
    if (content.is_string()) { dt(segs, content.get<std::string>()); return; }
    if (content.is_array()) {
        for (const auto & part : content) {
            if (part.is_string()) { dt(segs, part.get<std::string>()); continue; }
            if (!part.is_object()) fail("content part is neither string nor object");
            std::string ptype;
            if (part.contains("type") && part["type"].is_string()) ptype = part["type"].get<std::string>();
            if (ptype == "text") {
                dt(segs, text_of(part, "text"));
            } else if (ptype == "image" || ptype == "image_url") {
                sp(segs, "<|vision_start|><|image_pad|><|vision_end|>");
            } else if (ptype == "video" || ptype == "video_url") {
                sp(segs, "<|vision_start|><|video_pad|><|vision_end|>");
            } else if (ptype == "audio" || ptype == "audio_url") {
                sp(segs, "<|audio_start|><|audio_pad|><|audio_end|>");
            } else {
                fail("unsupported content part type: " + ptype);
            }
        }
        return;
    }
    dt(segs, as_text(content));
}

std::string reasoning_to_text(const ordered_json & r) {
    if (r.is_null()) return "";
    if (r.is_string()) return r.get<std::string>();
    if (r.is_array()) {
        std::string out;
        for (const auto & part : r) {
            if (part.is_string()) {
                out += part.get<std::string>();
            } else if (part.is_object() &&
                       (!part.contains("type") || part["type"].is_null() ||
                        (part["type"].is_string() && part["type"].get<std::string>() == "text"))) {
                out += text_of(part, "text");
            } else {
                out += as_text(part);
            }
        }
        return out;
    }
    return as_text(r);
}

// ---- Tool arguments -----------------------------------------------------------------------------

std::vector<std::pair<std::string, ordered_json>> normalize_arguments(const ordered_json & arguments_in) {
    std::vector<std::pair<std::string, ordered_json>> pairs;
    ordered_json arguments = arguments_in;
    if (arguments.is_null()) return pairs;
    if (arguments.is_string()) {
        const std::string s = py_strip(arguments.get<std::string>());
        if (s.empty()) return pairs;
        try {
            arguments = ordered_json::parse(s);
        } catch (const std::exception &) {
            fail("tool arguments not valid JSON: " + s.substr(0, 200));
        }
    }
    if (arguments.is_object()) {
        for (auto it = arguments.begin(); it != arguments.end(); ++it) {
            pairs.emplace_back(it.key(), it.value());
        }
        return pairs;
    }
    if (arguments.is_array()) {
        for (const auto & item : arguments) {
            if (!item.is_object()) fail("list argument element must be dict");
            for (auto it = item.begin(); it != item.end(); ++it) {
                pairs.emplace_back(it.key(), it.value());
            }
        }
        return pairs;
    }
    fail("unsupported arguments type");
}

void tool_call_segments(segs_t & segs, const ordered_json & tc) {
    if (!tc.is_object()) fail("tool_call is not an object");
    std::string name;
    ordered_json arguments;
    const ordered_json * fn = nullptr;
    if (tc.contains("function") && tc["function"].is_object()) fn = &tc["function"];
    const ordered_json & src = fn ? *fn : tc;
    if (src.contains("name") && !src["name"].is_null()) {
        if (!src["name"].is_string()) fail("tool_call name is not a string");
        name = src["name"].get<std::string>();
    }
    if (src.contains("arguments")) arguments = src["arguments"];

    const auto pairs = normalize_arguments(arguments);
    std::string body = "<function=" + name + ">\n";
    for (const auto & kv : pairs) {
        body += "<parameter=" + kv.first + ">\n" + as_text(kv.second) + "\n</parameter>\n";
    }
    body += "</function>\n";

    sp(segs, std::string(TOOL_CALL_O) + "\n");
    dt(segs, body);
    sp(segs, TOOL_CALL_C);
}

// ---- Messages -----------------------------------------------------------------------------------

std::string id_key(const ordered_json & v) {
    if (v.is_string()) return v.get<std::string>();
    return qwen4_json_dumps(v);
}

std::vector<ordered_json> reorder_tool_results(const std::vector<ordered_json> & messages) {
    std::vector<ordered_json> out;
    // id -> position (1-based); first occurrence wins
    std::map<std::string, size_t> id_index;
    size_t i = 0;
    const size_t n = messages.size();
    while (i < n) {
        const auto & m = messages[i];
        const std::string role = m.value("role", std::string());
        if (role == "assistant") {
            id_index.clear();
            auto it = m.find("tool_calls");
            if (it != m.end() && it->is_array()) {
                size_t pos = 0;
                for (const auto & tc : *it) {
                    pos++;
                    if (!tc.is_object()) continue;
                    auto idit = tc.find("id");
                    if (idit == tc.end() || idit->is_null()) continue;
                    id_index.emplace(id_key(*idit), pos);
                }
            }
            out.push_back(m);
            i++;
            continue;
        }
        if (role != "tool") {
            out.push_back(m);
            i++;
            continue;
        }
        struct entry { size_t pos; size_t off; const ordered_json * msg; };
        std::vector<entry> run;
        size_t off = 0;
        bool unresolved = false;
        while (i < n && messages[i].value("role", std::string()) == "tool") {
            const auto & tm = messages[i];
            const ordered_json * cid = nullptr;
            auto a = tm.find("tool_call_id");
            if (a != tm.end()) {
                cid = &*a;
            } else {
                auto b = tm.find("id");
                if (b != tm.end()) cid = &*b;
            }
            bool found = false;
            size_t pos = 0;
            if (cid && !cid->is_null()) {
                auto f = id_index.find(id_key(*cid));
                if (f != id_index.end()) { found = true; pos = f->second; }
            }
            if (!found) unresolved = true;
            run.push_back({pos, off, &tm});
            off++;
            i++;
        }
        if (!unresolved) {
            std::stable_sort(run.begin(), run.end(), [](const entry & x, const entry & y) {
                return x.pos != y.pos ? x.pos < y.pos : x.off < y.off;
            });
        }
        for (const auto & e : run) out.push_back(*e.msg);
    }
    return out;
}

std::vector<ordered_json> normalize_messages(const ordered_json & messages) {
    if (!messages.is_array()) fail("messages is not an array");
    std::vector<ordered_json> msgs;
    for (const auto & m0 : messages) {
        if (!m0.is_object()) fail("message is not an object");
        ordered_json m = m0;
        if (!m.contains("role") || !m["role"].is_string()) fail("message without role");
        std::string role = m["role"].get<std::string>();
        if (role == "developer") { role = "system"; m["role"] = role; }
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            fail("unsupported message role: " + role);
        }
        if (!m.contains("reasoning_content") && m.contains("reasoning")) {
            m["reasoning_content"] = m["reasoning"];
            m.erase("reasoning");
        }
        msgs.push_back(std::move(m));
    }
    return reorder_tool_results(msgs);
}

std::vector<ordered_json> normalize_tools(const ordered_json & tools) {
    std::vector<ordered_json> out;
    if (tools.is_null()) return out;
    if (!tools.is_array()) fail("tools is not an array");
    for (const auto & t : tools) {
        if (!t.is_object()) fail("unsupported tool spec");
        if (t.contains("type") && t["type"] == "function" && t.contains("function")) {
            out.push_back(t);
        } else if (t.contains("function")) {
            ordered_json o = ordered_json::object();
            o["type"] = "function";
            o["function"] = t["function"];
            out.push_back(o);
        } else {
            ordered_json o = ordered_json::object();
            o["type"] = "function";
            o["function"] = t;
            out.push_back(o);
        }
    }
    return out;
}

void render_tools_block(segs_t & segs, const std::vector<ordered_json> & tools) {
    sp(segs,
       "# Tools\n\n"
       "You may call one or more functions to assist with the user query.\n\n"
       "You are provided with function signatures within <tools></tools> XML tags:\n"
       "<tools>\n");
    for (const auto & t : tools) {
        dt(segs, qwen4_json_dumps(t));
        sp(segs, "\n");
    }
    sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    sp(segs, std::string(TOOL_CALL_O) + "\n");
    dt(segs,
       "<function={function-name}>\n"
       "<parameter={parameter-name}>\n"
       "{parameter-value}\n"
       "</parameter>\n"
       "</function>\n");
    sp(segs, TOOL_CALL_C);
}

void render_system(segs_t & segs, const ordered_json & m, const std::vector<ordered_json> * tools) {
    sp(segs, std::string(IM_START) + "system\n");
    segs_t content_segs;
    render_content(content_segs, m.contains("content") ? m["content"] : ordered_json());
    bool any_text = false;
    for (auto & s : content_segs) {
        if (!s.text.empty()) any_text = true;
        segs.push_back(s);
    }
    if (tools && !tools->empty()) {
        if (any_text) sp(segs, "\n\n");
        render_tools_block(segs, *tools);
    }
    sp(segs, std::string(IM_END) + "\n");
}

void render_user(segs_t & segs, const ordered_json & m) {
    sp(segs, std::string(IM_START) + "user\n");
    render_content(segs, m.contains("content") ? m["content"] : ordered_json());
    sp(segs, std::string(IM_END) + "\n");
}

void render_tool(segs_t & segs, const ordered_json & m) {
    sp(segs, std::string(IM_START) + "tool\n");
    render_content(segs, m.contains("content") ? m["content"] : ordered_json());
    sp(segs, std::string("\n") + IM_END + "\n");
}

void render_assistant(segs_t & segs, const ordered_json & m) {
    sp(segs, std::string(IM_START) + "assistant\n");
    segs_t content_block;
    render_content(content_block, m.contains("content") ? m["content"] : ordered_json());

    // canonicalize the outer data edges of the content as in the reference (up to the first control segment)
    for (auto & s : content_block) {
        if (s.text.empty()) continue;
        if (s.special) break;
        s.text = py_lstrip(s.text);
        if (!s.text.empty()) break;
    }
    for (auto it = content_block.rbegin(); it != content_block.rend(); ++it) {
        if (it->text.empty()) continue;
        if (it->special) break;
        it->text = py_rstrip(it->text);
        if (!it->text.empty()) break;
    }

    const std::string reasoning_text =
        py_strip(reasoning_to_text(m.contains("reasoning_content") ? m["reasoning_content"] : ordered_json()));
    sp(segs, THINK_O);
    dt(segs, reasoning_text);
    sp(segs, THINK_C);

    for (auto & s : content_block) segs.push_back(s);

    auto tcit = m.find("tool_calls");
    if (tcit != m.end() && !tcit->is_null()) {
        if (!tcit->is_array()) fail("tool_calls is not an array");
        for (const auto & tc : *tcit) tool_call_segments(segs, tc);
    }
    sp(segs, IM_END);
    sp(segs, "\n");
}

// (enable_thinking, reasoning_effort) -> effective thinking level (THINKING_MAPPING)
std::string normalize_thinking(const std::optional<bool> & enable, const std::string & effort) {
    if (!effort.empty() && effort != "xhigh" && effort != "high" && effort != "low" && effort != "off") {
        fail("unsupported reasoning_effort value: " + effort);
    }
    std::string res;
    if (!enable.has_value()) {
        res = effort.empty() ? "high" : effort;
    } else if (!*enable) {
        if (effort.empty() || effort == "off") res = "off";
    } else {
        if (effort.empty())        res = "high";
        else if (effort != "off")  res = effort;
    }
    if (res.empty()) {
        fail("conflict thinking settings: enable_thinking=" + std::string(enable.value_or(false) ? "true" : "false") +
             " reasoning_effort=" + effort);
    }
    return res;
}

} // namespace

std::string qwen4_json_dumps(const ordered_json & v) {
    std::string out;
    dumps_into(v, out);
    return out;
}

std::vector<qwen4_segment> qwen4_encode_segments(
        const ordered_json & messages,
        const ordered_json & tools,
        const qwen4_encode_opts & opts) {
    const std::string effort = normalize_thinking(opts.enable_thinking, opts.reasoning_effort);
    std::vector<ordered_json> msgs = normalize_messages(messages);
    const std::vector<ordered_json> tools_norm = normalize_tools(tools);

    {
        ordered_json sys = ordered_json::object();
        sys["role"] = "system";
        sys["content"] = "Reasoning effort is set to " + effort + ".";
        msgs.insert(msgs.begin(), sys);
    }
    // tools block goes into the first system message; otherwise prepend an empty one
    size_t tools_target = (size_t) -1;
    if (!tools_norm.empty()) {
        if (msgs.empty() || msgs[0].value("role", std::string()) != "system") {
            ordered_json sys = ordered_json::object();
            sys["role"] = "system";
            sys["content"] = "";
            msgs.insert(msgs.begin(), sys);
        }
        tools_target = 0;
    }

    segs_t segs;
    for (size_t i = 0; i < msgs.size(); i++) {
        const std::string role = msgs[i].value("role", std::string());
        if (role == "system")         render_system(segs, msgs[i], i == tools_target ? &tools_norm : nullptr);
        else if (role == "user")      render_user(segs, msgs[i]);
        else if (role == "assistant") render_assistant(segs, msgs[i]);
        else if (role == "tool")      render_tool(segs, msgs[i]);
        else fail("unsupported message role: " + role);
    }

    if (opts.add_generation_prompt) {
        sp(segs, std::string(IM_START) + "assistant\n");
        sp(segs, THINK_O);
        if (effort == "off") sp(segs, THINK_C);
    }

    std::vector<qwen4_segment> out;
    out.reserve(segs.size());
    for (auto & s : segs) {
        if (!s.text.empty()) out.push_back({std::move(s.text), s.special});
    }
    return out;
}

std::vector<llama_token> qwen4_encode(
        const llama_vocab * vocab,
        const ordered_json & messages,
        const ordered_json & tools,
        const qwen4_encode_opts & opts) {
    std::vector<llama_token> ids;
    for (const auto & s : qwen4_encode_segments(messages, tools, opts)) {
        const auto t = common_tokenize(vocab, s.text, /*add_special=*/false, /*parse_special=*/s.allow_special);
        ids.insert(ids.end(), t.begin(), t.end());
    }
    return ids;
}
