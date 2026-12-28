#include "fle-recipe.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#if defined(_WIN32)
#  define FLE_SEP '\\'
#else
#  define FLE_SEP '/'
#  include <sys/stat.h>
#endif

namespace {

// ---------------------------------------------------------------------------------------------------------------------
// a small TOML reader: tables, arrays of tables, strings, integers, booleans, arrays, inline tables, comments
// ---------------------------------------------------------------------------------------------------------------------

struct tv {
    enum kind_t { NONE, STR, INT, BOOL, ARR, TBL } k = NONE;
    std::string s;
    std::vector<tv> a;
    std::vector<std::pair<std::string, tv>> t;

    tv * find(const std::string & key) {
        for (auto & kv : t) {
            if (kv.first == key) {
                return &kv.second;
            }
        }
        return nullptr;
    }
    const tv * find(const std::string & key) const {
        for (auto & kv : t) {
            if (kv.first == key) {
                return &kv.second;
            }
        }
        return nullptr;
    }
};

struct parser {
    const std::string & x;
    size_t p = 0;
    int line = 1;

    explicit parser(const std::string & text) : x(text) {}

    [[noreturn]] void fail(const std::string & what) const {
        throw std::runtime_error("line " + std::to_string(line) + ": " + what);
    }

    bool eof() const { return p >= x.size(); }

    void skip_ws() { // blanks and tabs only
        while (!eof() && (x[p] == ' ' || x[p] == '\t' || x[p] == '\r')) {
            p++;
        }
    }
    void skip_comment() {
        if (!eof() && x[p] == '#') {
            while (!eof() && x[p] != '\n') {
                p++;
            }
        }
    }
    // blanks, comments and newlines (inside arrays)
    void skip_all() {
        for (;;) {
            skip_ws();
            skip_comment();
            if (!eof() && x[p] == '\n') {
                line++;
                p++;
                continue;
            }
            break;
        }
    }

    static bool bare_char(char c) { return std::isalnum((unsigned char) c) || c == '_' || c == '-'; }

    std::string parse_string() {
        const char q = x[p++];
        std::string r;
        if (q == '\'') {
            while (!eof() && x[p] != '\'' && x[p] != '\n') {
                r += x[p++];
            }
            if (eof() || x[p] != '\'') {
                fail("unterminated string");
            }
            p++;
            return r;
        }
        if (x.compare(p, 2, "\"\"") == 0) {
            fail("multi-line strings are not supported");
        }
        while (!eof() && x[p] != '"') {
            if (x[p] == '\n') {
                fail("unterminated string");
            }
            if (x[p] == '\\' && p + 1 < x.size()) {
                p++;
                switch (x[p]) {
                    case 'n': r += '\n'; break;
                    case 't': r += '\t'; break;
                    case 'r': r += '\r'; break;
                    case '"': r += '"';  break;
                    case '\\': r += '\\'; break;
                    default: r += '\\'; r += x[p]; break;
                }
                p++;
                continue;
            }
            r += x[p++];
        }
        if (eof()) {
            fail("unterminated string");
        }
        p++;
        return r;
    }

    std::string parse_key_part() {
        skip_ws();
        if (eof()) {
            fail("key expected");
        }
        if (x[p] == '"' || x[p] == '\'') {
            return parse_string();
        }
        std::string r;
        while (!eof() && bare_char(x[p])) {
            r += x[p++];
        }
        if (r.empty()) {
            fail("key expected");
        }
        return r;
    }

    std::vector<std::string> parse_key_path() {
        std::vector<std::string> path;
        path.push_back(parse_key_part());
        for (;;) {
            skip_ws();
            if (!eof() && x[p] == '.') {
                p++;
                path.push_back(parse_key_part());
            } else {
                break;
            }
        }
        return path;
    }

    tv parse_value() {
        skip_ws();
        if (eof()) {
            fail("value expected");
        }
        tv v;
        const char c = x[p];
        if (c == '"' || c == '\'') {
            v.k = tv::STR;
            v.s = parse_string();
        } else if (c == '[') {
            p++;
            v.k = tv::ARR;
            for (;;) {
                skip_all();
                if (eof()) {
                    fail("unterminated array");
                }
                if (x[p] == ']') {
                    p++;
                    break;
                }
                v.a.push_back(parse_value());
                skip_all();
                if (!eof() && x[p] == ',') {
                    p++;
                }
            }
        } else if (c == '{') {
            p++;
            v.k = tv::TBL;
            for (;;) {
                skip_ws();
                if (eof()) {
                    fail("unterminated inline table");
                }
                if (x[p] == '}') {
                    p++;
                    break;
                }
                auto path = parse_key_path();
                skip_ws();
                if (eof() || x[p] != '=') {
                    fail("'=' expected");
                }
                p++;
                set_path(v, path, parse_value());
                skip_ws();
                if (!eof() && x[p] == ',') {
                    p++;
                }
            }
        } else {
            std::string w;
            while (!eof() && x[p] != ',' && x[p] != ']' && x[p] != '}' && x[p] != '#' && x[p] != '\n' && x[p] != ' ' && x[p] != '\t' && x[p] != '\r') {
                w += x[p++];
            }
            if (w == "true" || w == "false") {
                v.k = tv::BOOL;
                v.s = w;
            } else if (!w.empty() && (std::isdigit((unsigned char) w[0]) || w[0] == '-' || w[0] == '+')) {
                v.k = tv::INT;
                v.s.clear();
                for (char ch : w) {
                    if (ch != '_') {
                        v.s += ch;
                    }
                }
            } else {
                fail("cannot read value '" + w + "'");
            }
        }
        return v;
    }

    // navigates (and creates) the tables of a dotted path; an array of tables continues in its last element
    tv & descend(tv & root, const std::vector<std::string> & path, size_t n) {
        tv * cur = &root;
        for (size_t i = 0; i < n; i++) {
            tv * nx = cur->find(path[i]);
            if (!nx) {
                cur->t.emplace_back(path[i], tv());
                nx = &cur->t.back().second;
                nx->k = tv::TBL;
            }
            if (nx->k == tv::ARR) {
                if (nx->a.empty()) {
                    fail("empty array of tables '" + path[i] + "'");
                }
                nx = &nx->a.back();
            }
            if (nx->k != tv::TBL) {
                fail("'" + path[i] + "' is not a table");
            }
            cur = nx;
        }
        return *cur;
    }

    void set_path(tv & tbl, const std::vector<std::string> & path, tv && v) {
        tv & parent = descend(tbl, path, path.size() - 1);
        if (parent.find(path.back())) {
            fail("duplicate key '" + path.back() + "'");
        }
        parent.t.emplace_back(path.back(), std::move(v));
    }

    tv parse_document() {
        tv root;
        root.k = tv::TBL;
        tv * cur = &root;
        while (!eof()) {
            skip_all();
            if (eof()) {
                break;
            }
            if (x[p] == '[') {
                const bool is_arr = x.compare(p, 2, "[[") == 0;
                p += is_arr ? 2 : 1;
                auto path = parse_key_path();
                skip_ws();
                if (is_arr) {
                    if (x.compare(p, 2, "]]") != 0) {
                        fail("']]' expected");
                    }
                    p += 2;
                    tv & parent = descend(root, path, path.size() - 1);
                    tv * arr = parent.find(path.back());
                    if (!arr) {
                        parent.t.emplace_back(path.back(), tv());
                        arr = &parent.t.back().second;
                        arr->k = tv::ARR;
                    }
                    if (arr->k != tv::ARR) {
                        fail("'" + path.back() + "' is not an array of tables");
                    }
                    arr->a.emplace_back();
                    arr->a.back().k = tv::TBL;
                    cur = &arr->a.back();
                } else {
                    if (eof() || x[p] != ']') {
                        fail("']' expected");
                    }
                    p++;
                    cur = &descend(root, path, path.size());
                }
            } else {
                auto path = parse_key_path();
                skip_ws();
                if (eof() || x[p] != '=') {
                    fail("'=' expected");
                }
                p++;
                set_path(*cur, path, parse_value());
            }
            skip_ws();
            skip_comment();
            if (!eof() && x[p] != '\n') {
                fail("unexpected text after value");
            }
        }
        return root;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------------------------------------

const tv * path_get(const tv & root, const std::string & dotted) {
    const tv * cur = &root;
    size_t b = 0;
    while (cur) {
        const size_t e = dotted.find('.', b);
        const std::string part = dotted.substr(b, e == std::string::npos ? std::string::npos : e - b);
        if (cur->k == tv::ARR && !cur->a.empty()) {
            cur = &cur->a.back();
        }
        if (cur->k != tv::TBL) {
            return nullptr;
        }
        cur = cur->find(part);
        if (e == std::string::npos) {
            break;
        }
        b = e + 1;
    }
    return cur;
}

std::string get_str(const tv & root, const std::string & key, const std::string & def = "") {
    const tv * v = path_get(root, key);
    return v && v->k == tv::STR ? v->s : def;
}

std::vector<std::string> get_strs(const tv & root, const std::string & key) {
    std::vector<std::string> r;
    const tv * v = path_get(root, key);
    if (v && v->k == tv::ARR) {
        for (auto & e : v->a) {
            if (e.k == tv::STR) {
                r.push_back(e.s);
            }
        }
    }
    return r;
}

bool file_exists(const std::string & path) {
#if defined(_WIN32)
    std::ifstream f(path, std::ios::binary);
    return f.good();
#else
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
#endif
}

std::string join(const std::string & a, const std::string & b) {
    if (a.empty()) {
        return b;
    }
    if (!b.empty() && (b[0] == '/' || b[0] == '\\')) {
        return b;
    }
    return a.back() == '/' || a.back() == '\\' ? a + b : a + FLE_SEP + b;
}

std::string dir_of(const std::string & path) {
    const size_t i = path.find_last_of("/\\");
    return i == std::string::npos ? "." : path.substr(0, i);
}

std::string base_of(const std::string & path) {
    const size_t i = path.find_last_of("/\\");
    return i == std::string::npos ? path : path.substr(i + 1);
}

bool read_file(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

std::vector<std::string> search_dirs(const fle_recipe_ctx & ctx) {
    std::vector<std::string> d = ctx.dirs;
    if (!ctx.env_recipe_dir.empty()) {
        d.push_back(ctx.env_recipe_dir);
    }
    if (!ctx.exe_dir.empty()) {
        d.push_back(join(ctx.exe_dir, "recipes"));
        d.push_back(join(join(join(ctx.exe_dir, ".."), "share"), "fle/recipes"));
    }
    d.push_back("recipes");
    return d;
}

bool is_path_like(const std::string & s) {
    return s.find('/') != std::string::npos || s.find('\\') != std::string::npos ||
           (s.size() > 5 && s.compare(s.size() - 5, 5, ".toml") == 0);
}

// finds the file of a recipe in the models folder: <dir>/<file>, <dir>/<basename>, <dir>/<repo>/<file>, and in FLE Link's folder <dir>/<owner>__<name>/<file>
std::string find_model_file(const std::vector<std::string> & roots, const std::string & repo, const std::string & file) {
    for (const auto & r : roots) {
        std::vector<std::string> cand = { join(r, file), join(r, base_of(file)) };
        if (!repo.empty()) {
            cand.push_back(join(join(r, repo), file));
            cand.push_back(join(join(r, repo), base_of(file)));
            std::string flat = repo;
            for (size_t i = flat.find('/'); i != std::string::npos; i = flat.find('/', i + 2)) {
                flat.replace(i, 1, "__");
            }
            cand.push_back(join(join(r, flat), file));
            cand.push_back(join(join(r, flat), base_of(file)));
        }
        for (const auto & c : cand) {
            if (file_exists(c)) {
                return c;
            }
        }
    }
    return "";
}

std::string replace_all(std::string s, const std::string & from, const std::string & to) {
    if (from.empty()) {
        return s;
    }
    size_t i = 0;
    while ((i = s.find(from, i)) != std::string::npos) {
        s.replace(i, from.size(), to);
        i += to.size();
    }
    return s;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------

bool fle_version_less(const std::string & a, const std::string & b) {
    auto nums = [](const std::string & s) {
        std::vector<long> r;
        size_t i = (!s.empty() && (s[0] == 'v' || s[0] == 'V')) ? 1 : 0;
        while (i < s.size()) {
            if (!std::isdigit((unsigned char) s[i])) {
                break; // "-rc1" and the like end the comparison
            }
            long n = 0;
            while (i < s.size() && std::isdigit((unsigned char) s[i])) {
                n = n * 10 + (s[i++] - '0');
            }
            r.push_back(n);
            if (i < s.size() && s[i] == '.') {
                i++;
            } else {
                break;
            }
        }
        return r;
    };
    auto x = nums(a);
    auto y = nums(b);
    const size_t n = std::max(x.size(), y.size());
    x.resize(n, 0);
    y.resize(n, 0);
    return x < y;
}

static std::string find_recipe_file(const fle_recipe_ctx & ctx, std::string & err) {
    if (is_path_like(ctx.name)) {
        if (!file_exists(ctx.name)) {
            err = "recipe file '" + ctx.name + "' not found";
            return "";
        }
        return ctx.name;
    }
    const auto dirs = search_dirs(ctx);
    for (const auto & d : dirs) {
        const std::string f = join(d, ctx.name + ".toml");
        if (file_exists(f)) {
            return f;
        }
    }
    err = "recipe '" + ctx.name + "' not found; searched:";
    for (const auto & d : dirs) {
        err += "\n  " + d;
    }
    err += "\n(--recipe-dir DIR or $FLE_RECIPE_DIR add a folder; --recipe list shows what exists)";
    return "";
}

std::vector<std::pair<std::string, std::string>> fle_recipe_list(const fle_recipe_ctx & ctx) {
    std::vector<std::pair<std::string, std::string>> r;
    // the index file a release carries keeps its order; a folder without one (a source tree, your own recipes) is read as it is
    for (const auto & d : search_dirs(ctx)) {
        std::string idx;
        if (!read_file(join(d, "index.txt"), idx)) {
            std::vector<std::string> names;
            std::error_code ec;
            for (std::filesystem::directory_iterator it(d, ec), end; !ec && it != end; it.increment(ec)) {
                const auto p = it->path();
                if (p.extension() == ".toml" && it->is_regular_file(ec)) {
                    names.push_back(p.stem().string());
                }
            }
            std::sort(names.begin(), names.end());
            for (const auto & name : names) {
                r.emplace_back(name, join(d, name + ".toml"));
            }
            continue;
        }
        {
            std::stringstream ss(idx);
            std::string name;
            while (std::getline(ss, name)) {
                while (!name.empty() && (name.back() == '\r' || name.back() == ' ')) {
                    name.pop_back();
                }
                if (!name.empty() && name[0] != '#' && file_exists(join(d, name + ".toml"))) {
                    r.emplace_back(name, join(d, name + ".toml"));
                }
            }
        }
    }
    return r;
}

bool fle_recipe_load(const fle_recipe_ctx & ctx, fle_recipe_result & res, std::string & err) {
    const std::string path = find_recipe_file(ctx, err);
    if (path.empty()) {
        return false;
    }
    std::string text;
    if (!read_file(path, text)) {
        err = "cannot read recipe '" + path + "'";
        return false;
    }
    tv doc;
    try {
        parser ps(text);
        doc = ps.parse_document();
    } catch (const std::exception & e) {
        err = "recipe '" + path + "': " + e.what();
        return false;
    }

    res.path        = path;
    res.id          = get_str(doc, "id", base_of(path));
    res.title       = get_str(doc, "title");
    res.min_version = get_str(doc, "engine.min_version");
    res.max_version = get_str(doc, "engine.max_version");

    // where the model files are looked for
    std::vector<std::string> roots;
    if (!ctx.models_dir.empty()) {
        roots.push_back(ctx.models_dir);
    }
    if (!ctx.env_models_dir.empty()) {
        roots.push_back(ctx.env_models_dir);
    }
    roots.push_back(dir_of(path));
    roots.push_back(join(dir_of(path), ".."));
    roots.push_back(".");
    const std::string models_root = !ctx.models_dir.empty() ? ctx.models_dir : (!ctx.env_models_dir.empty() ? ctx.env_models_dir : ".");

    const std::string model_repo = get_str(doc, "model.repo");
    auto resolve = [&](const std::string & what, const std::string & repo, const std::string & file) -> std::string {
        if (file.empty()) {
            return "";
        }
        std::string f = find_model_file(roots, repo.empty() ? model_repo : repo, file);
        if (f.empty()) {
            res.missing.push_back(what + ": " + file);
            f = join(models_root, file); // shown in --recipe-print; the load then fails with a clear message
        }
        return f;
    };

    // the main model: the first file; the engine finds the other parts itself
    const auto files = get_strs(doc, "model.files");
    std::string model_path;
    if (!files.empty()) {
        model_path = resolve("model", "", files[0]);
        for (size_t i = 1; i < files.size(); i++) {
            resolve("model part", "", files[i]);
        }
    } else {
        err = "recipe '" + path + "' has no [model] files";
        return false;
    }

    std::string draft_path, mmproj_path;
    if (const tv * d = path_get(doc, "draft")) {
        draft_path = resolve("draft", get_str(*d, "repo"), get_str(*d, "file"));
    }
    if (const tv * m = path_get(doc, "mmproj")) {
        mmproj_path = resolve("mmproj", get_str(*m, "repo"), get_str(*m, "file"));
    }
    std::vector<std::pair<std::string, std::string>> extras;
    std::vector<std::string> ohne; // placeholders of files the recipe can do without: the settings that name them are left out
    if (const tv * e = path_get(doc, "extra")) {
        if (e->k == tv::ARR) {
            for (const auto & x : e->a) {
                const std::string key = get_str(x, "key");
                // "window" (FLE_BASALT_DENSE_FP4, the decode windows' own projections) is a lever and no part of the model: without the file the recipe starts all the same
                const std::string file = get_str(x, "file"), repo = get_str(x, "repo");
                if (key == "window" && find_model_file(roots, repo.empty() ? model_repo : repo, file).empty()) {
                    ohne.push_back("{extra:" + key + "}");
                    res.notes.push_back("note: " + file + " is not here (" + (repo.empty() ? model_repo : repo) + "): the recipe runs without it, answers come a little slower");
                    continue;
                }
                extras.emplace_back(key, resolve("extra " + key, repo, file));
            }
        }
    }

    // [[run.variant]] as FLE Link applies them (flelink crates/flelink-core/src/recipe.rs, Recipe::for_machine): first the
    // variant without `os` with the largest vram_gib the GPU reaches, then, on top of it, the variant for this system
    // (`os` = linux, windows or macos) with the largest vram_gib the GPU reaches. A missing vram_gib is 0 (every machine).
    // A variant for another system is never applied.
    int vram = ctx.vram_gib;
    if (vram < 0 && ctx.vram_fn) {
        vram = ctx.vram_fn();
    }
    if (vram < 0) {
        vram = 0;
    }
    const std::string os = ctx.os.empty() ? fle_recipe_this_os() : ctx.os;
    auto gib_of = [](const tv & v) -> long {
        const tv * g = v.find("vram_gib");
        return g && g->k == tv::INT ? std::strtol(g->s.c_str(), nullptr, 10) : 0;
    };
    auto best = [&](bool for_os) -> const tv * {
        const tv * pick = nullptr;
        long pick_gib = -1;
        if (const tv * vs = path_get(doc, "run.variant")) {
            if (vs->k == tv::ARR) {
                for (const auto & v : vs->a) {
                    const tv * o = v.find("os");
                    const bool has_os = o && o->k == tv::STR;
                    if (has_os != for_os || (has_os && o->s != os)) {
                        continue;
                    }
                    const long gib = gib_of(v);
                    if (gib <= vram && gib > pick_gib) { // max_by_key: the last of equal floors wins there, too
                        pick = &v;
                        pick_gib = gib;
                    } else if (gib <= vram && gib == pick_gib) {
                        pick = &v;
                    }
                }
            }
        }
        return pick;
    };
    std::vector<const tv *> variants;
    if (const tv * v = best(false)) {
        variants.push_back(v);
        res.notes.push_back("variant for >= " + std::to_string(gib_of(*v)) + " GiB of GPU memory (found " + std::to_string(vram) + ")");
    }
    if (const tv * v = best(true)) {
        variants.push_back(v);
        res.notes.push_back("variant for " + os + ", >= " + std::to_string(gib_of(*v)) + " GiB of GPU memory (found " + std::to_string(vram) + ")");
    }

    // arguments
    auto sub = [&](std::string s) {
        s = replace_all(s, "{draft}", draft_path);
        s = replace_all(s, "{mmproj}", mmproj_path);
        s = replace_all(s, "{physical_cores}", std::to_string(ctx.phys_cores));
        s = replace_all(s, "{physical_cores_up_to_8}", std::to_string(std::min(ctx.phys_cores, 8)));
        s = replace_all(s, "{profile}", join(join(models_root, "profiles"), res.id + ".prof"));
        s = replace_all(s, "{hot_mlock_gb}", std::to_string(std::max(0, std::min(75, ctx.ram_gib - 60))));
        for (const auto & e : extras) {
            s = replace_all(s, "{extra:" + e.first + "}", e.second);
        }
        return s;
    };

    res.args.push_back("-m");
    res.args.push_back(model_path);

    long context = 0;
    if (const tv * c = path_get(doc, "run.context")) {
        context = std::strtol(c->s.c_str(), nullptr, 10);
    }
    std::vector<std::string> args = get_strs(doc, "run.args");

    // environment: run.env
    std::vector<std::pair<std::string, std::string>> env;
    auto add_env = [&](const tv * t) {
        if (t && t->k == tv::TBL) {
            for (const auto & kv : t->t) {
                if (kv.second.k == tv::STR || kv.second.k == tv::INT || kv.second.k == tv::BOOL) {
                    bool found = false;
                    for (auto & e : env) {
                        if (e.first == kv.first) {
                            e.second = kv.second.s;
                            found = true;
                        }
                    }
                    if (!found) {
                        env.emplace_back(kv.first, kv.second.s);
                    }
                }
            }
        }
    };
    add_env(path_get(doc, "run.env"));

    // one variant over run, in FLE Link's order (Recipe::apply_variant): drop_args (each flag with its value when the
    // next item is a value), context, args (a flag run.args has gets the new value in place, any other is appended),
    // drop_env, then env on top
    auto is_value = [](const std::string & x) {
        if (x.empty() || x[0] != '-') {
            return true;
        }
        char * end = nullptr;
        std::strtod(x.c_str(), &end);
        return end && *end == '\0';
    };
    for (const tv * v : variants) {
        for (const auto & flag : get_strs(*v, "drop_args")) {
            for (auto p = std::find(args.begin(), args.end(), flag); p != args.end(); p = std::find(args.begin(), args.end(), flag)) {
                const bool with_value = p + 1 != args.end() && is_value(*(p + 1));
                args.erase(p, p + (with_value ? 2 : 1));
            }
        }
        if (const tv * c = v->find("context")) {
            context = std::strtol(c->s.c_str(), nullptr, 10);
        }
        const auto vargs = get_strs(*v, "args");
        for (size_t i = 0; i < vargs.size();) {
            const std::string & flag = vargs[i];
            const bool has_value = i + 1 < vargs.size() && is_value(vargs[i + 1]);
            const auto p = std::find(args.begin(), args.end(), flag);
            if (p != args.end() && has_value && p + 1 != args.end()) {
                *(p + 1) = vargs[i + 1];
            } else if (p != args.end() && !has_value) {
                // the flag is there already
            } else if (has_value) {
                args.push_back(flag);
                args.push_back(vargs[i + 1]);
            } else {
                args.push_back(flag);
            }
            i += has_value ? 2 : 1;
        }
        for (const auto & n : get_strs(*v, "drop_env")) {
            env.erase(std::remove_if(env.begin(), env.end(), [&](const std::pair<std::string, std::string> & e) { return e.first == n; }), env.end());
        }
        add_env(v->find("env"));
    }

    if (context > 0) {
        res.args.push_back("-c");
        res.args.push_back(std::to_string(context));
    }
    for (const auto & a : args) {
        res.args.push_back(sub(a));
    }
    env.erase(std::remove_if(env.begin(), env.end(), [&](const std::pair<std::string, std::string> & e) {
        return std::any_of(ohne.begin(), ohne.end(), [&](const std::string & o) { return e.second.find(o) != std::string::npos; });
    }), env.end());
    for (auto & e : env) {
        e.second = sub(e.second);
    }
    res.env = env;
    return true;
}

std::string fle_recipe_this_os() {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "macos";
#elif defined(__linux__)
    return "linux";
#else
    return "other";
#endif
}
