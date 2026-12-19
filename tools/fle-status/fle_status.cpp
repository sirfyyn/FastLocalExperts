// fle-status: a full-screen status of a running llama-server (FLE), like htop
// reads /health, /props, /slots, /metrics and /fle/log over plain HTTP, see docs/fle/STATUS.md
//
//   fle-status [--url http://host:port] [--api-key KEY] [--once] [--interval S]
//
// no dependencies besides the C++ standard library, POSIX sockets and the vendored nlohmann/json

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;
static std::string model_name(const json & props); // below, next to draw_header

static const double NaN = std::nan("");

static bool g_color = true; // ANSI colors and UTF-8 box/bar characters, off for --once

// ---------------------------------------------------------------------------------------------
// formatting helpers
// ---------------------------------------------------------------------------------------------

static std::string fmt(const char * f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

// foreground colors close with "default foreground", so that a reverse-video row keeps its background
static std::string paint(int code, const std::string & s) {
    return g_color ? fmt("\033[%dm", code) + s + "\033[39m" : s;
}
static std::string red   (const std::string & s) { return paint(31, s); }
static std::string green (const std::string & s) { return paint(32, s); }
static std::string yellow(const std::string & s) { return paint(33, s); }
static std::string cyan  (const std::string & s) { return paint(36, s); }
static std::string bold  (const std::string & s) { return g_color ? "\033[1m" + s + "\033[22m" : s; }
static std::string dim   (const std::string & s) { return g_color ? "\033[2m" + s + "\033[22m" : s; }

// the 256-colour palette of the overview, the colours of FLE Link: pink only for what is running right now,
// green for done, grey for everything at rest (256 colours, because the macOS Terminal has no 24-bit colour)
enum : int {
    C_WHITE = 255, C_FG = 252, C_DIM = 245, C_FAINT = 240, C_LINE = 237, C_TRACK = 235, C_TAB = 236,
    C_PINK = 198, C_PINK_DIM = 125, C_CYAN = 74, C_CYAN_DIM = 31, C_GREEN = 114, C_YELLOW = 221, C_RED = 203,
    C_METER = 242, C_DRAFT = 103,
};
static std::string white(const std::string & s) { return g_color ? "\033[1;38;5;255m" + s + "\033[22;39m" : s; }

static double g_interval = 1.0; // poll interval, for the time axis of the charts

static std::string human_bytes(double b) {
    if (std::isnan(b)) { return "-"; }
    const char * u[] = { "B", "KiB", "MiB", "GiB", "TiB" };
    int i = 0;
    while (b >= 1024.0 && i < 4) { b /= 1024.0; i++; }
    return i == 0 ? fmt("%.0f %s", b, u[i]) : fmt("%.1f %s", b, u[i]);
}

static std::string human_count(double n) {
    if (std::isnan(n)) { return "-"; }
    if (n >= 1e9) { return fmt("%.2fG", n / 1e9); }
    if (n >= 1e6) { return fmt("%.2fM", n / 1e6); }
    if (n >= 1e4) { return fmt("%.1fk", n / 1e3); }
    return fmt("%.0f", n);
}

static std::string human_dur(double s) {
    if (std::isnan(s)) { return "-"; }
    const long t = (long) s;
    if (t >= 86400) { return fmt("%ldd %ldh", t / 86400, (t % 86400) / 3600); }
    if (t >= 3600)  { return fmt("%ldh %02ldm", t / 3600, (t % 3600) / 60); }
    if (t >= 60)    { return fmt("%ldm %02lds", t / 60, t % 60); }
    return fmt("%lds", t);
}

static std::string clock_str(time_t t) {
    struct tm tmv;
    localtime_r(&t, &tmv);
    char buf[16];
    strftime(buf, sizeof(buf), "%H:%M:%S", &tmv);
    return buf;
}

static std::string pct(double f) {
    return std::isnan(f) ? "-" : fmt("%.1f %%", 100.0 * f);
}

static std::string rate(double v) {
    return std::isnan(v) ? "-" : fmt("%.1f t/s", v);
}

// a bar of w cells for the fraction f in [0, 1]
static std::string bar(double f, int w) {
    if (std::isnan(f)) { f = 0; }
    f = std::min(1.0, std::max(0.0, f));
    const int n = (int) std::lround(f * w);
    std::string s;
    if (g_color) {
        for (int i = 0; i < w; i++) { s += i < n ? "█" : "░"; }
    } else {
        s = "[";
        for (int i = 0; i < w; i++) { s += i < n ? '#' : '-'; }
        s += "]";
    }
    return s;
}

// a small line chart of the last w values, scaled to the maximum
static std::string spark(const std::vector<double> & v, int w) {
    if (v.empty()) { return ""; }
    const size_t first = v.size() > (size_t) w ? v.size() - w : 0;
    double mx = 0;
    for (size_t i = first; i < v.size(); i++) {
        if (!std::isnan(v[i])) { mx = std::max(mx, v[i]); }
    }
    static const char * lv_u[] = { "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█" };
    static const char   lv_a[] = ".:-=+*#%";
    std::string s;
    for (size_t i = first; i < v.size(); i++) {
        if (std::isnan(v[i]) || mx <= 0 || v[i] <= 0) { s += g_color ? "▁" : "_"; continue; }
        const int k = std::min(7, (int) (v[i] / mx * 7.999));
        if (g_color) { s += lv_u[k]; } else { s += lv_a[k]; }
    }
    return s;
}

// visible width of a string with ANSI sequences and UTF-8
static int vis_len(const std::string & s) {
    int n = 0;
    for (size_t i = 0; i < s.size(); ) {
        const unsigned char c = s[i];
        if (c == 0x1b) {
            i++;
            if (i < s.size() && s[i] == '[') {
                i++;
                while (i < s.size() && !(s[i] >= 0x40 && s[i] <= 0x7e)) { i++; }
            }
            i++;
        } else {
            n++;
            i += c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
        }
    }
    return n;
}

// cut to w visible columns, pad with spaces if wanted
static std::string fit(const std::string & s, int w, bool pad) {
    std::string out;
    int n = 0;
    size_t i = 0;
    for (; i < s.size(); ) {
        const unsigned char c = s[i];
        if (c == 0x1b) {
            size_t j = i + 1;
            if (j < s.size() && s[j] == '[') {
                j++;
                while (j < s.size() && !(s[j] >= 0x40 && s[j] <= 0x7e)) { j++; }
            }
            j++;
            out.append(s, i, j - i);
            i = j;
            continue;
        }
        if (n >= w) { break; }
        const size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
        out.append(s, i, len);
        i += len;
        n++;
    }
    if (pad) { out.append(std::max(0, w - n), ' '); }
    return out;
}

// ---------------------------------------------------------------------------------------------
// HTTP: a plain GET over a socket (http only), enough for the status endpoints
// ---------------------------------------------------------------------------------------------

struct Url {
    std::string host = "127.0.0.1";
    int         port = 8080;
};

static bool parse_url(std::string u, Url & out) {
    if (u.rfind("http://", 0) == 0) {
        u = u.substr(7);
    } else if (u.rfind("https://", 0) == 0) {
        return false;
    }
    const size_t slash = u.find('/');
    if (slash != std::string::npos) { u = u.substr(0, slash); }
    const size_t colon = u.rfind(':');
    if (colon != std::string::npos && u.find(']') == std::string::npos) {
        out.host = u.substr(0, colon);
        out.port = atoi(u.c_str() + colon + 1);
    } else if (!u.empty()) {
        out.host = u;
    }
    return !out.host.empty() && out.port > 0 && out.port < 65536;
}

static bool http_get(const Url & url, const std::string & path, const std::string & key, int timeout_ms,
                     int & status, std::string & body, std::string & err) {
    status = 0;
    body.clear();

    struct addrinfo hints = {};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo * ai = nullptr;
    if (getaddrinfo(url.host.c_str(), std::to_string(url.port).c_str(), &hints, &ai) != 0 || !ai) {
        err = "cannot resolve " + url.host;
        return false;
    }

    int fd = -1;
    for (auto * a = ai; a; a = a->ai_next) {
        fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) { continue; }
        fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
        int rc = connect(fd, a->ai_addr, a->ai_addrlen);
        if (rc < 0 && errno == EINPROGRESS) {
            struct pollfd p = { fd, POLLOUT, 0 };
            if (poll(&p, 1, timeout_ms) == 1) {
                int e = 0;
                socklen_t l = sizeof(e);
                getsockopt(fd, SOL_SOCKET, SO_ERROR, &e, &l);
                rc = e == 0 ? 0 : -1;
            } else {
                rc = -1;
            }
        }
        if (rc == 0) { break; }
        close(fd);
        fd = -1;
    }
    freeaddrinfo(ai);
    if (fd < 0) {
        err = fmt("cannot connect to %s:%d", url.host.c_str(), url.port);
        return false;
    }
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) & ~O_NONBLOCK);
    struct timeval tv = { timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    std::string req = "GET " + path + " HTTP/1.1\r\nHost: " + url.host + ":" + std::to_string(url.port) +
                      "\r\nAccept: */*\r\nConnection: close\r\nUser-Agent: fle-status\r\n";
    if (!key.empty()) { req += "Authorization: Bearer " + key + "\r\n"; }
    req += "\r\n";
    for (size_t sent = 0; sent < req.size(); ) {
        const ssize_t n = send(fd, req.data() + sent, req.size() - sent, 0);
        if (n <= 0) { err = "send failed"; close(fd); return false; }
        sent += n;
    }

    std::string raw;
    char buf[16384];
    for (;;) {
        const ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (raw.empty()) { err = "timeout"; close(fd); return false; }
            break;
        }
        if (n == 0) { break; }
        raw.append(buf, n);
        if (raw.size() > (size_t) 64 << 20) { break; }
    }
    close(fd);

    const size_t he = raw.find("\r\n\r\n");
    if (raw.compare(0, 5, "HTTP/") != 0 || he == std::string::npos) {
        err = "bad response";
        return false;
    }
    const size_t sp = raw.find(' ');
    status = sp == std::string::npos ? 0 : atoi(raw.c_str() + sp + 1);

    std::string head = raw.substr(0, he);
    std::transform(head.begin(), head.end(), head.begin(), [](unsigned char c) { return std::tolower(c); });
    std::string rest = raw.substr(he + 4);
    if (head.find("transfer-encoding: chunked") != std::string::npos) {
        size_t i = 0;
        while (i < rest.size()) {
            const size_t e = rest.find("\r\n", i);
            if (e == std::string::npos) { break; }
            const size_t len = strtoul(rest.c_str() + i, nullptr, 16);
            if (len == 0) { break; }
            body.append(rest, e + 2, len);
            i = e + 2 + len + 2;
        }
    } else {
        body = std::move(rest);
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// the data: one snapshot per poll
// ---------------------------------------------------------------------------------------------

struct Metric {
    std::string name; // without the llamacpp: prefix
    std::string labels;
    double      v = 0;
};

struct Snap {
    double      t = 0;     // steady clock, seconds
    time_t      wall = 0;
    bool        reachable = false;
    std::string err;
    int         health_code = 0;
    std::string health;

    bool        has_metrics = false;
    std::string metrics_err;
    std::vector<Metric> m;

    bool        has_slots = false;
    json        slots;

    bool        has_log = false;
    json        log;
};

static std::vector<Metric> parse_metrics(const std::string & text) {
    std::vector<Metric> res;
    size_t i = 0;
    while (i < text.size()) {
        size_t e = text.find('\n', i);
        if (e == std::string::npos) { e = text.size(); }
        std::string line = text.substr(i, e - i);
        i = e + 1;
        if (line.empty() || line[0] == '#') { continue; }
        Metric m;
        size_t p = 0;
        while (p < line.size() && line[p] != '{' && line[p] != ' ') { p++; }
        m.name = line.substr(0, p);
        if (m.name.rfind("llamacpp:", 0) == 0) { m.name = m.name.substr(9); }
        if (p < line.size() && line[p] == '{') {
            bool q = false;
            size_t k = p + 1;
            for (; k < line.size(); k++) {
                if (line[k] == '"') { q = !q; }
                if (line[k] == '}' && !q) { break; }
            }
            m.labels = line.substr(p + 1, k > p + 1 ? k - p - 1 : 0);
            p = k + 1;
        }
        m.v = strtod(line.c_str() + p, nullptr);
        res.push_back(std::move(m));
    }
    return res;
}

static double mget(const Snap & s, const char * name, const char * label = nullptr) {
    for (const auto & m : s.m) {
        if (m.name == name && (!label || m.labels.find(label) != std::string::npos)) { return m.v; }
    }
    return NaN;
}

static std::string label_of(const Metric & m, const char * key) {
    const std::string k = std::string(key) + "=\"";
    const size_t a = m.labels.find(k);
    if (a == std::string::npos) { return ""; }
    const size_t b = m.labels.find('"', a + k.size());
    return m.labels.substr(a + k.size(), b - a - k.size());
}

struct Shared {
    std::mutex       mtx;
    std::deque<Snap> queue;
    json             props;
    bool             has_props = false;
};

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static Snap fetch(const Url & url, const std::string & key, Shared & sh, bool want_props) {
    Snap s;
    s.t    = now_s();
    s.wall = time(nullptr);
    std::string body, err;
    int code = 0;

    if (!http_get(url, "/health", key, 2000, code, body, err)) {
        s.err = err;
        return s;
    }
    s.reachable   = true;
    s.health_code = code;
    try {
        const json j = json::parse(body);
        if (j.contains("status")) {
            s.health = j["status"].get<std::string>();
        } else if (j.contains("error")) {
            s.health = j["error"].value("message", "error");
        }
    } catch (...) {
        s.health = code == 200 ? "ok" : "error";
    }
    if (code != 200 && code != 503) { s.err = fmt("/health returned %d", code); }
    if (code != 200) { return s; }

    if (http_get(url, "/metrics?keep_buckets=1", key, 3000, code, body, err) && code == 200) {
        s.has_metrics = true;
        s.m = parse_metrics(body);
    } else {
        s.metrics_err = err.empty() ? fmt("/metrics returned %d (start the server with --metrics)", code) : err;
    }
    if (http_get(url, "/slots", key, 3000, code, body, err) && code == 200) {
        try { s.slots = json::parse(body); s.has_slots = s.slots.is_array(); } catch (...) {}
    }
    if (s.has_metrics && http_get(url, "/fle/log", key, 3000, code, body, err) && code == 200) {
        try { s.log = json::parse(body); s.has_log = true; } catch (...) {}
    }
    if (want_props && http_get(url, "/props", key, 3000, code, body, err) && code == 200) {
        try {
            json j = json::parse(body);
            j.erase("chat_template");
            j.erase("chat_template_tool_use");
            j.erase("ui_settings");
            std::lock_guard<std::mutex> lock(sh.mtx);
            sh.props     = std::move(j);
            sh.has_props = true;
        } catch (...) {}
    }
    return s;
}

// ---------------------------------------------------------------------------------------------
// the model: history and what is derived from it
// ---------------------------------------------------------------------------------------------

struct Run {
    time_t start = 0;
    double dur = 0;
    double dec_tok = 0, dec_s = 0, pre_tok = 0, pre_s = 0;
    double pre_cached = NaN;     // prompt tokens taken from the prompt cache
    double steps = NaN, acc_tok = NaN; // draft verification steps and accepted draft tokens
    double draft = NaN; // acceptance
    double hit = NaN;   // MoE cache hit rate
};

static double ratio(double a, double b) { return b > 0 ? a / b : NaN; }

struct Model {
    std::deque<Snap> hist;
    json  props;
    bool  has_props = false;

    std::vector<double> dec_series, pre_series, hit_series;
    double dec_now = NaN, pre_now = NaN, dec_last = NaN, pre_last = NaN;
    std::deque<Run> runs;

    bool in_run = false;
    Snap run_start, run_last;

    const Snap & cur() const { return hist.back(); }
    bool has() const { return !hist.empty(); }

    static double d(const Snap & a, const Snap & b, const char * name, const char * label = nullptr) {
        const double x = mget(a, name, label), y = mget(b, name, label);
        return std::isnan(x) || std::isnan(y) ? NaN : y - x;
    }

    static Run make_run(const Snap & a, const Snap & b) {
        Run r;
        r.start      = a.wall;
        r.dur        = b.t - a.t;
        r.dec_tok    = d(a, b, "tokens_predicted_total");
        r.dec_s      = d(a, b, "tokens_predicted_seconds_total");
        r.pre_tok    = d(a, b, "prompt_tokens_total");
        r.pre_s      = d(a, b, "prompt_seconds_total");
        r.pre_cached = d(a, b, "prompt_tokens_cached_total");
        r.steps      = d(a, b, "spec_decode_num_drafts_total");
        r.acc_tok    = d(a, b, "spec_decode_num_accepted_tokens_total");
        r.draft      = ratio(r.acc_tok, d(a, b, "spec_decode_num_draft_tokens_total"));
        const double h = d(a, b, "moe_cache_hits_total", "target");
        const double m = d(a, b, "moe_cache_misses_total", "target");
        r.hit = ratio(h, h + m);
        return r;
    }

    // the run that is going on now, from its first poll to the last one
    bool live(Run & r) const {
        if (!in_run) { return false; }
        r = make_run(run_start, run_last);
        return true;
    }

    void close_run() {
        if (!in_run) { return; }
        in_run = false;
        Run r = make_run(run_start, run_last);
        if (r.dec_tok > 0 || r.pre_tok > 0) {
            runs.push_back(r);
            while (runs.size() > 50) { runs.pop_front(); }
        }
    }

    void push(Snap s) {
        if (!s.reachable || !s.has_metrics) {
            close_run();
            hist.push_back(std::move(s));
            while (hist.size() > 600) { hist.pop_front(); }
            return;
        }

        // the previous snapshot with metrics, for the rates
        const Snap * prev = nullptr;
        for (auto it = hist.rbegin(); it != hist.rend(); ++it) {
            if (it->has_metrics) { prev = &*it; break; }
        }
        if (prev) {
            const double dtok = d(*prev, s, "tokens_predicted_total");
            const double dsec = d(*prev, s, "tokens_predicted_seconds_total");
            const double ptok = d(*prev, s, "prompt_tokens_total");
            const double psec = d(*prev, s, "prompt_seconds_total");
            dec_now = dsec > 0 ? dtok / dsec : NaN;
            pre_now = psec > 0 ? ptok / psec : NaN;
            if (!std::isnan(dec_now)) { dec_last = dec_now; }
            if (!std::isnan(pre_now)) { pre_last = pre_now; }
            dec_series.push_back(std::isnan(dec_now) ? 0 : dec_now);
            pre_series.push_back(std::isnan(pre_now) ? 0 : pre_now);
            const double h = d(*prev, s, "moe_cache_hits_total", "target");
            const double m = d(*prev, s, "moe_cache_misses_total", "target");
            hit_series.push_back(ratio(h, h + m));
            for (auto * v : { &dec_series, &pre_series, &hit_series }) {
                while (v->size() > 300) { v->erase(v->begin()); }
            }

            const bool busy    = mget(s, "requests_processing") > 0;
            const bool changed = dtok > 0 || ptok > 0 || dsec > 0 || psec > 0;
            if (busy || changed) {
                if (!in_run) { in_run = true; run_start = *prev; }
                run_last = s;
            } else {
                close_run();
            }
        }
        hist.push_back(std::move(s));
        while (hist.size() > 600) { hist.pop_front(); }
    }

    // average over the whole uptime
    double dec_avg() const {
        if (!has() || !cur().has_metrics) { return NaN; }
        return ratio(mget(cur(), "tokens_predicted_total"), mget(cur(), "tokens_predicted_seconds_total"));
    }
    double pre_avg() const {
        if (!has() || !cur().has_metrics) { return NaN; }
        return ratio(mget(cur(), "prompt_tokens_total"), mget(cur(), "prompt_seconds_total"));
    }
};

// ---------------------------------------------------------------------------------------------
// the screens: each tab is a list of rows, a row may have detail lines that a click opens
// ---------------------------------------------------------------------------------------------

struct Row {
    std::string              text;
    std::vector<std::string> detail;
    bool                     head = false;
};

// the overview is drawn as a picture (draw_overview); the other tabs are lists of rows
enum { TAB_OVERVIEW = 0, TAB_SLOTS, TAB_CACHE, TAB_LOG, TAB_DETAILS, N_TABS };
static const char * TAB_NAMES[N_TABS] = { "Overview", "Slots", "Cache", "Log", "Details" };

static std::string label(const char * s) { return dim(fmt("%-13s", s)); }

static Row head(const std::string & s) { Row r; r.head = true; r.text = white(s); return r; }

static Row row(const std::string & s, std::vector<std::string> detail = {}) {
    Row r;
    r.text   = s;
    r.detail = std::move(detail);
    return r;
}

struct State {
    std::string state;  // text with color
    int    n_busy = 0;
    int    n_slots = 0;
};

static State get_state(const Model & md) {
    State st;
    const Snap & s = md.cur();
    if (!s.reachable) { st.state = red("DOWN"); return st; }
    if (s.health_code == 503) { st.state = yellow("LOADING"); return st; }
    if (!std::isnan(mget(s, "slots_total"))) {
        st.n_slots = (int) std::lround(mget(s, "slots_total"));
    } else {
        st.n_slots = md.has_props ? md.props.value("total_slots", 0) : (s.has_slots ? (int) s.slots.size() : 0);
    }
    double busy = mget(s, "requests_processing");
    if (std::isnan(busy)) {
        busy = 0;
        if (s.has_slots) { for (const auto & sl : s.slots) { if (sl.value("is_processing", false)) { busy++; } } }
    }
    st.n_busy = (int) busy;
    if (md.has_props && md.props.value("is_sleeping", false)) { st.state = dim("SLEEPING"); return st; }
    st.state = st.n_busy > 0 ? yellow("BUSY") : green("IDLE");
    return st;
}

static std::vector<std::pair<int, double>> accept_positions(const Snap & s) {
    std::vector<std::pair<int, double>> v;
    for (const auto & m : s.m) {
        if (m.name == "spec_decode_num_accepted_tokens_per_pos_total") {
            v.push_back({ atoi(label_of(m, "position").c_str()), m.v });
        }
    }
    std::sort(v.begin(), v.end());
    return v;
}

struct Dev { std::string name, type; double used, total; };
static std::vector<Dev> devices_of(const Snap & s) {
    std::vector<Dev> v;
    for (const auto & m : s.m) {
        if (m.name == "device_memory_total_bytes") {
            Dev d;
            d.name  = label_of(m, "device");
            d.type  = label_of(m, "type");
            d.total = m.v;
            d.used  = 0;
            for (const auto & u : s.m) {
                if (u.name == "device_memory_used_bytes" && label_of(u, "device") == d.name) { d.used = u.v; }
            }
            v.push_back(d);
        }
    }
    return v;
}

static const int BAR_W = 24;

static std::string moe_line(const Snap & s, const char * model, double * hit_out = nullptr) {
    const std::string lb = fmt("model=\"%s\"", model);
    const double h = mget(s, "moe_cache_hits_total", lb.c_str());
    const double m = mget(s, "moe_cache_misses_total", lb.c_str());
    if (std::isnan(h)) { return ""; }
    const double f = ratio(h, h + m);
    if (hit_out) { *hit_out = f; }
    return fmt("%s %s  hits %s, misses %s", bar(f, BAR_W).c_str(), pct(f).c_str(), human_count(h).c_str(), human_count(m).c_str());
}

static std::vector<Row> tab_status(const Model & md) {
    std::vector<Row> rows;
    const Snap & s = md.cur();
    const State st = get_state(md);

    rows.push_back(head("Server"));
    {
        std::string t = label("State") + st.state;
        if (s.reachable && s.health_code == 200) { t += fmt("  %d/%d slots busy", st.n_busy, st.n_slots); }
        if (s.health_code == 503) { t += "  " + s.health; }
        std::vector<std::string> det;
        if (!s.reachable) { det.push_back("cannot reach the server: " + s.err); }
        if (!s.has_metrics && s.reachable && s.health_code == 200) { det.push_back(s.metrics_err); }
        if (!s.err.empty() && s.reachable) { det.push_back(s.err); }
        rows.push_back(row(t, det));
    }
    if (md.has_props) {
        const auto & p = md.props;
        const std::string path = p.value("model_path", "");
        // without -a the alias is the path: the file's name reads better
        const std::string name = model_name(p);
        rows.push_back(row(label("Model") + bold(name) + "  " + p.value("model_ftype", ""),
                           { "file: " + path, "alias: " + p.value("model_alias", "") }));
        rows.push_back(row(label("Build") + p.value("build_info", "?")));
        const int n_ctx = p.contains("default_generation_settings") ? p["default_generation_settings"].value("n_ctx", 0) : 0;
        rows.push_back(row(label("Slots") + fmt("%d, context %d tokens per slot", st.n_slots, n_ctx)));
    }
    if (s.has_metrics) {
        rows.push_back(row(label("Uptime") + human_dur(mget(s, "uptime_seconds"))));
    }

    if (s.has_metrics) {
        rows.push_back(head("Speed"));
        const double pavg = md.pre_avg(), davg = md.dec_avg();
        rows.push_back(row(label("Prefill") + fmt("%-12s", rate(md.pre_now).c_str()) + dim(fmt(" last %s, avg %s   ", rate(md.pre_last).c_str(), rate(pavg).c_str())) +
                               spark(md.pre_series, 40),
                           { fmt("prompt tokens processed: %s (+%s from the prompt cache)", human_count(mget(s, "prompt_tokens_total")).c_str(),
                                 human_count(mget(s, "prompt_tokens_cached_total")).c_str()),
                             fmt("prompt time: %s", human_dur(mget(s, "prompt_seconds_total")).c_str()),
                             "now = tokens per second of prompt time in the last poll; 0 shows as _" }));
        rows.push_back(row(label("Decode") + bold(fmt("%-12s", rate(md.dec_now).c_str())) + dim(fmt(" last %s, avg %s   ", rate(md.dec_last).c_str(), rate(davg).c_str())) +
                               spark(md.dec_series, 40),
                           { fmt("tokens generated: %s in %s of decode time", human_count(mget(s, "tokens_predicted_total")).c_str(),
                                 human_dur(mget(s, "tokens_predicted_seconds_total")).c_str()),
                             fmt("llama_decode calls: %s, busy slots per call %.2f", human_count(mget(s, "n_decode_total")).c_str(),
                                 mget(s, "n_busy_slots_per_decode")),
                             "now = tokens per second of decode time in the last poll" }));

        const double dr = mget(s, "spec_decode_num_draft_tokens_total");
        const double ac = mget(s, "spec_decode_num_accepted_tokens_total");
        if (!std::isnan(dr) && dr > 0) {
            const auto pos = accept_positions(s);
            const double steps = mget(s, "spec_decode_num_drafts_total");
            std::string line = label("Draft") + fmt("%.2f accepted", ac / dr);
            std::string pp;
            std::vector<std::string> det = { fmt("drafted %s, accepted %s, verification steps %s", human_count(dr).c_str(),
                                                  human_count(ac).c_str(), human_count(steps).c_str()) };
            for (const auto & pr : pos) {
                const double f = ratio(pr.second, steps);
                if (pr.first < 8) { pp += fmt(" %d:%.0f%%", pr.first + 1, 100 * f); }
                det.push_back(fmt("position %d  %s %s", pr.first + 1, bar(f, 20).c_str(), pct(f).c_str()));
            }
            rows.push_back(row(line + dim("   by position" + pp), det));
        }

        rows.push_back(head("Memory"));
        const std::string moe = moe_line(s, "target");
        if (!moe.empty()) {
            rows.push_back(row(label("Expert cache") + moe, { "see the Cache tab" }));
        }
        const double kvu = mget(s, "kv_cells_used"), kvt = mget(s, "kv_cells_total");
        if (!std::isnan(kvt) && kvt > 0) {
            rows.push_back(row(label("KV cache") + bar(kvu / kvt, BAR_W) + " " + pct(kvu / kvt) + fmt("  %s / %s cells", human_count(kvu).c_str(), human_count(kvt).c_str()),
                               { "cells in use = tokens held by the slots (prompt cache included)" }));
        }
        for (const auto & dv : devices_of(s)) {
            if (dv.type == "gpu") {
                rows.push_back(row(label(("VRAM " + dv.name).c_str()) + bar(dv.used / dv.total, BAR_W) + " " +
                                   fmt("%.1f / %.1f GiB", dv.used / 1073741824.0, dv.total / 1073741824.0),
                                   { "used by all processes on this device, as the driver reports it" }));
            }
        }
        for (const auto & dv : devices_of(s)) {
            if (dv.type == "cpu") {
                const double rss = mget(s, "process_resident_bytes");
                const bool   host = dv.used > 0 || std::isnan(rss);
                const double used = host ? dv.used : rss;
                rows.push_back(row(label("RAM") + bar(used / dv.total, BAR_W) + " " +
                                   fmt("%s%.1f / %.1f GiB", host ? "" : "server ", used / 1073741824.0, dv.total / 1073741824.0) +
                                   (std::isnan(rss) || !host ? "" : "  server " + human_bytes(rss)),
                                   { "RAM of the host (all processes), and the resident set of llama-server" }));
            }
        }
        const double cc = mget(s, "ctx_checkpoints_created_total"), cr = mget(s, "ctx_checkpoints_restored_total");
        rows.push_back(row(label("Checkpoints") + fmt("%s created, %s restored", human_count(cc).c_str(), human_count(cr).c_str())));
    } else if (s.reachable && s.health_code == 200) {
        rows.push_back(head("Speed"));
        rows.push_back(row(dim("no metrics: start llama-server with --metrics")));
    }

    rows.push_back(head("Last runs"));
    if (md.runs.empty()) {
        rows.push_back(row(dim("none since fle-status started (it sees a run while it watches; the totals are under Speed)")));
    }
    int shown = 0;
    for (auto it = md.runs.rbegin(); it != md.runs.rend() && shown < 5; ++it, ++shown) {
        rows.push_back(row(fmt("%s  %5s  prefill %s (%s tok)  decode %s (%s tok)  draft %s", clock_str(it->start).c_str(), human_dur(it->dur).c_str(),
                               rate(ratio(it->pre_tok, it->pre_s)).c_str(), human_count(it->pre_tok).c_str(),
                               rate(ratio(it->dec_tok, it->dec_s)).c_str(), human_count(it->dec_tok).c_str(),
                               std::isnan(it->draft) ? "-" : fmt("%.2f", it->draft).c_str())));
    }

    rows.push_back(head("Warnings"));
    if (s.has_metrics) {
        rows.push_back(row(label("Since start") + fmt("%.0f warnings, %.0f errors", mget(s, "log_warnings_total"), mget(s, "log_errors_total"))));
    }
    if (s.has_log) {
        const auto & lines = s.log["lines"];
        int n = 0;
        for (auto it = lines.rbegin(); it != lines.rend() && n < 3; ++it, ++n) {
            const bool er = it->value("level", "") == "error";
            const std::string msg = it->value("msg", "");
            rows.push_back(row(dim(clock_str((time_t) it->value("t", 0))) + " " + (er ? red("error ") : yellow("warn  ")) + msg, { msg }));
        }
    }
    return rows;
}

static std::vector<Row> tab_slots(const Model & md) {
    std::vector<Row> rows;
    const Snap & s = md.cur();
    rows.push_back(head("Slots"));
    if (!s.has_slots) {
        rows.push_back(row(dim(s.reachable ? "no slot data (GET /slots is disabled with --no-slots)" : "no connection")));
    } else {
        for (const auto & sl : s.slots) {
            const bool busy = sl.value("is_processing", false);
            const int n_ctx = sl.value("n_ctx", 0);
            const int n_prompt = sl.value("n_prompt_tokens", 0);
            int n_dec = 0, n_rem = 0;
            if (sl.contains("next_token") && sl["next_token"].is_array() && !sl["next_token"].empty()) {
                n_dec = sl["next_token"][0].value("n_decoded", 0);
                n_rem = sl["next_token"][0].value("n_remain", 0);
            }
            std::string t = fmt("#%-2d ", sl.value("id", 0)) + (busy ? yellow("busy") : green("idle")) + "  ";
            t += fmt("prompt %d tok", n_prompt);
            if (sl.contains("n_prompt_tokens_cache")) { t += fmt(" (%d from cache)", sl.value("n_prompt_tokens_cache", 0)); }
            t += fmt("  decoded %d", n_dec);
            if (busy) { t += fmt("  remaining %d", n_rem); }
            t += fmt("  ctx %d", n_ctx);
            if (sl.value("speculative", false)) { t += "  " + dim("draft"); }
            std::vector<std::string> det;
            const std::string dump = sl.dump(2);
            size_t i = 0;
            while (i < dump.size() && det.size() < 60) {
                size_t e = dump.find('\n', i);
                if (e == std::string::npos) { e = dump.size(); }
                det.push_back(dump.substr(i, e - i));
                i = e + 1;
            }
            rows.push_back(row(t, det));
        }
    }

    rows.push_back(head("Runs (busy periods, newest first)"));
    if (md.runs.empty()) { rows.push_back(row(dim("none since fle-status started"))); }
    for (auto it = md.runs.rbegin(); it != md.runs.rend(); ++it) {
        rows.push_back(row(fmt("%s  %5s  prefill %s (%s tok)  decode %s (%s tok)  draft %s  moe hit %s", clock_str(it->start).c_str(), human_dur(it->dur).c_str(),
                               rate(ratio(it->pre_tok, it->pre_s)).c_str(), human_count(it->pre_tok).c_str(),
                               rate(ratio(it->dec_tok, it->dec_s)).c_str(), human_count(it->dec_tok).c_str(),
                               std::isnan(it->draft) ? "-" : fmt("%.2f", it->draft).c_str(), pct(it->hit).c_str()),
                           { "a run is a stretch of polls with work going on; slots of several requests are merged",
                             fmt("duration %s, prompt time %s, decode time %s", human_dur(it->dur).c_str(), human_dur(it->pre_s).c_str(), human_dur(it->dec_s).c_str()) }));
    }
    return rows;
}

static std::vector<Row> tab_cache(const Model & md) {
    std::vector<Row> rows;
    const Snap & s = md.cur();
    if (!s.has_metrics) {
        rows.push_back(row(dim("no metrics: start llama-server with --metrics")));
        return rows;
    }

    for (const char * model : { "target", "draft" }) {
        const std::string lb = fmt("model=\"%s\"", model);
        const double h = mget(s, "moe_cache_hits_total", lb.c_str());
        if (std::isnan(h)) {
            if (std::string(model) == "target") {
                rows.push_back(head("Expert cache"));
                rows.push_back(row(dim("this model runs without an expert cache (--moe-cache-size)")));
            }
            continue;
        }
        const double m = mget(s, "moe_cache_misses_total", lb.c_str());
        const double mc = mget(s, "moe_cache_misses_cpu_total", lb.c_str());
        const double up = mget(s, "moe_cache_uploaded_bytes_total", lb.c_str());
        const double cp = mget(s, "moe_cache_copied_experts_total", lb.c_str());
        rows.push_back(head(std::string("Expert cache, ") + model + " model"));
        rows.push_back(row(label("Hit rate") + bar(ratio(h, h + m), BAR_W) + " " + pct(ratio(h, h + m)),
                           { fmt("hits %.0f, misses %.0f since start", h, m) }));
        if (std::string(model) == "target") {
            rows.push_back(row(label("Last 5 min") + spark(md.hit_series, 60), { "hit rate per poll, scaled to the maximum" }));
        }
        rows.push_back(row(label("Hits") + human_count(h), { fmt("%.0f lookups served from the device cache", h) }));
        rows.push_back(row(label("Misses") + human_count(m) + (m > 0 && !std::isnan(mc) ? fmt("  (%.0f %% on the CPU)", 100 * mc / m) : ""),
                           { fmt("misses %.0f, of these computed on the CPU %.0f", m, mc) }));
        rows.push_back(row(label("Uploaded") + human_bytes(up), { "host to device bytes uploaded for misses",
                                                                   fmt("copied from the cache for large batches: %.0f experts", cp) }));
        // upload rate over the history
        if (md.hist.size() >= 2) {
            const Snap * a = nullptr;
            for (auto it = md.hist.rbegin(); it != md.hist.rend(); ++it) {
                if (it->has_metrics && s.t - it->t >= 10) { a = &*it; break; }
            }
            if (a) {
                const double du = mget(s, "moe_cache_uploaded_bytes_total", lb.c_str()) - mget(*a, "moe_cache_uploaded_bytes_total", lb.c_str());
                rows.push_back(row(label("Upload rate") + human_bytes(du / (s.t - a->t)) + "/s" + dim(fmt("  (over %.0f s)", s.t - a->t))));
            }
        }
    }

    rows.push_back(head("Draft acceptance by position"));
    const auto pos = accept_positions(s);
    const double steps = mget(s, "spec_decode_num_drafts_total");
    if (pos.empty()) {
        rows.push_back(row(dim("no speculative decoding yet")));
    }
    for (const auto & pr : pos) {
        const double f = ratio(pr.second, steps);
        rows.push_back(row(label(fmt("position %d", pr.first + 1).c_str()) + bar(f, BAR_W) + " " + pct(f),
                           { fmt("accepted %.0f of %.0f verification steps", pr.second, steps) }));
    }

    rows.push_back(head("KV cache and checkpoints"));
    const double kvu = mget(s, "kv_cells_used"), kvt = mget(s, "kv_cells_total");
    if (!std::isnan(kvt) && kvt > 0) {
        rows.push_back(row(label("KV cells") + bar(kvu / kvt, BAR_W) + " " + pct(kvu / kvt) + fmt("  %.0f / %.0f", kvu, kvt),
                           { "cells in use = tokens held by the slots (prompt cache included)" }));
    }
    rows.push_back(row(label("Checkpoints") + fmt("%.0f created, %.0f restored", mget(s, "ctx_checkpoints_created_total"), mget(s, "ctx_checkpoints_restored_total")),
                       { "context checkpoints: snapshots of the state that let a later prompt skip the prefill of a shared prefix" }));

    rows.push_back(head("Devices"));
    for (const auto & dv : devices_of(s)) {
        rows.push_back(row(label(dv.name.c_str()) + bar(dv.used / dv.total, BAR_W) + " " +
                           fmt("%.1f / %.1f GiB", dv.used / 1073741824.0, dv.total / 1073741824.0) + dim("  " + dv.type),
                           { fmt("free %.2f GiB", (dv.total - dv.used) / 1073741824.0) }));
    }
    const double rss = mget(s, "process_resident_bytes");
    if (!std::isnan(rss)) { rows.push_back(row(label("llama-server") + human_bytes(rss) + " resident")); }
    return rows;
}

static std::vector<Row> tab_log(const Model & md) {
    std::vector<Row> rows;
    const Snap & s = md.cur();
    rows.push_back(head("Warnings and errors (newest first)"));
    if (!s.has_log) {
        rows.push_back(row(dim(s.has_metrics ? "no log data" : "no log: start llama-server with --metrics")));
        return rows;
    }
    rows.push_back(row(fmt("%lld warnings and %lld errors since start", (long long) s.log.value("warnings", 0), (long long) s.log.value("errors", 0))));
    const auto & lines = s.log["lines"];
    for (auto it = lines.rbegin(); it != lines.rend(); ++it) {
        const bool er = it->value("level", "") == "error";
        const std::string msg = it->value("msg", "");
        rows.push_back(row(dim(clock_str((time_t) it->value("t", 0))) + " " + (er ? red("error ") : yellow("warn  ")) + msg,
                           { msg }));
    }
    if (lines.empty()) { rows.push_back(row(dim("nothing logged"))); }
    return rows;
}

static std::vector<Row> build_tab(int tab, const Model & md) {
    if (!md.has()) { return { row(dim("waiting for the first poll")) }; }
    switch (tab) {
        case TAB_SLOTS: return tab_slots(md);
        case TAB_CACHE: return tab_cache(md);
        case TAB_LOG:   return tab_log(md);
        default:        return tab_status(md); // the details, and the rows behind the overview (--once)
    }
}

// ---------------------------------------------------------------------------------------------
// the overview: a picture of cells instead of a list of rows (decode large, tiles, the last runs)
// ---------------------------------------------------------------------------------------------

static int u8len(unsigned char c) { return c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4; }

static const char * LV[8] = { "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█" };

struct Cell {
    std::string g = " ";
    int  fg = -1;
    int  bg = -1;
    bool b  = false;
};

struct Canvas {
    int w, h;
    std::vector<Cell> c;

    Canvas(int w_, int h_) : w(std::max(1, w_)), h(std::max(1, h_)), c((size_t) std::max(1, w_) * std::max(1, h_)) {}

    // writes s from column x, at most maxw cells (-1: to the edge); returns the column after it
    int put(int x, int y, const std::string & s, int fg = -1, bool b = false, int bg = -1, int maxw = -1) {
        int n = 0;
        for (size_t i = 0; i < s.size(); ) {
            const int len = u8len(s[i]);
            if (maxw >= 0 && n >= maxw) { break; }
            if (x >= 0 && x < w && y >= 0 && y < h) {
                Cell & k = c[(size_t) y * w + x];
                k.g.assign(s, i, len);
                k.fg = fg;
                k.bg = bg;
                k.b  = b;
            }
            x++;
            n++;
            i += len;
        }
        return x;
    }
    int right(int x_end, int y, const std::string & s, int fg = -1, bool b = false) {
        return put(x_end - vis_len(s), y, s, fg, b);
    }
    void rep(int x, int y, int n, const char * g, int fg) {
        for (int i = 0; i < n; i++) { put(x + i, y, g, fg); }
    }
    void box(int x, int y, int bw, int bh, const std::string & title, const std::string & tr = "") {
        put(x, y, "╭", C_LINE);
        rep(x + 1, y, bw - 2, "─", C_LINE);
        put(x + bw - 1, y, "╮", C_LINE);
        for (int i = 1; i < bh - 1; i++) {
            put(x, y + i, "│", C_LINE);
            put(x + bw - 1, y + i, "│", C_LINE);
        }
        put(x, y + bh - 1, "╰", C_LINE);
        rep(x + 1, y + bh - 1, bw - 2, "─", C_LINE);
        put(x + bw - 1, y + bh - 1, "╯", C_LINE);
        if (!title.empty()) { put(x + 2, y, " " + title + " ", C_DIM, false, -1, bw - 4); }
        if (!tr.empty() && vis_len(title) + vis_len(tr) + 8 < bw) { right(x + bw - 2, y, " " + tr + " ", C_FAINT); }
    }
    void meter(int x, int y, int n, double f, int on, int off = C_TRACK) {
        if (std::isnan(f)) { f = 0; }
        f = std::min(1.0, std::max(0.0, f));
        const int k = (int) std::lround(f * n);
        rep(x, y, k, "█", on);
        rep(x + k, y, n - k, "█", off);
    }
    // one row of the last n values, scaled to mx (or to their maximum if mx <= 0); right-aligned, newest right
    void spark(int x, int y, int n, const std::vector<double> & v, double mx, int fg) {
        const size_t first = v.size() > (size_t) n ? v.size() - n : 0;
        if (!(mx > 0)) {
            mx = 0;
            for (size_t i = first; i < v.size(); i++) { if (!std::isnan(v[i])) { mx = std::max(mx, v[i]); } }
        }
        int xx = x + n - (int) (v.size() - first);
        for (size_t i = first; i < v.size(); i++, xx++) {
            const double a = v[i];
            if (std::isnan(a) || a <= 0 || mx <= 0) { continue; }
            put(xx, y, LV[std::min(7, (int) (a / mx * 7.999))], fg);
        }
    }
    // a column chart, rows high, eight steps per row; right-aligned, newest right
    void cols(int x, int y, int n, int rows, const std::vector<double> & v, double mx, int fg) {
        const size_t first = v.size() > (size_t) n ? v.size() - n : 0;
        int xx = x + n - (int) (v.size() - first);
        for (size_t i = first; i < v.size(); i++, xx++) {
            const double a = v[i];
            if (std::isnan(a) || a <= 0 || mx <= 0) { continue; }
            const int units = std::max(1, (int) std::lround(std::min(1.0, a / mx) * rows * 8));
            for (int r = 0; r < rows; r++) {
                const int f = units - (rows - 1 - r) * 8;
                if (f > 0) { put(xx, y + r, f >= 8 ? "█" : LV[f - 1], fg); }
            }
        }
    }
    // one screen row with SGR codes, exactly w cells
    std::string row(int y) const {
        std::string out = "\033[0m";
        int cf = -1, cb = -1;
        bool cbold = false;
        for (int x = 0; x < w; x++) {
            const Cell & k = c[(size_t) y * w + x];
            if (k.fg != cf || k.bg != cb || k.b != cbold) {
                out += "\033[0m";
                if (k.b) { out += "\033[1m"; }
                if (k.fg >= 0) { out += fmt("\033[38;5;%dm", k.fg); }
                if (k.bg >= 0) { out += fmt("\033[48;5;%dm", k.bg); }
                cf = k.fg; cb = k.bg; cbold = k.b;
            }
            out += k.g;
        }
        return out + "\033[0m";
    }
};

// digits three rows high; returns the column after them
static int big_digits(Canvas & cv, int x, int y, const std::string & s, int fg) {
    static const char * D[10][3] = {
        { "█▀█", "█ █", "█▄█" }, { "▄█ ", " █ ", "▄█▄" }, { "▀▀█", "█▀▀", "█▄▄" }, { "▀▀█", " ▀█", "▄▄█" },
        { "█ █", "▀▀█", "  █" }, { "█▀▀", "▀▀█", "▄▄█" }, { "█▀▀", "█▀█", "█▄█" }, { "▀▀█", "  █", "  █" },
        { "█▀█", "█▀█", "█▄█" }, { "█▀█", "▀▀█", "▄▄█" },
    };
    for (const char ch : s) {
        if (ch >= '0' && ch <= '9') {
            for (int r = 0; r < 3; r++) { cv.put(x, y + r, D[ch - '0'][r], fg); }
            x += 4;
        } else if (ch == '.') {
            cv.put(x, y + 2, "▄", fg);
            x += 2;
        } else if (ch == '-') {
            cv.put(x, y + 1, "▄▄▄", fg);
            x += 4;
        } else {
            x += 2;
        }
    }
    return x;
}

static std::string grouped(double v) {
    if (std::isnan(v)) { return "-"; }
    const std::string s = fmt("%.0f", std::fabs(v));
    std::string out;
    for (size_t i = 0; i < s.size(); i++) {
        if (i > 0 && (s.size() - i) % 3 == 0) { out += ','; }
        out += s[i];
    }
    return v < 0 ? "-" + out : out;
}
static std::string kcount(double v) {
    if (std::isnan(v)) { return "-"; }
    if (v >= 1e6) { return fmt("%.1fM", v / 1e6); }
    if (v >= 1e3) { return fmt("%.1fk", v / 1e3); }
    return fmt("%.0f", v);
}
static std::string num1(double v) { return std::isnan(v) ? "-" : fmt("%.1f", v); }
static std::string gib(double b)  { return std::isnan(b) ? "-" : fmt("%.1f", b / 1073741824.0); }

// what the server does right now, and the slot it does it in
struct Now {
    std::string word = "waiting";
    int    color   = C_DIM;
    bool   reading = false, writing = false;
    int    slot = -1, n_slots = 0, n_busy = 0, queued = 0;
    double n_ctx = NaN, prompt = NaN, reply = NaN;
};

static Now get_now(const Model & md) {
    Now n;
    if (!md.has()) { return n; }
    const Snap & s = md.cur();
    if (!s.reachable)          { n.word = "down";              n.color = C_RED;    return n; }
    if (s.health_code == 503)  { n.word = "loading the model"; n.color = C_YELLOW; return n; }
    const State st = get_state(md);
    n.n_slots = st.n_slots;
    n.n_busy  = st.n_busy;
    const double q = mget(s, "requests_deferred");
    n.queued = std::isnan(q) ? 0 : (int) q;

    // the slot to show: the first busy one, else the first
    const json * pick = nullptr;
    if (s.has_slots) {
        for (const auto & sl : s.slots) { if (sl.value("is_processing", false)) { pick = &sl; break; } }
        if (!pick && !s.slots.empty()) { pick = &s.slots[0]; }
    }
    double dec = 0;
    if (pick) {
        n.slot  = pick->value("id", 0);
        n.n_ctx = pick->value("n_ctx", 0);
        if (pick->contains("next_token") && (*pick)["next_token"].is_array() && !(*pick)["next_token"].empty()) {
            dec = (*pick)["next_token"][0].value("n_decoded", 0);
        }
        n.reply = dec;
        if (pick->contains("n_prompt_tokens_processed")) {
            n.prompt = pick->value("n_prompt_tokens_processed", 0) + pick->value("n_prompt_tokens_cache", 0);
        } else {
            n.prompt = pick->value("n_prompt_tokens", 0);
        }
    }
    if (md.has_props && md.props.value("is_sleeping", false)) { n.word = "sleeping"; return n; }
    if (n.n_busy > 0) {
        const bool writes = pick ? dec > 0 : !std::isnan(md.dec_now);
        n.writing = writes;
        n.reading = !writes;
        n.word    = writes ? "writing a reply" : "reading the prompt";
        n.color   = writes ? C_PINK : C_CYAN;
    } else {
        n.word = "idle";
    }
    return n;
}

// without -a the alias is the model's path: the file's name, without .gguf, reads better
static std::string model_name(const json & props) {
    std::string name = props.value("model_alias", "?");
    const size_t s = name.find_last_of("/\\");
    if (s != std::string::npos) {
        name = name.substr(s + 1);
    }
    if (name.size() > 5 && name.compare(name.size() - 5, 5, ".gguf") == 0) {
        name.resize(name.size() - 5);
    }
    return name;
}

static void draw_header(Canvas & cv, std::vector<std::pair<int, int>> & tab_x, int tab, const Model & md, const std::string & url) {
    const int W = cv.w;
    int x = cv.put(1, 0, "FLE", C_WHITE, true);
    x = cv.put(x + 1, 0, "status", C_DIM) + 3;
    if (md.has_props) {
        // the name never runs into the state and the clock on the right
        std::string name = model_name(md.props);
        const int room = std::max(8, W / 2 - x);
        if ((int) name.size() > room) {
            name = name.substr(0, room - 1) + "~";
        }
        x = cv.put(x, 0, name, C_WHITE, true);
        const int n_ctx = md.props.contains("default_generation_settings") ? md.props["default_generation_settings"].value("n_ctx", 0) : 0;
        if (n_ctx > 0) { cv.put(x, 0, n_ctx % 1024 == 0 ? fmt(" · %dK context", n_ctx / 1024) : fmt(" · %d context", n_ctx), C_DIM); }
    }
    const Now n = get_now(md);
    const std::string clk = md.has() ? clock_str(md.cur().wall) : "";
    const int cx = W - 1 - (int) clk.size();
    cv.put(cx, 0, clk, C_DIM);
    cv.right(cx - 2, 0, " ● " + n.word, n.color, n.reading || n.writing);

    tab_x.assign(N_TABS, { 0, 0 });
    x = 1;
    for (int i = 0; i < N_TABS; i++) {
        const std::string name = fmt(" %d %s ", i + 1, TAB_NAMES[i]);
        tab_x[i] = { x, x + (int) name.size() };
        if (i == tab) { cv.put(x, 1, name, C_WHITE, true, C_TAB); } else { cv.put(x, 1, name, C_DIM); }
        x += (int) name.size() + 1;
    }
    if (x + vis_len(url) + 2 < W) { cv.right(W - 1, 1, url, C_FAINT); }
    cv.rep(0, 2, W, "─", C_LINE);
}

static void draw_footer(Canvas & cv, int tab) {
    const int y = cv.h - 1;
    int x = 1;
    auto key = [&](const char * k, const char * t) {
        x = cv.put(x, y, k, C_WHITE, true);
        x = cv.put(x + 1, y, t, C_DIM) + 3;
    };
    key("1-5", "views");
    if (tab == TAB_OVERVIEW) {
        key("click", "a tab");
    } else {
        key("↑↓", "select");
        key("Enter", "details");
        key("PgUp/PgDn", "scroll");
    }
    const std::string q = "q closes, the server keeps running";
    if (x + vis_len(q) < cv.w) { cv.right(cv.w - 1, y, q, C_FAINT); } else { cv.right(cv.w - 1, y, "q quit", C_FAINT); }
}

// the Now line and the context of the slot as one strip: prompt, reply, free
static void draw_now(Canvas & cv, const Now & n, int y) {
    const int W = cv.w;
    int x = cv.put(1, y, "Now", C_WHITE, true) + 3;
    const struct { const char * w; bool on; int c; } words[] = {
        { "idle",    !n.reading && !n.writing, C_DIM },
        { "reading", n.reading,                C_CYAN },
        { "writing", n.writing,                C_PINK },
    };
    for (const auto & w : words) {
        x = cv.put(x, y, w.on ? std::string("[") + w.w + "]" : std::string(" ") + w.w + " ", w.on ? w.c : C_FAINT, w.on && w.c != C_DIM) + 2;
    }
    x = cv.put(x, y, fmt("queued %d", n.queued), n.queued > 0 ? C_YELLOW : C_FAINT);
    if (n.slot >= 0) {
        const std::string used = kcount(n.prompt + n.reply) + " / " + kcount(n.n_ctx);
        std::string info = fmt("slot %d", n.slot) + (n.n_slots > 1 ? fmt(" of %d", n.n_slots) : "") + "   prompt " + grouped(n.prompt);
        if (n.reply > 0) { info += "  reply " + grouped(n.reply); }
        info += "   " + used;
        if (x + 3 + vis_len(info) >= W) { info = fmt("slot %d  ", n.slot) + used; }
        if (x + 3 + vis_len(info) < W) { cv.right(W - 1, y, info, C_DIM); }
    }
    const int sw = W - 2;
    if (n.n_ctx > 0) {
        int a = (int) std::lround(std::min(1.0, n.prompt / n.n_ctx) * sw);
        int b = (int) std::lround(std::min(1.0, n.reply / n.n_ctx) * sw);
        if (n.prompt > 0) { a = std::max(a, 1); }
        if (n.reply > 0)  { b = std::max(b, 1); }
        b = std::min(b, sw - a);
        cv.rep(1, y + 1, a, "━", n.reading ? C_CYAN : n.writing ? C_CYAN_DIM : C_FAINT);
        cv.rep(1 + a, y + 1, b, "━", n.writing ? C_PINK : C_FAINT);
        cv.rep(1 + a + b, y + 1, sw - a - b, "━", C_TRACK);
    }
}

// the runs as a table, the one going on first; from row y to row last
static void draw_runs(Canvas & cv, const Model & md, const Now & n, int y, int last) {
    if (y + 2 > last) { return; }
    const int W = cv.w;
    cv.put(1, y, "Recent runs", C_WHITE, true);
    const std::string note = "a run is one busy stretch, parallel requests merge";
    if (14 + vis_len(note) < W) { cv.right(W - 1, y, note, C_FAINT); }
    cv.put(1, y + 1, fmt("%-10s%-10s%8s%9s%8s%8s%7s%8s", "TIME", "STATUS", "PROMPT", "CACHED", "REPLY", "TOK/S", "DRAFT", "TIME"), C_FAINT);
    int yy = y + 2;
    auto line = [&](const Run & r, const char * st, int stc, int fg) {
        int x = cv.put(1, yy, fmt("%-10s", clock_str(r.start).c_str()), fg);
        x = cv.put(x, yy, fmt("%-10s", st), stc, stc == C_PINK || stc == C_CYAN);
        const double cached = std::isnan(r.pre_cached) ? 0 : r.pre_cached;
        const double dps = r.steps > 0 ? 1 + r.acc_tok / r.steps : NaN;
        cv.put(x, yy, fmt("%8s%9s%8s%8s%7s%8s", grouped(r.pre_tok + cached).c_str(), grouped(cached).c_str(), grouped(r.dec_tok).c_str(),
                          num1(ratio(r.dec_tok, r.dec_s)).c_str(), std::isnan(dps) ? "-" : fmt("%.2f", dps).c_str(),
                          fmt("%.1f s", r.dur).c_str()), fg);
        yy++;
    };
    Run live;
    if (md.live(live) && yy <= last) {
        line(live, n.writing ? "writing" : n.reading ? "reading" : "busy", n.writing ? C_PINK : n.reading ? C_CYAN : C_DIM, C_FG);
    }
    for (auto it = md.runs.rbegin(); it != md.runs.rend() && yy <= last; ++it) {
        line(*it, "done", C_GREEN, C_DIM);
    }
    if (md.runs.empty() && !md.in_run) { cv.put(1, yy, "none yet: runs appear here while fle-status watches", C_FAINT); }
}

struct MemTile {
    std::string title, value, sub;
    double f = NaN;
};

static std::vector<MemTile> mem_tiles(const Snap & s) {
    std::vector<MemTile> v;
    const auto devs = devices_of(s);
    for (const auto & dv : devs) {
        if (dv.type == "gpu") {
            v.push_back({ dv.name, gib(dv.used) + " / " + gib(dv.total) + " GiB", "free " + gib(dv.total - dv.used) + " GiB", ratio(dv.used, dv.total) });
        }
    }
    for (const auto & dv : devs) {
        if (dv.type == "cpu") {
            const double rss = mget(s, "process_resident_bytes");
            if (!(dv.used > 0) && !std::isnan(rss)) {
                v.push_back({ "RAM", "server " + gib(rss) + " / " + gib(dv.total) + " GiB", "the host's use is not reported", ratio(rss, dv.total) });
            } else {
                v.push_back({ "RAM", gib(dv.used) + " / " + gib(dv.total) + " GiB", std::isnan(rss) ? "host, all processes" : "server " + human_bytes(rss), ratio(dv.used, dv.total) });
            }
        }
    }
    const double kvu = mget(s, "kv_cells_used"), kvt = mget(s, "kv_cells_total");
    if (kvt > 0) {
        v.push_back({ "KV cache", kcount(kvu) + " / " + kcount(kvt),
                      fmt("checkpoints %s/%s", human_count(mget(s, "ctx_checkpoints_created_total")).c_str(), human_count(mget(s, "ctx_checkpoints_restored_total")).c_str()),
                      kvu / kvt });
    }
    const double h = mget(s, "moe_cache_hits_total", "model=\"target\"");
    if (!std::isnan(h)) {
        const double m  = mget(s, "moe_cache_misses_total", "model=\"target\"");
        const double mc = mget(s, "moe_cache_misses_cpu_total", "model=\"target\"");
        v.push_back({ "Expert cache", fmt("%.1f %% hits", 100 * ratio(h, h + m)),
                      m > 0 && !std::isnan(mc) ? fmt("%.0f %% of misses on CPU", 100 * mc / m) : "3 Cache for more", ratio(h, h + m) });
    } else {
        v.push_back({ "Experts", "no expert cache", "nothing to cache", NaN });
    }
    return v;
}

static void draw_overview(Canvas & cv, const Model & md, int top) {
    const int W = cv.w, H = cv.h;
    const int last = H - 2; // the footer is on H - 1
    if (!md.has()) { cv.put(1, top, "waiting for the first poll", C_DIM); return; }
    const Snap & s = md.cur();
    if (!s.reachable) {
        cv.put(1, top, "cannot reach the server: " + s.err, C_RED);
        cv.put(1, top + 1, "fle-status keeps trying; q closes it", C_DIM);
        return;
    }
    if (s.health_code == 503) {
        cv.put(1, top, "the server is loading the model: " + s.health, C_YELLOW);
        return;
    }
    if (!s.has_metrics) {
        cv.put(1, top, "no metrics: start llama-server with --metrics", C_YELLOW);
        cv.put(1, top + 1, "5 Details shows what /health, /props and /slots tell", C_DIM);
        return;
    }
    if (W < 60 || H < 20) {
        cv.put(1, top, "the overview needs at least 60 x 20; 5 Details shows the same as a list", C_DIM);
        return;
    }

    const Now n = get_now(md);
    draw_now(cv, n, top);

    Run lr;
    const bool has_last = !md.runs.empty();
    if (has_last) { lr = md.runs.back(); }
    const double last_dec = has_last ? ratio(lr.dec_tok, lr.dec_s) : NaN;
    double best = NaN;
    for (const auto & r : md.runs) {
        const double v = ratio(r.dec_tok, r.dec_s);
        if (r.dec_tok >= 32 && !std::isnan(v) && (std::isnan(best) || v > best)) { best = v; }
    }
    // the large number: now while writing, else the last run
    double big = NaN;
    std::string under = "no reply yet";
    int big_c = C_FAINT;
    if (n.writing && !std::isnan(md.dec_now)) { big = md.dec_now; under = "now"; big_c = C_PINK; }
    else if (!std::isnan(last_dec))          { big = last_dec;   under = "last run"; }

    const auto pos = accept_positions(s);
    const double steps_all = mget(s, "spec_decode_num_drafts_total");
    const double acc_all   = mget(s, "spec_decode_num_accepted_tokens_total");
    const bool   has_draft = !pos.empty() && steps_all > 0;
    const double pavg = md.pre_avg();

    const bool wide = W >= 100 && H >= 28;
    if (wide) {
        const int py = top + 3, LW = W / 2, PH = 12, TH = 6;
        const int inner = LW - 4;

        // decode
        cv.box(0, py, LW, PH, "Decode", fmt("last %.0f s", inner * g_interval));
        const int bx = big_digits(cv, 3, py + 1, std::isnan(big) ? "-" : fmt("%.0f", big), big_c);
        cv.put(bx + 1, py + 1, "tok/s", C_WHITE, true);
        cv.put(bx + 1, py + 2, under, C_DIM);
        int x = cv.put(3, py + 5, "avg ", C_DIM);
        x = cv.put(x, py + 5, num1(md.dec_avg()), C_FG);
        x = cv.put(x, py + 5, "   last run ", C_DIM);
        x = cv.put(x, py + 5, num1(last_dec), C_FG);
        x = cv.put(x, py + 5, "   best ", C_DIM);
        cv.put(x, py + 5, num1(best), C_FG);
        double mx = std::isnan(best) ? 0 : best;
        for (size_t i = md.dec_series.size() > (size_t) inner ? md.dec_series.size() - inner : 0; i < md.dec_series.size(); i++) {
            mx = std::max(mx, md.dec_series[i]);
        }
        mx *= 1.08;
        cv.cols(2, py + 6, inner, 4, md.dec_series, mx, C_PINK_DIM);
        if (n.writing && !md.dec_series.empty()) { cv.cols(2 + inner - 1, py + 6, 1, 4, { md.dec_series.back() }, mx, C_PINK); }
        cv.put(2, py + 10, fmt("-%.0f s", inner * g_interval), C_FAINT);
        cv.right(2 + inner, py + 10, "now", C_FAINT);

        // four tiles on the right
        const int rx = LW + 1, tw = (W - rx - 1) / 2, rx2 = rx + tw + 1, tw2 = W - rx2, tin = tw - 4, tin2 = tw2 - 4;

        cv.box(rx, py, tw, TH, "Prefill");
        if (n.reading && !std::isnan(md.pre_now)) {
            cv.put(rx + 2, py + 1, grouped(md.pre_now) + " tok/s", C_CYAN, true, -1, tin);
            cv.put(rx + 2, py + 2, "reading the prompt now", C_DIM, false, -1, tin);
        } else {
            cv.put(rx + 2, py + 1, std::isnan(pavg) ? "-" : grouped(pavg) + " tok/s", C_FG, true, -1, tin);
            cv.put(rx + 2, py + 2, "average since start", C_DIM, false, -1, tin);
        }
        cv.spark(rx + 2, py + 4, tin, md.pre_series, 0, C_CYAN_DIM);

        cv.box(rx2, py, tw2, TH, has_draft ? fmt("Draft · %d positions", (int) pos.size()) : "Draft");
        if (!has_draft) {
            cv.put(rx2 + 2, py + 1, "off", C_FAINT, true);
            cv.put(rx2 + 2, py + 2, "no draft tokens yet", C_DIM, false, -1, tin2);
        } else {
            cv.put(rx2 + 2, py + 1, fmt("%.2f tok / step", 1 + acc_all / steps_all), C_FG, true, -1, tin2);
            const int rows = std::min((int) pos.size(), TH - 3);
            for (int i = 0; i < rows; i++) {
                const double f = ratio(pos[i].second, steps_all);
                const int yy = py + 2 + i;
                cv.put(rx2 + 2, yy, fmt("%d", pos[i].first + 1), C_DIM);
                cv.meter(rx2 + 4, yy, std::max(1, tw2 - 11), f, C_DRAFT);
                cv.right(rx2 + tw2 - 2, yy, fmt("%.0f%%", 100 * f), C_DIM);
            }
        }

        cv.box(rx, py + TH, tw, TH, "Prompt cache");
        if (has_last && !std::isnan(lr.pre_cached)) {
            const double tot = lr.pre_cached + lr.pre_tok;
            cv.put(rx + 2, py + TH + 1, fmt("%.0f %% reused", 100 * ratio(lr.pre_cached, tot)), C_FG, true, -1, tin);
            cv.put(rx + 2, py + TH + 2, grouped(lr.pre_cached) + " of " + grouped(tot), C_DIM, false, -1, tin);
            cv.put(rx + 2, py + TH + 3, "last run", C_FAINT, false, -1, tin);
            std::vector<double> reuse;
            for (const auto & r : md.runs) { reuse.push_back(ratio(r.pre_cached, r.pre_cached + r.pre_tok)); }
            cv.spark(rx + 2, py + TH + 4, tin, reuse, 1.0, C_METER);
        } else {
            cv.put(rx + 2, py + TH + 1, "-", C_FAINT, true);
            cv.put(rx + 2, py + TH + 2, "no run yet", C_DIM, false, -1, tin);
        }

        cv.box(rx2, py + TH, tw2, TH, "Prompt time");
        if (has_last) {
            cv.put(rx2 + 2, py + TH + 1, fmt("%.2f s", lr.pre_s), C_FG, true, -1, tin2);
            cv.put(rx2 + 2, py + TH + 2, "before the first token", C_DIM, false, -1, tin2);
            cv.put(rx2 + 2, py + TH + 3, "last run", C_FAINT, false, -1, tin2);
        } else {
            cv.put(rx2 + 2, py + TH + 1, "-", C_FAINT, true);
        }
        cv.put(rx2 + 2, py + TH + 4, fmt("%d/%d busy · %d queued", n.n_busy, n.n_slots, n.queued), C_DIM, false, -1, tin2);

        // memory
        const int my = py + PH;
        auto tiles = mem_tiles(s);
        if (tiles.size() > 5) { tiles.resize(5); }
        const int k = (int) tiles.size();
        const int mw = (W - (k - 1)) / k;
        for (int i = 0; i < k; i++) {
            const int x0 = i * (mw + 1);
            const int w0 = i == k - 1 ? W - x0 : mw;
            const auto & t = tiles[i];
            cv.box(x0, my, w0, 5, t.title);
            cv.put(x0 + 2, my + 1, t.value, std::isnan(t.f) ? C_FAINT : C_FG, !std::isnan(t.f), -1, w0 - 4);
            if (!std::isnan(t.f)) { cv.meter(x0 + 2, my + 2, w0 - 4, t.f, t.f > 0.95 ? C_YELLOW : C_METER); }
            cv.put(x0 + 2, my + 3, t.sub, C_DIM, false, -1, w0 - 4);
        }

        draw_runs(cv, md, n, my + 6, last);
        return;
    }

    // compact: 60 to 99 columns or fewer than 28 rows
    const int a = top + 3;
    const int bx = big_digits(cv, 2, a, std::isnan(big) ? "-" : fmt("%.0f", big), big_c);
    cv.put(bx + 1, a, "tok/s", C_WHITE, true);
    cv.put(bx + 1, a + 1, under, C_DIM);
    const int kx = std::max(bx + 12, W / 2 - 2);
    auto kv = [&](int y, const char * l, const std::string & v, int c) {
        cv.put(kx, y, fmt("%-10s", l), C_DIM);
        cv.put(kx + 10, y, v, c, false, -1, W - kx - 11);
    };
    kv(a, "Prefill", n.reading && !std::isnan(md.pre_now) ? grouped(md.pre_now) + " tok/s now" : (std::isnan(pavg) ? "-" : grouped(pavg) + " tok/s avg"), n.reading ? C_CYAN : C_FG);
    std::string dr = "off";
    if (has_draft) {
        dr = fmt("%.2f/step ", 1 + acc_all / steps_all);
        for (size_t i = 0; i < pos.size() && i < 3; i++) { dr += fmt(" %d:%.0f%%", pos[i].first + 1, 100 * ratio(pos[i].second, steps_all)); }
    }
    kv(a + 1, "Draft", dr, has_draft ? C_FG : C_FAINT);
    kv(a + 2, "Cache", has_last && !std::isnan(lr.pre_cached) ? fmt("%.0f %% of the prompt reused", 100 * ratio(lr.pre_cached, lr.pre_cached + lr.pre_tok)) : "-", C_FG);
    kv(a + 3, "Prompt", has_last ? fmt("%.2f s before the first token", lr.pre_s) : "-", C_FG);

    double mx = std::isnan(best) ? 0 : best;
    for (double v : md.dec_series) { mx = std::max(mx, v); }
    mx *= 1.08;
    const int cw = W - 4;
    cv.put(2, a + 4, fmt("decode, last %.0f s", cw * g_interval), C_FAINT);
    cv.right(2 + cw, a + 4, "now", C_FAINT);
    cv.cols(2, a + 5, cw, 2, md.dec_series, mx, C_PINK_DIM);
    if (n.writing && !md.dec_series.empty()) { cv.cols(2 + cw - 1, a + 5, 1, 2, { md.dec_series.back() }, mx, C_PINK); }

    // memory, two to a row
    auto tiles = mem_tiles(s);
    const int half = (W - 2) / 2;
    int my = a + 8;
    for (size_t i = 0; i < tiles.size() && my <= last - 3; i++) {
        const auto & t = tiles[i];
        const int x0 = 1 + (int) (i % 2) * half;
        const int xe = x0 + half - 3; // two cells between the columns
        cv.put(x0, my, fmt("%-9s", t.title.c_str()), C_DIM, false, -1, 9);
        const int vw = vis_len(t.value);
        if (!std::isnan(t.f)) { cv.meter(x0 + 10, my, std::max(1, xe - vw - 1 - (x0 + 10)), t.f, t.f > 0.95 ? C_YELLOW : C_METER); }
        cv.right(xe, my, t.value, std::isnan(t.f) ? C_FAINT : C_FG);
        if (i % 2 == 1) { my++; }
    }
    if (tiles.size() % 2 == 1) { my++; }
    draw_runs(cv, md, n, my + 1, last);
}

// ---------------------------------------------------------------------------------------------
// the terminal
// ---------------------------------------------------------------------------------------------

static struct termios g_orig;
static bool g_raw = false;
static std::atomic<bool> g_resized{false};
static std::atomic<bool> g_quit{false};

static void term_restore() {
    if (!g_raw) { return; }
    g_raw = false;
    // mouse off, cursor on, leave the alternate screen
    const char * off = "\033[?1006l\033[?1000l\033[?25h\033[?1049l";
    ssize_t r = write(1, off, strlen(off));
    (void) r;
    tcsetattr(0, TCSANOW, &g_orig);
}

static void on_signal(int sig) {
    if (sig == SIGWINCH) { g_resized = true; return; }
    term_restore();
    _exit(128 + sig);
}

static bool term_raw() {
    if (!isatty(0) || !isatty(1)) { return false; }
    tcgetattr(0, &g_orig);
    struct termios t = g_orig;
    t.c_lflag &= ~(ICANON | ECHO | IEXTEN); // ISIG stays: Ctrl-C ends the program
    t.c_iflag &= ~(IXON | ICRNL);
    t.c_cc[VMIN]  = 0;
    t.c_cc[VTIME] = 0;
    tcsetattr(0, TCSANOW, &t);
    g_raw = true;
    // alternate screen, hide cursor, mouse: press/release (1000) in SGR encoding (1006)
    const char * on = "\033[?1049h\033[?25l\033[?1000h\033[?1006h";
    ssize_t r = write(1, on, strlen(on));
    (void) r;
    atexit(term_restore);
    struct sigaction sa = {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    for (int sig : { SIGINT, SIGTERM, SIGHUP, SIGWINCH }) { sigaction(sig, &sa, nullptr); }
    return true;
}

struct Ui {
    int  tab = TAB_OVERVIEW;
    int  sel[N_TABS]    = {};
    bool open[N_TABS]   = {};
    int  scroll[N_TABS] = {};

    // from the last render, for mouse hits
    std::vector<std::pair<int, int>> tab_x;  // tab -> [x0, x1) columns
    std::vector<int> line_row;               // body line -> row index, -1 if none
    int body_h = 0;
};

static void term_size(int & w, int & h) {
    struct winsize ws = {};
    if (ioctl(1, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) { w = ws.ws_col; h = ws.ws_row; } else { w = 100; h = 30; }
}

// the whole screen as one string
static std::string render(Ui & ui, const Model & md, const std::string & url) {
    int W, H;
    term_size(W, H);
    std::string out = "\033[H";

    // header, tabs and footer are drawn as cells; the overview too, the other tabs are lists of rows
    Canvas cv(W, H);
    draw_header(cv, ui.tab_x, ui.tab, md, url);
    draw_footer(cv, ui.tab);
    if (ui.tab == TAB_OVERVIEW) {
        ui.body_h = std::max(1, H - 4);
        ui.line_row.clear();
        draw_overview(cv, md, 3);
        for (int y = 0; y < cv.h; y++) { out += cv.row(y) + (y + 1 < cv.h ? "\r\n" : ""); }
        return out;
    }
    for (int y = 0; y < 3 && y < cv.h; y++) { out += cv.row(y) + "\r\n"; }

    // body
    const int body_h = std::max(1, H - 4);
    ui.body_h = body_h;
    std::vector<Row> rows = build_tab(ui.tab, md);
    int & sel = ui.sel[ui.tab];
    sel = std::max(0, std::min(sel, (int) rows.size() - 1));

    std::vector<std::string> lines;
    ui.line_row.clear();
    int sel_line = 0;
    for (int i = 0; i < (int) rows.size(); i++) {
        const bool is_sel = i == sel;
        if (is_sel) { sel_line = (int) lines.size(); }
        std::string txt = (rows[i].head ? " " : "  ") + rows[i].text;
        if (is_sel && !rows[i].head) {
            txt = "\033[7m" + fit(txt, W, true) + "\033[27m";
        }
        lines.push_back(txt);
        ui.line_row.push_back(i);
        if (is_sel && ui.open[ui.tab] && !rows[i].detail.empty()) {
            for (const auto & d : rows[i].detail) {
                // wrap long details
                const int wrap = std::max(20, W - 8);
                size_t k = 0;
                do {
                    size_t e = std::min(d.size(), k + wrap);
                    while (e < d.size() && (d[e] & 0xC0) == 0x80) { e++; } // do not split a UTF-8 character
                    lines.push_back("    " + cyan("|") + " " + dim(d.substr(k, e - k)));
                    ui.line_row.push_back(i);
                    k = e;
                } while (k < d.size());
            }
        }
    }
    int & sc = ui.scroll[ui.tab];
    sc = std::max(0, std::min(sc, std::max(0, (int) lines.size() - body_h)));
    out += "";
    for (int y = 0; y < body_h; y++) {
        const int li = sc + y;
        out += (li < (int) lines.size() ? fit(lines[li], W, false) : "") + "\033[0m\033[K\r\n";
    }
    (void) sel_line;

    // footer
    out += cv.row(cv.h - 1);
    return out;
}

static void ensure_visible(Ui & ui, const Model & md) {
    // keep the selected row in view after a key move (lines before the row: one per row plus open details)
    std::vector<Row> rows = build_tab(ui.tab, md);
    int line = 0;
    for (int i = 0; i < (int) rows.size() && i < ui.sel[ui.tab]; i++) { line++; }
    int & sc = ui.scroll[ui.tab];
    if (line < sc) { sc = line; }
    if (line >= sc + ui.body_h) { sc = line - ui.body_h + 1; }
}

// returns true if something changed
static bool handle_click(Ui & ui, int x, int y, const Model & md) {
    // x, y are 1-based; the tabs are on screen row 2
    if (y == 2) {
        for (int i = 0; i < N_TABS && i < (int) ui.tab_x.size(); i++) {
            if (x - 1 >= ui.tab_x[i].first && x - 1 < ui.tab_x[i].second) {
                ui.tab = i;
                return true;
            }
        }
        return false;
    }
    if (ui.tab == TAB_OVERVIEW) { return false; }
    const int by = y - 4; // the list starts on screen row 4 (1-based)
    if (by < 0 || by >= ui.body_h) { return false; }
    const int li = ui.scroll[ui.tab] + by;
    if (li < 0 || li >= (int) ui.line_row.size()) { return false; }
    const int ri = ui.line_row[li];
    const auto rows = build_tab(ui.tab, md);
    if (ri < 0 || ri >= (int) rows.size() || rows[ri].head) { return false; }
    if (ui.sel[ui.tab] == ri) {
        ui.open[ui.tab] = !ui.open[ui.tab];
    } else {
        ui.sel[ui.tab]  = ri;
        ui.open[ui.tab] = true;
    }
    return true;
}

static void move_sel(Ui & ui, const Model & md, int dir) {
    const auto rows = build_tab(ui.tab, md);
    int i = ui.sel[ui.tab] + dir;
    while (i >= 0 && i < (int) rows.size() && rows[i].head) { i += dir; }
    if (i >= 0 && i < (int) rows.size()) { ui.sel[ui.tab] = i; }
    ensure_visible(ui, md);
}

// parses the input buffer, returns true if the screen has to be redrawn
static bool handle_input(Ui & ui, std::string & buf, const Model & md) {
    bool dirty = false;
    size_t i = 0;
    while (i < buf.size()) {
        const unsigned char c = buf[i];
        if (c == 0x1b) {
            if (i + 1 >= buf.size()) { break; } // incomplete, wait for more
            if (buf[i + 1] != '[') { i += 2; continue; }
            size_t j = i + 2;
            while (j < buf.size() && !(buf[j] >= 0x40 && buf[j] <= 0x7e)) { j++; }
            if (j >= buf.size()) { break; }
            const std::string params = buf.substr(i + 2, j - i - 2);
            const char fin = buf[j];
            i = j + 1;
            if (!params.empty() && params[0] == '<') {
                int b = 0, x = 0, y = 0;
                if (sscanf(params.c_str() + 1, "%d;%d;%d", &b, &x, &y) == 3) {
                    const int btn = b & ~(4 | 8 | 16);
                    if (fin == 'M' && btn == 0) { dirty |= handle_click(ui, x, y, md); }
                    else if (btn == 64) { ui.scroll[ui.tab] = std::max(0, ui.scroll[ui.tab] - 3); dirty = true; }
                    else if (btn == 65) { ui.scroll[ui.tab] += 3; dirty = true; }
                }
                continue;
            }
            switch (fin) {
                case 'A': move_sel(ui, md, -1); dirty = true; break;
                case 'B': move_sel(ui, md, +1); dirty = true; break;
                case 'C': ui.tab = (ui.tab + 1) % N_TABS; dirty = true; break;
                case 'D': ui.tab = (ui.tab + N_TABS - 1) % N_TABS; dirty = true; break;
                case 'Z': ui.tab = (ui.tab + N_TABS - 1) % N_TABS; dirty = true; break;
                case 'H': ui.scroll[ui.tab] = 0; ui.sel[ui.tab] = 0; dirty = true; break;
                case 'F': ui.scroll[ui.tab] = 1 << 20; dirty = true; break;
                case '~':
                    if (params == "5") { ui.scroll[ui.tab] = std::max(0, ui.scroll[ui.tab] - ui.body_h + 1); dirty = true; }
                    if (params == "6") { ui.scroll[ui.tab] += ui.body_h - 1; dirty = true; }
                    break;
                default: break;
            }
            continue;
        }
        i++;
        switch (c) {
            case 'q': case 'Q': g_quit = true; break;
            case '\t': ui.tab = (ui.tab + 1) % N_TABS; dirty = true; break;
            case '1': case '2': case '3': case '4': case '5':
                if (c - '1' < N_TABS) { ui.tab = c - '1'; dirty = true; }
                break;
            case '\r': case '\n': case ' ': ui.open[ui.tab] = !ui.open[ui.tab]; dirty = true; break;
            case 'j': move_sel(ui, md, +1); dirty = true; break;
            case 'k': move_sel(ui, md, -1); dirty = true; break;
            default: break;
        }
    }
    buf.erase(0, i);
    return dirty;
}

// ---------------------------------------------------------------------------------------------
// --once: the text version
// ---------------------------------------------------------------------------------------------

static void print_once(const Model & md, const std::string & url) {
    printf("fle-status  %s  %s\n", url.c_str(), md.has() ? clock_str(md.cur().wall).c_str() : "");
    // the overview is a picture; as text it is the details list, then the other lists
    for (const int t : { TAB_DETAILS, TAB_SLOTS, TAB_CACHE, TAB_LOG }) {
        if (t == TAB_LOG && md.has() && md.cur().has_log && md.cur().log["lines"].empty()) { continue; }
        for (const auto & r : build_tab(t, md)) {
            if (r.head) { printf("\n== %s\n", r.text.c_str()); } else { printf("  %s\n", r.text.c_str()); }
        }
    }
}

// ---------------------------------------------------------------------------------------------

static void usage() {
    printf("usage: fle-status [--url http://host:port] [--api-key KEY] [--once] [--interval SECONDS]\n"
           "\n"
           "A full-screen status of a running llama-server (FLE), updated every second.\n"
           "The server needs --metrics for most of the values (GET /slots is on by default).\n"
           "\n"
           "  --url URL        server, default http://127.0.0.1:8080 (http only, use an ssh tunnel for remote hosts)\n"
           "  --api-key KEY    bearer token, if the server was started with --api-key\n"
           "  --once           print a text version without control characters and exit\n"
           "                   (two polls one second apart, so that the speeds are current)\n"
           "  --interval S     poll interval in seconds, default 1\n"
           "\n"
           "tabs: 1 Overview (decode, draft, prompt cache, memory, the last runs), 2 Slots, 3 Cache, 4 Log, 5 Details\n"
           "keys: q quit (the server keeps running), Tab/1-5/left/right tabs, up/down select, Enter details, PgUp/PgDn scroll\n"
           "mouse: click on a tab or a row, wheel scrolls (needs a terminal with SGR mouse mode)\n");
}

int main(int argc, char ** argv) {
    std::string url_s = "http://127.0.0.1:8080";
    std::string key;
    bool once = false;
    double interval = 1.0;
    if (const char * e = getenv("FLE_STATUS_URL")) { url_s = e; }
    if (const char * e = getenv("LLAMA_API_KEY"))  { key = e; }

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--url" && i + 1 < argc)             { url_s = argv[++i]; }
        else if (a == "--api-key" && i + 1 < argc)    { key = argv[++i]; }
        else if (a == "--interval" && i + 1 < argc)   { interval = std::max(0.2, atof(argv[++i])); }
        else if (a == "--once")                       { once = true; }
        else if (a == "-h" || a == "--help")          { usage(); return 0; }
        else { fprintf(stderr, "unknown argument: %s\n", a.c_str()); usage(); return 2; }
    }

    g_interval = interval;

    Url url;
    if (!parse_url(url_s, url)) {
        fprintf(stderr, "bad --url '%s' (only http://host:port is supported)\n", url_s.c_str());
        return 2;
    }
    const std::string shown = fmt("http://%s:%d", url.host.c_str(), url.port);

    Shared sh;
    Model md;

    if (once) {
        g_color = false;
        Snap a = fetch(url, key, sh, true);
        if (!a.reachable) {
            fprintf(stderr, "fle-status: %s (%s)\n", a.err.c_str(), shown.c_str());
            return 1;
        }
        {
            std::lock_guard<std::mutex> lock(sh.mtx);
            md.props = sh.props; md.has_props = sh.has_props;
        }
        md.push(a);
        if (a.has_metrics) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1000));
            md.push(fetch(url, key, sh, false));
        }
        print_once(md, shown);
        return md.cur().health_code == 200 ? 0 : 1;
    }

    if (!term_raw()) {
        fprintf(stderr, "fle-status: not a terminal, use --once for a text version\n");
        return 2;
    }

    std::atomic<bool> stop{false};
    std::thread worker([&]() {
        double last_props = -1e9;
        while (!stop) {
            const double t0 = now_s();
            const bool want = t0 - last_props > 15;
            Snap s = fetch(url, key, sh, want);
            if (want && s.reachable) { last_props = t0; }
            {
                std::lock_guard<std::mutex> lock(sh.mtx);
                sh.queue.push_back(std::move(s));
            }
            while (!stop && now_s() - t0 < interval) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
    });

    Ui ui;
    std::string inbuf;
    bool dirty = true;
    double last_draw = 0;
    while (!g_quit) {
        {
            std::lock_guard<std::mutex> lock(sh.mtx);
            while (!sh.queue.empty()) {
                md.push(std::move(sh.queue.front()));
                sh.queue.pop_front();
                dirty = true;
            }
            if (sh.has_props) { md.props = sh.props; md.has_props = true; }
        }
        if (g_resized.exchange(false)) { dirty = true; }
        if (dirty || now_s() - last_draw > 1.0) {
            const std::string frame = render(ui, md, shown);
            ssize_t r = write(1, frame.data(), frame.size());
            (void) r;
            last_draw = now_s();
            dirty = false;
        }

        struct pollfd p = { 0, POLLIN, 0 };
        if (poll(&p, 1, 100) > 0 && (p.revents & POLLIN)) {
            char b[256];
            const ssize_t n = read(0, b, sizeof(b));
            if (n > 0) { inbuf.append(b, n); }
            else if (n == 0) { break; }
            dirty |= handle_input(ui, inbuf, md);
        } else if (!inbuf.empty()) {
            inbuf.clear(); // a lone ESC
        }
    }

    stop = true;
    worker.join();
    term_restore();
    return 0;
}
