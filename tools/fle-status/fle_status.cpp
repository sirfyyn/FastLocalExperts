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

    void close_run() {
        if (!in_run) { return; }
        in_run = false;
        Run r;
        r.start   = run_start.wall;
        r.dur     = run_last.t - run_start.t;
        r.dec_tok = d(run_start, run_last, "tokens_predicted_total");
        r.dec_s   = d(run_start, run_last, "tokens_predicted_seconds_total");
        r.pre_tok = d(run_start, run_last, "prompt_tokens_total");
        r.pre_s   = d(run_start, run_last, "prompt_seconds_total");
        r.draft   = ratio(d(run_start, run_last, "spec_decode_num_accepted_tokens_total"),
                          d(run_start, run_last, "spec_decode_num_draft_tokens_total"));
        const double h = d(run_start, run_last, "moe_cache_hits_total", "target");
        const double m = d(run_start, run_last, "moe_cache_misses_total", "target");
        r.hit = ratio(h, h + m);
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

static const char * TAB_NAMES[] = { "Status", "Slots", "Cache", "Log" };
static const int    N_TABS = 4;

static std::string label(const char * s) { return dim(fmt("%-13s", s)); }

static Row head(const std::string & s) { Row r; r.head = true; r.text = bold(cyan(s)); return r; }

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
        rows.push_back(row(label("Model") + bold(p.value("model_alias", "?")) + "  " + p.value("model_ftype", ""),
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
                rows.push_back(row(label("RAM") + bar(dv.used / dv.total, BAR_W) + " " +
                                   fmt("%.1f / %.1f GiB", dv.used / 1073741824.0, dv.total / 1073741824.0) +
                                   (std::isnan(rss) ? "" : "  server " + human_bytes(rss)),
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
        rows.push_back(row(dim("none yet")));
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
    if (md.runs.empty()) { rows.push_back(row(dim("none yet"))); }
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
        case 0:  return tab_status(md);
        case 1:  return tab_slots(md);
        case 2:  return tab_cache(md);
        default: return tab_log(md);
    }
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
    int  tab = 0;
    int  sel[N_TABS]    = { 0, 0, 0, 0 };
    bool open[N_TABS]   = { false, false, false, false };
    int  scroll[N_TABS] = { 0, 0, 0, 0 };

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

    // title and tabs
    std::string t = bold(" fle-status ") + dim(url) + "   ";
    ui.tab_x.assign(N_TABS, { 0, 0 });
    int x = vis_len(t);
    for (int i = 0; i < N_TABS; i++) {
        const std::string name = fmt(" %d %s ", i + 1, TAB_NAMES[i]);
        ui.tab_x[i] = { x, x + (int) name.size() };
        t += i == ui.tab ? "\033[7m" + name + "\033[27m" : name;
        x += (int) name.size();
    }
    std::string right;
    if (md.has()) {
        const Snap & s = md.cur();
        right = clock_str(s.wall) + (s.reachable ? green(" ●") : red(" ○"));
    }
    const int gap = std::max(1, W - vis_len(t) - vis_len(right) - 1);
    t += std::string(gap, ' ') + right;
    out += fit(t, W, true) + "\033[0m\033[K\r\n";
    out += dim(std::string(W, '-').substr(0, W)) + "\033[K\r\n";

    // body
    const int body_h = std::max(1, H - 3);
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
    std::string foot = " q quit   click or 1-4/Tab: tabs   up/down/click: select   Enter/click: details   wheel/PgUp/PgDn: scroll";
    out += "\033[7m" + fit(foot, W, true) + "\033[0m";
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
    // x, y are 1-based
    if (y == 1) {
        for (int i = 0; i < N_TABS; i++) {
            if (x - 1 >= ui.tab_x[i].first && x - 1 < ui.tab_x[i].second) {
                ui.tab = i;
                return true;
            }
        }
        return false;
    }
    const int by = y - 3; // body starts on screen row 3 (1-based)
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
            case '1': case '2': case '3': case '4': ui.tab = c - '1'; dirty = true; break;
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
    for (int t = 0; t < N_TABS; t++) {
        if (t == 3 && md.has() && md.cur().has_log && md.cur().log["lines"].empty()) { continue; }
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
           "keys: q quit, Tab/1-4/left/right tabs, up/down select, Enter details, PgUp/PgDn scroll\n"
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
