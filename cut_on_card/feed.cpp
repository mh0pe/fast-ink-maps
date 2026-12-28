// Fetches pieces of the public scans over HTTPS and unpacks them, with many connections inside one process and no Python in between.
// feed_get hands over a list of requests and returns when all are done; several callers may do so at once and share the connections, first come first served (whole files and ranges, how = 0, go before packed blocks).
// A request is one byte range of one file; its bytes go straight to their place (how = 0; how = 2: the same, through the memory) or are parts that are each unpacked to their own place with vc-delta3d (how = 1).
// Every answer is checked for its length; 403/404 means "nothing stored there" (how = 1: an error too, since the file's table names the block); everything else is tried again on a new connection, six times, and is an error after that. The store's certificate is checked.
// feed_keep turns on the memory (struct Keep): what was fetched once with how = 1 or 2 stays in the machine's memory as it came, and the next one who asks gets it from there. Without it everything is as if it weren't there.
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
extern "C" {          // the few OpenSSL 3 functions needed, declared here so that no header files have to be installed
struct SSL_CTX; struct SSL; struct SSL_METHOD;
const SSL_METHOD* TLS_client_method(); SSL_CTX* SSL_CTX_new(const SSL_METHOD*); int SSL_CTX_load_verify_locations(SSL_CTX*, const char*, const char*); void SSL_CTX_set_verify(SSL_CTX*, int, void*); void SSL_CTX_set_default_read_buffer_len(SSL_CTX*, size_t);
long SSL_CTX_ctrl(SSL_CTX*, int, long, void*); SSL* SSL_new(SSL_CTX*); void SSL_free(SSL*); int SSL_set_fd(SSL*, int); int SSL_set1_host(SSL*, const char*); long SSL_ctrl(SSL*, int, long, void*); int SSL_connect(SSL*); int SSL_read(SSL*, void*, int); int SSL_write(SSL*, const void*, int);
int vc_decompress(const uint8_t*, size_t, void*, size_t);
}
namespace {
int64_t num(const std::string& l, size_t i) { int64_t v = 0; while (i < l.size() && l[i] == 32) i++; for (; i < l.size() && l[i] >= 48 && l[i] <= 57; i++) v = v * 10 + l[i] - 48; return v; }
double cpu() { timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
// The memory for blocks: equal shelves (a block's name says which), each with its own lock and a ring of bytes, where a new block goes behind the last one and over the oldest.
// Bytes are numbered through from the first one ever put in. A ring holds the last `cap` of them, so a block is there as long as the number of its first byte is; no list of what was overwritten is needed.
// Everything on a shelf is read and written under its lock, the bytes too: a copy of 100 kB, some 20 us, and unpacked from the copy. So nobody ever sees a block that is being overwritten, and nobody waits long.
// In front of every block stands what it is: file, place, length, the sum of its bytes. What doesn't fit to the last letter counts as not there and is fetched again.
// All programs of a machine that give the same `name` share one memory. It is a file without a name (memfd); the small file `name` only says which programs have it open ("pid number"), and whoever comes opens it there, through /proc. So it is given back when the last of them has ended, however it ended.
// A program that is killed while it holds a shelf leaves the lock to the next one, who is told so: the shelf counts as empty then. If somebody keeps a shelf for 10 s (a stopped program, say), the others do without it: the memory never holds up a run.
struct Keep {
    static bool number(const char*& q, int64_t& v) { while (*q == ' ' || *q == '\n') q++; if (*q < '0' || *q > '9') return false; for (v = 0; *q >= '0' && *q <= '9'; q++) if ((v = 10 * v + *q - '0') >> 50) return false; return true; }          // the next whole number of a text. Not sscanf or strtol: compiled on a system of 2023 or later they tie the library to such systems
    struct alignas(128) Shelf { pthread_mutex_t m; uint64_t end, cap; };          // end: the number of the next byte
    struct Head { char mark[16]; uint64_t all, cap, slots, shelves; };          // at the very beginning: how the memory is laid out
    struct Slot { uint64_t tag, no; };          // where a block lies: the number of its first byte, + 1
    struct Rec { uint64_t at, len, sum, name; };          // stands in front of a block; then the file's name, `name` letters, then the bytes
    static constexpr int WAYS = 8;          // places in the table for one tag; the oldest makes room
    static constexpr char MARK[16] = "scan memory 1";          // another layout needs another number
    uint8_t *p = nullptr, *rings; Shelf* shelf; Slot* table; uint64_t all, cap, slots; int shelves, fd = -1; bool joined = false; std::atomic<int64_t> hits{0}, bytes{0}, spoiled{0}; std::atomic<uint64_t> lost{0}; static inline int patience = 10;
    static uint64_t table_at(uint64_t shelves) { return 4096 + shelves * sizeof(Shelf); }
    static uint64_t rings_at(uint64_t shelves, uint64_t slots) { return table_at(shelves) + shelves * slots * sizeof(Slot) + 4095 & ~4095ull; }
    explicit Keep(uint64_t size, const char* name = "") {          // size: only the first program's counts
        Head h{}; std::string who; const int l = *name ? open(name, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600) : -1;
        if (l >= 0) {
            for (int i = 0; flock(l, LOCK_EX | LOCK_NB) && i < 1000 * patience; i++) usleep(1000); char t[8192]; t[std::max<ssize_t>(0, read(l, t, sizeof t - 1))] = 0; int64_t pid, k;          // one after the other
            for (const char* q = t; number(q, pid) && number(q, k);) {
                char a[64], b[64] = ""; struct stat st; snprintf(a, sizeof a, "/proc/%lld/fd/%lld", (long long)pid, (long long)k); if (readlink(a, b, sizeof b - 1) < 0 || strcmp(b, (std::string("/memfd:") + MARK + " (deleted)").c_str())) continue;          // it has ended, or the number belongs to something else by now
                who += std::to_string(pid) + " " + std::to_string(k) + "\n"; if (fd >= 0 || (fd = open(a, O_RDWR | O_CLOEXEC)) < 0) continue;
                if (pread(fd, &h, sizeof h, 0) != sizeof h || memcmp(h.mark, MARK, sizeof MARK) || fstat(fd, &st) || h.shelves - 1 > 63 || h.slots < WAYS || !h.cap || h.all != (uint64_t)st.st_size || h.all != rings_at(h.shelves, h.slots) + h.shelves * h.cap) { ::close(fd); fd = -1; }
            }
        }
        joined = fd >= 0; if (!joined) { h.shelves = std::min<uint64_t>(64, std::max<uint64_t>(1, size >> 25)); h.cap = size / h.shelves & ~4095ull; h.slots = std::max<uint64_t>(WAYS, h.cap >> 18 << 3); h.all = rings_at(h.shelves, h.slots) + h.shelves * h.cap; memcpy(h.mark, MARK, sizeof MARK); who.clear(); }          // room in the table for blocks of 32 kB; most have about 100
        all = h.all; cap = h.cap; slots = h.slots; shelves = (int)h.shelves; if (l >= 0 && !joined && cap && (fd = memfd_create(MARK, MFD_CLOEXEC)) >= 0 && ftruncate(fd, all)) { ::close(fd); fd = -1; }
        void* m = cap ? mmap(nullptr, all, PROT_READ | PROT_WRITE, MAP_NORESERVE | (fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED), fd, 0) : MAP_FAILED;          // the machine gives the pages when they are first written, not now
        if (m != MAP_FAILED) {
            p = (uint8_t*)m; shelf = (Shelf*)(p + 4096); table = (Slot*)(p + table_at(shelves)); rings = p + rings_at(shelves, slots); madvise(m, all, MADV_HUGEPAGE);          // large pages, where the machine gives them
            if (!joined) { pthread_mutexattr_t a; pthread_mutexattr_init(&a); pthread_mutexattr_setpshared(&a, PTHREAD_PROCESS_SHARED); pthread_mutexattr_setrobust(&a, PTHREAD_MUTEX_ROBUST); for (int i = 0; i < shelves; i++) { pthread_mutex_init(&shelf[i].m, &a); shelf[i].cap = cap; } memcpy(p, &h, sizeof h); }
            if (fd >= 0) { who += std::to_string(getpid()) + " " + std::to_string(fd) + "\n"; if (ftruncate(l, 0) || pwrite(l, who.data(), who.size(), 0) < 0) {} }          // if that fails, the next program begins a memory of its own
        }
        if (l >= 0) ::close(l);
    }
    ~Keep() { if (p) munmap(p, all); if (fd >= 0) ::close(fd); }
    static uint64_t sum(const uint8_t* d, uint64_t n, uint64_t z = 0) {          // four sums side by side, about 15 GB/s
        uint64_t h[4] = {z + 1, z + 2, z + 3, z + 4}, w[4]; auto mix = [](uint64_t a, uint64_t b) { a = (a ^ b) * 0x9E3779B97F4A7C15; return a ^ a >> 29; };
        for (; n >= 32; d += 32, n -= 32) { memcpy(w, d, 32); for (int i = 0; i < 4; i++) h[i] = mix(h[i], w[i]); } if (n) { memset(w, 0, 32); memcpy(w, d, n); for (int i = 0; i < 4; i++) h[i] = mix(h[i], w[i]); } return mix(mix(mix(h[0], h[1]), h[2]), h[3]);
    }
    struct At {          // one block's shelf, locked, and its part of the table
        const char* key; uint64_t k, at, tag; Shelf& s; uint8_t* ring; Slot* g; bool held;
        At(Keep& K, const char* key, int64_t at) : key(key), k(strlen(key)), at(at), tag(sum((const uint8_t*)key, k, at)), s(K.shelf[tag % K.shelves]), ring(K.rings + tag % K.shelves * K.cap), g(K.table + tag % K.shelves * K.slots + tag / K.shelves % (K.slots / WAYS) * WAYS) { held = K.lock((int)(tag % K.shelves)); }
        ~At() { if (held) pthread_mutex_unlock(&s.m); }
        const uint8_t* find(uint64_t len, Rec& q) {          // the block's bytes, or nothing
            for (int i = 0; i < WAYS && held; i++) {
                const uint64_t no = g[i].no - 1, o = no % s.cap; if (g[i].tag != tag || no >= s.end || s.end - no > s.cap) continue;          // free, or overwritten since
                memcpy(&q, ring + o, sizeof q); if (q.at == at && q.len == len && q.name == k && o + sizeof q + k + len <= s.cap && !memcmp(ring + o + sizeof q, key, k)) return ring + o + sizeof q + k;
            }
            return nullptr;
        }
    };
    bool lock(int i) {
        if (lost >> i & 1) return false; Shelf& s = shelf[i]; int e = pthread_mutex_trylock(&s.m); if (e == EBUSY) { timespec t; clock_gettime(CLOCK_REALTIME, &t); t.tv_sec += patience; e = pthread_mutex_timedlock(&s.m, &t); }
        if (e == EOWNERDEAD) { s.end += s.cap; e = pthread_mutex_consistent(&s.m); }          // left behind by a killed program, perhaps in the middle of a block: a whole round further, so that nothing on the shelf counts any more
        if (e) lost |= 1ull << i; return !e;
    }
    bool has(const char* key, int64_t at, uint64_t len) { Rec q; At a(*this, key, at); return a.find(len, q); }
    bool get(const char* key, int64_t at, uint64_t len, uint8_t* d) {
        Rec q; { At a(*this, key, at); const uint8_t* b = a.find(len, q); if (!b) return false; memcpy(d, b, len); }
        if (sum(d, len) != q.sum) { spoiled++; return false; } hits++; bytes += len; return true;
    }
    void put(const char* key, int64_t at, const uint8_t* d, uint64_t len) {
        Rec q; const uint64_t z = sum(d, len); At a(*this, key, at); Shelf& s = a.s; const uint64_t need = sizeof q + a.k + len + 63 & ~63ull; if (!a.held || need > s.cap || a.find(len, q)) return;          // two windows may have fetched the same block
        uint64_t no = s.end;
        if (s.cap == cap && no < cap && no >> 24 != no + need >> 24 && scarce()) { if (no < need) return; s.cap = no; }          // the machine runs short before the first round is full: the shelf stays as large as it is and begins the next round here
        if (no % s.cap + need > s.cap) no += s.cap - no % s.cap;          // a block lies in one piece
        s.end = no + need;          // from here on what lay there counts as gone
        uint8_t* b = a.ring + no % s.cap; q = {a.at, len, z, a.k}; memcpy(b, &q, sizeof q); memcpy(b + sizeof q, key, a.k); memcpy(b + sizeof q + a.k, d, len);
        Slot* w = a.g; for (int i = 0; i < WAYS; i++) { if (a.g[i].tag == a.tag) { w = a.g + i; break; } if (a.g[i].no < w->no) w = a.g + i; } *w = {a.tag, no + 1};
    }
    static bool scarce() { int64_t t = 0, a = 0; if (FILE* f = fopen("/proc/meminfo", "r")) { char l[200]; const char* q; while (fgets(l, sizeof l, f) && !(!strncmp(l, "MemAvailable:", 13) && number(q = l + 13, a))) if (!strncmp(l, "MemTotal:", 9)) number(q = l + 9, t); fclose(f); } return a < t / 16; }
    void filled(int64_t& now, int64_t& ever) { for (int i = 0; i < shelves; i++) if (lock(i)) { now += std::min(shelf[i].end, shelf[i].cap); ever += shelf[i].end; pthread_mutex_unlock(&shelf[i].m); } }
};
struct Batch { int n, how; const char* const* key; const int64_t *a, *b, *first, *parts, *off, *len, *size; uint8_t* const* to; int64_t* got; std::atomic<int> left; std::atomic<bool> bad{false}; std::mutex m; std::condition_variable c; std::string err; };
struct Job { Batch* b; int i; };
struct Feed { std::string host, proxy; int pport = 0; SSL_CTX* ctx; std::vector<sockaddr_in> ip; std::vector<std::thread> t; std::deque<Job> q; std::mutex m; std::condition_variable c; bool stop = false; std::atomic<int64_t> bytes{0}, again{0}, opened{0}, fetch_us{0}, unpack_us{0}, keep_us{0}; Keep* keep = nullptr; };
struct Conn {
    Feed* f; int id, k = -1; SSL* s = nullptr; std::vector<uint8_t> in = std::vector<uint8_t>(65536); size_t p = 0, e = 0;
    void close() { if (s) SSL_free(s); s = nullptr; if (k >= 0) ::close(k); k = -1; p = e = 0; }
    const char* open() {
        k = socket(AF_INET, SOCK_STREAM, 0); int one = 1; setsockopt(k, IPPROTO_TCP, TCP_NODELAY, &one, 4); timeval v{15, 0}; setsockopt(k, SOL_SOCKET, SO_RCVTIMEO, &v, sizeof v); setsockopt(k, SOL_SOCKET, SO_SNDTIMEO, &v, sizeof v);
        const sockaddr_in& a = f->ip[(id + 7 * f->opened++) % f->ip.size()]; if (connect(k, (const sockaddr*)&a, sizeof a)) return "no connection";
        if (f->pport) { std::string r = "CONNECT " + f->host + ":443 HTTP/1.1\r\nHost: " + f->host + ":443\r\n\r\n"; if (send(k, r.data(), r.size(), 0) < 0) return "proxy"; std::string h; char ch; while (h.size() < 4096 && (h.size() < 4 || h.compare(h.size() - 4, 4, "\r\n\r\n"))) { if (recv(k, &ch, 1, 0) != 1) return "proxy"; h += ch; } if (h.find(" 200") == std::string::npos) return "proxy says no"; }
        s = SSL_new(f->ctx); SSL_set_fd(s, k); SSL_set1_host(s, f->host.c_str()); SSL_ctrl(s, 55 /* server name */, 0, (void*)f->host.c_str()); return SSL_connect(s) == 1 ? nullptr : "no TLS";
    }
    bool more() { int n = SSL_read(s, in.data(), (int)in.size()); if (n <= 0) return false; p = 0; e = n; return true; }
    bool read(uint8_t* d, size_t n) { size_t m = std::min(n, e - p); if (d) memcpy(d, in.data() + p, m), d += m; p += m; n -= m; while (n) { if (d && n >= 16384) { int g = SSL_read(s, d, (int)std::min<size_t>(n, 1 << 30)); if (g <= 0) return false; d += g; n -= g; } else { if (!more()) return false; m = std::min(n, e); if (d) memcpy(d, in.data(), m), d += m; p = m; n -= m; } } return true; }
    bool line(std::string& l) { l.clear(); for (;;) { if (p == e && !more()) return false; char ch = in[p++]; if (ch == '\n') { if (!l.empty() && l.back() == '\r') l.pop_back(); return true; } l += ch; if (l.size() > 16384) return false; } }
    // one request; body to d if it is given, else to buf. -> bytes, -1 nothing there, -2 failed (why)
    int64_t get(const char* key, int64_t a, int64_t b, uint8_t* d, int64_t room, std::vector<uint8_t>& buf, std::string& why) {
        if (!s) if (const char* w = open()) { why = w; return -2; }
        char r[2048]; int n = a < 0 ? snprintf(r, sizeof r, "GET /%s HTTP/1.1\r\nHost: %s\r\nRange: bytes=%lld\r\n\r\n", key, f->host.c_str(), (long long)a) : b > a ? snprintf(r, sizeof r, "GET /%s HTTP/1.1\r\nHost: %s\r\nRange: bytes=%lld-%lld\r\n\r\n", key, f->host.c_str(), (long long)a, (long long)b - 1) : snprintf(r, sizeof r, "GET /%s HTTP/1.1\r\nHost: %s\r\n\r\n", key, f->host.c_str());
        if (SSL_write(s, r, n) != n) { why = "send"; return -2; }
        std::string l; if (!line(l)) { why = "no answer"; return -2; } int st = l.size() > 12 ? num(l, 9) : 0; int64_t L = -1; bool chunked = false, bye = false;
        for (;;) { if (!line(l)) { why = "cut short"; return -2; } if (l.empty()) break; for (size_t i = 0; i < l.size() && l[i] != ':'; i++) l[i] = tolower(l[i]); if (!l.compare(0, 15, "content-length:")) L = num(l, 15); if (!l.compare(0, 18, "transfer-encoding:")) chunked = true; if (!l.compare(0, 11, "connection:") && l.find("close") != std::string::npos) bye = true; }
        if (st != 200 && st != 206) { bool ok = true; if (chunked) { while (ok && (ok = line(l))) { size_t z = 0; for (char ch : l) { int v = ch >= 48 && ch <= 57 ? ch - 48 : (ch | 32) >= 97 && (ch | 32) <= 102 ? (ch | 32) - 87 : -1; if (v < 0) break; z = z * 16 + v; } ok = read(nullptr, z); if (ok) ok = line(l); if (!z) break; } } else ok = L >= 0 && read(nullptr, L); if (!ok || bye) close(); if (st == 403 || st == 404) return -1; why = "status " + std::to_string(st); return -2; }
        if (L < 0 || (a >= 0 && b > a && L != b - a) || (a < 0 && L > -a) || (d && L > room)) { why = "length " + std::to_string(L); return -2; }
        if (!d) { if ((int64_t)buf.size() < L) buf.resize(L); d = buf.data(); }
        if (!read(d, L)) { why = "cut short"; return -2; } if (bye) close(); return L;
    }
};
void work(Feed* f, int id) {
    Conn c{f, id}; std::vector<uint8_t> buf; if (c.open()) c.close();          // connected before the first request comes; if that fails, the request tries again and says why
    for (;;) {
        Job j; { std::unique_lock<std::mutex> l(f->m); f->c.wait(l, [&] { return f->stop || !f->q.empty(); }); if (f->stop) { c.close(); return; } j = f->q.front(); f->q.pop_front(); }
        Batch& B = *j.b; int i = j.i; std::string why; int64_t n = -2; Keep* K = f->keep; const char* key = B.key[i]; double t0 = cpu(); auto took = [&](std::atomic<int64_t>& c) { double t = cpu(); c += (int64_t)((t - t0) * 1e6); t0 = t; };
        auto fetch = [&](int64_t from, int64_t to, uint8_t* d, int64_t room) { int64_t n = -2; for (int a = 0; a < 6; a++) { n = c.get(key, from, to, d, room, buf, why); if (n == -1 && B.how == 1) n = -2, why = "not there, though the file's table names it"; if (n != -2) break; c.close(); f->again++; if (a) usleep(50000 << a); } if (n > 0) f->bytes += n; took(f->fetch_us); return n; };
        if (B.bad) ;
        else if (int64_t p = B.first[i]; B.how != 1) {
            if (K && B.how == 2 && K->get(key, 0, B.size[p], B.to[p])) n = B.size[p];
            else { n = fetch(B.a[i], B.b[i], B.to[p], B.size[p]); if (K && B.how == 2 && n == B.size[p]) K->put(key, 0, B.to[p], n); }
            if (K && B.how == 2) took(f->keep_us);
        } else for (int64_t e = p + B.parts[i], q; p < e; p = q) {          // blocks that follow one another in a file: one after the other from the memory; what is missing between two that are there comes in one request
            q = p + 1; n = 0; const int64_t a = B.a[i];
            if (K) {
                if ((int64_t)buf.size() < B.len[p]) buf.resize(B.len[p]);
                bool y = K->get(key, a + B.off[p], B.len[p], buf.data()); took(f->keep_us); if (y) { y = vc_decompress(buf.data(), B.len[p], B.to[p], B.size[p]); took(f->unpack_us); if (y) continue; }
                while (q < e && !K->has(key, a + B.off[q], B.len[q])) q++;
            } else q = e;
            if ((n = fetch(a + B.off[p], a + B.off[q - 1] + B.len[q - 1], nullptr, 0)) < 0) break;
            for (int64_t r = p; r < q; r++) {
                const uint8_t* d = buf.data() + B.off[r] - B.off[p]; if (B.off[r] - B.off[p] + B.len[r] > n || !vc_decompress(d, B.len[r], B.to[r], B.size[r])) { why = "a block that cannot be unpacked"; n = -2; break; }
                if (K) { took(f->unpack_us); K->put(key, a + B.off[r], d, B.len[r]); took(f->keep_us); }          // only what could be unpacked goes into the memory
            }
            took(f->unpack_us); if (n < 0) break;
        }
        if (n == -2 && !B.bad.exchange(true)) { std::lock_guard<std::mutex> l(B.m); B.err = std::string(B.key[i]) + ": " + why; }
        B.got[i] = n; if (B.left.fetch_sub(1) == 1) { std::lock_guard<std::mutex> l(B.m); B.c.notify_all(); }
    }
}
}
extern "C" void* feed_new(const char* host, const char* proxy, int pport, const char* ca, int threads, char* err, int en) {
    Feed* f = new Feed; f->host = host; f->proxy = proxy ? proxy : ""; f->pport = pport; f->ctx = SSL_CTX_new(TLS_client_method()); if (!f->ctx || !SSL_CTX_load_verify_locations(f->ctx, ca, nullptr)) { snprintf(err, en, "no certificates in %s", ca); return nullptr; }
    SSL_CTX_set_verify(f->ctx, 1, nullptr); SSL_CTX_ctrl(f->ctx, 41 /* read ahead */, 1, nullptr); SSL_CTX_set_default_read_buffer_len(f->ctx, 1 << 18);
    for (int k = 0; k < (pport ? 1 : 6); k++) { addrinfo h{}, *r = nullptr; h.ai_family = AF_INET; h.ai_socktype = SOCK_STREAM; if (getaddrinfo(pport ? proxy : host, std::to_string(pport ? pport : 443).c_str(), &h, &r) == 0) { for (addrinfo* q = r; q; q = q->ai_next) { sockaddr_in s = *(sockaddr_in*)q->ai_addr; bool seen = false; for (auto& o : f->ip) seen |= o.sin_addr.s_addr == s.sin_addr.s_addr; if (!seen) f->ip.push_back(s); } freeaddrinfo(r); } usleep(20000); }
    if (f->ip.empty()) { snprintf(err, en, "the store's address was not found"); return nullptr; }
    for (int i = 0; i < threads; i++) f->t.emplace_back(work, f, i); return f;
}
extern "C" int feed_get(void* F, int n, int how, const char* const* key, const int64_t* a, const int64_t* b, const int64_t* first, const int64_t* parts, const int64_t* off, const int64_t* len, const int64_t* size, uint8_t* const* to, int64_t* got, char* err, int en) {
    if (!n) return 0; Feed* f = (Feed*)F; Batch B; B.n = n; B.how = how; B.key = key; B.a = a; B.b = b; B.first = first; B.parts = parts; B.off = off; B.len = len; B.size = size; B.to = to; B.got = got; B.left = n;
    std::vector<char> now(n, how != 1); if (how && f->keep) for (int i = 0; i < n; i++) now[i] = f->keep->has(key[i], a[i] + off[first[i]], how == 1 ? len[first[i]] : size[first[i]]);
    { std::lock_guard<std::mutex> l(f->m); for (int i = n - 1; i >= 0; i--) if (now[i]) f->q.push_front({&B, i}); for (int i = 0; i < n; i++) if (!now[i]) f->q.push_back({&B, i}); } f->c.notify_all();          // small whole reads (what lies where) go first, and what is in the memory: it needn't wait behind the network
    std::unique_lock<std::mutex> l(B.m); B.c.wait(l, [&] { return B.left == 0; }); if (B.bad) { snprintf(err, en, "%s", B.err.c_str()); return 1; } return 0;
}
extern "C" void feed_count(void* F, int64_t* o) { Feed* f = (Feed*)F; o[0] = f->bytes; o[1] = f->again; o[2] = f->opened; o[3] = f->fetch_us; o[4] = f->unpack_us; o[5] = (int64_t)f->ip.size(); }
extern "C" void feed_end(void* F) { Feed* f = (Feed*)F; { std::lock_guard<std::mutex> l(f->m); f->stop = true; } f->c.notify_all(); for (auto& t : f->t) t.join(); delete f->keep; delete f; }
// turns the memory on, before the first feed_get: up to `bytes` of the machine's memory, taken as it fills; `name`: see Keep. -> how many bytes, 0: there is none
extern "C" int64_t feed_keep(void* F, int64_t bytes, const char* name) { Feed* f = (Feed*)F; Keep* k = bytes > 0 ? new Keep(bytes, name) : nullptr; if (k && !k->p) { delete k; k = nullptr; } f->keep = k; return k ? k->cap * k->shelves : 0; }
// what the memory did: blocks and bytes taken from it, blocks whose sum was wrong, processor us for finding, copying and summing, bytes filled now, bytes ever put in
extern "C" void feed_kept(void* F, int64_t* o) { Feed* f = (Feed*)F; Keep* k = f->keep; o[0] = k ? (int64_t)k->hits : 0; o[1] = k ? (int64_t)k->bytes : 0; o[2] = k ? (int64_t)k->spoiled : 0; o[3] = f->keep_us; o[4] = o[5] = 0; if (k) k->filled(o[4], o[5]); }
