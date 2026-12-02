/* s2pro-native — HTTP server & sampling hardening selftest.
 * Exercises auth on /v1/voices and /v1/tts, unauthenticated /healthz,
 * non-finite temperature/top_p rejection (HTTP 400), and sampler NaN/Inf
 * guards against the real src/http/http.c and src/slowar/sampling.c over a
 * loopback socket. Exit 0 on pass.
 */
#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "s2pro/scheduler.h"
#include "s2pro/server.h"
#include "s2pro/status.h"
#include "s2pro/voices.h"
#include "../src/slowar/slowar_internal.h"

static int failures = 0;

#define T(cond, name)                                                          \
    do {                                                                       \
        if (cond) {                                                            \
            fprintf(stderr, "ok   %s\n", (name));                              \
        } else {                                                               \
            fprintf(stderr, "FAIL %s\n", (name));                              \
            failures++;                                                        \
        }                                                                      \
    } while (0)

/* ---- mock scheduler & voices -------------------------------------------- */

struct s2p_sched {
    int submits;
    s2p_sampling_cfg last_sampling;
};

struct s2p_voices {
    s2p_voice voice;
};

void s2p_sched_get_stats(s2p_sched* s, s2p_sched_stats* out) {
    (void)s;
    memset(out, 0, sizeof(*out));
    out->active_sessions = 0;
    out->queued = 0;
    out->frames_decoded = 12;
    out->requests_done = 3;
}

s2p_status s2p_sched_submit(s2p_sched* s, const s2p_request_text* req,
                            const s2p_sampling_cfg* sampling, s2p_audio_cb cb,
                            void* user, uint64_t* req_id) {
    (void)req;
    s->submits++;
    if (sampling) s->last_sampling = *sampling;
    if (req_id) *req_id = (uint64_t)s->submits;
    int16_t pcm[4] = {0, 100, -100, 0};
    (void)cb(user, pcm, 4, 1);
    return S2P_OK;
}

s2p_status s2p_sched_cancel(s2p_sched* s, uint64_t req_id) {
    (void)s;
    (void)req_id;
    return S2P_OK;
}

int s2p_voices_count(const s2p_voices* v) {
    return v ? 1 : 0;
}

const s2p_voice* s2p_voices_at(const s2p_voices* v, int i) {
    return (v && i == 0) ? &v->voice : NULL;
}

const s2p_voice* s2p_voices_find(const s2p_voices* v, const char* name) {
    if (v && name && strcmp(v->voice.name, name) == 0) return &v->voice;
    return NULL;
}

/* ---- HTTP client helper ------------------------------------------------- */

typedef struct {
    s2p_sched* sched;
    s2p_server_opts opts;
    s2p_status rc;
} srv_ctx;

static void* srv_thread_fn(void* arg) {
    srv_ctx* ctx = (srv_ctx*)arg;
    ctx->rc = s2p_server_run(ctx->sched, &ctx->opts);
    return NULL;
}

static int pick_free_port(void) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    if (bind(fd, (struct sockaddr*)&a, sizeof(a)) < 0) {
        close(fd);
        return -1;
    }
    socklen_t len = sizeof(a);
    if (getsockname(fd, (struct sockaddr*)&a, &len) < 0) {
        close(fd);
        return -1;
    }
    int port = ntohs(a.sin_port);
    close(fd);
    return port;
}

static int connect_loopback(int port) {
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((uint16_t)port);
    for (int i = 0; i < 100; i++) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        if (connect(fd, (struct sockaddr*)&a, sizeof(a)) == 0) return fd;
        close(fd);
        usleep(20000);
    }
    return -1;
}

static int http_req(int port, const char* method, const char* path,
                    const char* auth, const char* body, char* resp,
                    size_t resp_cap) {
    int fd = connect_loopback(port);
    if (fd < 0) return -1;
    size_t blen = body ? strlen(body) : 0;
    char req[4096];
    int n = snprintf(req, sizeof(req),
                     "%s %s HTTP/1.1\r\n"
                     "Host: 127.0.0.1:%d\r\n"
                     "%s%s%s"
                     "Content-Length: %zu\r\n"
                     "Connection: close\r\n\r\n"
                     "%s",
                     method, path, port,
                     auth ? "Authorization: " : "", auth ? auth : "",
                     auth ? "\r\n" : "",
                     blen, body ? body : "");
    if (n <= 0 || (size_t)n >= sizeof(req)) {
        close(fd);
        return -1;
    }
    size_t sent = 0;
    while (sent < (size_t)n) {
        ssize_t w = send(fd, req + sent, (size_t)n - sent, 0);
        if (w <= 0) {
            close(fd);
            return -1;
        }
        sent += (size_t)w;
    }
    size_t total = 0;
    while (total + 1 < resp_cap) {
        ssize_t r = recv(fd, resp + total, resp_cap - 1 - total, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        total += (size_t)r;
    }
    resp[total] = '\0';
    close(fd);
    return (int)total;
}

static void test_sampler_nonfinite(void) {
    s2p_sampling_cfg def = s2p_sampling_defaults();
    s2ps_sampler sp;

    s2p_sampling_cfg cfg = def;
    cfg.temperature = NAN;
    cfg.top_p = NAN;
    cfg.repetition_penalty = NAN;
    s2ps_sampler_init(&sp, &cfg, 1);
    T(isfinite(sp.temperature) && sp.temperature == def.temperature,
      "sampler clamps NaN temperature to default");
    T(isfinite(sp.top_p) && sp.top_p == 1.0f,
      "sampler clamps NaN top_p to 1.0");
    T(isfinite(sp.rep_penalty) && sp.rep_penalty == 1.0f,
      "sampler clamps NaN rep_penalty to 1.0");

    cfg = def;
    cfg.temperature = INFINITY;
    cfg.top_p = INFINITY;
    cfg.repetition_penalty = INFINITY;
    s2ps_sampler_init(&sp, &cfg, 2);
    T(isfinite(sp.temperature) && sp.temperature == def.temperature,
      "sampler clamps +Inf temperature to default");
    T(isfinite(sp.top_p) && sp.top_p == 1.0f,
      "sampler clamps +Inf top_p to 1.0");
    T(isfinite(sp.rep_penalty) && sp.rep_penalty == 1.0f,
      "sampler clamps +Inf rep_penalty to 1.0");

    cfg = def;
    cfg.temperature = -INFINITY;
    cfg.top_p = -INFINITY;
    cfg.repetition_penalty = -INFINITY;
    s2ps_sampler_init(&sp, &cfg, 3);
    T(isfinite(sp.temperature) && sp.temperature == def.temperature,
      "sampler clamps -Inf temperature to default");
    T(isfinite(sp.top_p) && sp.top_p == 1.0f,
      "sampler clamps -Inf top_p to 1.0");
    T(isfinite(sp.rep_penalty) && sp.rep_penalty == 1.0f,
      "sampler clamps -Inf rep_penalty to 1.0");

    cfg = def;
    cfg.temperature = -0.5f;
    s2ps_sampler_init(&sp, &cfg, 4);
    T(sp.temperature == 0.0f, "sampler clamps finite negative temp to greedy");
}

int main(void) {
    test_sampler_nonfinite();

    int port = pick_free_port();
    T(port > 0, "pick ephemeral port");
    if (port <= 0) return 1;

    s2p_sched sched;
    memset(&sched, 0, sizeof(sched));
    s2p_voices voices;
    memset(&voices, 0, sizeof(voices));
    voices.voice.name = "test-voice";
    voices.voice.transcript = "hello";
    voices.voice.duration_s = 3.5;
    voices.voice.part.T = 75;

    srv_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.sched = &sched;
    ctx.opts.port = port;
    ctx.opts.bind_addr = "127.0.0.1";
    ctx.opts.auth_token = "test-secret-token";
    ctx.opts.voices = &voices;

    pthread_t th;
    T(pthread_create(&th, NULL, srv_thread_fn, &ctx) == 0, "start http server");

    char resp[4096];

    /* 1. /healthz remains unauthenticated */
    T(http_req(port, "GET", "/healthz", NULL, NULL, resp, sizeof(resp)) > 0 &&
          strstr(resp, "HTTP/1.1 200 OK") != NULL &&
          strstr(resp, "\"status\":\"ok\"") != NULL,
      "GET /healthz succeeds without auth");

    /* 2. /v1/voices requires bearer auth when token is configured */
    T(http_req(port, "GET", "/v1/voices", NULL, NULL, resp, sizeof(resp)) > 0 &&
          strstr(resp, "HTTP/1.1 401 Unauthorized") != NULL,
      "GET /v1/voices rejects missing token");

    T(http_req(port, "GET", "/v1/voices", "Bearer wrong-token", NULL, resp,
               sizeof(resp)) > 0 &&
          strstr(resp, "HTTP/1.1 401 Unauthorized") != NULL,
      "GET /v1/voices rejects wrong token");

    T(http_req(port, "GET", "/v1/voices", "Bearer test-secret-token", NULL,
               resp, sizeof(resp)) > 0 &&
          strstr(resp, "HTTP/1.1 200 OK") != NULL &&
          strstr(resp, "\"name\":\"test-voice\"") != NULL,
      "GET /v1/voices accepts valid token");

    /* 3. /v1/tts requires bearer auth */
    T(http_req(port, "POST", "/v1/tts", NULL, "{\"text\":\"hi\"}", resp,
               sizeof(resp)) > 0 &&
          strstr(resp, "HTTP/1.1 401 Unauthorized") != NULL,
      "POST /v1/tts rejects missing token");

    /* 4. Non-finite temperature / top_p rejected with 400 */
    const char* bad_temp[] = {
        "{\"text\":\"hi\",\"temperature\":1e500}",
        "{\"text\":\"hi\",\"temperature\":-1e500}",
        "{\"text\":\"hi\",\"temperature\":1e39}",
        "{\"text\":\"hi\",\"temperature\":-1e39}",
    };
    for (size_t i = 0; i < sizeof(bad_temp) / sizeof(bad_temp[0]); i++) {
        T(http_req(port, "POST", "/v1/tts", "Bearer test-secret-token",
                   bad_temp[i], resp, sizeof(resp)) > 0 &&
              strstr(resp, "HTTP/1.1 400 Bad Request") != NULL &&
              strstr(resp, "temperature must be finite") != NULL,
          "POST /v1/tts rejects non-finite temperature");
    }

    const char* bad_top_p[] = {
        "{\"text\":\"hi\",\"top_p\":1e500}",
        "{\"text\":\"hi\",\"top_p\":-1e500}",
        "{\"text\":\"hi\",\"top_p\":1e39}",
        "{\"text\":\"hi\",\"top_p\":-1e39}",
    };
    for (size_t i = 0; i < sizeof(bad_top_p) / sizeof(bad_top_p[0]); i++) {
        T(http_req(port, "POST", "/v1/tts", "Bearer test-secret-token",
                   bad_top_p[i], resp, sizeof(resp)) > 0 &&
              strstr(resp, "HTTP/1.1 400 Bad Request") != NULL &&
              strstr(resp, "top_p must be finite") != NULL,
          "POST /v1/tts rejects non-finite top_p");
    }
    T(sched.submits == 0, "rejected requests never hit scheduler");

    /* 5. Valid finite sampling params succeed */
    T(http_req(port, "POST", "/v1/tts", "Bearer test-secret-token",
               "{\"text\":\"hi\",\"temperature\":0.7,\"top_p\":0.9,"
               "\"stream\":false}",
               resp, sizeof(resp)) > 0 &&
          strstr(resp, "HTTP/1.1 200 OK") != NULL &&
          sched.submits == 1 &&
          fabsf(sched.last_sampling.temperature - 0.7f) < 1e-6f &&
          fabsf(sched.last_sampling.top_p - 0.9f) < 1e-6f,
      "POST /v1/tts accepts finite temperature and top_p");

    kill(getpid(), SIGTERM);
    pthread_join(th, NULL);
    T(ctx.rc == S2P_OK, "http server stopped cleanly");

    if (failures) {
        printf("selftest_http: %d FAILURES\n", failures);
        return 1;
    }
    printf("selftest_http: all passed\n");
    return 0;
}
