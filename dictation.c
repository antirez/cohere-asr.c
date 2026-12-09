#define _GNU_SOURCE
#include "internal.h"
#include "dictation_wayland.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pipewire/pipewire.h>
#include <signal.h>
#include <spa/param/audio/format-utils.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

/* SIGINT can arrive on any thread, including a BLAS worker. Wake the
 * PipeWire loop even when the main thread is decoding a segment. */
static volatile sig_atomic_t interrupt_fd;
static volatile sig_atomic_t interrupted;
static void interrupt(int signal_number) {
    (void)signal_number;
    int saved = errno;
    uint64_t one = 1;
    interrupted = 1;
    ssize_t result = write(interrupt_fd, &one, sizeof(one));
    (void)result;
    errno = saved;
}

struct session {
    int lock, socket;
    struct sockaddr_un address;
};

/* Return 1 to record, 0 after a stop request, or -1 on error. */
static int open_session(struct session *s) {
    const char *runtime = getenv("XDG_RUNTIME_DIR");
    char directory[sizeof(s->address.sun_path)];
    char lock_path[sizeof(directory) + sizeof("/lock")];
    if (!runtime || runtime[0] != '/' ||
        snprintf(directory, sizeof(directory), "%s/cohere-asr-dictation", runtime) >=
            (int)sizeof(directory) ||
        snprintf(s->address.sun_path, sizeof(s->address.sun_path), "%s/control", directory) >=
            (int)sizeof(s->address.sun_path)) {
        errno = EINVAL;
        return -1;
    }
    if (mkdir(directory, 0700) < 0 && errno != EEXIST) return -1;
    struct stat st;
    if (lstat(directory, &st) < 0) return -1;
    if (!S_ISDIR(st.st_mode) || st.st_uid != getuid() || (st.st_mode & 0777) != 0700) {
        errno = EACCES;
        return -1;
    }
    snprintf(lock_path, sizeof(lock_path), "%s/lock", directory);
    s->lock = open(lock_path, O_CREAT | O_RDONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (s->lock < 0) return -1;
    int leader = flock(s->lock, LOCK_EX | LOCK_NB) == 0;
    if (!leader && errno != EWOULDBLOCK) return -1;

    s->socket = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (s->socket < 0) return -1;
    s->address.sun_family = AF_UNIX;
    if (leader) {
        /* Only the process that owns the lock can replace a stale socket. */
        if (unlink(s->address.sun_path) < 0 && errno != ENOENT) return -1;
        if (bind(s->socket, (struct sockaddr *)&s->address, sizeof(s->address)) < 0) return -1;
        return 1;
    }

    /* A concurrent start can hold the lock before it has bound the socket. */
    const struct timespec delay = {.tv_nsec = 10000000};
    for (int attempt = 0; attempt < 100; attempt++) {
        if (sendto(s->socket, "S", 1, 0, (struct sockaddr *)&s->address, sizeof(s->address)) == 1) {
            fputs("Dictation stop requested.\n", stderr);
            return 0;
        }
        if (errno != ENOENT && errno != ECONNREFUSED && errno != EINTR) return -1;
        if (flock(s->lock, LOCK_EX | LOCK_NB) == 0) {
            fputs("Dictation already stopped.\n", stderr);
            return 0;
        }
        nanosleep(&delay, NULL);
    }
    return -1;
}

static int stop_requested(int fd) {
    char command;
    return recv(fd, &command, sizeof(command), MSG_DONTWAIT) == 1 && command == 'S';
}

struct capture {
    struct desktop *desktop;
    struct pw_thread_loop *loop;
    struct pw_stream *stream;
    struct spa_source *stop_event, *toggle_event;
    float *pcm;
    size_t capacity, head, used;
    bool running, done, failed;
    bool output_failed; /* accessed by the decoder thread only */
};

/* Stream callbacks run with the thread loop lock held. */
static void finish_capture(struct capture *c, bool failed) {
    bool active = !c->done;
    c->done = true;
    c->failed |= failed;
    if (active) pw_stream_set_active(c->stream, false);
    pw_thread_loop_signal(c->loop, false);
}

static bool copy_audio(struct capture *c, const struct spa_data *data) {
    if (!data->chunk || !data->maxsize) return true;
    if (data->chunk->flags & SPA_CHUNK_FLAG_CORRUPTED) return false;
    bool empty = data->chunk->flags & SPA_CHUNK_FLAG_EMPTY;
    if (!empty && !data->data) return false;
    size_t count = SPA_MIN(data->chunk->size, data->maxsize) / sizeof(float);
    if (count > c->capacity - c->used) return false;

    size_t offset = data->chunk->offset % data->maxsize;
    size_t tail = (c->head + c->used) % c->capacity;
    size_t copied = 0;
    while (copied < count) {
        size_t samples = SPA_MIN(count - copied, c->capacity - tail);
        size_t bytes = samples * sizeof(float);
        if (empty) {
            memset(c->pcm + tail, 0, bytes);
        } else {
            const char *src = data->data;
            size_t first = SPA_MIN(bytes, data->maxsize - offset);
            memcpy(c->pcm + tail, src + offset, first);
            memcpy((char *)(c->pcm + tail) + first, src, bytes - first);
            offset = (offset + bytes) % data->maxsize;
        }
        tail = 0;
        copied += samples;
    }
    c->used += count;
    return true;
}

static void capture_process(void *userdata) {
    struct capture *c = userdata;
    struct pw_buffer *buffer;
    while ((buffer = pw_stream_dequeue_buffer(c->stream))) {
        bool ok = c->done || !buffer->buffer->n_datas || copy_audio(c, buffer->buffer->datas);
        pw_stream_queue_buffer(c->stream, buffer);
        if (!ok) {
            fputs("PipeWire audio is corrupt or the dictation buffer is full.\n", stderr);
            finish_capture(c, true);
            return;
        }
    }
    pw_thread_loop_signal(c->loop, false);
}

static void capture_state(void *userdata, enum pw_stream_state old, enum pw_stream_state state,
                          const char *error) {
    struct capture *c = userdata;
    if (!c->done && (state == PW_STREAM_STATE_ERROR ||
                     (state == PW_STREAM_STATE_UNCONNECTED && old >= PW_STREAM_STATE_PAUSED))) {
        fprintf(stderr, "PipeWire capture failed: %s\n", error ? error : "input disconnected");
        c->failed = c->done = true;
        pw_thread_loop_signal(c->loop, false);
    }
}

static void capture_stop(void *userdata, int fd, uint32_t mask) {
    struct capture *c = userdata;
    if (!(mask & SPA_IO_IN)) return;
    uint64_t value;
    bool stop = fd == interrupt_fd ? read(fd, &value, sizeof(value)) == sizeof(value)
                                   : stop_requested(fd);
    if (stop && !c->done) {
        capture_process(c);
        finish_capture(c, false);
        /* The terminal echoes Ctrl+C without advancing to a new line. */
        if (fd == interrupt_fd && isatty(STDERR_FILENO)) fputc('\n', stderr);
    }
}

static bool open_capture(struct capture *c, int toggle_fd) {
    static const struct pw_stream_events events = {
        PW_VERSION_STREAM_EVENTS, .state_changed = capture_state, .process = capture_process};
    c->capacity = (size_t)30 * RATE;
    c->pcm = malloc(c->capacity * sizeof(*c->pcm));
    c->loop = pw_thread_loop_new("cohere-dictation", NULL);
    if (!c->pcm || !c->loop) return false;
    c->running = pw_thread_loop_start(c->loop) == 0;
    if (!c->running) return false;

    pw_thread_loop_lock(c->loop);
    struct pw_loop *loop = pw_thread_loop_get_loop(c->loop);
    struct pw_properties *props =
        pw_properties_new(PW_KEY_MEDIA_TYPE, "Audio", PW_KEY_MEDIA_CATEGORY, "Capture",
                          PW_KEY_MEDIA_ROLE, "Communication", NULL);
    if (props) c->stream = pw_stream_new_simple(loop, "Cohere Dictation", props, &events, c);
    int result = -ENOMEM;
    if (c->stream) {
        c->stop_event = pw_loop_add_io(loop, interrupt_fd, SPA_IO_IN, false, capture_stop, c);
        if (toggle_fd >= 0)
            c->toggle_event = pw_loop_add_io(loop, toggle_fd, SPA_IO_IN, false, capture_stop, c);
        uint8_t bytes[256];
        struct spa_pod_builder builder = SPA_POD_BUILDER_INIT(bytes, sizeof(bytes));
        struct spa_audio_info_raw info = {
            .format = SPA_AUDIO_FORMAT_F32, .rate = RATE, .channels = 1,
            .position = {SPA_AUDIO_CHANNEL_MONO}};
        const struct spa_pod *format = spa_format_audio_raw_build(&builder, SPA_PARAM_EnumFormat, &info);
        if (c->stop_event && (toggle_fd < 0 || c->toggle_event) && format)
            result = pw_stream_connect(c->stream, PW_DIRECTION_INPUT, PW_ID_ANY,
                                       PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS,
                                       &format, 1);
    }
    pw_thread_loop_unlock(c->loop);
    if (result < 0)
        fprintf(stderr, "Cannot start PipeWire capture: %s\n", strerror(-result));
    return result >= 0;
}

static void close_capture(struct capture *c) {
    if (c->running) pw_thread_loop_stop(c->loop);
    if (c->toggle_event) pw_loop_destroy_source(pw_thread_loop_get_loop(c->loop), c->toggle_event);
    if (c->stop_event) pw_loop_destroy_source(pw_thread_loop_get_loop(c->loop), c->stop_event);
    if (c->stream) pw_stream_destroy(c->stream);
    if (c->loop) pw_thread_loop_destroy(c->loop);
    free(c->pcm);
}

static void wait_for_audio(struct capture *c) {
    struct timespec deadline;
    pw_thread_loop_get_time(c->loop, &deadline, 5LL * SPA_NSEC_PER_SEC);
    while (!c->used && !c->done) {
        int result = pw_thread_loop_timed_wait_full(c->loop, &deadline);
        if (result < 0 && !c->used && !c->done) {
            fputs("Timed out waiting for the default PipeWire audio input.\n", stderr);
            finish_capture(c, true);
        }
    }
}

static size_t read_capture(float *pcm, size_t capacity, void *userdata) {
    struct capture *c = userdata;
    pw_thread_loop_lock(c->loop);
    wait_for_audio(c);
    size_t count = SIZE_MAX;
    if (!c->failed) {
        count = SPA_MIN(capacity, c->used);
        size_t first = SPA_MIN(count, c->capacity - c->head);
        memcpy(pcm, c->pcm + c->head, first * sizeof(float));
        memcpy(pcm + first, c->pcm, (count - first) * sizeof(float));
        c->head = (c->head + count) % c->capacity;
        c->used -= count;
    }
    pw_thread_loop_unlock(c->loop);
    return count;
}

static void emit(const char *text, void *userdata) {
    struct capture *c = userdata;
    if (c->output_failed) return;
    if (c->desktop) {
        if (desktop_type(c->desktop, text)) return;
    } else {
        if (fputs(text, stdout) != EOF && fflush(stdout) == 0) return;
        perror("Cannot write transcript");
    }
    c->output_failed = true;
    pw_thread_loop_lock(c->loop);
    finish_capture(c, true);
    pw_thread_loop_unlock(c->loop);
}

static bool dictate(cohere_ctx *model, cohere_options options, struct desktop *desktop,
                    int toggle_fd, bool stream) {
    struct capture c = {.desktop = desktop};
    bool ok = false;
    pw_init(NULL, NULL);
    if (!open_capture(&c, toggle_fd)) goto done;

    pw_thread_loop_lock(c.loop);
    wait_for_audio(&c);
    bool ready = !c.failed && c.used;
    ok = !c.failed;
    pw_thread_loop_unlock(c.loop);
    if (!ready) goto done;

    fputs(toggle_fd >= 0 ? "Recording. Run the toggle command again or press Ctrl+C to finish.\n"
                         : "Recording. Press Ctrl+C to finish.\n", stderr);
    options.emit = stream ? emit : NULL;
    options.userdata = &c;
    char *text = stream ? cohere_transcribe_microphone_stream(model, read_capture, &c, &options)
                        : cohere_transcribe_stream(model, read_capture, &c, &options, NULL);
    ok = text && !c.output_failed;
    if (ok && desktop && !stream) ok = desktop_type(desktop, text);
    if (ok && !desktop && (puts(stream ? "" : text) == EOF || fflush(stdout) == EOF)) {
        perror("Cannot write transcript");
        ok = false;
    }
    free(text);
done:
    close_capture(&c);
    pw_deinit();
    return ok;
}

static void usage(FILE *f) {
    fputs("Usage: cohere_asr_dictation -d MODEL [options]\n"
          "Record the default PipeWire microphone. Press Ctrl+C to finish.\n"
          "  -d, --model-dir DIR     model directory\n"
          "  --stream                output text at speech pauses or the segment limit (default 3s)\n"
          "  --type                  type into the focused Wayland window (default: stdout)\n"
          "  --toggle                first call starts recording, next --toggle call stops it\n"
          "  --language NAME         language name or code (default auto)\n"
          "  --list-languages        print language choices\n"
          "  --transcript-mode MODE  verbatim (default) or clean\n"
          "  --clean                 shorthand for --transcript-mode clean\n"
          "  -S SECONDS              maximum chunk length, 1..35 (default 35, or 3 with --stream)\n"
          "  -W SECONDS              quiet-cut window, (0,35] (default 5, or 1 with --stream)\n"
          "  -t THREADS              CPU worker count (default 8)\n", f);
}

int main(int argc, char **argv) {
    const char *dir = NULL;
    int threads = 8;
    bool stream = false, type = false, toggle = false;
    cohere_options options = {0};
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (!strcmp(arg, "-h") || !strcmp(arg, "--help")) {
            usage(stdout);
            return 0;
        } else if (!strcmp(arg, "--list-languages")) {
            puts(cohere_languages());
            return 0;
        } else if (!strcmp(arg, "--stream"))
            stream = true;
        else if (!strcmp(arg, "--type"))
            type = true;
        else if (!strcmp(arg, "--toggle"))
            toggle = true;
        else if (!strcmp(arg, "--clean"))
            options.clean = 1;
        else if (i + 1 == argc)
            goto bad;
        else if (!strcmp(arg, "-d") || !strcmp(arg, "--model-dir"))
            dir = argv[++i];
        else if (!strcmp(arg, "--language"))
            options.language = argv[++i];
        else if (!strcmp(arg, "--transcript-mode")) {
            const char *mode = argv[++i];
            if (strcmp(mode, "verbatim") && strcmp(mode, "clean")) goto bad;
            options.clean = !strcmp(mode, "clean");
        } else if (!strcmp(arg, "-S") || !strcmp(arg, "-W") || !strcmp(arg, "-t")) {
            const char *value = argv[++i];
            char *end;
            errno = 0;
            double n = strtod(value, &end);
            if (errno || end == value || *end || !isfinite(n)) goto bad;
            if (!strcmp(arg, "-t")) {
                if (n < 1 || n > 1024 || n != (int)n) goto bad;
                threads = (int)n;
            } else if (!strcmp(arg, "-S")) {
                if (n < 1 || n > 35) goto bad;
                options.segment_sec = n;
            } else {
                if (n <= 0 || n > 35) goto bad;
                options.search_sec = n;
            }
        } else
            goto bad;
    }
    if (!dir || cohere_language_id(options.language) < 0) goto bad;
    if (stream) {
        if (!options.segment_sec) options.segment_sec = 3;
        if (!options.search_sec) options.search_sec = 1;
    }

    struct session session = {.lock = -1, .socket = -1};
    struct desktop desktop = {0};
    bool ok = false;
    if (toggle) {
        int state = open_session(&session);
        if (state < 0) perror("Cannot open dictation session");
        if (state <= 0) return state < 0;
    }
    if (type && !desktop_connect(&desktop)) goto done;
    interrupt_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (interrupt_fd < 0) {
        perror("eventfd");
        goto done;
    }
    struct sigaction action = {.sa_handler = interrupt, .sa_flags = SA_RESTART};
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, NULL) < 0) {
        perror("sigaction");
        goto done;
    }
    double start = now_ms();
    cohere_ctx *model = cohere_load(dir, threads);
    if (!model) {
        fprintf(stderr, "Cannot load %s with %s\n", dir, cohere_backend());
        goto done;
    }
    fprintf(stderr, "%s (%s) loaded in %.0f ms\n", cohere_variant(model), cohere_backend(),
            now_ms() - start);
    ok = interrupted || (toggle && stop_requested(session.socket)) ||
         dictate(model, options, type ? &desktop : NULL, session.socket, stream);
    cohere_free(model);
    if (!ok) fputs("Microphone transcription failed.\n", stderr);
done:
    desktop_close(&desktop);
    if (toggle) {
        unlink(session.address.sun_path);
        close(session.socket);
        close(session.lock);
    }
    return ok ? 0 : 1;
bad:
    usage(stderr);
    return 2;
}
