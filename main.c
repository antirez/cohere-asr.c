#include "internal.h"
#include <errno.h>
#include <math.h>
#include <string.h>

static void usage(FILE *f) {
    fprintf(f, "Usage: cohere_asr -d MODEL (-i file.wav | --stdin | --batch) [options]\n"
               "  -i, --input FILE        PCM16 WAV (repeat to reuse the model)\n"
               "  --stdin                 WAV or raw s16le mono 16 kHz\n"
               "  --stream                sequential chunks (8s default), live with --stdin, overrides -P\n"
               "  --batch                 read language<TAB>mode<TAB>path records from stdin\n"
               "  --language NAME         language name or code (default auto)\n"
               "  --list-languages        print language choices\n"
               "  --transcript-mode MODE  verbatim (default) or clean\n"
               "  --clean                 shorthand for --transcript-mode clean\n"
               "  -S SECONDS              maximum chunk length, 1..35 (default 35)\n"
               "  -W SECONDS              quiet-cut window, (0,35] (default 5)\n"
               "  -P CHUNKS               chunks of a file decoded together, 1..64 (CUDA, default\n"
               "                          up to 16 by free memory; 1 decodes them in order)\n"
               "  --hotwords FILE         names and terms to prefer, one per line\n"
               "  --boost X               change the --hotwords bonus (default 1, above 2 text can loop)\n"
               "  -t THREADS              CPU worker count (default 8)\n"
               "  --silent                print only the completed transcript\n"
               "  --timestamps            JSON with word start and end times in seconds\n"
               "  --json                  one JSON record per input, including timings\n");
}
static void emit(const char *text, void *arg) {
    (void)arg;
    fputs(text, stdout);
    fflush(stdout);
}
static void quote(FILE *f, const char *s) {
    putc('"', f);
    for (; *s; s++) {
        unsigned char c = *s;
        if (c == '"' || c == '\\') putc('\\', f);
        if (c < 32)
            fprintf(f, "\\u%04x", c);
        else
            putc(c, f);
    }
    putc('"', f);
}
typedef struct {
    FILE *file;
    int n;
} word_buffer;
static void print_word(const char *word, double start, double end, void *arg) {
    word_buffer *w = arg;
    if (w->n++) fputc(',', w->file);
    fputc('[', w->file);
    quote(w->file, word);
    fprintf(w->file, ",%.3f,%.3f]", start, end);
}
static int transcribe(cohere_ctx *m, const char *path, cohere_options *opts, int silent, int json,
                      int live) {
    size_t n = 0;
    pcm_input input = {0};
    float *pcm = live ? NULL : cohere_read_audio(path, &n);
    if (live && !stdin_start(&input)) {
        fprintf(stderr, "Streaming stdin requires mono 16 kHz PCM16 WAV or s16le\n");
        return 1;
    }
    if (!live && !pcm) {
        fprintf(stderr, "Invalid or empty audio input\n");
        return 1;
    }
    cohere_stats stats;
    char *words = NULL;
    size_t bytes = 0;
    word_buffer w = {0};
    if (opts->word) {
        w.file = open_memstream(&words, &bytes);
        if (!w.file) {
            free(pcm);
            return 1;
        }
        opts->userdata = &w;
    }
    double start = now_ms();
    opts->emit = silent || json ? NULL : emit;
    char *text = live ? cohere_transcribe_stream(m, stdin_reader, &input, opts, &stats)
                      : cohere_transcribe(m, pcm, n, opts, &stats);
    double elapsed = now_ms() - start;
    free(pcm);
    if (w.file && fclose(w.file)) {
        free(text);
        free(words);
        return 1;
    }
    if (!text) {
        free(words);
        fprintf(stderr, "Transcription failed\n");
        return 1;
    }
    if (json) {
        printf("{\"file\":");
        quote(stdout, path ? path : "-");
        printf(",\"text\":");
        quote(stdout, text);
        if (opts->word) printf(",\"words\":[%s]", words ? words : "");
        printf(",\"audio_s\":%.5f,\"wall_ms\":%.3f,\"encoder_ms\":%.3f,"
               "\"decoder_ms\":%.3f,\"tokens\":%d,\"segments\":%d}\n",
               stats.audio_sec, elapsed, stats.encode_ms, stats.decode_ms, stats.tokens,
               stats.segments);
    } else
        puts(silent ? text : "");
    fflush(stdout);
    if (!silent)
        fprintf(
            stderr,
            "Inference: %.0f ms, %d text tokens (%.1f tok/s, encoding: %.0fms, decoding: %.0fms)\n"
            "Audio: %.2f s processed in %.3f s (%.2fx realtime)\n",
            elapsed, stats.tokens, stats.tokens * 1000 / fmax(stats.decode_ms, .001),
            stats.encode_ms, stats.decode_ms, stats.audio_sec, elapsed / 1000,
            stats.audio_sec * 1000 / fmax(elapsed, .001));
    free(words);
    free(text);
    return 0;
}
static char *read_text(const char *path) {
    char *text = NULL;
    size_t cap = 0;
    FILE *f = fopen(path, "r");
    if (f && getdelim(&text, &cap, 0, f) < 0 && feof(f)) { /* an empty file */
        free(text);
        text = calloc(1, 1);
    }
    if (!f || !feof(f)) { /* a zero byte also stops before the end */
        fprintf(stderr, "Cannot read %s as text\n", path);
        free(text);
        text = NULL;
    }
    if (f) fclose(f);
    return text;
}
static int mode(const char *s) {
    return !strcmp(s, "clean") ? 1 : !strcmp(s, "verbatim") ? 0 : -1;
}
static double numeric(const char *s) {
    char *end;
    errno = 0;
    double n = strtod(s, &end);
    return errno || end == s || *end || !isfinite(n) ? -1 : n;
}
int main(int argc, char **argv) {
    cohere_options opts = {0};
    const char *dir = NULL, *terms = NULL;
    int files = 0, stream = 0, raw = 0, batch = 0, silent = 0, json = 0, threads = 8;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            usage(stdout);
            return 0;
        } else if (!strcmp(a, "--list-languages")) {
            puts(cohere_languages());
            return 0;
        } else if (!strcmp(a, "--stream"))
            stream = 1;
        else if (!strcmp(a, "--stdin"))
            raw = 1;
        else if (!strcmp(a, "--batch"))
            batch = 1;
        else if (!strcmp(a, "--silent"))
            silent = 1;
        else if (!strcmp(a, "--timestamps")) {
            opts.word = print_word;
            json = 1;
        } else if (!strcmp(a, "--json"))
            json = 1;
        else if (!strcmp(a, "--clean"))
            opts.clean = 1;
        else if (i + 1 == argc)
            goto bad;
        else if (!strcmp(a, "-d") || !strcmp(a, "--model-dir"))
            dir = argv[++i];
        else if (!strcmp(a, "-i") || !strcmp(a, "--input"))
            argv[files++] = argv[++i];
        else if (!strcmp(a, "--language"))
            opts.language = argv[++i];
        else if (!strcmp(a, "--transcript-mode"))
            opts.clean = mode(argv[++i]);
        else if (!strcmp(a, "-S")) {
            opts.segment_sec = numeric(argv[++i]);
            if (!(opts.segment_sec >= 1 && opts.segment_sec <= 35)) goto bad;
        } else if (!strcmp(a, "-W")) {
            opts.search_sec = numeric(argv[++i]);
            if (!(opts.search_sec > 0 && opts.search_sec <= 35)) goto bad;
        } else if (!strcmp(a, "-P")) {
            double n = numeric(argv[++i]);
            if (n < 1 || n > MAX_SLOTS || n != (int)n) goto bad;
            opts.parallel = (int)n;
        } else if (!strcmp(a, "--hotwords"))
            terms = argv[++i];
        else if (!strcmp(a, "--boost")) {
            opts.hotword_boost = numeric(argv[++i]);
            if (!(opts.hotword_boost > 0 && opts.hotword_boost <= 100)) goto bad;
        } else if (!strcmp(a, "-t")) {
            double n = numeric(argv[++i]);
            if (n < 1 || n > 1024 || n != (int)n) goto bad;
            threads = (int)n;
        } else
            goto bad;
    }
    if (!dir || (files > 0) + raw + batch != 1 || opts.clean < 0 ||
        cohere_language_id(opts.language) < 0)
        goto bad;
    if (stream) {
        /* File and batch inputs use the offline API. Parallel decoding
         * buffers whole chunks, so disable it for incremental output. */
        opts.parallel = 1;
        if (!opts.segment_sec) opts.segment_sec = 8;
        if (!opts.search_sec) opts.search_sec = 1;
    }
    char *hotwords = terms ? read_text(terms) : NULL;
    if (terms && !hotwords) return 1;
    opts.hotwords = hotwords;
    double start = now_ms();
    cohere_ctx *m = opts.word ? cohere_load_timed(dir, threads) : cohere_load(dir, threads);
    if (!m) {
        fprintf(stderr, "Cannot load %s with %s\n", dir, cohere_backend());
        return 1;
    }
    if (!silent)
        fprintf(stderr, "%s (%s) loaded in %.0f ms\n", cohere_variant(m), cohere_backend(),
                now_ms() - start);
    int status = 0;
    if (batch) {
        char *line = NULL;
        size_t cap = 0;
        while (getline(&line, &cap, stdin) >= 0) {
            line[strcspn(line, "\r\n")] = 0;
            char *kind = strchr(line, '\t'), *path = kind ? strchr(kind + 1, '\t') : NULL;
            if (!kind || !path) {
                fprintf(stderr, "Expected language<TAB>mode<TAB>path\n");
                status = 1;
                break;
            }
            *kind++ = 0;
            *path++ = 0;
            opts.language = line;
            opts.clean = mode(kind);
            if (cohere_language_id(line) < 0 || opts.clean < 0 || !*path) {
                fprintf(stderr, "Invalid batch language, mode or path\n");
                status = 1;
                break;
            }
            if (transcribe(m, path, &opts, silent, json, 0)) {
                status = 1;
                break;
            }
        }
        if (ferror(stdin)) status = 1;
        free(line);
    } else if (raw)
        status = transcribe(m, NULL, &opts, silent, json, stream);
    else
        for (int i = 0; i < files; i++) status |= transcribe(m, argv[i], &opts, silent, json, 0);
    cohere_free(m);
    free(hotwords);
    return status;
bad:
    usage(stderr);
    return 2;
}
