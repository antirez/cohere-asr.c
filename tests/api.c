/* Check the public interface independently of main.c and the WAV CLI. */
#include "cohere_asr.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const float *pcm;
    size_t left;
    char text[8192];
    int words;
    double end;
} test;

static size_t read_block(float *dst, size_t capacity, void *arg) {
    test *t = arg;
    if (t->left == SIZE_MAX) return SIZE_MAX;
    size_t n = t->left < capacity ? t->left : capacity;
    if (n > 997) n = 997;
    memcpy(dst, t->pcm, n * sizeof(float));
    t->pcm += n;
    t->left -= n;
    return n;
}
static void emit(const char *s, void *arg) {
    test *t = arg;
    assert(strlen(t->text) + strlen(s) < sizeof(t->text));
    strcat(t->text, s);
}
static void word(const char *s, double begin, double end, void *arg) {
    test *t = arg;
    assert(*s && begin >= t->end && end > begin);
    t->end = end;
    t->words++;
}
int main(int argc, char **argv) {
    assert(argc == 3);
    size_t n;
    float *pcm = cohere_read_audio(argv[2], &n);
    assert(pcm && n);
    cohere_ctx *m = cohere_load_timed(argv[1], 8);
    assert(m);
    test t = {.pcm = pcm, .left = SIZE_MAX};
    cohere_options opts = {.language = "Italian", .emit = emit, .word = word, .userdata = &t};
    cohere_stats stats;
    assert(!cohere_transcribe_stream(m, read_block, &t, &opts, NULL));
    t.left = n;
    char *result = cohere_transcribe_stream(m, read_block, &t, &opts, &stats);
    assert(result && !strcmp(result, t.text) && strstr(result, "bambini"));
    assert(t.words > 10 && t.end <= stats.audio_sec && stats.tokens > 0 && !t.left);
    opts.emit = NULL;
    opts.word = NULL;
    opts.beam_size = 1;
    char *file = cohere_transcribe(m, pcm, n, &opts, NULL);
    assert(file && !strcmp(file, result));
    free(file);
    opts.beam_size = 2;
    assert(!cohere_transcribe(m, pcm, n, &opts, NULL));
    opts.beam_size = 5;
    t = (test){.pcm = pcm, .left = n};
    assert(!cohere_transcribe_stream(m, read_block, &t, &opts, NULL) && t.left == n);
    opts.parallel = 65;
    assert(!cohere_transcribe(m, pcm, n, &opts, NULL));
    opts.parallel = 0;
    opts.emit = emit;
    opts.word = word;
    char *beam = cohere_transcribe(m, pcm, n, &opts, &stats);
    if (!strcmp(cohere_backend(), "CUDA/cuBLAS") || !strcmp(cohere_backend(), "Metal")) {
        assert(beam && !strcmp(beam, t.text) && strstr(beam, "bambini"));
        assert(t.words > 10 && t.end <= stats.audio_sec && stats.tokens > 0);
        /* Switch back to greedy and reuse the beam cache. */
        opts = (cohere_options){.language = "Italian"};
        file = cohere_transcribe(m, pcm, n, &opts, NULL);
        assert(file && !strcmp(file, result));
        free(file);
        opts.beam_size = 5;
        opts.parallel = 1;
        file = cohere_transcribe(m, pcm, n, &opts, NULL);
        assert(file && !strcmp(file, beam));
        free(file);

        /* Grow the beam cache, reuse slots and return to a single chunk. */
        opts.segment_sec = 4;
        opts.search_sec = .1;
        char *one = cohere_transcribe(m, pcm, n, &opts, &stats);
        assert(one && stats.segments > 2);
        t = (test){0};
        opts.parallel = 2;
        opts.emit = emit;
        opts.word = word;
        opts.userdata = &t;
        file = cohere_transcribe(m, pcm, n, &opts, &stats);
        assert(file && !strcmp(file, one) && !strcmp(file, t.text));
        assert(t.words > 0 && t.end <= stats.audio_sec);
        free(file);
        free(one);
        opts = (cohere_options){.language = "Italian", .beam_size = 5};
        file = cohere_transcribe(m, pcm, n, &opts, NULL);
        assert(file && !strcmp(file, beam));
        free(file);
    } else
        assert(!beam);
    free(beam);
    free(result);
    free(pcm);
    printf("%s %s: reader errors, callbacks and context reuse passed\n", cohere_backend(),
           cohere_variant(m));
    cohere_free(m);
    return 0;
}
