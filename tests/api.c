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
    char *file = cohere_transcribe(m, pcm, n, &opts, NULL);
    assert(file && !strcmp(file, result));
    free(file);
    opts.hotwords = "affidi";
    opts.hotword_boost = -1;
    assert(!cohere_transcribe(m, pcm, n, &opts, NULL));
    opts.hotword_boost = 10;
    file = cohere_transcribe(m, pcm, n, &opts, NULL);
    assert(file && strstr(file, "affidi") && !strstr(result, "affidi"));
    free(file);
    opts.hotwords = NULL;
    file = cohere_transcribe(m, pcm, n, &opts, NULL);
    assert(file && !strcmp(file, result));
    free(file);
    free(result);
    free(pcm);
    printf("%s %s: reader errors, callbacks and context reuse passed\n", cohere_backend(),
           cohere_variant(m));
    cohere_free(m);
    return 0;
}
