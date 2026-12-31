#ifndef COHERE_ASR_H
#define COHERE_ASR_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct cohere_ctx cohere_ctx;
typedef void (*cohere_callback)(const char *utf8, void *userdata);

typedef void (*cohere_word_callback)(const char *word, double start, double end, void *userdata);
typedef struct {
    const char *language; /* ISO code, English name, "auto" or NULL */
    int clean;            /* zero keeps repetitions and fillers */
    double segment_sec;   /* 0 = 35, otherwise 1..35 */
    double search_sec;    /* 0 = search last 5 seconds for a quiet cut */
    cohere_callback emit; /* optional incremental text, valid during call */
    void *userdata;
    cohere_word_callback word; /* requires cohere_load_timed(), times in seconds */
    int parallel;              /* chunks decoded together: 0 = backend default, 1 = one at a time */
    int beam_size;             /* 0 or 1 = greedy, 5 = CUDA or Metal offline */
} cohere_options;

typedef struct {
    double audio_sec, encode_ms, decode_ms;
    int tokens, segments;
} cohere_stats;

/* A context owns all device state and caches. Reuse it across requests.
 * Serialize calls on each context. OpenBLAS thread count is process-wide.
 * Zero keeps the current thread count. Load returns NULL on failure. */
cohere_ctx *cohere_load(const char *model_dir, int threads);
cohere_ctx *cohere_load_timed(const char *model_dir, int threads);
void cohere_free(cohere_ctx *ctx);
const char *cohere_backend(void);
const char *cohere_variant(const cohere_ctx *ctx);
const char *cohere_languages(void);
int cohere_language_id(const char *name);

/* Input is mono 16 kHz, nominal range [-1,1]. Free the returned text with
 * free(). Empty text is valid. Both opts and stats can be NULL.
 * Beam search emits the winning text for each chunk in order. It requires
 * CUDA or Metal and is unavailable with cohere_transcribe_stream(). */
char *cohere_transcribe(cohere_ctx *ctx, const float *pcm, size_t count, const cohere_options *opts,
                        cohere_stats *stats);
/* The reader returns up to capacity mono 16 kHz samples, zero at EOF or
 * SIZE_MAX on error. Audio is consumed in bounded chunks, and emit() is
 * called during decoding, before the next chunk is requested. */
typedef size_t (*cohere_reader)(float *pcm, size_t capacity, void *userdata);
char *cohere_transcribe_stream(cohere_ctx *ctx, cohere_reader read, void *userdata,
                               const cohere_options *opts, cohere_stats *stats);
/* PCM16 WAV, or NULL for stdin (also accepts raw mono s16le at 16 kHz). */
float *cohere_read_audio(const char *path, size_t *count);
#ifdef __cplusplus
}
#endif
#endif
