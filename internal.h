#ifndef COHERE_INTERNAL_H
#define COHERE_INTERNAL_H
#include "cohere_asr.h"
#include "backend.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum {
    VOCAB = 16384,
    DEC = 1024,
    KV = 512,
    LIMIT = 512,
    PROMPT = 6,
    EOS = 3,
    MAX_SLOTS = 64,
    MAX_FRAMES = 3500,
    MAX_STEPS = (MAX_FRAMES + 7) / 8,
    BANDS = 128,
    RATE = 16000
};
typedef struct {
    buf w, b;
} affine;
typedef struct {
    affine gate, up, down;
    buf norm;
} feedforward;
typedef struct {
    buf norm, q, k, v, qn, kn;
    affine out;
} attention;
typedef struct {
    feedforward ff[2];
    attention self;
    buf norm, dw, bias;
    affine pw1, pw2;
} enc_layer;
typedef struct {
    attention self, cross;
    feedforward ff;
    buf key, value, audio_key, audio_value;
} dec_layer;

enum { BLANK = 14964, CTC_PAD = 14976, WORD_WIDTH = 256 };
typedef struct {
    buf ctc, enc, sub, mel, hidden, classifier;
    float ctc_bias[BLANK + 1], out_bias[2];
    buf norm[4], offset[4];
    affine conv[4], point[4];
    float *scores, *boundaries;
    struct bpe *bpe;
} timing;
struct cohere_ctx {
    timing *times;
    device *dev;
    int width, nenc, ndec;
    char *vocab[VOCAB];
    affine conv[7], sub;
    enc_layer enc[48];
    dec_layer dec[8];
    buf enc_norm, bridge, embedding, dec_norm;
    /* Scratch storage, sized once for the largest supported chunk. */
    buf mel, sub1, sub2, x, z, u, v, q, k, val, att, projected, logits, scores;
    float *features;
    /* Parallel decoding: per-slot caches and audio keys, allocated on first use. */
    int slots;
    buf slot_key[8], slot_value[8], slot_audio_key[8], slot_audio_value[8], slot_logits;
};
int bpe_init(timing *head);
int bpe_token(timing *head, const char *name, int id);
int bpe_merge(timing *head, const char *left, const char *right, int rank);
void bpe_free(timing *head);
void timing_forward(cohere_ctx *m, int layer, int steps, int frames);
int mostly_cjk(const char *text);
int align_words(cohere_ctx *m, const cohere_options *opts, const char *text, const int *pieces,
                int npieces, int lang, int frames, double offset);
int load_checkpoint(cohere_ctx *ctx, const char *dir);
const char *beam_error(const cohere_options *opts, int stream);
typedef struct {
    int step;
    beam_input path[LIMIT];
    double score[BEAM_SIZE];
    beam_choices first;
} beam_state;
/* Return 0 to continue, -1 on failure, or the winning length including EOS. */
int beam_advance(beam_state *s, const beam_choices *row, int *ids);
void log_mel(float *features, const float *samples, int count);
double now_ms(void);
typedef struct {
    unsigned char first[4];
    size_t prefix, remaining;
} pcm_input;
int stdin_start(pcm_input *in);
size_t stdin_reader(float *pcm, size_t capacity, void *arg);
#endif
