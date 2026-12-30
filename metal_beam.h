/* Shared by the Metal host and shaders. Offsets are in floats, relative
 * to one layer's cache. The GPU has no double type (see beam_choices). */
typedef struct {
    int token, pos, frames, audio;
    int offset[512];
} BeamRow;
typedef struct {
    int id[5];
    float logit[5], sum;
} BeamResult;
enum { BEAM_HEADS = NUM_OPS, BEAM_ATTEND };
