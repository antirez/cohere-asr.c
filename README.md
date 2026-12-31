# cohere-asr

Native C inference for [Cohere Transcribe 2](https://cohere.com/blog/transcribe-2)
and Nano. One inference graph runs on OpenBLAS, CUDA, ROCm or Metal. It
reads the original BF16 safetensors and tokenizer directly. Inference is
local and needs no Python runtime, model conversion, server or API key.

## Quick start

On a machine with a C11 compiler, Make, OpenBLAS development files and
`pkg-config`, run

```sh
make -j blas
./download_model.py nano --tests
./cohere_asr -d cohere-transcribe-2.0-nano --language Italian \
    -i cohere-transcribe-2.0-nano/tests/audio/it_it-1694__row_000233.wav
```

For the larger model on Strix Halo, run

```sh
make -j rocm
./download_model.py 2b
./cohere_asr_rocm -d cohere-transcribe-2.0 -i recording.wav --language it
```

The downloader uses Python 3 and curl. [models.json](models.json) pins the
[Cohere 2B](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
and [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
revisions, file sizes and hashes. The weights alone are 4.29 GB and 912 MB
respectively. The script verifies existing files and refuses to overwrite a
different file. Use `-d DIR` to choose another destination. The model cards
describe the weights, supported uses and licensing.

## Builds

| Target | Executable | Requirements |
| --- | --- | --- |
| `make blas` or `make` | `cohere_asr` | OpenBLAS with CBLAS headers |
| `make cuda` | `cohere_asr_cuda` | CUDA Toolkit, nvcc and cuBLAS |
| `make rocm` | `cohere_asr_rocm` | ROCm, hipcc and rocBLAS |
| `make metal` | `cohere_asr_metal` | Apple silicon, macOS command line tools and xxd |

Each executable uses a single backend. The GPU builds have no OpenBLAS
dependency. The build targets 64-bit little-endian Linux and macOS.

* CUDA defaults to `CUDA_HOME=/usr/local/cuda` and `CUDA_ARCH=native`.
  To cross-build for another NVIDIA GPU, specify e.g. `CUDA_ARCH=sm_90`.
* ROCm defaults to `ROCM_PATH=/opt/rocm` and `GPU_ARCH=gfx1151` for the
  Radeon 8060S. Set `GPU_ARCH` to the target reported by `rocminfo`.
  On gfx11 targets a wave matrix kernel handles compatible shapes. Other
  targets and shapes use rocBLAS. Set `HIP_FLAGS=` to use rocBLAS for
  all matrix-matrix products.
* CUDA and ROCm record the single-token decoder step once and replay it
  with the current token, position and audio length. If capture is unavailable
  the decoder issues individual kernels. Set `COHERE_GRAPHS=0` to force this
  path, for example when profiling.
* CUDA computes the encoder self-attention with two strided batched SGEMMs
  and a row softmax, in FP32. Set `COHERE_GEMM_ATTENTION=0` to use the
  shared attention kernel instead.
* The Metal executable embeds its shaders. Metal compiles them at load time.
  It requires 32-lane SIMD groups and SIMD group matrix operations.
* Override `BLAS_CFLAGS` and `BLAS_LIBS` if pkg-config cannot find OpenBLAS.
  On macOS with Homebrew, set
  `PKG_CONFIG_PATH="$(brew --prefix openblas)/lib/pkgconfig"` in the build
  environment. Make enables OpenMP when the compiler supports it. Use
  `make blas OMP_FLAGS=` for a build using only OpenBLAS threading.
  With OpenMP, workers divide the output columns of each large projection
  and run single-threaded BLAS calls. They also parallelize attention heads
  and the larger elementwise operations. On AVX-512 with multiple workers,
  decoder projections retain the original BF16 weights and widen them to
  FP32 in registers. CPU matrix products accumulate in FP32.
* Run `make clean` before changing architecture or compiler flags.
  It leaves checkpoints and fixtures in place.

## Usage

```sh
# Keep the model resident and process multiple files in order.
./cohere_asr -d cohere-transcribe-2.0 -i first.wav -i second.wav --json

# Decode an Opus voice note using ffmpeg, emitting only the completed text.
ffmpeg -v error -i note.ogg -f s16le -ar 16000 -ac 1 - | \
    ./cohere_asr_rocm -d cohere-transcribe-2.0 --stdin --silent

# Word timestamps and the model's clean transcription mode.
./cohere_asr_metal -d cohere-transcribe-2.0 -i talk.wav --clean --timestamps

# Try width-five beam search on an offline recording.
./cohere_asr_cuda -d cohere-transcribe-2.0-nano -i talk.wav --beam-size 5
./cohere_asr_metal -d cohere-transcribe-2.0-nano -i talk.wav --beam-size 5 --timestamps

# Transcribe a live 16 kHz mono s16le stream in short chunks.
./cohere_asr_cuda -d cohere-transcribe-2.0-nano --stdin --stream -S 5 < live.pcm
```

* The default is automatic language selection and verbatim text. Use
  `--language it` or `--language Italian` to force Italian, and
  `--list-languages` for all 14 choices. `--clean` selects the model's
  disfluency-removal prompt. `--transcript-mode verbatim` and
  `--transcript-mode clean` are the explicit forms.
* `-i` accepts PCM16 WAV. Channels are averaged and audio is resampled to
  16 kHz. `--stdin` also accepts raw little-endian signed 16-bit mono at
  16 kHz. With `--stream --stdin`, WAV must already be mono at 16 kHz.
* Greedy decoding flushes complete UTF-8 fragments as they are generated.
  Diagnostics and performance counters go to stderr. `--silent` buffers
  the final answer and suppresses routine diagnostics. `-t N` sets the
  CPU worker count, default 8. GPU builds ignore this option.
* `--json` writes one object per recording with `file`, `text`, `audio_s`,
  `wall_ms`, `encoder_ms`, `decoder_ms`, `tokens` and `segments`.
  `--timestamps` implies JSON and adds `words`, an array of
  `[word, start_seconds, end_seconds]` triples on the original timeline.
  The extra alignment heads are loaded and evaluated only when requested.
  Wall time excludes checkpoint loading and offline input conversion.
  For live input it includes time spent waiting for samples.
* `--batch` reads one request per line on stdin. Each request consists of
  a language, a mode and a WAV path separated by tabs. With `--json` each
  request yields a flushed JSON line. A malformed record or failed request
  ends the batch with a nonzero exit status.

```sh
printf 'it\tverbatim\tfirst.wav\nauto\tclean\tsecond.wav\n' | \
    ./cohere_asr_rocm -d cohere-transcribe-2.0 --batch --json --silent
```

### Beam search

Greedy decoding is the default (`--beam-size 1`). On CUDA and Metal,
`--beam-size 5` keeps five candidate transcripts per chunk. They are ranked by
the sum of token log probabilities, including the end token, with no length
penalty. A finished candidate keeps its score. Decoding stops when the
best candidate has finished. Only the winning text is emitted and aligned.

Both models support beam search for files, offline stdin and batch requests,
including `--timestamps`. Long recordings use parallel chunks by default.
For example, `--beam-size 5 -P 4` decodes up to four chunks at a time,
each with its own five candidates. Beam search is unavailable with `--stream`.
Batch requests reuse the context and its cache. Each input line is processed
and flushed separately, so a client can wait for a reply before sending more.
See the [CUDA](BENCHMARKS.md#cuda-beam-search) and
[Metal](BENCHMARKS.md#metal-beam-search) measurements.

### Long audio and streaming

The encoder processes up to 35 seconds at a time. For longer audio the
runner looks for a quiet 100 ms interval in the final 5 seconds and starts
the next chunk there. `-S` sets the maximum length from 1 to 35 seconds.
`-W` sets the search interval in seconds, capped at half a chunk. A window
below 0.2 seconds disables the search. Digital silence is skipped.

CUDA can decode several chunks together for both greedy and beam search.
Metal does this for beam search.
All cuts are found first, then each decoder step evaluates every running
chunk, and a chunk that finishes is replaced by the next one. Text and word
times are emitted in order once all earlier chunks are complete. `-P N`
sets the number of chunks, up to 64. CUDA defaults to at most 16, budgeting
half the free device memory. Metal defaults to at most eight, budgeting
half the remaining recommended GPU working set. Greedy decoding on CUDA
uses about 45 MB of device memory per chunk for the 2B model.
With word timestamps each chunk also keeps about 27 MB of host memory for
its alignment scores. `-P 1` decodes the chunks one at a time. `--stream`
overrides `-P` for files, batch requests and stdin so text can be emitted
as tokens are decoded.

Beam search allocates its cache on first use and grows it as needed.
One chunk uses about 80 MiB of extra device memory for 2B or 40 MiB for
Nano. With multiple chunks the cache also holds their audio keys and
values, bringing the cost to about 107 MiB per slot for 2B or 54 MiB
for Nano. The context retains its largest cache for reuse. Use a smaller
`-P` from the start to limit memory use.

`--stream` defaults to 8-second chunks with a 1-second search window.
Live stdin needs one sample of lookahead or EOF to close a chunk. Input
buffering is bounded in this mode. File input and offline stdin are read
into memory. Each chunk has an independent encoder and decoder context.
The model is bidirectional, so the first tokens arrive after the initial
chunk fills. There is no revision of earlier output. Cuts inside words can
affect recognition, and the 2B model can collapse identical repeated
sentences in the same window. Smaller chunks can help with repetition.
The decoder enforces the released 512-token generation limit and reports
an error on exhaustion.

### C library

See [cohere_asr.h](cohere_asr.h) and the [executable API test](tests/api.c).
Build `libcohere_asr.a`, `libcohere_asr_cuda.a`, `libcohere_asr_rocm.a` or
`libcohere_asr_metal.a` with Make and link one archive with the corresponding
libraries shown in the [Makefile](Makefile). For example, `make build/api-blas`
builds the CPU archive and links the example with the appropriate OpenMP
flags. When linking your own program, include `-fopenmp` if the archive
was compiled with it.

Load a context once with `cohere_load(dir, threads)`. Initialize
`cohere_options` to zero to use the offline defaults. Pass mono 16 kHz
float samples to `cohere_transcribe` or supply a reader function to
`cohere_transcribe_stream`. The latter uses the options' chunk length,
so set `segment_sec` and `search_sec` explicitly for shorter live windows.
Set `emit` for incremental text. Set `beam_size` to zero or one for greedy
decoding. For offline beam search on CUDA or Metal, set `beam_size = 5`. Leave
`parallel` at zero for automatic scheduling or set it to 1 through 64.
In this mode `emit` receives the winning text in chunk order.
For word times, load with
`cohere_load_timed` and set `word`. Both callbacks receive `userdata`
and transient strings valid during the call. Serialize requests per
context. OpenBLAS thread selection is process-wide. Passing zero for
`threads` leaves that setting unchanged and disables outer parallelism.
Free returned strings and PCM with `free` and release the context with `cohere_free`.

### Internals

* [audio.c](audio.c) implements the WAV reader, sinc resampler, deterministic
  dither, pre-emphasis, 512-point FFT and normalized 128-band log-mels.
* [checkpoint.c](checkpoint.c) maps safetensors, validates each required
  tensor and folds batch normalization into the depthwise convolutions.
* [cohere_asr.c](cohere_asr.c) contains 8× convolutional subsampling,
  the 24- or 48-layer FastConformer encoder, bridge, 4- or 8-layer decoder,
  cross-attention and self-attention caches, greedy generation and UTF-8 output.
  It evaluates the six prompt tokens together with a causal mask and
  computes logits only for the last prompt position. For parallel decoding
  each row of a step carries its own chunk, position and token, so new
  chunks enter with their prompt while others generate.
* [beam.c](beam.c) prunes candidates independently for each chunk and
  traces the winning token sequence through parent indices.
  [CUDA](gpu_beam.h) and [Metal](metal.m) batch the five rows of each
  active chunk into one decoder step. Rows in the same chunk share audio keys and
  values. Self-attention follows a table of cache offsets so siblings
  can share prefix entries without copying them. The GPU returns only
  the top five tokens per row and a normalizer over the full vocabulary.
  Metal keeps the offset tables in shared memory and computes two rows by
  four output channels per SIMD group with float activations. It uses
  Metal.framework directly, with no MLX dependency.
* [cpu.c](cpu.c) implements FP32 CPU execution. [gpu.cu](gpu.cu) uses
  cuBLAS, rocBLAS or RDNA 3 matrix instructions. [metal.m](metal.m)
  dispatches the embedded Metal [matrix kernels](shaders.metal). The
  three GPU backends share
  [attention, normalization and decoding kernels](gpu_kernels.h).
  [gpu_parallel.h](gpu_parallel.h) has the CUDA row kernels for parallel
  decoding and the SGEMM encoder attention.
  Dense GPU weights are FP16 with FP32 accumulation and residuals.
  A single pass normalizes each self-attention head, applies rotary
  embeddings and writes decoder keys into the cache.
* [timing.c](timing.c) runs the auxiliary CTC and word-boundary heads,
  tokenizes the recognized text with a second BPE vocabulary, and uses
  dynamic programming to align words and refine boundaries on a 10 ms
  grid. Japanese and Chinese use pieces. Auto mode detects these scripts
  heuristically. The Unicode normalization covers the common cases in
  the supported languages and can differ from full Unicode NFKC.

## Tests

```sh
./download_model.py nano --tests
make test                   # OpenBLAS
make test-rocm              # or test-cuda, test-metal
python3 tests/smoke.py ./cohere_asr_cuda cohere-transcribe-2.0-nano --check-parallel --check-beam
./download_model.py 2b --tests
make test-rocm MODEL_DIR=cohere-transcribe-2.0
python3 tests/regression.py ./cohere_asr_rocm cohere-transcribe-2.0 --languages it --timestamps
```

Test targets exercise the archive, CLI, malformed input, silence, resampling,
multiple requests, live output before EOF and multi-chunk timestamps. CUDA
and ROCm tests compare graph replay with the eager decoder across inputs
from 20 ms to 35 seconds in varying order. `make test-beam` checks ranking
and backtracking without a GPU or a checkpoint. `make test-cuda` and
`make test-metal` check switching decoders on one context and multi-chunk
beam alignment. CUDA also checks beam replay. `make test-metal-beam`
checks selection, normalization and cache release without a checkpoint.
Combining `--check-parallel` and `--check-beam` exercises all 64 slots
and refills one.
The regression test compares greedy output in both transcript modes for
28 public clips against the pinned model outputs.
Use `--max-cer 0` for strict character equality or `--out results.jsonl` to
inspect individual comparisons. Run `python3 tests/bench.py --help` for
repeatable latency measurements and comparison against a second binary.
See [measurements and limitations](BENCHMARKS.md).
