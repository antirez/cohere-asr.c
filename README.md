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
| `make dictation` | `cohere_asr_dictation` | Linux, OpenBLAS, PipeWire, Wayland client and libxkbcommon development files, `wayland-scanner` |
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
* Text is flushed as the decoder generates complete UTF-8 fragments.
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

### Microphone dictation on Linux

Build the microphone client with `make dictation`. Run it with the model
directory and speak when `Recording` appears on stderr.

```sh
./cohere_asr_dictation -d cohere-transcribe-2.0-nano --language it > transcript.txt
```

Press Ctrl+C to stop the default PipeWire microphone and write the complete
transcript to stdout. Add `--stream` to print text while you speak.
Streaming can start decoding a short phrase after about 300 ms of quiet audio.
For continuous speech, the default maximum segment length is 3 seconds.
Use `-S` to change this limit. A search window below 0.2 seconds
(`-W 0.1`, for example) disables pause detection and quiet cuts.
Both modes process the remaining audio when you stop.

Use `--type` to send text to the field with keyboard focus on Wayland.
The compositor must support the virtual keyboard protocol. For example, run
this command in one terminal, focus another terminal or editor, and speak.

```sh
./cohere_asr_dictation -d cohere-transcribe-2.0-nano --language it --stream --type --toggle
```

While the first recording is active, the second invocation behaves as follows.

| How you start the client | What happens when you run the same command again | How to stop |
| --- | --- | --- |
| Without `--toggle` | Each invocation starts an independent recording. | Press Ctrl+C in the terminal that started that recording. |
| With `--toggle` | The first invocation starts recording. The next invocation with `--toggle` stops that session. | Run the command again or press Ctrl+C in the original terminal. |

Bind the toggle command to a key press in your window manager to stop
while the target field has focus. Use absolute paths to the binary and
the model in the shortcut. The recorder delivers any remaining words
after it closes the microphone.

`--stream` controls when the text appears. With `--stream --type`, each
decoded text fragment goes to the focused field as soon as it is ready.
Omit `--stream` to insert the complete transcript after recording.
During typing, the client replaces line breaks and tabs with spaces.

### Long audio and streaming

The encoder processes up to 35 seconds at a time. For longer audio the
runner looks for a quiet 100 ms interval in the final 5 seconds and starts
the next chunk there. `-S` sets the maximum length from 1 to 35 seconds.
`-W` sets the search interval in seconds, capped at half a chunk. A window
below 0.2 seconds disables the search. Digital silence is skipped.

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
Set `emit` for incremental text. For word times, load with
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
  computes logits only for the last prompt position.
* [cpu.c](cpu.c) implements FP32 CPU execution. [gpu.cu](gpu.cu) uses
  cuBLAS, rocBLAS or RDNA 3 matrix instructions. [metal.m](metal.m)
  dispatches the embedded Metal [matrix kernels](shaders.metal). The
  three GPU backends share
  [attention, normalization and decoding kernels](gpu_kernels.h).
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
make test-dictation         # Linux, PipeWire tools, WirePlumber 0.5+ and dbus-run-session
make test-dictation-wayland # also requires Sway and foot
make test-rocm              # or test-cuda, test-metal
./download_model.py 2b --tests
make test-rocm MODEL_DIR=cohere-transcribe-2.0
python3 tests/regression.py ./cohere_asr_rocm cohere-transcribe-2.0 --languages it --timestamps
```

Test targets exercise the archive, CLI, malformed input, silence, resampling,
multiple requests, live output before EOF and multi-chunk timestamps. CUDA
and ROCm tests compare graph replay with the eager decoder across inputs
from 20 ms to 35 seconds in varying order. The tests then compare both modes
for 28 public clips against the pinned model outputs.
Use `--max-cer 0` for strict character equality or `--out results.jsonl` to
inspect individual comparisons. Run `python3 tests/bench.py --help` for
repeatable latency measurements and comparison against a second binary.
See [measurements and limitations](BENCHMARKS.md).
