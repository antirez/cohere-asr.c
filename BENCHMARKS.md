# Transcribe 2 measurements

## Italian latency before and after optimization

Both versions ran the same two public Italian recordings (35.04 seconds
total), using automatic language selection, verbatim output and no word
timing. The baseline is commit `3b05e6f`. For each binary and model,
discard one warmup per clip, take the median of five subsequent requests
per clip and sum the two medians. These are elapsed inference times with
the model resident. The transcript was identical across repeats and
between versions in every comparison.

| Hardware | 2B before → after | Speedup | Nano before → after | Speedup |
| --- | ---: | ---: | ---: | ---: |
| OpenBLAS, Ryzen AI Max+ 395, 8 workers | 4214.7 → 2008.0 ms | 2.10× | 1678.4 → 656.3 ms | 2.56× |
| ROCm, Radeon 8060S | 998.1 → 612.1 ms | 1.63× | 414.4 → 287.3 ms | 1.44× |
| CUDA, NVIDIA GB10 | 405.1 → 331.2 ms | 1.22× | 201.5 → 162.3 ms | 1.24× |
| Metal, Apple M5 Max | 626.2 → 439.7 ms | 1.42× | 281.9 → 186.8 ms | 1.51× |

For 2B, the largest encoder gains came from distributing OpenBLAS work
across one team of workers (2806 → 1395 ms) and using RDNA 3 wave matrix
instructions on the 8060S (434 → 201 ms). Most of the gains on Metal
and CUDA came from the decoder (371 → 195 and 280 → 206 ms respectively).

Save a copy of the previous executable before rebuilding. To reproduce
the ROCm comparison with both sets of test files downloaded, run

```sh
python3 tests/bench.py ./cohere_asr_rocm cohere-transcribe-2.0 \
    cohere-transcribe-2.0-nano --baseline /path/to/old/cohere_asr_rocm --repeat 5
```

Omit `--baseline` to measure a single build. Use `--languages it en` for
another selection of fixtures or `--timestamps` to include alignment.

## Short recordings and process startup

For a four-second excerpt from the beginning of `it_it-1694__row_000233.wav`,
the two columns below measure different ways of running 2B. Resident time
is the median of seven requests after one warmup. Fresh-process time is
the median of three separate invocations of `BINARY -d MODEL -i excerpt.wav`
with the filesystem cache warm. It includes process startup, model loading,
inference and exit. It excludes media conversion and Telegram overhead.

| Backend | Resident before → after | Fresh process before → after |
| --- | ---: | ---: |
| OpenBLAS | 626 → 327 ms | 2042 → 1733 ms |
| ROCm | 139 → 91 ms | 995 → 858 ms |
| CUDA | 66 → 52 ms | 1404 → 1146 ms |
| Metal | 87 → 69 ms | 648 → 533 ms |

On the 8060S, loading the 2B model took a median 717 ms in the new
binary. A caller that keeps the model loaded with `--batch` or the C API
avoids this cost on subsequent requests.

## Reference agreement and throughput

Each row covers the same 28 public recordings, two in each of 14 languages,
once in each of the two transcription modes. Each checkpoint ships its own
expected transcripts and word timings. The test verifies the audio hashes,
forces the fixture language and compares Unicode strings including punctuation.
Exact matches measure implementation agreement with Cohere's model outputs.
Human reference text is used separately in the Italian comparison below.

| Backend and hardware | 2B exact | Nano exact | 2B speed | Nano speed |
| --- | ---: | ---: | ---: | ---: |
| OpenBLAS, Ryzen AI Max+ 395, 8 workers | 56/56 | 56/56 | 16.41× | 50.03× |
| ROCm, Radeon 8060S | 56/56 | 55/56 | 51.21× | 109.08× |
| CUDA, NVIDIA GB10 | 56/56 | 56/56 | 94.61× | 190.61× |
| Metal, Apple M5 Max | 56/56 | 55/56 | 73.74× | 170.78× |

The two differing results are the same punctuation substitution on Nano
in Chinese verbatim mode for `cmn_hans_cn-1759__row_000709.wav`. ROCm
and Metal output a comma where the reference has `。`. This is one
character out of 10,194 per affected suite. The previous version differed
on CUDA and Metal for this clip. All 32 Italian comparisons matched
exactly across checkpoints, modes and backends.

Speed is audio duration divided by summed inference wall time for one
resident pass over 976.8 seconds per model and backend. The first request
is included. Loading the checkpoint, reading WAVs and optional word timing
are excluded. There is one recording in flight at a time. Throughput varies
with clip length, speech density and other work on the machine.

Reproduce with the downloaded test data and the desired executable

```sh
python3 tests/regression.py ./cohere_asr_rocm cohere-transcribe-2.0
python3 tests/regression.py ./cohere_asr_rocm cohere-transcribe-2.0-nano
```

### Word timing

A second pass with `--timestamps` produced the same transcript agreement.
All four backends matched every 2B word triple (1,883/1,883). For Nano,
OpenBLAS matched 1,906/1,906 triples, Metal 1,902, ROCm 1,900 and CUDA
1,898. All word labels agreed. The only differences larger than 10 ms
were the end times for the Japanese piece `成` on the GPUs, 80 ms earlier
than the fixture in both modes. These results measure agreement with the
checkpoint fixtures. Ground-truth timing accuracy requires independent
annotations.

## Italian comparison with Qwen

The following comparison was recorded with `3b05e6f` before the speed
optimizations above. It uses **five public FLEURS clips** totaling 74.04
seconds and 138 reference words. Three came from the strix-asr fixtures
(`it_it_0000` through `it_it_0002`) and two from the Cohere fixtures
(`it_it-1694__row_000233` and `it_it-1842__row_000443`). These are read
sentences. No private voice notes were used. Conversational speech,
regional accents, background noise and Opus compression need separate tests.

| Resident model on Radeon 8060S | Total time | Speed | Word edits | WER |
| --- | ---: | ---: | ---: | ---: |
| Transcribe 2, 2B | 2.183 s | 33.92× | 0/138 | 0.00% |
| Qwen3-ASR 1.7B, Q8 decoder | 7.250 s | 10.21× | 3/138 | 2.17% |
| Transcribe 2 Nano | 0.905 s | 81.85× | 2/138 | 1.45% |
| Qwen3-ASR 0.6B, Q8 decoder | 3.392 s | 21.83× | 9/138 | 6.52% |

Both systems selected the language automatically and used their default
segmentation. Cohere ran in verbatim mode. Each model was loaded once.
For each clip, discard one warmup, take the median of three measured runs
and sum the five medians. Wall time excludes loading and file I/O. The
resulting speed ratios were 3.32× for the larger pair and 3.75× for the
smaller pair. The models differ in size, architecture and numerical format.

For WER, lowercase text, normalize curly apostrophes, keep word characters
and apostrophes, and sum per-clip word-level Levenshtein distances. This
counts an elision written as two words as multiple edits. Nano twice
rendered *rachide* as *arachide*. Qwen 1.7B omitted *in*, *ha* and *il*.
The sample is too small to rank general Italian accuracy.

Run the comparison on Strix Halo with both checkpoints installed, the
2B fixtures downloaded, and a strix-asr checkout containing `asr-bench`,
the two Qwen checkpoints under `models/` and the Italian FLEURS data

```sh
python3 tests/italian.py ~/strix-asr
```

## CUDA beam search

These measurements used both pinned checkpoints on Modal with an NVIDIA
RTX PRO 6000 Blackwell Server Edition, CUDA 12.9 and `CUDA_ARCH=sm_120`.
All timings exclude model loading, audio conversion and word alignment.

### Recognition accuracy

Each [LibriSpeech](https://www.openslr.org/12/) test utterance was decoded
separately in English, verbatim mode. Both decoders saw all 2,620 files in
`test-clean` and 2,939 in `test-other`. The references contain 52,576 and
52,343 words respectively. [The scorer](tests/librispeech.py) uses the
same tokenizer as [the Italian comparison](tests/italian.py). It lowercases
text, maps curly apostrophes to straight ones and extracts runs of word
characters and apostrophes. Numbers are left as written. WER is the sum
of per-utterance word edit distances divided by the total reference words.

| Model | Split | Greedy WER (edits) | Beam 5 WER (edits) | Clips improved / worsened |
| --- | --- | ---: | ---: | ---: |
| 2B | test-clean | 1.691% (889) | 1.676% (881) | 13 / 8 |
| 2B | test-other | 2.980% (1,560) | 2.959% (1,549) | 18 / 11 |
| Nano | test-clean | 1.991% (1,047) | 1.959% (1,030) | 18 / 5 |
| Nano | test-other | 3.762% (1,969) | 3.722% (1,948) | 34 / 21 |

Beam search saved 19 word edits for 2B and 38 for Nano across 104,919
reference words. These differences are small and specific to English
read speech. Individual transcripts can get worse.

For a multilingual check, we used all 9,911 test recordings from the
[FLEURS revision](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/parquet-data)
in the 14 locales covered by the checkpoint fixtures. Each recording
was decoded in verbatim mode with its language specified. For character
error rate (CER), compare the `transcription` field and the output after
Unicode NFKC normalization and case folding, retaining only letters,
marks and numbers. Sum edit distances within each language, divide by
its reference character count and average the 14 rates equally.

| Model | Greedy CER | Beam 5 CER | Languages improved / tied / worsened |
| --- | ---: | ---: | ---: |
| 2B | 2.168% | 2.142% | 9 / 1 / 4 |
| Nano | 2.991% | 2.901% | 14 / 0 / 0 |

Empty transcripts count as deletions. Nano produced four with greedy
decoding and six with beam search. The two additional blanks were in
Vietnamese. One other Vietnamese recording accounted for 486 of the
853 net character edits saved by Nano. Omitting that recording changes
its mean CER comparison to 2.952% versus 2.901%.

### Resident inference time

For short inputs, each run covers all 28 checkpoint recordings (488.4 s)
using automatic language detection and verbatim transcription.
[The benchmark](tests/bench.py)
discards one warmup per clip, then sums the median times of five passes
per clip. The table shows the median of three runs, rotating the order of
`41d2e04`, greedy and beam search. Each model ran on a single GPU.

| Model | Greedy on `41d2e04` | Greedy | Beam 5 | Beam overhead vs greedy |
| --- | ---: | ---: | ---: | ---: |
| 2B | 2,246.2 ms | 2,244.5 ms | 2,273.4 ms | +1.29% |
| Nano | 1,254.1 ms | 1,253.6 ms | 1,271.1 ms | +1.39% |

### Long recordings

We joined the utterances from each LibriSpeech test chapter in reference
order with no added silence. These 177 reconstructed recordings contain
10.75 hours of speech. The default 35 s chunks and 5 s quiet-cut window
produced 1,275 chunks, with up to 19 per recording. Each run warmed up on
the longest chapter, then summed the wall times for all 177 recordings.
The table gives the median of three runs, rotating the order of the three
decoders on the same GPU for each model.

| Model | Greedy | Beam 5 | Beam 5 `-P 1` | Beam speedup over `-P 1` |
| --- | ---: | ---: | ---: | ---: |
| 2B | 76.838 s | 79.076 s | 176.415 s | 2.23× |
| Nano | 60.791 s | 61.755 s | 116.588 s | 1.89× |

Parallel and single-chunk beam search returned identical text and token
counts on every chapter. Parallel beam took 2.9% longer than greedy on 2B
and 1.6% longer on Nano. Small timing differences vary between runs.

For a case where all 16 slots stay busy until the last token, a single
WAV repeated the 24.68 s fixture `ar_eg-1795__row_000336.wav` 16 times.
Each copy fills one chunk with `--language ar -S 24.68 -W 0.1`. The
table reports the median wall time for five requests after warmup.

| Model | Greedy | Beam 5 | Beam 5 `-P 1` | Beam speedup over `-P 1` |
| --- | ---: | ---: | ---: | ---: |
| 2B | 628.7 ms | 708.1 ms | 2,122.5 ms | 3.00× |
| Nano | 385.9 ms | 449.7 ms | 1,224.0 ms | 2.72× |

Beam search evaluates up to five rows per active chunk. Its overhead
depends on the GPU and how many chunks remain active at each step.

### Reproducing the comparison

Run `make cuda`, then `./download_model.py 2b --tests` and
`./download_model.py nano --tests`. Extract the two
[OpenSLR test archives](https://www.openslr.org/12/) under `results-local/`.
With the `flac` command installed, run

```sh
for split in test-clean test-other; do
    dir="results-local/LibriSpeech/$split"
    find "$dir" -name '*.flac' -exec flac -d -s {} +
    for model in cohere-transcribe-2.0 cohere-transcribe-2.0-nano; do
        for width in 1 5; do
            python3 tests/librispeech.py ./cohere_asr_cuda "$model" "$dir" \
                --beam-size "$width" --out "results-local/$model-$split-$width.jsonl"
        done
    done
done
for width in 1 5; do
    python3 tests/bench.py ./cohere_asr_cuda cohere-transcribe-2.0 \
        cohere-transcribe-2.0-nano --beam-size "$width" --repeat 5 \
        --languages ar de el en es fr it ja ko nl pl pt vi zh
done
```

The chapter comparison rotates the three modes over three rounds. The
scorer creates temporary WAVs (about 1.24 GB) and discards the warmup.
Add `--out FILE` to save per-chapter JSON lines for a run.

```sh
score_librispeech_chapters() {
    python3 tests/librispeech.py ./cohere_asr_cuda "$model" \
        results-local/LibriSpeech/test-clean results-local/LibriSpeech/test-other \
        --chapters "$@"
}
for model in cohere-transcribe-2.0 cohere-transcribe-2.0-nano; do
    for mode in greedy beam sequential beam sequential greedy sequential greedy beam; do
        case "$mode" in
            greedy)     score_librispeech_chapters ;;
            beam)       score_librispeech_chapters --beam-size 5 ;;
            sequential) score_librispeech_chapters --beam-size 5 -P 1 ;;
        esac
    done
done
```

## Metal beam search

These tests used the 10-core GPUs in an M4 Mac mini and an M2 MacBook Air.
Both machines had 24 GB of unified memory and ran macOS 27.2.1. Both built
the native Metal executable with `make metal` (Apple clang 21) and used
the pinned checkpoints. Timings exclude model loading, WAV I/O and word
alignment. The Air ran on AC with its lid open for the timing tables.
Each batch request runs to completion before the next one. Parallelism
here is across candidates and chunks within a recording.

### Recognition accuracy on Apple silicon

We used the [same test sets and scoring rules as CUDA](#recognition-accuracy).
The 5,559 LibriSpeech utterances contain 104,919 reference words. FLEURS
covers 9,911 recordings in 14 languages. The table shows pooled word error
rate for LibriSpeech and the unweighted mean of the per-language character
error rates for FLEURS. All outputs, including empty ones, count.

| GPU | Model | Greedy WER (edits) | Beam 5 WER (edits) | Greedy CER | Beam 5 CER |
| --- | --- | ---: | ---: | ---: | ---: |
| M4 | 2B | 2.334% (2,449) | 2.316% (2,430) | 2.168% | 2.143% |
| M4 | Nano | 2.875% (3,016) | 2.838% (2,978) | 2.991% | 2.901% |
| M2 | 2B | 2.334% (2,449) | 2.316% (2,430) | 2.168% | 2.142% |
| M2 | Nano | 2.873% (3,014) | 2.838% (2,978) | 2.992% | 2.901% |

On FLEURS, 2B improved CER in nine languages and tied in Mandarin on
both GPUs. Arabic, Spanish, Italian and Polish had more character edits.
Neither decoder returned an empty transcript with 2B.

Nano improved CER in 13 languages on each GPU. Italian got slightly worse
on M4 and Arabic tied on M2. Both GPUs produced four empty Nano transcripts
with greedy decoding and six with beam search, including two extra blanks
in Vietnamese. One other Vietnamese clip saved 486 character edits
out of a net 847 saved on M4 and 854 on M2. Without that clip the
mean CER fell from about 2.952% to 2.901% on both machines.

On LibriSpeech, five Nano greedy transcripts differed between the GPUs.
All five differences reproduced on `41d2e04`. The log-mel
features matched exactly. The subsampled encoder inputs already differed.
At the first differing token of each recording the top two logits traded
places, with a gap below 0.0015 on both machines.

With beam search, both GPUs returned identical text and token counts on
all 5,559 LibriSpeech utterances with 2B and on 5,556 with Nano. None
of the three differences changed the number of word errors. On FLEURS
the GPUs differed on seven beam transcripts with 2B and 12 with Nano.

### Short recordings

We ran all 28 checkpoint clips (488.4 s) in automatic language mode,
verbatim. Before measuring each model, we looped over those clips with
beam search for at least five minutes to measure sustained performance.
Each run warmed up once per recording, then summed the median wall times
of three measured passes per recording. The table reports the median of
three runs, rotating the order of upstream, greedy and beam search.
The machines also ran other applications.

| GPU | Model | Greedy on `41d2e04` | Greedy | Beam 5 | Overhead vs greedy |
| --- | --- | ---: | ---: | ---: | ---: |
| M4 | 2B | 24,647.5 ms | 24,633.4 ms | 24,849.8 ms | +0.88% |
| M4 | Nano | 8,160.8 ms | 8,202.8 ms | 8,241.4 ms | +0.47% |
| M2 | 2B | 37,554.0 ms | 37,695.2 ms | 40,479.4 ms | +7.39% |
| M2 | Nano | 10,850.1 ms | 10,867.3 ms | 12,397.3 ms | +14.08% |

### Long recordings

We joined the utterances of each LibriSpeech chapter in reference order.
Each configuration ran all 177 chapters once after warming up on the longest.
The 10.75 hours of audio produced 1,275 chunks. `-P 8` allows 40 candidate
rows per step. Shorter chapters and uneven chunk lengths leave fewer
rows active. Greedy on Metal runs one chunk at a time.

| GPU | Model | Greedy | Beam 5 `-P 8` | Beam 5 `-P 1` | Overall speedup | Decoder speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M4 | 2B | 2,068.434 s | 1,783.151 s | 2,089.721 s | 1.17× | 2.07× |
| M4 | Nano | 651.664 s | 475.444 s | 651.673 s | 1.37× | 2.13× |
| M2 | 2B | 3,071.415 s | 3,101.674 s | 3,276.748 s | 1.06× | 1.44× |
| M2 | Nano | 888.722 s | 825.627 s | 1,003.721 s | 1.22× | 1.54× |

Both speedups compare beam search at `-P 8` with `-P 1`. The decoder
column uses the CLI's `decoder_ms`, excluding the encoder. Compared with
greedy decoding, eight-slot beam search cut total time by 13.8% on 2B
and 27.0% on Nano on the M4. On the M2 it took 1.0% longer on 2B and
7.1% less time on Nano. Small differences can vary between runs.
Parallel and sequential beam search produced the same text and token
counts on every chapter on both Macs.

### Equal-length batches

We also repeated the 24.68 s Arabic clip 16 times with exact cuts, as in
the [CUDA comparison](#long-recordings). With equal-length inputs, all
slots stay busy until the last token. Times below are medians of five
beam requests after a warmup, in milliseconds for the whole recording.

| GPU | Model | `-P 1` | `-P 2` | `-P 4` | `-P 8` | `-P 16` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M4 | 2B | 22,098 | 19,030 | 18,099 | 17,798 | 17,504 |
| M4 | Nano | 7,753 | 5,737 | 5,119 | 4,947 | 4,938 |
| M2 | 2B | 35,577 | 32,405 | 31,641 | 31,530 | 30,356 |
| M2 | Nano | 11,670 | 9,807 | 9,317 | 9,057 | 8,777 |

Compared with one slot, eight sped up the decoder alone by 2.33× on 2B
and 2.43× on Nano on the M4, and by 1.54× and 1.62× on the M2. Going
from eight to 16 slots reduced total inference time by less than 4% in
all four cases and doubled the cache size. The automatic scheduler
therefore caps parallelism at eight slots. Use `-P` to override it.

We also grew a single context through one, two, four, eight and 16 slots,
then went back to one and reused the larger cache. On both Macs,
`MTLDevice.currentAllocatedSize` rose by 859 MiB for 2B and 430 MiB for
Nano at eight slots relative to the loaded model. At 16 slots it rose by
1,718 MiB and 859 MiB, respectively. Reusing the context with fewer slots
kept that allocation stable. After `cohere_free`, the device reported less
than 1 MiB allocated in each test process.

### Decoder checks

The 28 checkpoint clips in both transcript modes gave 112 cases across
the two checkpoints. On each Mac, greedy output matched `41d2e04` in text,
token count and word times. For beam search, we checked the five best
logits and their token IDs against the same Mac's single-row decoder at
each step, restoring each parent's cache separately. All 40,557 rows per
Mac matched. Metal sums the full softmax denominator in float. The maximum
relative error against a double-precision CPU sum was below 1e-6.

With the fixture language specified, the two GPUs returned the same
8,086 text token IDs with beam search. Two words had different times
between chips in both transcript modes. The German “ist” started 10 ms
later on M2 with Nano. The initial “29” in Mandarin was at 1.76–1.84 s on M4
and 2.00–2.24 s on M2 with 2B. Both differences also
occurred with upstream greedy decoding. Under automatic language detection,
one of 56 beam transcripts differed between GPUs. Nano inserted a space
in the Korean spelling of Flagstaff on M4. Both spellings had the same
number of tokens.

A separate search over the original Metal decoder at `41d2e04` ran one
candidate at a time, copied its prefix, and ranked the full vocabulary
on the CPU in double precision. It matched the batched decoder on the
112 fixture cases and the 56 automatic-language cases on each Mac. We
also replayed every public utterance where greedy and beam differed in
text or token count, or either output was empty. All 2,287 cases on M4
and 2,280 on M2 matched in text, token count and chunk count.

The 22 beam differences between chips across 30,940 utterance and model
pairs also reproduced with that serial search. The 18 greedy differences
reproduced on upstream. On the reconstructed chapters, only Nano beam
output differed between GPUs, in punctuation and capitalization in
`test-other-6432-63722`. Both versions had 39 word errors, and the serial
search reproduced each version on its respective GPU.

We also repeated the 177 chapters with `--timestamps`. On each chip, the
automatic scheduler and `-P 1` returned identical word labels and times
for all 104,669 words on 2B and 104,655 on Nano. All intervals were in
bounds and none overlapped. Between chips, word labels matched at every
index after the WER scorer's normalization. Start or end times differed
for 94 words on 2B and 86 on Nano. Of these, ten on 2B and six on Nano
differed by more than 10 ms. The largest differences were 110 and 60 ms,
respectively. Measuring timing accuracy would require human annotations.

### Reproducing the Metal measurements

Build with `make metal` and download both pinned checkpoints with tests.
Use the [same archives and WAV preparation as CUDA](#reproducing-the-comparison).
Replace `cohere_asr_cuda` with `cohere_asr_metal` for the individual
utterances. After the five-minute warmup above, the following commands
run one round over the short recordings and a pass over the chapters.

```sh
metal_chapters() {
    TMPDIR="$PWD/results-local" python3 tests/librispeech.py ./cohere_asr_metal \
        "$model" results-local/LibriSpeech/test-clean results-local/LibriSpeech/test-other \
        --chapters "$@"
}
for model in cohere-transcribe-2.0 cohere-transcribe-2.0-nano; do
    for width in 1 5; do
        python3 tests/bench.py ./cohere_asr_metal "$model" --beam-size "$width" \
            --repeat 3 --languages ar de el en es fr it ja ko nl pl pt vi zh
    done
    metal_chapters --beam-size 1
    metal_chapters --beam-size 5 -P 8
    metal_chapters --beam-size 5 -P 1
done
```
