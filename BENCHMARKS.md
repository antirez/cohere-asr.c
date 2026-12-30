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
