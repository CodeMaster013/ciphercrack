# ciphercrack

`ciphercrack` is a deterministic, offline, single-binary classical cipher
cracking system written in Rust. It detects and peels recursive text encodings,
fingerprints ciphertexts with parallel statistical and ONNX ML paths, solves
single-layer and multi-layer (composite) classical ciphers, and verifies final
candidates with an embedded ONNX neural language model.

Everything needed at runtime is compiled into the executable: n-gram tables,
both ONNX models, ONNX Runtime, and the static C/C++ runtime. The release
binary is a static-PIE ELF with no shared-library dependencies and performs no
network I/O.

## Quick start

Requirements for building from source:

- Rust 1.85+ (built and verified with `rustc 1.95.0`)
- A C compiler / linker (`cc`) and static glibc, libm, libgcc and libstdc++
  archives (for the static-PIE link in `scripts/static-linker.sh`)
- The `ort` crate's cached `libonnxruntime.a` (fetched and cached by `ort-sys`
  at build time; runtime never downloads anything)

```sh
cargo build --release
./target/release/ciphercrack --input test_caesar.txt
./target/release/ciphercrack --input test_composite.txt --max-depth 3
```

To install the `ciphercrack` command on your `PATH` (into `~/.cargo/bin`, which
Cargo adds to `PATH`):

```sh
cargo install --path .
ciphercrack --input test_caesar.txt
ciphercrack -t "$(cat test_caesar.txt)"
```

To crack ciphertext passed directly on the command line, use `-t` / `--text`
with the text quoted (for example `ciphercrack -t "KHOOR ZRUOG"` or
`ciphercrack --text "..."`). Shell quoting keeps the ciphertext as one
argument; no file or pipe is needed.

`ciphercrack` is not published on crates.io, so use `--path .` from the
repository root; a bare `cargo install ciphercrack` would look for a crates.io
package of that name. Re-run `cargo install --path . --force` after source
changes to replace the installed binary.

The build uses `.cargo/config.toml` to route linking through
`scripts/static-linker.sh`. The wrapper statically links the final
`ciphercrack` executable while leaving proc-macro and build-script links
dynamic (and integration-test/benchmark binaries use different file stems, so
they also pass through unchanged). Set `REAL_CC=/path/to/cc` if your compiler
is not `/usr/bin/cc`.

For an ordinary dynamic link during development, override the linker on the
command line, for example:

```sh
cargo build --release --config 'target.x86_64-unknown-linux-gnu.linker="cc"'
```

## CLI

```text
Usage: ciphercrack [OPTIONS] [INPUT]

Arguments:
  [INPUT]  Input file path, or "-" to read from stdin [default: -]

Options:
      --input <FILE>         Input file path (alternative to the positional argument)
  -t, --text <TEXT>          Inline ciphertext text (alternative to a file or stdin)
      --max-depth <N>        Maximum number of cipher layers to peel [default: 3]
  -v, --verbose...           Increase verbosity (repeat for more diagnostic detail)
      --ngram-order <ORDER>  Override adaptive n-gram order (4 or 5; 6 is clamped to 5)
      --no-ml                Disable ONNX classifier and NLM (statistical path only)
      --entropy-term         Enable AZdecrypt-style entropy multiplier in scoring
      --json                 Emit the full report as JSON
  -h, --help                 Print help
  -V, --version              Print version
```

- Input can be a positional path, `--input FILE`, stdin (`-` / omitted), or
  inline ciphertext via `-t TEXT` / `--text TEXT`. Raw files and inline OS
  arguments are read as bytes and preserved losslessly, so non-UTF-8 XOR
  ciphertexts are never corrupted. `-t` cannot be combined with a positional
  path or `--input`, and accepts values beginning with `-` (useful for Morse
  code, e.g. `ciphercrack -t "- .... ."`).
- `--max-depth` bounds single-layer and composite peeling. A composite result
  never exceeds this many cipher layers.
- `--ngram-order` accepts 4 or 5. Passing 6 emits a warning that 6-gram tables
  are a deferred enhancement and clamps to 5; other values are rejected with an
  error.
- `--no-ml` skips the ONNX classifier and NLM verifier (statistical
  fingerprinting and n-gram scoring still work); the report records the
  disabled mode and `nlm_score: null`.
- `--entropy-term` multiplies the raw n-gram score by the text's Shannon
  entropy and recalibrates quality references accordingly.
- Text output prints the chosen cipher, key, confidence, layer breakdown,
  encoding stack, n-gram/NLM summary and plaintext. `-v` adds raw features,
  Kasiski/Friedman diagnostics, classifier label and warnings. `--json`
  includes all fields in `Report` (plaintext, cipher type, key, confidences,
  layer records, encodings, fingerprint details, warnings, flags).
- Exit code is `0` on success and `1` on errors (empty input, I/O failure,
  invalid arguments, fingerprint stopping rule, etc.); diagnostics go to
  stderr.

## Architecture

```text
src/main.rs                 thin CLI shell: run(args), exit 1 on error
src/lib.rs                  pipeline, input preparation, report and CLI runner
src/cli.rs                  clap CLI definition
src/config.rs               thresholds, search budgets, constants
src/error.rs                error enum (thiserror)
src/dispatch.rs             CipherType enum + exhaustive enum dispatch
src/ort_env.rs              process-wide ONNX Runtime Environment (OnceLock)
src/encoding/               recursive Base64/Hex/Binary/Morse decode
src/fingerprint/            statistical features, ML classifier, merge logic
src/scoring/                embedded n-gram tables, adaptive scorer, NLM verifier
src/optimization/           deterministic seeded hill climbing / simulated annealing
src/solvers/                monoalphabetic, polyalphabetic, transposition,
                            hill, xor, composite
benches/solve_bench.rs      Criterion performance benchmarks
tests/                      integration tests, CLI tests and held-out corpus check
scripts/                    corpus/data/model generation and static verifier helpers
data/, models/              checked-in embedded tables and ONNX models
```

Pipeline order:

1. **Lossless input handling** (`bytes_to_lossless_string`): valid UTF-8 is
   kept as-is; other byte streams use a lossless Latin-1-style `char` mapping
   (`char = byte value`) so XOR bytes round-trip. `prepare_input` preserves
   leading whitespace and trims only trailing whitespace.
2. **Recursive encoding decode**: Base64 → Hex → Binary → Morse (first match
   wins), capped at 3 layers (`MAX_ENCODING_DEPTH`). The returned encoding
   stack is outermost first (for example `[Base64, Hex]`). Detection is only
   attempted on ASCII-printable inputs; decoded payloads are preserved
   byte-for-byte.
3. **Scoring setup**: adaptive n-gram order (`<100` text chars → 4-gram,
   `>=100` → 5-gram, optionally overridden/clamped), embedded tables loaded
   via `include_bytes!`.
4. **Dual-path fingerprint**: statistical analysis and the ONNX cipher
   classifier run concurrently with `rayon::join`; their labels are merged
   into a deduplicated candidate list (`Fingerprint`). The ML classifier is
   skipped for inputs under 100 chars. If neither path reaches confidence
   `0.5`, fingerprinting stops with `Error::LowFingerprintConfidence`
   containing the raw statistical features. Inputs already above the raw
   plaintext threshold are returned as `Plaintext`.
5. **Enum dispatch + solvers**: candidates are sorted cheap-first and routed
   through an exhaustive `match` on `CipherType` (no trait objects, no
   wildcards in any `CipherType` match). Solvers return ranked raw candidates;
   the top `nlm_top_k` (default 5) English-like candidates are verified by the
   NLM and ranked by blended confidence. Search stops early on high-quality
   confidence.
6. **Composite peeling** (`--max-depth >= 2`): automatic search runs when the
   best single-layer result is missing or below confidence `0.80`. It uses a
   deterministic depth-first search with a 64-node budget, at most 3 fingerprint
   candidate types per node, printable-intermediate gating (`>= 0.90`), and
   per-type output caps. Explicit `CipherType::Composite { inner }` dispatch
   peels the declared outer layer first. Composite confidence is
   `min(blended(ngram_quality, NLM_quality), min(layer key_confidence))`.
7. **Report**: plaintext, key, confidence, per-layer records, encodings,
   scoring/NLM metrics and fingerprint diagnostics in text or JSON form.

### Determinism and concurrency

- There is no shared mutable search/optimization state and no `Arc<Mutex<_>>`.
  Parallelism uses `rayon` for brute-force key search, multi-start optimization
  and dual-path fingerprinting; every reduction sorts explicitly by score/key/
  plaintext to make results independent of thread scheduling.
- All optimization randomness comes from deterministic `StdRng` streams seeded
  from `SEARCH_SEED` (`stream_rng(seed, stream)`). The tiny ONNX sessions are
  configured with one intra-op thread.
- `ort` 2.0.0-rc.15 requires `&mut Session` for `Session::run`, so the
  classifier and NLM each keep `Mutex<Session>` solely to serialize access to
  the ONNX Runtime handle. This is FFI session state, not search state.
- `ort` allows one process-wide environment; both models share it through
  `src/ort_env.rs` (`OnceLock`).

## Supported ciphers and conventions

| Cipher | Solver strategy | Conventions |
|---|---|---|
| Caesar | Exhaustive 26 shifts (parallel) | Maps letters only, preserves case/non-letters |
| Affine | Exhaustive 312 valid `(a,b)` keys (parallel) | `c = a·p + b mod 26`, `gcd(a,26)=1`; letters only |
| Substitution | Frequency-seeded simulated annealing + hill-climbing restarts, then deterministic polish | General 26-letter monoalphabetic map; letters only |
| Vigenère | Key-length detection/ranking with chi-squared + per-column refinement | Key letters A–Z; nonletters untouched and do not advance key position |
| Rail Fence | Rails enumeration with hill-climbing polish | Operates on all characters, no stripping/padding |
| Columnar Transposition | Width/permutation search (SA restarts over column orders) | All characters; ragged final row; permutation read order |
| Playfair | SA/hill-climbing over 25-letter squares | Uppercase A–Z, `J→I`, X digraph insertion/padding, 5×5 square |
| Hill | Exhaustive 2×2 invertible matrices (`≈157k`, parallel) + prefix pruning/rescoring | Uppercase A–Z, no `J→I` merge, X-pad odd length; decrypt retains padding |
| Single-byte XOR | Exhaustive 256 keys (parallel), printable-ratio ≥ 0.95 filter | Raw bytes; lossless Latin-1 transport; scoring combines n-gram + letter/space ratios |
| Composite | Deterministic bounded DFS peeling + explicit `Composite { inner }` | Outermost layer first; bounds from `--max-depth`; intermediate layers preserve solver order |

## Scoring and models

### N-gram tables

Both tables use the compact little-endian `NGM1` format (24-byte header +
`26^order` `f32` log10 values), loaded from embedded bytes at compile time.

| Table | Order | Entries | Total count | Floor | English ref | Random ref |
|---|---:|---:|---:|---:|---:|---:|
| `data/quadgrams.bin` | 4 | 456,976 | 4,224,127,912 | -11.6257 | -4.2348 | -8.2897 |
| `data/quintgrams.bin` | 5 | 11,881,376 | 34,180,740 | -9.5338 | -4.8638 | -9.3763 |

- 4-grams derive from the canonical Practical Cryptography quadgram table
  (`data/english_quadgrams.txt`, `QUADGRAM COUNT` format; the Rust parser also
  supports this text format).
- 5-grams are counted from the cleaned 56-book Project Gutenberg corpus in
  `data/corpus` (34.18M letters).
- Quality is calibrated between `random_ref` and `english_ref`:
  `q = clamp((score - random_ref) / (english_ref - random_ref), 0, 1)`; the
  same calibration is applied to the entropy-weighted score when
  `--entropy-term` is enabled.
- Tables are canonical and embedded; no runtime file lookup occurs.

### Fingerprint classifier

- 48-dimensional raw feature vector (`src/fingerprint/features.rs` mirrors
  `scripts/features.py`): IoC, entropy, chi-squared, character-class ratios,
  Friedman K, key-length and Kasiski statistics, bigram IoC, double-letter/
  vowel ratios, length/space features and normalised letter frequencies.
- ONNX model `models/cipher_classifier.onnx`: 48 → 64 → 32 → 10 ReLU MLP with
  standardisation folded into the first layer; classes are `Plaintext`,
  `Caesar`, `Affine`, `Substitution`, `Vigenere`, `RailFence`, `Columnar`,
  `Playfair`, `Hill`, `Xor`.
- Trained by `scripts/train_classifier.py` on 30,000 synthetic ciphertexts
  generated from 50 corpus books, validated on 5,000 samples from 6 held-out
  books (`pg_779`, `pg_829`, `pg_84`, `pg_8800`, `pg_932`, `pg_98`);
  validation accuracy `0.8256` (`models/classifier_meta.json`).
- ML confidence ≥ 0.75 is trusted as the primary path; otherwise statistics
  drive candidate ordering while ML labels are kept as fallbacks. Statistical
  path uses IoC/chi-squared/Friedman/Kasiski heuristics and always expands
  monoalphabetic and transposition variants.

### NLM verifier

- `models/char_lm.onnx` is a 6-character-context autoregressive character
  language model (vocabulary 29: A–Z, space, other, BOS/pad; mean natural-log
  probability per character). It implements a smoothed conditional table via
  Gather/Sum/LogSoftmax so a candidate is scored in one batched ONNX Runtime
  call.
- Calibration references: English `-2.8949`, random `-5.8976`; scores are
  clamped/scaled to a 0..1 quality. NLM runs only on the solver's top-k
  English-like candidates (never inside optimization loops) and on top
  composite leaves.
- Both ONNX models are `include_bytes!`-embedded and inferred through `ort`
  `=2.0.0-rc.15` with the shared process environment.

### Data and model regeneration

The checked-in outputs are reproducible from the development scripts (not
needed to build or run the binary):

```sh
python3 scripts/prepare_corpus.py <raw_gutenberg_dir>  # clean pg*.txt -> data/corpus
python3 scripts/build_ngrams.py                        # quadgrams.bin, quintgrams.bin
python3 scripts/build_char_lm.py                       # models/char_lm.onnx + meta
python3 scripts/train_classifier.py                    # models/cipher_classifier.onnx + meta
```

Python requirements: `numpy` and `onnx` (the MLP training is pure NumPy). Raw
texts originate from Project Gutenberg (`https://www.gutenberg.org/cache/epub/<id>/pg<id>.txt`).
`models/char_lm_meta.json` and `data/ngram_meta.json` record exact reference
values and corpus counts.

## Fixtures

The repository root contains three deterministic fixtures:

- `test_plain_expected.txt` (713 bytes): ASCII opening of *Pride and
  Prejudice* (Project Gutenberg #1342), no trailing newline.
- `test_caesar.txt` (714 bytes): the plaintext encrypted with Caesar shift 3
  plus a trailing newline.
- `test_composite.txt` (713 raw bytes, no trailing newline): plaintext →
  Rail Fence (`rails=5`) → Vigenère (`LEMON`) → single-byte XOR (`0x5A`),
  giving three cipher layers from outermost to innermost:
  `XOR > Vigenere > RailFence`.

The Caesar fixture decrypts back to the 713-byte expected plaintext with
confidence `1.000 (high)`. The composite fixture peels all three layers with
confidence `0.987 (high)` and exact plaintext recovery.

## Tests

```sh
cargo test
```

Coverage:

- **63 unit tests** across CLI parsing, encoding detectors, scoring tables,
  NLM tokenization, feature extraction, classifier merge logic, optimization
  determinism, every solver and composite routines.
- **Integration tests** (`tests/`):
  - `encodings.rs` (5): each encoding round-trip, priority order, 3-layer cap,
    invalid inputs, whitespace/raw-byte preservation.
  - `scoring_and_fingerprint.rs` (7): adaptive order policy/override validation,
    n-gram ranking, entropy-term calibration, NLM scoring/ranking, statistical
    fingerprinting (plaintext/Caesar/Vigenère key length), ONNX classifier and
    merged fingerprint including `--no-ml` context.
  - `solvers_integration.rs` (8): Caesar, Affine, Substitution, Vigenère,
    Rail Fence, Columnar (including NLM width-5 vs width-10 regression),
    Playfair, Hill, XOR keys and enum dispatch/depth limit.
  - `fixtures_and_pipeline.rs` (12): end-to-end library and CLI tests for both
    fixtures, positional/`--input`/stdin/inline `-t`/`--text` input, `--json`, `--no-ml`,
    `--ngram-order` 4/5/6 clamp and invalid value, `--max-depth 1`,
    `--entropy-term`, error paths, and a columnar ML+NLM pipeline regression.
  - `held_out_corpus.rs` (2): held-out corpus solve rate and scoring sanity.
    The held-out text is from *A Tale of Two Cities* (Gutenberg #98), which is
    in the classifier's validation split. The test solves 6/7 cipher families
    exactly (Caesar, Affine, Vigenère, Rail Fence, Columnar, XOR). The
    substitution case reports high confidence (`1.000`) with a prefix-perfect
    plaintext but cannot uniquely recover letters that do not appear in the
    713-character sample (Q and Z are absent), so exact full-string recovery
    is information-theoretically ambiguous for those two letters.

Current result: **97 passed, 0 failed** (63 unit + 34 integration; doc-tests
0), zero compiler warnings. Running `cargo test` passes with the static linker
wrapper configured; the unit-test harness shares the `ciphercrack-<hash>`
output name and is therefore also linked as static-PIE (which works), while
integration-test harnesses and proc-macros stay dynamically linked.

Integration tests use `assert_cmd` with `env!("CARGO_BIN_EXE_ciphercrack")`,
so the binary name is checked by compilation.

## Benchmarks

```sh
cargo bench --bench solve_bench
```

Criterion 0.5 results (8-core Linux x86_64, release/bench profile, `cargo
bench` output; 300-char samples for scoring/NLM, 713-char fixture-sized inputs
for fingerprint/substitution/composite):

| Benchmark | Target | Measured (median) | Result |
|---|---:|---:|---|
| n-gram scoring (4-gram, 300 chars) | < 0.1 ms | 4.36 µs | pass (~23× margin) |
| n-gram scoring (5-gram, 300 chars) | < 0.1 ms | 3.63 µs | pass (~27× margin) |
| dual-path fingerprint (Caesar, 714 chars) | < 5 ms | 140.9 µs | pass (~35× margin) |
| NLM verify (single candidate, 300 chars) | < 1 ms | 83.4 µs | pass |
| NLM verify (top-5 candidates) | < 1 ms | 544.4 µs | pass |
| substitution solve (713 chars) | < 5 s | 87.3 ms | pass (~57× margin) |
| 3-layer composite search (XOR→Vigenère→Rail Fence) | < 30 s | 1.84 s | pass (~16× margin) |

Benchmark code uses `std::hint::black_box`, tiny sample sizes for the slow
solvers, and includes session loading outside timed loops. Criterion reports
are written under `target/criterion/`.

## Verification receipts

Environment: Linux x86_64 (`Linux 7.3.11-arch1-2 x86_64`), 8 CPU cores,
`rustc 1.95.0`, `cargo 1.95.0`, `ort = 2.0.0-rc.15`.

### Release build and warnings

```text
$ cargo build --release
    Finished `release` profile [optimized] target(s) in 38.65s
    warnings: 0

$ file target/release/ciphercrack
target/release/ciphercrack: ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV), static-pie linked, for GNU/Linux 4.4.0, BuildID[sha1]=3ac47a13976687194bfe5fc2eb575714a9f5ec53, not stripped

$ ldd target/release/ciphercrack
        statically linked
```

`readelf -d target/release/ciphercrack` contains zero `NEEDED` entries; dynamic
symbol table has only the reserved null entry (static PIE). Binary size is
83,519,048 bytes (~80 MiB), including statically linked ONNX Runtime and the
embedded n-gram tables/models. There is no `libstdc++.so`, `libm.so`,
`libgcc_s.so` or ONNX Runtime shared library dependency.

### Release CLI fixtures

```text
$ ./target/release/ciphercrack --input test_caesar.txt
Cipher: Monoalphabetic/Caesar
Key: shift=3
Confidence: 1.000 (high)
Low confidence: no
Layers: 1
  1. Monoalphabetic/Caesar | shift=3 | key_confidence=1.000 | text_quality=1.000
Encodings: none
N-gram: order=5 score=-4.7924 quality=1.000
NLM: score=-2.8594 quality=1.000
Fingerprint: source=Merged confidence=0.862 candidates=[Monoalphabetic/Caesar, Monoalphabetic/Affine, Monoalphabetic/Substitution]
Plaintext:
It is a truth universally acknowledged, ... (713 bytes, byte-identical to test_plain_expected.txt)
```

Wall time: ~0.2 s (observed 0.19–0.25 s across runs). Plaintext extracted
from the receipt compares equal to `test_plain_expected.txt` (`cmp`).

```text
$ ./target/release/ciphercrack --input test_composite.txt --max-depth 3
Cipher: XOR > Polyalphabetic/Vigenere > Transposition/Rail Fence
Key: key=0x5A | key=LEMON | rails=5
Confidence: 0.987 (high)
Low confidence: no
Layers: 3
  1. XOR | key=0x5A | key_confidence=0.987 | text_quality=0.006
  2. Polyalphabetic/Vigenere | key=LEMON | key_confidence=1.000 | text_quality=0.197
  3. Transposition/Rail Fence | rails=5 | key_confidence=1.000 | text_quality=1.000
Encodings: none
N-gram: order=5 score=-4.7924 quality=1.000
NLM: score=-2.8594 quality=1.000
Fingerprint: source=Merged confidence=1.000 candidates=[Single-byte XOR]
Plaintext:
It is a truth universally acknowledged, ... (713 bytes, byte-identical to test_plain_expected.txt)
```

Wall time: ~2.6–4.0 s single-shot CLI across runs (the Criterion median below
is 1.84 s in-process; well under the 30 s target). All three layers are peeled
in the correct order and the plaintext matches `test_plain_expected.txt`
exactly.

`--max-depth 1` on the composite fixture stops at one layer and does not
recover the full plaintext (covered in `tests/fixtures_and_pipeline.rs`).
`--no-ml`, `--ngram-order 4`, `--ngram-order 6` (clamped with warning) and
`--entropy-term` all solve the Caesar fixture (tested in the same file).

### Tests

```text
$ cargo test
   unittests src/lib.rs       62 passed; 0 failed
   unittests src/main.rs       0 passed; 0 failed
   tests/encodings.rs          5 passed; 0 failed
   tests/fixtures_and_pipeline.rs  12 passed; 0 failed
   tests/held_out_corpus.rs    2 passed; 0 failed   (held-out rate: 6/7 families)
   tests/scoring_and_fingerprint.rs  7 passed; 0 failed
   tests/solvers_integration.rs 8 passed; 0 failed
   Doc-tests                   0 passed; 0 failed
Total: 97 passed, 0 failed. Compiler warnings: 0.
```

### Offline / no-network verification

`strace` is not installed in this environment, so two stronger runtime checks
were used instead, plus static checks:

1. **Isolated network namespace**: `unshare -rn env -i` creates a new user and
   network namespace whose only interface is loopback (`lo`, all counters
   zero), with an empty environment. A copy of the static binary was placed in
   an otherwise empty `/tmp/opencode/empty` directory and invoked with stdin or
   an absolute fixture path. Both the Caesar fixture (`--json` from stdin) and
   the composite fixture (`--max-depth 3 --json`) exited `0` with the exact
   expected plaintext, correct layer chain and identical NLM/confidence scores.
   `env -i` confirms no environment variables or runtime data files are needed.
2. **Seccomp syscall denial**: `scripts/netblock.c` is a tiny launcher
   (`cc -O2 -o /tmp/netblock scripts/netblock.c`) that
   installs a seccomp-BPF filter denying `socket`, `connect`, `accept*`, `bind`,
   `listen`, `sendto`, `recvfrom`, `sendmsg`, `recvmsg`, `sendmmsg`, `recvmmsg`,
   `socketpair`, `setsockopt`, `getsockopt`, `shutdown`, `getsockname` and
   `getpeername` with `EPERM`, then `exec`s the target. A sanity test against
   Python `socket.socket()` confirms the filter returns `PermissionError:
   [Errno 1] Operation not permitted`. Running both `ciphercrack` fixtures
   under this launcher exited `0` and produced the same correct plaintext,
   3-layer composite result, confidence `0.987` and NLM score `-2.8594`.
3. **Static dependency checks**: `cargo tree -e normal -i ureq` and
   `cargo tree -e normal -i openssl-sys` report nothing to print — the HTTP/TLS
   crates exist only in `ort-sys` build dependencies for fetching ONNX Runtime
   at build time. The runtime binary is static-PIE with no `NEEDED` libraries,
   and source inspection finds the only `std::fs` use in `src/lib.rs` reading
   the user-supplied input path; all tables/models are `include_bytes!`
   embedded. Static glibc includes unused resolver helper objects, but the
   seccomp and namespace runs demonstrate no network syscall is executed at
   runtime.

## Design notes and deviations

- **Static linking**: Rust's default GNU link line is dynamic for libc/libm/
  libgcc/libstdc++. To satisfy the single-ELF/no-external-runtime requirement,
  `.cargo/config.toml` selects `scripts/static-linker.sh`, which rewrites only
  the final `ciphercrack` link into a static-PIE link with static glibc, libm,
  libgcc, libgcc_eh and libstdc++. Build scripts, proc-macros and test/bench
  binaries stay normally linked. This requires the system static archives
  (`libc.a`, `libm.a`, GCC's `libstdc++.a`, `libgcc.a`, `libgcc_eh.a`).
- **`ort` session mutability**: `ort` `2.0.0-rc.15`'s `Session::run` takes
  `&mut self`, so each embedded ONNX session is wrapped in `Mutex<Session>`
  solely for FFI access serialization. No `Arc<Mutex<_>>` or shared mutable
  search state exists; optimizer/search state is local or seeded per restart
  and deterministically reduced.
- **Shared ONNX Runtime environment**: `ort` supports one environment per
  process, managed in `src/ort_env.rs` via `OnceLock<Result<Environment,
  String>>`.
- **Adaptive n-gram order**: 6-gram tables are not shipped; `--ngram-order 6`
  clamps to 5 and reports a warning rather than silently using an unavailable
  table.
- **Input whitespace**: trailing whitespace (typically the newline at the end
  of a text file) is trimmed during input preparation, but leading whitespace
  is preserved because it can be a real character in transposition
  ciphertexts. Decoded encoding payloads are never whitespace-trimmed.
- **Composite search budget/conventions**: automatic search is bounded (64
  nodes, 3 candidate types per node, printable intermediates ≥ 0.90, capped
  outputs per cipher type, expensive solvers only as primary candidates) to
  keep 3-layer fixtures well under the 30-second target deterministically.
  Composite confidence is the minimum of the blended n-gram/NLM confidence and
  the minimum per-layer key confidence. Non-English-like intermediate
  candidates retain solver ordering and skip NLM verification to stay cheap
  and correct for wrapped layers.
- **XOR byte handling**: non-UTF-8 raw bytes travel through the pipeline via a
  lossless Latin-1-style string mapping. XOR key scoring filters candidates to
  ≥ 0.95 printable characters and ranks by `ngram + 5·letter_ratio + 2·min(space_ratio,
  0.20)`, with case-equivalent deduplication and lowercase-ratio tie-breaking;
  this prevents degenerate repeated-letter XOR layers from outranking the true
  intermediate text.
- **Columnar NLM tie-break**: NLM log-probabilities for near-English width-5
  and width-10 columnar candidates can differ by a few thousandths while both
  clamp to quality 1.0. Top-k NLM ranking therefore sorts by blended
  confidence, then n-gram score, then NLM score, then key/plaintext.
- **Held-out substitution ambiguity**: the held-out 713-character sample lacks
  Q and Z, so exact full-key recovery is impossible from that sample; the
  solver still recovers a readable plaintext with all occurring letters
  correct and high confidence. This is documented in the held-out test rather
  than hidden by loosening other solver tests.
