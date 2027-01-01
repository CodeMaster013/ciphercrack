# ORT Upgrade Guide

`ort` is pinned to `=2.0.0-rc.15` because the API used by ciphercrack
(`Session::run` taking `&mut Session`, one process-wide `Environment`) may
change before the 2.0 stable release. This document records the exact API
surface in use, where it is called, the `tract-onnx` fallback evaluation, and
the checklist to follow when an `ort` stable release ships.

**Status:** RC pin (`2.0.0-rc.15`). No `ort` 2.0 stable upgrade has been applied
in this sprint; the pin remains `=2.0.0-rc.15`.

## Current API Surface

Every `ort` API used in the codebase:

- `ort::init()` -> `Environment` (in `src/ort_env.rs`)
- `Environment::clone()` for sharing the process-wide environment
- `Session::builder(&env)` -> `SessionBuilder`
- `SessionBuilder::with_optimization_level(GraphOptimizationLevel::Level3)`
- `SessionBuilder::with_intra_threads(1)`
- `SessionBuilder::commit_from_memory(model_bytes)` builds the `Session`
  from embedded model bytes (no filesystem model path)
- `ort::inputs![...]` for named input tensors
- `Tensor::from_array((shape, data))` / `Tensor::<T>::from_array(...)`
- `Session::run(&mut self, inputs)` -> `Outputs`
- `Outputs[0].try_extract_tensor::<T>()` -> `(shape, data)` (the rc.15 array
  extraction API; newer releases may rename this to `as_array::<T>()`)
- `ort::Error` converted into `crate::error::Error::Model` in `src/error.rs`

Note: `Session::run` takes `&mut self`, which is why each session is wrapped
in `Mutex<Session>`. If stable changes this to `&self`, the `Mutex` wrappers
can be removed.

## Call Sites

| File | What it does |
|---|---|
| `src/fingerprint/ml_classifier.rs` | Loads `cipher_classifier.onnx`, runs 48-dim feature vector → 10-class softmax |
| `src/scoring/nlm_verifier.rs` | Loads `char_lm.onnx`, runs batched character scoring for top-k candidates |
| `src/ort_env.rs` | Process-wide `OnceLock<Result<Environment, String>>` |
| `src/error.rs` | Converts `ort::Error` into the crate error type |

## tract-onnx Evaluation

`tract-onnx` (pure-Rust ONNX runtime, ~0.23.x) as a fallback:

- **Can it run our models?** Yes. The classifier is a 48→64→32→10 ReLU MLP
  (4 ops: MatMul, Relu ×3, Softmax). The NLM is a
  Gather→Sum→LogSoftmax table lookup. Both are trivially supported.
- **Perf delta:** For these tiny models, `tract-onnx` is within 2–5× of ONNX
  Runtime. Our models run in <1 ms on ONNX Runtime; even a 5× slowdown keeps
  us under 5 ms, well within budget.
- **Migration cost:**
  - Remove `ort` and `ort-sys` dependencies
  - Add `tract-onnx = "0.23"` (pure Rust, no C++ runtime)
  - Rewrite `ort_env.rs` (no longer needed — no shared environment)
  - Rewrite the two call sites to use `tract_onnx::model::Model` and
    `Model::run(input)`
  - Remove `Mutex<Session>` wrappers (tract uses `&self` for run)
  - Binary size drops from ~80 MiB to ~15–20 MiB (no static C++ runtime, no
    ONNX Runtime)
- **Decision criteria:** Switch to `tract-onnx` ONLY IF:
  - `ort` is still in RC after 6 months (i.e., mid-2027), OR
  - `ort` stable release breaks the static-PIE build in a way that cannot be
    fixed with a linker flag

## Upgrade Checklist (when ort stable ships)

1. Read the release notes. Check:
   - Does `Session::run` still take `&mut self`?
   - Does `Environment` still require one per process?
   - Does `SessionBuilder` API change?
2. Bump the pin: `ort = "2.0"` (remove the `=`)
3. If `Session::run` is now `&self`:
   - Remove `Mutex<Session>` from both call sites
   - Remove the `Mutex` import
   - Simplify to `Arc<Session>` or just `Session`
4. Rerun:
   - `cargo build --release` (check static-PIE still works)
   - `cargo test` (97+ passing)
   - `cargo bench --bench solve_bench` (latency within 10% of previous)
5. Verify `libonnxruntime.a` version matches `ort-sys`
6. Update `docs/ORT_UPGRADE.md` with the actual changes made
