#!/usr/bin/env bash
# Static-PIE linker wrapper for the offline single-binary build.
#
# Rust's default Linux GNU link line links libc, libm, libgcc_s, and libstdc++
# dynamically, while ONNX Runtime is already a static archive. For the final
# ciphercrack executable this wrapper rewrites that link line to use static
# glibc/libm/libgcc/libstdc++ and the static-pie startup objects. The result is
# a self-contained ELF that runs without any shared-library dependency.
#
# Every other link (proc-macro crates, Cargo build scripts, integration test
# binaries and benchmarks) is passed through to the system compiler unchanged,
# so build tooling keeps normal dynamic linking (including OpenSSL for the
# ort-sys build script).
#
# Requirements: a glibc-based Linux target with static archives installed
# (libc.a, libm.a, libgcc.a, libgcc_eh.a, libstdc++.a). This does not work on
# musl targets (e.g. Alpine) or minimal containers without those archives; for
# development on such systems override the linker with `cc` instead (see
# README.md).
#
# Configured in .cargo/config.toml:
#   [target.x86_64-unknown-linux-gnu]
#   linker = "scripts/static-linker.sh"
set -euo pipefail

real_cc="${REAL_CC:-/usr/bin/cc}"
args=("$@")

# Only rewrite the link of the final ciphercrack binary (rustc links it to
# target/<profile>/deps/ciphercrack-<hash> before copying it into place).
is_final_binary=0
for ((i = 0; i + 1 < ${#args[@]}; i++)); do
    if [ "${args[$i]}" = "-o" ]; then
        base="$(basename "${args[$((i + 1))]}")"
        case "$base" in
            ciphercrack-*)
                is_final_binary=1
                ;;
        esac
    fi
done

if [ "$is_final_binary" -eq 0 ]; then
    exec "$real_cc" "$@"
fi

out=()
replaced=0
skip_libs=0
for arg in "${args[@]}"; do
    if [ "$replaced" -eq 0 ] && [ "$arg" = "-Wl,-Bdynamic" ]; then
        # Rust emits its native std libraries immediately after this flag as
        # "-lc -lm -lrt -lpthread -lstdc++ -lgcc_s -lutil -lrt -lpthread -lm
        # -ldl -lc". Replace that 12-library dynamic block with the static
        # glibc ordering used by crt-static (repeated libc and static unwinder
        # archives resolve the circular glibc/libgcc references).
        replaced=1
        skip_libs=12
        out+=(
            -Wl,-Bstatic
            -lstdc++
            -lgcc
            -lc
            -lm
            -lrt
            -lpthread
            -lstdc++
            -lutil
            -lrt
            -lpthread
            -lm
            -ldl
            -lc
            -lgcc_eh
            -lgcc
            -lc
            -Wl,-Bdynamic
        )
        continue
    fi
    if [ "$skip_libs" -gt 0 ]; then
        case "$arg" in
            -l*)
                skip_libs=$((skip_libs - 1))
                continue
                ;;
        esac
    fi
    if [ "$arg" = "-pie" ]; then
        arg="-static-pie"
    fi
    out+=("$arg")
done

if [ "$replaced" -eq 0 ]; then
    exec "$real_cc" "$@"
fi

exec "$real_cc" "${out[@]}"
