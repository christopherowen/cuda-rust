#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Verify the payloads of CUDA_OXIDE_EMBED with a real backend and a real ptxas.
#
# The unit tests cover the parts with a stand-in for ptxas. What they can't say
# is whether a program that `cargo oxide build` made holds the cubin that this
# ptxas makes from its own PTX. So this builds a crate with one kernel once per
# setting, and lets the program read its own bundle back:
#
#   1. no setting and `ptx`: the PTX alone, the same bytes;
#   2. `cubin`: a cubin alone, equal to what ptxas makes from that PTX;
#   3. `cubin+ptx`: both, and both equal to the ones of 1 and 2 although this is
#      another build in another directory, so the build is repeatable;
#   4. a kernel that ptxas refuses: the build fails and shows ptxas' message,
#      the kernel and the line. The same crate builds with `ptx`, where nobody
#      reads the instruction before the driver does;
#   5. a value that names no payload: the build fails.
#
# No GPU is needed, so whether a driver loads the cubin isn't tested here.
#
# Usage: scripts/check-embedded-cubin.sh [sm_XX]
# CARGO_OXIDE names the cargo-oxide command (default: `cargo oxide`), and
# CUDA_OXIDE_BACKEND the backend, as for any build.
set -euo pipefail

export LC_ALL=C

cd "$(dirname "$0")/.."
ROOT="${PWD}"
ARCH="${1:-sm_120}"
read -r -a CARGO_OXIDE <<<"${CARGO_OXIDE:-cargo oxide}"

fail() {
    echo "error: $*" >&2
    exit 1
}

# The tool that the backend will find; see PtxAssembler::discover.
ptxas_path() {
    local root
    if [[ -n "${CUDA_OXIDE_PTXAS:-}" ]]; then
        echo "${CUDA_OXIDE_PTXAS}"
        return
    fi
    for root in "${CUDA_TOOLKIT_PATH:-}" "${CUDA_HOME:-}" "${CUDA_PATH:-}" \
        /usr/local/cuda /opt/cuda; do
        if [[ -n "${root}" && -x "${root}/bin/ptxas" ]]; then
            echo "${root}/bin/ptxas"
            return
        fi
    done
    command -v ptxas || fail "no ptxas found; refusing to report success"
}
PTXAS="$(ptxas_path)"

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT
CRATE="${WORK}/one-kernel"
mkdir -p "${CRATE}/src"
cp rust-toolchain.toml "${CRATE}/"

cat >"${CRATE}/Cargo.toml" <<TOML
[package]
name = "one-kernel"
version = "0.0.0"
edition = "2024"
publish = false

[workspace]

[features]
refused = []

[dependencies]
cuda-device = { path = "${ROOT}/crates/cuda-device" }
cuda-macros = { path = "${ROOT}/crates/cuda-macros", default-features = false }
oxide-artifacts = { path = "${ROOT}/crates/oxide-artifacts", features = ["object-read"] }
TOML

cat >"${CRATE}/src/main.rs" <<'RUST'
use cuda_device::{DisjointSlice, kernel, thread};
use oxide_artifacts::{ArtifactEntryKind, read_artifact_bundles_from_object_bytes};

#[kernel]
pub fn scale(input: &[f32], mut out: DisjointSlice<f32>) {
    #[cfg(feature = "refused")]
    unsafe {
        cuda_device::ptx_asm!("not_an_instruction;")
    };
    let index = thread::index_1d();
    let i = index.get();
    if let Some(slot) = out.get_mut(index) {
        *slot = input[i] * 2.0;
    }
}

/// Writes each payload of this program's bundle to `<directory>/<kind>` and
/// prints what the bundle says about itself.
fn main() {
    let directory = std::path::PathBuf::from(std::env::args_os().nth(1).unwrap());
    let program = std::fs::read(std::env::current_exe().unwrap()).unwrap();
    let bundles = read_artifact_bundles_from_object_bytes(&program).unwrap();
    assert_eq!(bundles.len(), 1);
    let bundle = &bundles[0];
    let is_kernel = |kind| kind == ArtifactEntryKind::Kernel;
    let kernels: Vec<_> = bundle.entries.iter().filter(|e| is_kernel(e.kind)).collect();
    let names: Vec<_> = kernels.iter().map(|e| e.symbol.as_str()).collect();
    println!("{} {} {names:?}", bundle.name, bundle.target);
    for payload in &bundle.payloads {
        std::fs::write(directory.join(format!("{:?}", payload.kind)), &payload.bytes).unwrap();
    }
}
RUST

# build LABEL VALUE DIRECTORY [CARGO ARGUMENT...]: build with
# CUDA_OXIDE_EMBED=VALUE, or without it when VALUE is empty, in the target
# directory DIRECTORY. Builds that share one also show that a change of the
# setting rebuilds the crate.
build() {
    local label="$1" value="$2" target="${WORK}/$3"
    shift 3
    mkdir -p "${WORK}/${label}/payloads"
    (
        cd "${CRATE}"
        unset CUDA_OXIDE_EMBED
        if [[ -n "${value}" ]]; then
            export CUDA_OXIDE_EMBED="${value}"
        fi
        "${CARGO_OXIDE[@]}" build --arch "${ARCH}" \
            --cargo-target-dir "${target}" -- --release --offline "$@"
    ) >"${WORK}/${label}/log" 2>&1
}

show_log() {
    cat "${WORK}/$1/log" >&2
}

# expect LABEL VALUE DIRECTORY KINDS: the build works, and the program finds
# these payloads in its bundle.
expect() {
    local label="$1" value="$2" target="$3" wanted="$4" program found
    build "${label}" "${value}" "${target}" || {
        show_log "${label}"
        fail "${label}: the build failed"
    }
    program="$(find "${WORK}/${target}" -type f -name one-kernel -perm -u+x)"
    "${program}" "${WORK}/${label}/payloads" >"${WORK}/${label}/bundle" ||
        fail "${label}: the program can't read its bundle"
    grep -Fxq "one-kernel ${ARCH} [\"scale\"]" "${WORK}/${label}/bundle" ||
        fail "${label}: unexpected bundle: $(cat "${WORK}/${label}/bundle")"
    found="$(cd "${WORK}/${label}/payloads" && echo *)"
    [[ "${found}" == "${wanted}" ]] ||
        fail "${label}: the bundle holds ${found}, not ${wanted}"
    echo "OK: ${label}: ${found}"
}

same() {
    cmp "${WORK}/$1" "${WORK}/$2" || fail "$1 and $2 differ"
}

expect default "" first "Ptx"
expect ptx ptx first "Ptx"
same default/payloads/Ptx ptx/payloads/Ptx

expect cubin cubin first "Cubin"
cp "${WORK}/ptx/payloads/Ptx" "${WORK}/module.ptx"
"${PTXAS}" --gpu-name="${ARCH}" --fmad=true --verbose \
    --output-file "${WORK}/module.cubin" "${WORK}/module.ptx" 2>/dev/null
same cubin/payloads/Cubin module.cubin

expect both cubin+ptx second "Cubin Ptx"
same both/payloads/Cubin cubin/payloads/Cubin
same both/payloads/Ptx ptx/payloads/Ptx
echo "OK: the cubin is that of ${PTXAS}, and the builds repeat"

if build refused cubin first --features refused; then
    fail "refused: ptxas accepted an unknown instruction"
fi
for text in "Not a name of any known instruction: 'not_an_instruction'" \
    'in kernel `scale`: not_an_instruction;'; do
    grep -Fq "${text}" "${WORK}/refused/log" || {
        show_log refused
        fail "refused: the build doesn't say: ${text}"
    }
done
build refused-ptx ptx first --features refused || {
    show_log refused-ptx
    fail "refused-ptx: the build failed without ptxas"
}
echo "OK: a refusal shows the message, the kernel and the line"

if build wrong elf first; then
    fail "wrong: CUDA_OXIDE_EMBED=elf was accepted"
fi
grep -Fq 'CUDA_OXIDE_EMBED: invalid device payload `elf`' "${WORK}/wrong/log" || {
    show_log wrong
    fail "wrong: the build doesn't name the value"
}
echo "OK: a value that names no payload is refused"
