/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! PTX that libNVVM makes instead of `llc`.
//!
//! `CUDA_OXIDE_PTX_COMPILER=libnvvm` exports the device module as NVVM IR and
//! compiles it with the libNVVM and libdevice of the CUDA Toolkit, as nvcc does
//! with its own device code. The artifact of the crate is PTX as with `llc`, so
//! what follows (embedding it, or the cubin that `ptxas` makes from it) stays
//! the same. This is the difference to `--emit-nvvm-ir`, whose IR the program
//! compiles at run time, and to `--materialize-cubin`, which goes through LTOIR
//! and leaves no PTX to read.

use cuda_artifact_finalizer::{
    CudaArchParseError, DebugPolicy, FinalizationOptions, FinalizerError, NvvmCompiler,
    PtxCompiler, PtxCompilerParseError,
};
use reserved_oxide_symbols::{MATERIALIZE_CUBIN_ENV, PTX_COMPILER_ENV};
use thiserror::Error;

/// Reasons why libNVVM can't make a crate's PTX.
#[derive(Debug, Error)]
pub(crate) enum NvvmPtxError {
    #[error("{PTX_COMPILER_ENV}: {0}")]
    InvalidCompiler(#[from] PtxCompilerParseError),

    #[error("{PTX_COMPILER_ENV} is not valid Unicode")]
    NonUnicodeCompiler,

    #[error(
        "{PTX_COMPILER_ENV}=libnvvm asks for PTX, and `--emit-nvvm-ir` or `--materialize-cubin` ({MATERIALIZE_CUBIN_ENV}) for NVVM IR; choose one"
    )]
    WantsNvvmIr,

    #[error(
        "{PTX_COMPILER_ENV}=libnvvm needs the native device backend, and CUDA_OXIDE_DEVICE_BACKEND selects another"
    )]
    OtherBackend,

    #[error(transparent)]
    InvalidTarget(#[from] CudaArchParseError),

    #[error("libNVVM made no PTX from {name}: {source}")]
    Compilation {
        name: String,
        #[source]
        source: FinalizerError,
    },

    #[error("libNVVM's result for {0} is not a PTX module")]
    NotPtx(String),
}

/// Read `CUDA_OXIDE_PTX_COMPILER`. Unset means `llc`.
pub(crate) fn compiler_from_env() -> Result<PtxCompiler, NvvmPtxError> {
    parse_compiler(std::env::var(PTX_COMPILER_ENV))
}

fn parse_compiler(value: Result<String, std::env::VarError>) -> Result<PtxCompiler, NvvmPtxError> {
    match value {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(PtxCompiler::default()),
        Err(std::env::VarError::NotUnicode(_)) => Err(NvvmPtxError::NonUnicodeCompiler),
    }
}

/// Refuse, before any code is generated, a request for two kinds of output.
pub(crate) fn validate_request(
    compiler: PtxCompiler,
    wants_nvvm_ir: bool,
    native_backend: bool,
) -> Result<(), NvvmPtxError> {
    if compiler == PtxCompiler::Llc {
        return Ok(());
    }
    if wants_nvvm_ir {
        return Err(NvvmPtxError::WantsNvvmIr);
    }
    if !native_backend {
        return Err(NvvmPtxError::OtherBackend);
    }
    Ok(())
}

/// Compile the NVVM IR of one crate to PTX text.
pub(crate) fn compile(
    name: &str,
    nvvm_ir: &[u8],
    target: &str,
    allow_fma_contraction: bool,
    debug_policy: DebugPolicy,
) -> Result<String, NvvmPtxError> {
    let options = FinalizationOptions::new(target.parse()?)
        .with_fma_contraction(allow_fma_contraction)
        .with_debug_policy(debug_policy);
    let ptx = NvvmCompiler::discover()
        .and_then(|compiler| compiler.compile_nvvm_ir_to_ptx(name, nvvm_ir, &options))
        .map_err(|source| NvvmPtxError::Compilation {
            name: name.to_string(),
            source,
        })?;
    String::from_utf8(ptx)
        .ok()
        .filter(|ptx| ptx.contains(".version"))
        .ok_or_else(|| NvvmPtxError::NotPtx(name.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env::VarError;

    #[test]
    fn unset_means_llc_and_a_wrong_value_names_the_variable() {
        assert_eq!(
            parse_compiler(Err(VarError::NotPresent)).unwrap(),
            PtxCompiler::Llc
        );
        assert_eq!(
            parse_compiler(Ok("libnvvm".to_string())).unwrap(),
            PtxCompiler::LibNvvm
        );
        let error = parse_compiler(Ok("nvcc".to_string()))
            .unwrap_err()
            .to_string();
        assert!(
            error.starts_with("CUDA_OXIDE_PTX_COMPILER: invalid PTX compiler `nvcc`"),
            "{error}"
        );
        assert!(matches!(
            parse_compiler(Err(VarError::NotUnicode("x".into()))),
            Err(NvvmPtxError::NonUnicodeCompiler)
        ));
    }

    #[test]
    fn a_request_for_nvvm_ir_or_another_backend_is_refused() {
        use PtxCompiler::{LibNvvm, Llc};
        assert!(validate_request(LibNvvm, false, true).is_ok());
        assert!(validate_request(Llc, true, false).is_ok());
        assert!(matches!(
            validate_request(LibNvvm, true, true),
            Err(NvvmPtxError::WantsNvvmIr)
        ));
        assert!(matches!(
            validate_request(LibNvvm, false, false),
            Err(NvvmPtxError::OtherBackend)
        ));
    }

    #[test]
    fn an_unknown_target_is_refused_before_the_toolkit_is_needed() {
        assert!(matches!(
            compile("demo", b"; no module", "sm_wrong", true, DebugPolicy::None),
            Err(NvvmPtxError::InvalidTarget(_))
        ));
    }
}
