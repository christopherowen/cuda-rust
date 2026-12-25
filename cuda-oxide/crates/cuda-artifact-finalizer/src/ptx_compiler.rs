/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use std::str::FromStr;
use thiserror::Error;

/// Which compiler makes a crate's PTX.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PtxCompiler {
    /// LLVM's `llc`.
    #[default]
    Llc,
    /// libNVVM of the CUDA Toolkit, the optimizer and code generator of nvcc.
    LibNvvm,
}

/// A `CUDA_OXIDE_PTX_COMPILER` value that names no compiler.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[error("invalid PTX compiler `{0}`: expected `llc` or `libnvvm`")]
pub struct PtxCompilerParseError(String);

/// cargo-oxide and the rustc codegen backend read `CUDA_OXIDE_PTX_COMPILER`
/// with this parser, so both see the same request.
impl FromStr for PtxCompiler {
    type Err = PtxCompilerParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "llc" => Ok(Self::Llc),
            "libnvvm" => Ok(Self::LibNvvm),
            _ => Err(PtxCompilerParseError(value.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_name_selects_its_compiler_and_other_names_are_refused() {
        assert_eq!("llc".parse(), Ok(PtxCompiler::Llc));
        assert_eq!("libnvvm".parse(), Ok(PtxCompiler::LibNvvm));
        assert_eq!(PtxCompiler::default(), PtxCompiler::Llc);
        for name in ["", "1", "LLC", "nvvm", "nvcc"] {
            let error = name.parse::<PtxCompiler>().unwrap_err().to_string();
            assert!(error.contains(&format!("`{name}`")), "{error}");
        }
    }
}
