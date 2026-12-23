/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use std::str::FromStr;
use thiserror::Error;

/// What a crate's bundle holds for device code that `llc` wrote as PTX.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum DevicePayloads {
    /// The PTX. The driver compiles it when the program loads the module.
    #[default]
    Ptx,
    /// The cubin that `ptxas` made from the PTX during the build.
    Cubin,
    /// The cubin, which is what gets loaded, and the PTX beside it.
    CubinAndPtx,
}

impl DevicePayloads {
    /// Whether the build runs `ptxas`.
    #[must_use]
    pub fn has_cubin(self) -> bool {
        matches!(self, Self::Cubin | Self::CubinAndPtx)
    }

    /// Whether the PTX is in the bundle.
    #[must_use]
    pub fn has_ptx(self) -> bool {
        matches!(self, Self::Ptx | Self::CubinAndPtx)
    }
}

/// A `CUDA_OXIDE_EMBED` value that names no payload.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[error("invalid device payload `{0}`: expected `ptx`, `cubin` or `cubin+ptx`")]
pub struct DevicePayloadsParseError(String);

/// cargo-oxide and the rustc codegen backend read `CUDA_OXIDE_EMBED` with this
/// parser, so both see the same request.
impl FromStr for DevicePayloads {
    type Err = DevicePayloadsParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "ptx" => Ok(Self::Ptx),
            "cubin" => Ok(Self::Cubin),
            "cubin+ptx" => Ok(Self::CubinAndPtx),
            _ => Err(DevicePayloadsParseError(value.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_name_selects_its_payloads_and_other_names_are_refused() {
        for (name, cubin, ptx) in [
            ("ptx", false, true),
            ("cubin", true, false),
            ("cubin+ptx", true, true),
        ] {
            let payloads: DevicePayloads = name.parse().unwrap();
            assert_eq!((payloads.has_cubin(), payloads.has_ptx()), (cubin, ptx));
        }
        assert_eq!(DevicePayloads::default(), DevicePayloads::Ptx);
        for name in ["", "1", "Cubin", "ptx+cubin", "elf"] {
            let error = name.parse::<DevicePayloads>().unwrap_err().to_string();
            assert!(error.contains(&format!("`{name}`")), "{error}");
        }
    }
}
