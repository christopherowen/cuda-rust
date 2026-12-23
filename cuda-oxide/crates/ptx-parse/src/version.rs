/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use std::fmt;
use std::str::FromStr;

/// The PTX ISA version that a `.version` directive states, as `9.2`.
///
/// Versions are ordered as the PTX ISA orders them. Any `major.minor` pair is
/// accepted: like the rest of this crate, the type doesn't know which versions
/// a toolkit supports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PtxVersion {
    major: u16,
    minor: u16,
}

impl PtxVersion {
    pub const fn new(major: u16, minor: u16) -> Self {
        Self { major, minor }
    }

    pub const fn major(self) -> u16 {
        self.major
    }

    pub const fn minor(self) -> u16 {
        self.minor
    }
}

impl fmt::Display for PtxVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// The input isn't `<major>.<minor>` in decimal digits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxVersionParseError {
    input: String,
}

impl fmt::Display for PtxVersionParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "invalid PTX version `{}`: expected <major>.<minor>, such as 9.2",
            self.input
        )
    }
}

impl std::error::Error for PtxVersionParseError {}

impl FromStr for PtxVersion {
    type Err = PtxVersionParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        // `u16::from_str` alone would take a sign.
        let number = |digits: &str| {
            digits
                .bytes()
                .all(|byte| byte.is_ascii_digit())
                .then(|| digits.parse().ok())
                .flatten()
        };
        value
            .split_once('.')
            .and_then(|(major, minor)| Some(Self::new(number(major)?, number(minor)?)))
            .ok_or_else(|| PtxVersionParseError {
                input: value.to_string(),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_round_trip_and_follow_the_isa_order() {
        let versions = ["7.8", "8.0", "8.8", "9.0", "9.2", "9.10", "10.0"];
        for (index, text) in versions.iter().enumerate() {
            let version: PtxVersion = text.parse().unwrap();
            assert_eq!(version.to_string(), *text);
            for later in &versions[index + 1..] {
                assert!(version < later.parse().unwrap(), "{text} < {later}");
            }
        }
        assert_eq!("9.2".parse(), Ok(PtxVersion::new(9, 2)));
    }

    #[test]
    fn other_spellings_are_refused_with_the_input() {
        for text in [
            "", ".", "9", "92", "9.", ".2", "9.2.1", "+9.2", "9.-2", " 9.2", "9.2 ", "ptx92",
            "9,2", "9.70000",
        ] {
            let error = text.parse::<PtxVersion>().unwrap_err().to_string();
            assert!(error.contains(&format!("`{text}`")), "{error}");
        }
    }
}
