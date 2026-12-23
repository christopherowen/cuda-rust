/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Finished cubins from the PTX that `llc` wrote.
//!
//! `CUDA_OXIDE_EMBED=cubin` runs `ptxas` after `llc` and embeds what it makes,
//! as nvcc does. The code generator stays the same, so the cubin has the code
//! that the driver would have made from the PTX with the same `ptxas`, and a
//! driver older than the PTX ISA version can load it. This is the difference
//! to `--materialize-cubin` (see `materialize`), which compiles NVVM IR with
//! libNVVM and nvJitLink.

use crate::device_codegen::{DeviceCodegenArtifact, DeviceCodegenArtifactKind};
use cuda_artifact_finalizer::{
    CudaArchParseError, DebugPolicy, DevicePayloads, DevicePayloadsParseError, FinalizationOptions,
    FinalizerError, FinalizerOutput, KernelResourceUsage, NamedInput, PtxAssembler,
    require_expected_kernels,
};
use reserved_oxide_symbols::{EMBED_ENV, MATERIALIZE_CUBIN_ENV};
use thiserror::Error;

/// Reasons why a bundle can't hold the payloads that `CUDA_OXIDE_EMBED` names.
#[derive(Debug, Error)]
pub(crate) enum EmbedError {
    #[error("{EMBED_ENV}: {0}")]
    InvalidPayloads(#[from] DevicePayloadsParseError),

    #[error("{EMBED_ENV} is not valid Unicode")]
    NonUnicodePayloads,

    #[error(
        "{EMBED_ENV} asks for a cubin from ptxas and `--materialize-cubin` ({MATERIALIZE_CUBIN_ENV}) for one from libNVVM; choose one"
    )]
    TwoCubinProducers,

    #[error(
        "{EMBED_ENV}=cubin leaves no PTX for the generic #[cuda_module] loader, which merges the PTX of all bundles at run time; use {EMBED_ENV}=cubin+ptx"
    )]
    RequiresPtxBundleMerge,

    #[error("{EMBED_ENV} asks for {wanted}, but this crate was compiled to {found} and not to PTX")]
    NotPtx {
        wanted: &'static str,
        found: &'static str,
    },

    #[error(transparent)]
    InvalidTarget(#[from] CudaArchParseError),

    #[error("ptxas ({ptxas}) made no cubin from {ptx}: {source}")]
    Assembly {
        ptxas: String,
        ptx: String,
        #[source]
        source: FinalizerError,
    },

    #[error(transparent)]
    Finalizer(#[from] FinalizerError),
}

/// A cubin for the bundle, and what `ptxas` said about it.
pub(crate) struct AssembledCubin {
    pub(crate) artifact: DeviceCodegenArtifact,
    pub(crate) resource_usage: Vec<KernelResourceUsage>,
    pub(crate) warnings: Vec<String>,
}

/// Read `CUDA_OXIDE_EMBED`. Unset means PTX.
pub(crate) fn payloads_from_env() -> Result<DevicePayloads, EmbedError> {
    parse_payloads(std::env::var(EMBED_ENV))
}

fn parse_payloads(value: Result<String, std::env::VarError>) -> Result<DevicePayloads, EmbedError> {
    match value {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(DevicePayloads::default()),
        Err(std::env::VarError::NotUnicode(_)) => Err(EmbedError::NonUnicodePayloads),
    }
}

/// Refuse, before any code is generated, what the loader could not use.
pub(crate) fn validate_collection(
    payloads: DevicePayloads,
    materializes: bool,
    requires_ptx_bundle_merge: bool,
) -> Result<(), EmbedError> {
    if payloads.has_cubin() && materializes {
        return Err(EmbedError::TwoCubinProducers);
    }
    if payloads == DevicePayloads::Cubin && requires_ptx_bundle_merge {
        return Err(EmbedError::RequiresPtxBundleMerge);
    }
    Ok(())
}

/// Assemble the PTX in `artifact` for `target`, or return `None` when the
/// bundle takes `artifact` as it is.
pub(crate) fn assemble(
    payloads: DevicePayloads,
    artifact: &DeviceCodegenArtifact,
    target: &str,
    allow_fma_contraction: bool,
    debug_policy: DebugPolicy,
    expected_kernels: &[&str],
) -> Result<Option<AssembledCubin>, EmbedError> {
    if !needs_ptxas(payloads, artifact.kind)? {
        return Ok(None);
    }
    let assembler = PtxAssembler::discover()?;
    let options = FinalizationOptions::new(target.parse()?)
        .with_fma_contraction(allow_fma_contraction)
        .with_debug_policy(debug_policy);
    assemble_with(&assembler, artifact, &options, expected_kernels).map(Some)
}

fn needs_ptxas(
    payloads: DevicePayloads,
    kind: DeviceCodegenArtifactKind,
) -> Result<bool, EmbedError> {
    let (found, wanted) = match (kind, payloads) {
        (_, DevicePayloads::Ptx) => return Ok(false),
        (DeviceCodegenArtifactKind::Ptx, _) => return Ok(true),
        // The CUTLASS backend ends with a cubin of its own.
        (DeviceCodegenArtifactKind::Cubin, DevicePayloads::Cubin) => return Ok(false),
        (DeviceCodegenArtifactKind::Cubin, _) => ("a cubin", "its PTX beside the cubin"),
        (DeviceCodegenArtifactKind::NvvmIr, _) => ("NVVM IR", "a cubin from ptxas"),
        (DeviceCodegenArtifactKind::Ltoir, _) => ("LTOIR", "a cubin from ptxas"),
    };
    Err(EmbedError::NotPtx { wanted, found })
}

fn assemble_with(
    assembler: &PtxAssembler,
    artifact: &DeviceCodegenArtifact,
    options: &FinalizationOptions,
    expected_kernels: &[&str],
) -> Result<AssembledCubin, EmbedError> {
    let report = assembler
        .assemble_ptx_with_report(NamedInput::new(&artifact.name, &artifact.bytes), options)
        .and_then(|report| {
            require_expected_kernels(&report.image, FinalizerOutput::Cubin, expected_kernels)?;
            Ok(report)
        })
        .map_err(|source| EmbedError::Assembly {
            ptxas: assembler.ptxas_path().display().to_string(),
            ptx: artifact.name.clone(),
            source,
        })?;
    let warnings = report
        .info_log
        .iter()
        .flat_map(|log| log.lines())
        .filter(|line| line.starts_with("ptxas warning"))
        .map(str::to_string)
        .collect();
    let stem = artifact.name.strip_suffix(".ptx").unwrap_or(&artifact.name);
    Ok(AssembledCubin {
        artifact: DeviceCodegenArtifact {
            kind: DeviceCodegenArtifactKind::Cubin,
            name: format!("{stem}.cubin"),
            bytes: report.image,
        },
        resource_usage: report.resource_usage,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env::VarError;

    #[test]
    fn unset_means_ptx_and_a_wrong_value_names_the_variable() {
        assert_eq!(
            parse_payloads(Err(VarError::NotPresent)).unwrap(),
            DevicePayloads::Ptx
        );
        assert_eq!(
            parse_payloads(Ok("cubin+ptx".to_string())).unwrap(),
            DevicePayloads::CubinAndPtx
        );
        let error = parse_payloads(Ok("yes".to_string()))
            .unwrap_err()
            .to_string();
        assert!(
            error.starts_with("CUDA_OXIDE_EMBED: invalid device payload `yes`"),
            "{error}"
        );
        assert!(matches!(
            parse_payloads(Err(VarError::NotUnicode("x".into()))),
            Err(EmbedError::NonUnicodePayloads)
        ));
    }

    #[test]
    fn requests_that_the_loader_could_not_use_are_refused() {
        use DevicePayloads::{Cubin, CubinAndPtx, Ptx};
        assert!(matches!(
            validate_collection(Cubin, true, false),
            Err(EmbedError::TwoCubinProducers)
        ));
        assert!(matches!(
            validate_collection(CubinAndPtx, true, false),
            Err(EmbedError::TwoCubinProducers)
        ));
        assert!(matches!(
            validate_collection(Cubin, false, true),
            Err(EmbedError::RequiresPtxBundleMerge)
        ));
        assert!(validate_collection(CubinAndPtx, false, true).is_ok());
        assert!(validate_collection(Cubin, false, false).is_ok());
        assert!(validate_collection(Ptx, true, true).is_ok());
    }

    /// `scripts/check-embedded-cubin.sh` has the case where ptxas succeeds.
    #[cfg(unix)]
    #[test]
    fn a_refusal_names_the_tool_the_file_and_the_kernel() {
        use std::os::unix::fs::PermissionsExt;

        let directory =
            std::env::temp_dir().join(format!("cuda-oxide-embed-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let ptxas = directory.join("ptxas");
        std::fs::write(
            &ptxas,
            "#!/bin/sh\n\
             [ \"$1\" = --version ] && echo 'NVIDIA (R) Ptx optimizing assembler' && exit 0\n\
             for input; do :; done\n\
             echo \"ptxas $input, line 3; error   : Unknown modifier '.x'\" >&2\n\
             exit 255\n",
        )
        .unwrap();
        std::fs::set_permissions(&ptxas, std::fs::Permissions::from_mode(0o755)).unwrap();
        let assembler = PtxAssembler::discover_with(|name| {
            (name == "CUDA_OXIDE_PTXAS").then(|| ptxas.clone().into_os_string())
        })
        .unwrap();
        let artifact = DeviceCodegenArtifact {
            kind: DeviceCodegenArtifactKind::Ptx,
            name: "demo.ptx".to_string(),
            bytes: b".visible .entry scale()\n{\n\tadd.x %r1;\n}\n".to_vec(),
        };
        let options = FinalizationOptions::new("sm_121a".parse().unwrap());
        let error = assemble_with(&assembler, &artifact, &options, &["scale"])
            .err()
            .expect("the stand-in refuses every module")
            .to_string();
        std::fs::remove_dir_all(&directory).unwrap();
        assert_eq!(
            error,
            format!(
                "ptxas ({}) made no cubin from demo.ptx: ptxas failed with exit status: 255: \
                 ptxas demo.ptx, line 3; error   : Unknown modifier '.x'\n    \
                 in kernel `scale`: add.x %r1;\n",
                ptxas.display()
            )
        );
    }

    #[test]
    fn only_ptx_goes_to_ptxas() {
        use DeviceCodegenArtifactKind as Kind;
        use DevicePayloads::{Cubin, CubinAndPtx, Ptx};
        for kind in [Kind::Ptx, Kind::NvvmIr, Kind::Ltoir, Kind::Cubin] {
            assert!(!needs_ptxas(Ptx, kind).unwrap());
        }
        assert!(needs_ptxas(Cubin, Kind::Ptx).unwrap());
        assert!(needs_ptxas(CubinAndPtx, Kind::Ptx).unwrap());
        assert!(!needs_ptxas(Cubin, Kind::Cubin).unwrap());
        for (payloads, kind, text) in [
            (Cubin, Kind::NvvmIr, "compiled to NVVM IR and not to PTX"),
            (Cubin, Kind::Ltoir, "compiled to LTOIR and not to PTX"),
            (CubinAndPtx, Kind::Cubin, "its PTX beside the cubin"),
        ] {
            let error = needs_ptxas(payloads, kind).unwrap_err().to_string();
            assert!(error.contains(text), "{error}");
        }
    }
}
