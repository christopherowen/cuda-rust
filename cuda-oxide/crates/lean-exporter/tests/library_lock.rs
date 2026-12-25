/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Cargo starts one compiler process for each crate with kernels, and in a
//! fresh checkout all of them find the Lean library missing.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::process::Command;
use std::{env, fs};

const PACKAGE_ENV: &str = "LEAN_LIBRARY_LOCK_TEST_PACKAGE";

/// Stands in for `lake`, and fails if two of it run in one package.
const LAKE: &str = "#!/bin/sh
mkdir building || exit 1
sleep 0.3
mkdir -p .lake/build/lib/lean
: > .lake/build/lib/lean/CudaOxide.olean
echo built >> builds
rmdir building
";

#[test]
fn processes_build_the_library_one_after_the_other() {
    // As one of the processes below.
    if let Some(package) = env::var_os(PACKAGE_ENV) {
        lean_exporter::runner::ensure_lean_library_built(package.as_ref()).unwrap();
        return;
    }
    let root = env::temp_dir().join(format!("lean-library-lock-{}", std::process::id()));
    let (tools, package) = (root.join("tools"), root.join("package"));
    fs::create_dir_all(&tools).unwrap();
    fs::create_dir_all(&package).unwrap();
    fs::write(package.join("lakefile.toml"), "").unwrap();
    fs::write(tools.join("lake"), LAKE).unwrap();
    fs::set_permissions(tools.join("lake"), fs::Permissions::from_mode(0o755)).unwrap();
    let path = env::join_paths(
        std::iter::once(tools).chain(env::split_paths(&env::var_os("PATH").unwrap_or_default())),
    )
    .unwrap();

    let started: Vec<_> = (0..6)
        .map(|_| {
            Command::new(env::current_exe().unwrap())
                .args(["--exact", "processes_build_the_library_one_after_the_other"])
                .env(PACKAGE_ENV, &package)
                .env("PATH", &path)
                .spawn()
                .unwrap()
        })
        .collect();
    for mut process in started {
        assert!(process.wait().unwrap().success());
    }
    let builds = fs::read_to_string(package.join("builds")).unwrap();
    fs::remove_dir_all(root).unwrap();
    assert_eq!(builds, "built\n", "the others find it done");
}
