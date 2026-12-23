/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use dialect_nvvm::ops as nvvm;
use llvm_export::ops as llvm;
use pliron::builtin::op_interfaces::{CallOpCallable, CallOpInterface, SymbolOpInterface};
use pliron::common_traits::Verify;
use pliron::context::Context;
use pliron::linked_list::ContainsLinkedList;
use pliron::op::Op;
use pliron::operation::Operation;

use crate::common::{append_return, build_test_kernel, lowered_kernel_body, make_test_ctx};

#[test]
fn test_packed_atomic_add_lowers_to_exact_side_effecting_ptx() -> Result<(), anyhow::Error> {
    use dialect_mir::types::MirPtrType;
    use pliron::builtin::types::{IntegerType, Signedness};

    let mut ctx = make_test_ctx();
    let u32_ty = IntegerType::get(&ctx, 32, Signedness::Unsigned);
    let ptr_ty = MirPtrType::get_generic(&mut ctx, u32_ty.into(), true);
    let (module_ptr, entry) = build_test_kernel(&mut ctx, vec![ptr_ty.into(), u32_ty.into()]);
    let address = entry.deref(&ctx).get_argument(0);
    let addend = entry.deref(&ctx).get_argument(1);

    for op_info in [
        nvvm::NvvmAtomAddF16x2Op::get_concrete_op_info(),
        nvvm::NvvmAtomAddBf16x2Op::get_concrete_op_info(),
    ] {
        Operation::new(
            &mut ctx,
            op_info,
            vec![u32_ty.into()],
            vec![address, addend],
            vec![],
            0,
        )
        .insert_at_back(entry, &ctx);
    }
    for format in [
        nvvm::PackedAtomicFormatAttr::F16x2,
        nvvm::PackedAtomicFormatAttr::Bf16x2,
    ] {
        nvvm::PackedAtomicAddOp::build(&mut ctx, address, addend, format)
            .insert_at_back(entry, &ctx);
    }
    append_return(&mut ctx, entry);

    mir_lower::lower_mir_to_llvm(&mut ctx, module_ptr)
        .map_err(|error| anyhow::anyhow!("{error}"))?;

    let expected = [
        "atom.global.add.noftz.f16x2 $0, [$1], $2;",
        "atom.global.add.noftz.bf16x2 $0, [$1], $2;",
    ];
    let module_region = module_ptr.deref(&ctx).get_region(0);
    let module_block = module_region.deref(&ctx).iter(&ctx).next().unwrap();
    let mut lowered = Vec::new();

    for op in module_block.deref(&ctx).iter(&ctx) {
        let Some(function) = Operation::get_op::<llvm::FuncOp>(op, &ctx) else {
            continue;
        };
        if function.get_symbol_name(&ctx).to_string() != "kernel_func" {
            continue;
        }
        let body = function.get_operation().deref(&ctx).get_region(0);
        for block in body.deref(&ctx).iter(&ctx) {
            for body_op in block.deref(&ctx).iter(&ctx) {
                let Some(asm) = Operation::get_op::<llvm::InlineAsmOp>(body_op, &ctx) else {
                    continue;
                };
                let template = asm
                    .get_attr_llvm_inline_asm_template(&ctx)
                    .map(|value| String::from((*value).clone()))
                    .unwrap_or_default();
                assert!(
                    !template.contains("atom.cas"),
                    "packed atomic exact-native lowering must not use a CAS loop: {template}"
                );
                if !template.starts_with("atom.global.add.noftz.") {
                    continue;
                }
                lowered.push((
                    template,
                    asm.get_attr_llvm_inline_asm_constraints(&ctx)
                        .map(|value| String::from((*value).clone()))
                        .unwrap_or_default(),
                    llvm::asm_kind(&ctx, &asm),
                    body_op.deref(&ctx).get_num_operands(),
                    body_op.deref(&ctx).get_num_results(),
                ));
            }
        }
    }

    assert_eq!(lowered.len(), expected.len() * 2);
    for instruction in expected {
        let matches: Vec<_> = lowered
            .iter()
            .filter(|(template, _, _, _, _)| template == instruction)
            .collect();
        assert_eq!(
            matches.len(),
            2,
            "legacy and generated paths must have exact PTX parity for {instruction}"
        );
        for (_, constraints, kind, operands, results) in matches {
            assert_eq!(constraints, "=r,l,r,~{memory}");
            assert_eq!(*kind, llvm::AsmKind::SideEffect);
            assert_eq!(*operands, 2);
            assert_eq!(*results, 1);
        }
    }

    Ok(())
}

#[test]
fn test_generated_packed_atomic_add_libnvvm_route_is_exact() -> Result<(), anyhow::Error> {
    use dialect_mir::types::MirPtrType;
    use pliron::builtin::types::{IntegerType, Signedness};

    let mut ctx = make_test_ctx();
    let u32_ty = IntegerType::get(&ctx, 32, Signedness::Unsigned);
    let ptr_ty = MirPtrType::get_generic(&mut ctx, u32_ty.into(), true);
    let (module_ptr, entry) = build_test_kernel(&mut ctx, vec![ptr_ty.into(), u32_ty.into()]);
    let address = entry.deref(&ctx).get_argument(0);
    let addend = entry.deref(&ctx).get_argument(1);
    for format in [
        nvvm::PackedAtomicFormatAttr::F16x2,
        nvvm::PackedAtomicFormatAttr::Bf16x2,
    ] {
        nvvm::PackedAtomicAddOp::build(&mut ctx, address, addend, format)
            .insert_at_back(entry, &ctx);
    }
    append_return(&mut ctx, entry);

    mir_lower::lower_mir_to_llvm_with_options(
        &mut ctx,
        module_ptr,
        mir_lower::LoweringOptions {
            intrinsic_backend: mir_lower::IntrinsicBackend::LibNvvm,
            ..Default::default()
        },
    )
    .map_err(|error| anyhow::anyhow!("{error}"))?;

    let lowered = lowered_kernel_body(&ctx, module_ptr)
        .into_iter()
        .filter_map(|op| {
            let asm = Operation::get_op::<llvm::InlineAsmOp>(op, &ctx)?;
            let template = asm
                .get_attr_llvm_inline_asm_template(&ctx)
                .map(|value| String::from((*value).clone()))?;
            template.starts_with("atom.global.add.noftz.").then(|| {
                (
                    template,
                    asm.get_attr_llvm_inline_asm_constraints(&ctx)
                        .map(|value| String::from((*value).clone())),
                    llvm::asm_kind(&ctx, &asm),
                )
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(lowered.len(), 2);
    assert!(
        lowered
            .iter()
            .any(|(template, _, _)| { template == "atom.global.add.noftz.f16x2 $0, [$1], $2;" })
    );
    assert!(
        lowered
            .iter()
            .any(|(template, _, _)| { template == "atom.global.add.noftz.bf16x2 $0, [$1], $2;" })
    );
    for (_, constraints, kind) in lowered {
        assert_eq!(constraints.as_deref(), Some("=r,l,r,~{memory}"));
        assert_eq!(kind, llvm::AsmKind::SideEffect);
    }
    Ok(())
}

/// Scoped atomic loads and stores must lower to inline PTX, not to
/// `load atomic` / `store atomic`.
///
/// libNVVM rejects the IR-level form outright ("Atomic loads/stores are not
/// supported"), so lowering to `llvm::AtomicLoadOp` / `llvm::AtomicStoreOp`
/// produced modules that no `--materialize-cubin` build could consume, making
/// every `DeviceAtomic*::load` and `::store` call a build failure. The PTX
/// instructions themselves have existed since sm_70, so the ops lower through
/// inline assembly instead.
///
/// This asserts the exact template, constraints and asm kind, because all
/// three are load-bearing: the scope qualifier is the whole point of the
/// feature, the constraint register class must match the operand width, and
/// `SideEffect` plus the memory clobber is what stops a publication spin being
/// hoisted out of its loop.
#[test]
fn test_scoped_atomic_load_store_lower_to_inline_ptx() -> Result<(), anyhow::Error> {
    use dialect_mir::types::MirPtrType;
    use dialect_nvvm::ops::atomic::{
        AtomicOrdering, AtomicScope, NvvmAtomicLoadOp, NvvmAtomicStoreOp,
    };
    use pliron::builtin::types::{IntegerType, Signedness};

    let mut ctx = make_test_ctx();
    let u32_ty = IntegerType::get(&ctx, 32, Signedness::Unsigned);
    let u64_ty = IntegerType::get(&ctx, 64, Signedness::Unsigned);
    let ptr_ty = MirPtrType::get_global(&mut ctx, u32_ty.into(), true);
    let (module_ptr, entry) =
        build_test_kernel(&mut ctx, vec![ptr_ty.into(), u32_ty.into(), u64_ty.into()]);
    let address = entry.deref(&ctx).get_argument(0);
    let val32 = entry.deref(&ctx).get_argument(1);
    let val64 = entry.deref(&ctx).get_argument(2);

    // One per scope, so a regression that hardcodes a scope is caught rather
    // than passing on the Device case alone.
    NvvmAtomicLoadOp::build(
        &mut ctx,
        address,
        u32_ty.into(),
        AtomicOrdering::Relaxed,
        AtomicScope::Device,
    )
    .get_operation()
    .insert_at_back(entry, &ctx);
    NvvmAtomicLoadOp::build(
        &mut ctx,
        address,
        u32_ty.into(),
        AtomicOrdering::Acquire,
        AtomicScope::Block,
    )
    .get_operation()
    .insert_at_back(entry, &ctx);
    NvvmAtomicLoadOp::build(
        &mut ctx,
        address,
        u64_ty.into(),
        AtomicOrdering::Relaxed,
        AtomicScope::System,
    )
    .get_operation()
    .insert_at_back(entry, &ctx);
    NvvmAtomicStoreOp::build(
        &mut ctx,
        val32,
        address,
        AtomicOrdering::Release,
        AtomicScope::Device,
    )
    .get_operation()
    .insert_at_back(entry, &ctx);
    NvvmAtomicStoreOp::build(
        &mut ctx,
        val64,
        address,
        AtomicOrdering::Relaxed,
        AtomicScope::Device,
    )
    .get_operation()
    .insert_at_back(entry, &ctx);
    append_return(&mut ctx, entry);

    mir_lower::lower_mir_to_llvm(&mut ctx, module_ptr)
        .map_err(|error| anyhow::anyhow!("{error}"))?;

    let mut lowered = Vec::new();
    let module_region = module_ptr.deref(&ctx).get_region(0);
    let module_block = module_region.deref(&ctx).iter(&ctx).next().unwrap();
    for op in module_block.deref(&ctx).iter(&ctx) {
        let Some(function) = Operation::get_op::<llvm::FuncOp>(op, &ctx) else {
            continue;
        };
        if function.get_symbol_name(&ctx).to_string() != "kernel_func" {
            continue;
        }
        let body = function.get_operation().deref(&ctx).get_region(0);
        for block in body.deref(&ctx).iter(&ctx) {
            for body_op in block.deref(&ctx).iter(&ctx) {
                // The IR-level forms are what libNVVM rejects; neither may survive.
                assert!(
                    Operation::get_op::<llvm::AtomicLoadOp>(body_op, &ctx).is_none(),
                    "scoped atomic load must not lower to `load atomic`: libNVVM rejects it"
                );
                assert!(
                    Operation::get_op::<llvm::AtomicStoreOp>(body_op, &ctx).is_none(),
                    "scoped atomic store must not lower to `store atomic`: libNVVM rejects it"
                );
                let Some(asm) = Operation::get_op::<llvm::InlineAsmOp>(body_op, &ctx) else {
                    continue;
                };
                let template = asm
                    .get_attr_llvm_inline_asm_template(&ctx)
                    .map(|value| String::from((*value).clone()))
                    .unwrap_or_default();
                if !template.starts_with("ld.") && !template.starts_with("st.") {
                    continue;
                }
                lowered.push((
                    template,
                    asm.get_attr_llvm_inline_asm_constraints(&ctx)
                        .map(|value| String::from((*value).clone()))
                        .unwrap_or_default(),
                    llvm::asm_kind(&ctx, &asm),
                ));
            }
        }
    }

    // Every access keeps the `~{memory}` clobber, Relaxed included. Without
    // it LLVM may move plain loads and stores of the same address across the
    // asm, breaking the single-thread coherence Rust still guarantees for
    // Relaxed atomics; libcu++ keeps the clobber on its relaxed accesses too.
    let expected = [
        ("ld.relaxed.gpu.b32 $0, [$1];", "=r,l,~{memory}"),
        ("ld.acquire.cta.b32 $0, [$1];", "=r,l,~{memory}"),
        ("ld.relaxed.sys.b64 $0, [$1];", "=l,l,~{memory}"),
        ("st.release.gpu.b32 [$0], $1;", "l,r,~{memory}"),
        ("st.relaxed.gpu.b64 [$0], $1;", "l,l,~{memory}"),
    ];
    assert_eq!(
        lowered.len(),
        expected.len(),
        "expected one inline-asm op per scoped atomic load/store, got {lowered:?}"
    );
    for (template, constraints) in expected {
        let found = lowered
            .iter()
            .find(|(t, _, _)| t == template)
            .unwrap_or_else(|| panic!("missing lowering for {template}; got {lowered:?}"));
        assert_eq!(found.1, constraints, "constraints for {template}");
        // Not Convergent: these are per-thread accesses, not warp-synchronous.
        // SideEffect with the memory clobber is what keeps a spin re-reading.
        assert_eq!(
            found.2,
            llvm::AsmKind::SideEffect,
            "asm kind for {template}"
        );
    }
    Ok(())
}

#[test]
fn test_pointer_atomic_load_store_use_b64_pointer_registers() -> Result<(), anyhow::Error> {
    use dialect_mir::types::MirPtrType;
    use dialect_nvvm::ops::atomic::{
        AtomicOrdering, AtomicScope, NvvmAtomicLoadOp, NvvmAtomicStoreOp,
    };
    use pliron::builtin::types::{IntegerType, Signedness};

    let mut ctx = make_test_ctx();
    let u64_ty = IntegerType::get(&ctx, 64, Signedness::Unsigned);

    // Atomic value type: *mut u64.
    let value_ptr_ty: pliron::r#type::TypeHandle =
        MirPtrType::get_generic(&mut ctx, u64_ty.into(), true).into();

    // Atomic storage type: *mut (*mut u64).
    let address_ty: pliron::r#type::TypeHandle =
        MirPtrType::get_global(&mut ctx, value_ptr_ty, true).into();

    let (module_ptr, entry) = build_test_kernel(&mut ctx, vec![address_ty, value_ptr_ty]);
    let address = entry.deref(&ctx).get_argument(0);
    let pointer_value = entry.deref(&ctx).get_argument(1);

    NvvmAtomicLoadOp::build(
        &mut ctx,
        address,
        value_ptr_ty,
        AtomicOrdering::Relaxed,
        AtomicScope::System,
    )
    .get_operation()
    .insert_at_back(entry, &ctx);

    NvvmAtomicStoreOp::build(
        &mut ctx,
        pointer_value,
        address,
        AtomicOrdering::Relaxed,
        AtomicScope::System,
    )
    .get_operation()
    .insert_at_back(entry, &ctx);

    append_return(&mut ctx, entry);

    mir_lower::lower_mir_to_llvm(&mut ctx, module_ptr)
        .map_err(|error| anyhow::anyhow!("{error}"))?;

    let mut lowered = Vec::new();

    for op in lowered_kernel_body(&ctx, module_ptr) {
        let Some(asm) = Operation::get_op::<llvm::InlineAsmOp>(op, &ctx) else {
            continue;
        };

        let template = asm
            .get_attr_llvm_inline_asm_template(&ctx)
            .map(|value| String::from((*value).clone()))
            .unwrap_or_default();

        if !template.starts_with("ld.") && !template.starts_with("st.") {
            continue;
        }

        let constraints = asm
            .get_attr_llvm_inline_asm_constraints(&ctx)
            .map(|value| String::from((*value).clone()))
            .unwrap_or_default();

        lowered.push((template, constraints));
    }

    assert_eq!(
        lowered,
        vec![
            (
                "ld.relaxed.sys.b64 $0, [$1];".to_string(),
                "=l,l,~{memory}".to_string(),
            ),
            (
                "st.relaxed.sys.b64 [$0], $1;".to_string(),
                "l,l,~{memory}".to_string(),
            ),
        ]
    );

    Ok(())
}

#[test]
fn test_pointer_atomic_load_rejects_shared_value_pointer() -> Result<(), anyhow::Error> {
    use dialect_mir::types::MirPtrType;
    use dialect_nvvm::ops::atomic::{AtomicOrdering, AtomicScope, NvvmAtomicLoadOp};
    use pliron::builtin::types::{IntegerType, Signedness};

    let mut ctx = make_test_ctx();
    let u64_ty = IntegerType::get(&ctx, 64, Signedness::Unsigned);

    let shared_value_ptr_ty: pliron::r#type::TypeHandle =
        MirPtrType::get_shared(&mut ctx, u64_ty.into(), true).into();

    let address_ty: pliron::r#type::TypeHandle =
        MirPtrType::get_generic(&mut ctx, shared_value_ptr_ty, true).into();

    let (module_ptr, entry) = build_test_kernel(&mut ctx, vec![address_ty]);
    let address = entry.deref(&ctx).get_argument(0);

    NvvmAtomicLoadOp::build(
        &mut ctx,
        address,
        shared_value_ptr_ty,
        AtomicOrdering::Relaxed,
        AtomicScope::System,
    )
    .get_operation()
    .insert_at_back(entry, &ctx);

    append_return(&mut ctx, entry);

    let error = mir_lower::lower_mir_to_llvm(&mut ctx, module_ptr)
        .expect_err("shared pointer atomic values must fail closed")
        .to_string();

    assert!(
        error.contains("nvvm.atomic_load has an unsupported value type"),
        "unexpected error: {error}",
    );

    Ok(())
}

/// Orderings a PTX load or store cannot carry must be rejected, not silently
/// weakened.
///
/// Acquire is load-only, Release is store-only, and AcqRel makes no sense on
/// a single access. Approximating any of them with `relaxed` would be a
/// correctness bug that no runtime test would catch, because the wrong answer
/// only appears under contention on hardware that reorders.
#[test]
fn test_scoped_atomic_rejects_inexpressible_orderings() -> Result<(), anyhow::Error> {
    use dialect_mir::types::MirPtrType;
    use dialect_nvvm::ops::atomic::{
        AtomicOrdering, AtomicScope, NvvmAtomicLoadOp, NvvmAtomicStoreOp,
    };
    use pliron::builtin::types::{IntegerType, Signedness};

    for (is_load, ordering) in [
        (true, AtomicOrdering::Release), // release is store-only
        (true, AtomicOrdering::AcqRel),
        (false, AtomicOrdering::Acquire), // acquire is load-only
        (false, AtomicOrdering::AcqRel),
    ] {
        let mut ctx = make_test_ctx();
        let u32_ty = IntegerType::get(&ctx, 32, Signedness::Unsigned);
        let ptr_ty = MirPtrType::get_generic(&mut ctx, u32_ty.into(), true);
        let (module_ptr, entry) = build_test_kernel(&mut ctx, vec![ptr_ty.into(), u32_ty.into()]);
        let address = entry.deref(&ctx).get_argument(0);
        let val = entry.deref(&ctx).get_argument(1);

        if is_load {
            NvvmAtomicLoadOp::build(
                &mut ctx,
                address,
                u32_ty.into(),
                ordering.clone(),
                AtomicScope::Device,
            )
            .get_operation()
            .insert_at_back(entry, &ctx);
        } else {
            NvvmAtomicStoreOp::build(
                &mut ctx,
                val,
                address,
                ordering.clone(),
                AtomicScope::Device,
            )
            .get_operation()
            .insert_at_back(entry, &ctx);
        }
        append_return(&mut ctx, entry);

        let result = mir_lower::lower_mir_to_llvm(&mut ctx, module_ptr);
        assert!(
            result.is_err(),
            "{} with {ordering:?} ordering must be rejected, not approximated",
            if is_load { "load" } else { "store" }
        );
    }
    Ok(())
}

/// SeqCst load and store lower to one asm op whose template fuses the
/// `fence.sc` with the access, at every scope.
///
/// PTX has no sequentially consistent load or store instruction. libcu++ maps
/// a SeqCst load to `fence.sc.{scope}` followed by an acquire load at the
/// same scope, and a SeqCst store to `fence.sc.{scope}` followed by a release
/// store. Fusing the fence into the same template keeps the pair inseparable.
#[test]
fn test_seqcst_atomic_load_store_fuse_fence_into_template() -> Result<(), anyhow::Error> {
    use dialect_mir::types::MirPtrType;
    use dialect_nvvm::ops::atomic::{
        AtomicOrdering, AtomicScope, NvvmAtomicLoadOp, NvvmAtomicStoreOp,
    };
    use pliron::builtin::types::{IntegerType, Signedness};

    for (scope, ptx) in [
        (AtomicScope::Device, "gpu"),
        (AtomicScope::Block, "cta"),
        (AtomicScope::System, "sys"),
    ] {
        let mut ctx = make_test_ctx();
        let u32_ty = IntegerType::get(&ctx, 32, Signedness::Unsigned);
        let ptr_ty = MirPtrType::get_global(&mut ctx, u32_ty.into(), true);
        let (module_ptr, entry) = build_test_kernel(&mut ctx, vec![ptr_ty.into(), u32_ty.into()]);
        let address = entry.deref(&ctx).get_argument(0);
        let val = entry.deref(&ctx).get_argument(1);

        NvvmAtomicLoadOp::build(
            &mut ctx,
            address,
            u32_ty.into(),
            AtomicOrdering::SeqCst,
            scope.clone(),
        )
        .get_operation()
        .insert_at_back(entry, &ctx);
        NvvmAtomicStoreOp::build(&mut ctx, val, address, AtomicOrdering::SeqCst, scope)
            .get_operation()
            .insert_at_back(entry, &ctx);
        append_return(&mut ctx, entry);

        mir_lower::lower_mir_to_llvm(&mut ctx, module_ptr)
            .map_err(|error| anyhow::anyhow!("{error}"))?;

        let mut lowered = Vec::new();
        for op in lowered_kernel_body(&ctx, module_ptr) {
            let Some(asm) = Operation::get_op::<llvm::InlineAsmOp>(op, &ctx) else {
                continue;
            };
            lowered.push((
                asm.get_attr_llvm_inline_asm_template(&ctx)
                    .map(|value| String::from((*value).clone()))
                    .unwrap_or_default(),
                asm.get_attr_llvm_inline_asm_constraints(&ctx)
                    .map(|value| String::from((*value).clone()))
                    .unwrap_or_default(),
            ));
        }
        let expected = vec![
            (
                format!("fence.sc.{ptx}; ld.acquire.{ptx}.b32 $0, [$1];"),
                "=r,l,~{memory}".to_string(),
            ),
            (
                format!("fence.sc.{ptx}; st.release.{ptx}.b32 [$0], $1;"),
                "l,r,~{memory}".to_string(),
            ),
        ];
        assert_eq!(lowered, expected, "SeqCst lowering at scope {ptx}");
    }
    Ok(())
}

/// Float atomic loads and stores travel through integer registers with an
/// LLVM-level bitcast on each side.
///
/// The register classes in the constraints are integer (`h`/`r`/`l`), so
/// handing llc a float-typed asm operand or result is a constraint mismatch.
/// The store bitcasts the float to the same-width integer before the asm; the
/// load returns the integer and bitcasts it back to the float type. The f16
/// case also covers the `b16`/`h` arm end to end, which is what makes
/// `DeviceAtomicF16::load`/`store` compile at all.
#[test]
fn test_float_atomic_load_store_bitcast_through_integer_registers() -> Result<(), anyhow::Error> {
    use dialect_mir::types::{MirFP16Type, MirPtrType};
    use dialect_nvvm::ops::atomic::{
        AtomicOrdering, AtomicScope, NvvmAtomicLoadOp, NvvmAtomicStoreOp,
    };
    use llvm_export::types as llvm_types;
    use pliron::builtin::types::{FP32Type, IntegerType};
    use pliron::r#type::Typed;

    let is_expected_float = |ctx: &Context, ty: pliron::r#type::TypeHandle, width: u32| -> bool {
        let ty_ref = ty.deref(ctx);
        match width {
            16 => ty_ref.is::<llvm_types::HalfType>(),
            32 => ty_ref.is::<FP32Type>(),
            _ => false,
        }
    };
    let integer_width_of = |ctx: &Context, ty: pliron::r#type::TypeHandle| -> Option<u32> {
        ty.deref(ctx)
            .downcast_ref::<IntegerType>()
            .map(IntegerType::width)
    };

    for (is_f16, ptx_ty, reg, width) in [(false, "b32", "r", 32u32), (true, "b16", "h", 16u32)] {
        let mut ctx = make_test_ctx();
        let elem_ty: pliron::r#type::TypeHandle = if is_f16 {
            MirFP16Type::get(&ctx).into()
        } else {
            FP32Type::get(&ctx).into()
        };
        let ptr_ty = MirPtrType::get_generic(&mut ctx, elem_ty, true);
        let (module_ptr, entry) = build_test_kernel(&mut ctx, vec![ptr_ty.into(), elem_ty]);
        let address = entry.deref(&ctx).get_argument(0);
        let val = entry.deref(&ctx).get_argument(1);

        NvvmAtomicLoadOp::build(
            &mut ctx,
            address,
            elem_ty,
            AtomicOrdering::Relaxed,
            AtomicScope::Device,
        )
        .get_operation()
        .insert_at_back(entry, &ctx);
        NvvmAtomicStoreOp::build(
            &mut ctx,
            val,
            address,
            AtomicOrdering::Relaxed,
            AtomicScope::Device,
        )
        .get_operation()
        .insert_at_back(entry, &ctx);
        append_return(&mut ctx, entry);

        mir_lower::lower_mir_to_llvm(&mut ctx, module_ptr)
            .map_err(|error| anyhow::anyhow!("{error}"))?;

        let mut ld_asm = None;
        let mut st_asm = None;
        let mut bitcasts = Vec::new();
        for op in lowered_kernel_body(&ctx, module_ptr) {
            if let Some(asm) = Operation::get_op::<llvm::InlineAsmOp>(op, &ctx) {
                let template = asm
                    .get_attr_llvm_inline_asm_template(&ctx)
                    .map(|value| String::from((*value).clone()))
                    .unwrap_or_default();
                let constraints = asm
                    .get_attr_llvm_inline_asm_constraints(&ctx)
                    .map(|value| String::from((*value).clone()))
                    .unwrap_or_default();
                if template.starts_with("ld.") {
                    ld_asm = Some((op, template, constraints));
                } else if template.starts_with("st.") {
                    st_asm = Some((op, template, constraints));
                }
            }
            if Operation::get_op::<llvm::BitcastOp>(op, &ctx).is_some() {
                bitcasts.push(op);
            }
        }

        // Load direction: asm produces the staging integer, then one bitcast
        // turns it back into the float.
        let (ld_op, ld_template, ld_constraints) =
            ld_asm.expect("float atomic load must lower to inline asm");
        assert_eq!(ld_template, format!("ld.relaxed.gpu.{ptx_ty} $0, [$1];"));
        assert_eq!(ld_constraints, format!("={reg},l,~{{memory}}"));
        let ld_result = ld_op.deref(&ctx).get_result(0);
        assert_eq!(
            integer_width_of(&ctx, ld_result.get_type(&ctx)),
            Some(width),
            "load asm must produce the staging integer, not the float"
        );
        let load_cast = bitcasts
            .iter()
            .copied()
            .find(|&cast| cast.deref(&ctx).get_operand(0) == ld_result)
            .expect("load asm result must be bitcast back to the float type");
        let load_cast_ty = load_cast.deref(&ctx).get_result(0).get_type(&ctx);
        assert!(
            is_expected_float(&ctx, load_cast_ty, width),
            "load bitcast must produce the float type"
        );

        // Store direction: the float is bitcast to the staging integer, and
        // that integer is what the asm consumes.
        let (st_op, st_template, st_constraints) =
            st_asm.expect("float atomic store must lower to inline asm");
        assert_eq!(st_template, format!("st.relaxed.gpu.{ptx_ty} [$0], $1;"));
        assert_eq!(st_constraints, format!("l,{reg},~{{memory}}"));
        let stored = st_op.deref(&ctx).get_operand(1);
        assert_eq!(
            integer_width_of(&ctx, stored.get_type(&ctx)),
            Some(width),
            "store asm must consume the staging integer, not the float"
        );
        let store_cast = bitcasts
            .iter()
            .copied()
            .find(|&cast| cast.deref(&ctx).get_result(0) == stored)
            .expect("store asm value must come from a float-to-integer bitcast");
        let store_src_ty = store_cast.deref(&ctx).get_operand(0).get_type(&ctx);
        assert!(
            is_expected_float(&ctx, store_src_ty, width),
            "store bitcast must consume the float type"
        );
    }
    Ok(())
}

/// A SeqCst fence must go through the typed NVVM intrinsic, and a weaker one
/// through inline PTX.
///
/// PTX defines `membar.level` as a synonym for `fence.sc.level`, so
/// `llvm.nvvm.membar.{cta,gl,sys}` is an exact match for SeqCst and is the route
/// the rest of the crate already uses for fences. No intrinsic exists for a
/// weaker fence, and emitting `membar` for AcqRel would silently upgrade the
/// caller's request to sequential consistency, so that case emits
/// `fence.acq_rel.{scope}` directly.
#[test]
fn test_fence_uses_membar_intrinsic_only_for_seqcst() -> Result<(), anyhow::Error> {
    use dialect_mir::types::MirPtrType;
    use dialect_nvvm::ops::atomic::{AtomicOrdering, AtomicRmwKind, AtomicScope, NvvmAtomicRmwOp};
    use pliron::builtin::types::{IntegerType, Signedness};

    for (ordering, want_intrinsic, want_asm) in [
        (AtomicOrdering::SeqCst, Some("llvm_nvvm_membar_gl"), None),
        (AtomicOrdering::AcqRel, None, Some("fence.acq_rel.gpu;")),
    ] {
        let mut ctx = make_test_ctx();
        let u32_ty = IntegerType::get(&ctx, 32, Signedness::Unsigned);
        let ptr_ty = MirPtrType::get_generic(&mut ctx, u32_ty.into(), true);
        let (module_ptr, entry) = build_test_kernel(&mut ctx, vec![ptr_ty.into(), u32_ty.into()]);
        let address = entry.deref(&ctx).get_argument(0);
        let addend = entry.deref(&ctx).get_argument(1);

        NvvmAtomicRmwOp::build(
            &mut ctx,
            address,
            addend,
            u32_ty.into(),
            AtomicRmwKind::Add,
            ordering.clone(),
            AtomicScope::Device,
        )
        .get_operation()
        .insert_at_back(entry, &ctx);
        append_return(&mut ctx, entry);

        mir_lower::lower_mir_to_llvm(&mut ctx, module_ptr)
            .map_err(|error| anyhow::anyhow!("{error}"))?;

        let mut saw_intrinsic = false;
        let mut saw_asm = None;
        for op in lowered_kernel_body(&ctx, module_ptr) {
            if let Some(call) = Operation::get_op::<llvm::CallOp>(op, &ctx)
                && let CallOpCallable::Direct(callee) = call.callee(&ctx)
                && callee.to_string().contains("membar")
            {
                saw_intrinsic = true;
            }
            if let Some(asm) = Operation::get_op::<llvm::InlineAsmOp>(op, &ctx) {
                let t = asm
                    .get_attr_llvm_inline_asm_template(&ctx)
                    .map(|v| String::from((*v).clone()))
                    .unwrap_or_default();
                if t.starts_with("fence.") {
                    saw_asm = Some(t);
                }
            }
        }
        assert_eq!(
            saw_intrinsic,
            want_intrinsic.is_some(),
            "{ordering:?}: membar intrinsic presence"
        );
        assert_eq!(saw_asm.as_deref(), want_asm, "{ordering:?}: inline fence");
        // A SeqCst fence must never also emit `membar` as assembly: that would
        // mean both routes fired.
        if want_intrinsic.is_some() {
            assert!(saw_asm.is_none(), "{ordering:?}: emitted both routes");
        }
    }
    Ok(())
}

/// A first-class atomic fence must lower through the same libNVVM-safe routes
/// used by the RMW ordering workaround.
///
/// `core::sync::atomic::fence` imports with system scope, so the source-level
/// path depends on this exact mapping: Acquire/Release/AcqRel become
/// `fence.acq_rel.sys`, while SeqCst becomes `llvm.nvvm.membar.sys`.
#[test]
fn test_first_class_atomic_fence_lowers_at_system_scope() -> Result<(), anyhow::Error> {
    use dialect_nvvm::ops::atomic::{AtomicOrdering, AtomicScope, NvvmAtomicFenceOp};

    for ordering in [
        AtomicOrdering::Acquire,
        AtomicOrdering::Release,
        AtomicOrdering::AcqRel,
        AtomicOrdering::SeqCst,
    ] {
        let mut ctx = make_test_ctx();
        let (module_ptr, entry) = build_test_kernel(&mut ctx, vec![]);

        NvvmAtomicFenceOp::build(&mut ctx, ordering.clone(), AtomicScope::System)
            .get_operation()
            .insert_at_back(entry, &ctx);
        append_return(&mut ctx, entry);

        mir_lower::lower_mir_to_llvm(&mut ctx, module_ptr)
            .map_err(|error| anyhow::anyhow!("{error}"))?;

        let mut membar_calls = 0usize;
        let mut fence_asm = Vec::new();
        for op in lowered_kernel_body(&ctx, module_ptr) {
            assert!(
                Operation::get_op::<NvvmAtomicFenceOp>(op, &ctx).is_none(),
                "first-class atomic fence must be fully consumed by lowering"
            );

            if let Some(call) = Operation::get_op::<llvm::CallOp>(op, &ctx)
                && let CallOpCallable::Direct(callee) = call.callee(&ctx)
                && callee.to_string() == "llvm_nvvm_membar_sys"
            {
                membar_calls += 1;
            }

            let Some(asm) = Operation::get_op::<llvm::InlineAsmOp>(op, &ctx) else {
                continue;
            };
            let template = asm
                .get_attr_llvm_inline_asm_template(&ctx)
                .map(|value| String::from((*value).clone()))
                .unwrap_or_default();
            if template.starts_with("fence.") {
                assert_eq!(
                    asm.get_attr_llvm_inline_asm_constraints(&ctx)
                        .map(|value| String::from((*value).clone()))
                        .as_deref(),
                    Some("~{memory}")
                );
                assert_eq!(llvm::asm_kind(&ctx, &asm), llvm::AsmKind::SideEffect);
                fence_asm.push(template);
            }
        }

        match ordering {
            AtomicOrdering::SeqCst => {
                assert_eq!(membar_calls, 1, "SeqCst must use membar.sys");
                assert!(
                    fence_asm.is_empty(),
                    "SeqCst must not also emit an inline PTX fence"
                );
            }
            AtomicOrdering::Acquire | AtomicOrdering::Release | AtomicOrdering::AcqRel => {
                assert_eq!(membar_calls, 0, "weak fences must not use membar.sys");
                assert_eq!(
                    fence_asm,
                    vec!["fence.acq_rel.sys;".to_owned()],
                    "{ordering:?} must lower to one system-scope acq_rel fence"
                );
            }
            AtomicOrdering::Relaxed => unreachable!("Relaxed is not a valid Rust fence ordering"),
        }
    }

    Ok(())
}

#[test]
fn test_first_class_atomic_fence_rejects_relaxed() -> Result<(), anyhow::Error> {
    use dialect_nvvm::ops::atomic::{AtomicOrdering, AtomicScope, NvvmAtomicFenceOp};

    let mut ctx = make_test_ctx();
    let (module_ptr, entry) = build_test_kernel(&mut ctx, vec![]);
    NvvmAtomicFenceOp::build(&mut ctx, AtomicOrdering::Relaxed, AtomicScope::System)
        .get_operation()
        .insert_at_back(entry, &ctx);
    append_return(&mut ctx, entry);

    let result = mir_lower::lower_mir_to_llvm(&mut ctx, module_ptr);
    assert!(
        result.is_err(),
        "Relaxed is not a valid atomic fence ordering and must be rejected"
    );
    Ok(())
}

/// The atomic instructions of the lowered kernel, in order: the template and
/// constraints of inline PTX, the name and scope of an LLVM atomic, and the
/// callee of a fence intrinsic.
fn atomic_sequence(ctx: &Context, module: pliron::context::Ptr<Operation>) -> Vec<String> {
    use llvm_export::op_interfaces::SyncScopeInterface;

    let mut sequence = vec![];
    for op in lowered_kernel_body(ctx, module) {
        if let Some(asm) = Operation::get_op::<llvm::InlineAsmOp>(op, ctx) {
            let template =
                String::from((*asm.get_attr_llvm_inline_asm_template(ctx).unwrap()).clone());
            let constraints =
                String::from((*asm.get_attr_llvm_inline_asm_constraints(ctx).unwrap()).clone());
            assert_eq!(
                llvm::asm_kind(ctx, &asm),
                llvm::AsmKind::SideEffect,
                "{template}"
            );
            sequence.push(format!("{template} {constraints}"));
        } else if let Some(rmw) = Operation::get_op::<llvm::AtomicRmwOp>(op, ctx) {
            sequence.push(format!("atomicrmw {}", rmw.syncscope(ctx).to_name()));
        } else if let Some(cas) = Operation::get_op::<llvm::AtomicCmpxchgOp>(op, ctx) {
            sequence.push(format!("cmpxchg {}", cas.syncscope(ctx).to_name()));
        } else if let Some(call) = Operation::get_op::<llvm::CallOp>(op, ctx)
            && let CallOpCallable::Direct(callee) = call.callee(ctx)
        {
            sequence.push(callee.to_string());
        }
    }
    sequence
}

/// An `atom` without a scope is `.gpu` in PTX, and LLVM 21 drops the scope of
/// `atomicrmw` and `cmpxchg`. So every update of system scope must state
/// `.sys` in inline PTX, for every type and in every nonlocal storage, and an
/// update that PTX lacks must be refused instead of losing its scope.
#[test]
fn test_system_scope_rmw_lowers_to_scoped_ptx() -> Result<(), anyhow::Error> {
    use dialect_mir::types::{MirFP16Type, MirPtrType};
    use dialect_nvvm::ops::atomic::{AtomicOrdering, AtomicRmwKind, AtomicScope, NvvmAtomicRmwOp};
    use pliron::builtin::types::{FP32Type, FP64Type, IntegerType, Signedness};
    use pliron::r#type::{TypeHandle, Typed};

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Value {
        U32,
        I32,
        U64,
        I64,
        F16,
        F32,
        F64,
        Pointer,
    }
    use AtomicRmwKind::*;
    use Value::*;
    let cases = [
        (U32, Add, Some("add.u32")),
        (U32, Sub, Some("add.u32")),
        (U32, And, Some("and.b32")),
        (U32, Or, Some("or.b32")),
        (U32, Xor, Some("xor.b32")),
        (U32, Xchg, Some("exch.b32")),
        (U32, UMin, Some("min.u32")),
        (U32, UMax, Some("max.u32")),
        (I32, Add, Some("add.u32")),
        (I32, Sub, Some("add.u32")),
        (I32, Min, Some("min.s32")),
        (I32, Max, Some("max.s32")),
        (U64, Add, Some("add.u64")),
        (U64, Sub, Some("add.u64")),
        (U64, And, Some("and.b64")),
        (U64, Or, Some("or.b64")),
        (U64, Xor, Some("xor.b64")),
        (U64, Xchg, Some("exch.b64")),
        (U64, UMin, Some("min.u64")),
        (U64, UMax, Some("max.u64")),
        (I64, Add, Some("add.u64")),
        (I64, Sub, Some("add.u64")),
        (I64, Min, Some("min.s64")),
        (I64, Max, Some("max.s64")),
        (F16, FAdd, Some("add.noftz.f16")),
        (F16, Xchg, None),
        (F32, FAdd, Some("add.f32")),
        (F32, Xchg, Some("exch.b32")),
        (F64, FAdd, Some("add.f64")),
        (F64, Xchg, Some("exch.b64")),
        (Pointer, Xchg, Some("exch.b64")),
    ];

    // Generic, global, shared and cluster-shared storage.
    for space in [0, 1, 3, 7] {
        for (value, kind, opcode) in cases.clone() {
            for scope in [AtomicScope::System, AtomicScope::Device, AtomicScope::Block] {
                let case = format!("{value:?} {kind:?} {scope:?} in space {space}");
                let mut ctx = make_test_ctx();
                let ty: TypeHandle = match value {
                    U32 => IntegerType::get(&ctx, 32, Signedness::Unsigned).into(),
                    I32 => IntegerType::get(&ctx, 32, Signedness::Signed).into(),
                    U64 => IntegerType::get(&ctx, 64, Signedness::Unsigned).into(),
                    I64 => IntegerType::get(&ctx, 64, Signedness::Signed).into(),
                    F16 => MirFP16Type::get(&ctx).into(),
                    F32 => FP32Type::get(&ctx).into(),
                    F64 => FP64Type::get(&ctx).into(),
                    Pointer => {
                        let pointee = IntegerType::get(&ctx, 32, Signedness::Unsigned);
                        MirPtrType::get_generic(&mut ctx, pointee.into(), true).into()
                    }
                };
                let storage = MirPtrType::get(&mut ctx, ty, true, space);
                let (module, entry) = build_test_kernel(&mut ctx, vec![storage.into(), ty]);
                let address = entry.deref(&ctx).get_argument(0);
                let operand = entry.deref(&ctx).get_argument(1);
                NvvmAtomicRmwOp::build(
                    &mut ctx,
                    address,
                    operand,
                    ty,
                    kind.clone(),
                    AtomicOrdering::Relaxed,
                    scope.clone(),
                )
                .get_operation()
                .insert_at_back(entry, &ctx);
                append_return(&mut ctx, entry);

                let lowered = mir_lower::lower_mir_to_llvm(&mut ctx, module);
                let system = scope == AtomicScope::System;
                if system && opcode.is_none() {
                    let error = lowered.expect_err(&case).to_string();
                    assert!(
                        error.contains("PTX has no `atom` instruction for a system-scope Xchg"),
                        "{case}: {error}"
                    );
                    continue;
                }
                lowered.map_err(|error| anyhow::anyhow!("{case}: {error}"))?;
                module
                    .deref(&ctx)
                    .verify(&ctx)
                    .map_err(|error| anyhow::anyhow!("{case}: {error}"))?;

                let mut want = vec![];
                if space == 0 {
                    want.push("llvm_nvvm_isspacep_local".to_string());
                }
                want.push(match (&scope, opcode) {
                    (AtomicScope::System, Some(opcode)) => {
                        let register = match value {
                            F16 => "h",
                            U32 | I32 | F32 => "r",
                            U64 | I64 | F64 | Pointer => "l",
                        };
                        format!(
                            "atom.relaxed.sys.{opcode} $0, [$1], $2; ={register},l,{register},~{{memory}}"
                        )
                    }
                    (AtomicScope::Block, _) => "atomicrmw block".to_string(),
                    _ => "atomicrmw device".to_string(),
                });
                assert_eq!(atomic_sequence(&ctx, module), want, "{case}");

                if !system {
                    continue;
                }
                // The asm sees a generic address, an integer or pointer value,
                // and for a subtraction the negated value.
                let body = lowered_kernel_body(&ctx, module);
                let atom = *body
                    .iter()
                    .find(|&&op| Operation::get_op::<llvm::InlineAsmOp>(op, &ctx).is_some())
                    .unwrap();
                let address_ty = atom.deref(&ctx).get_operand(0).get_type(&ctx);
                assert_eq!(
                    address_ty
                        .deref(&ctx)
                        .downcast_ref::<llvm_export::types::PointerType>()
                        .unwrap()
                        .address_space(),
                    0,
                    "{case}"
                );
                let value_ty = atom.deref(&ctx).get_operand(1).get_type(&ctx);
                assert_eq!(
                    value_ty.deref(&ctx).downcast_ref::<IntegerType>().is_some(),
                    value != Pointer,
                    "{case}"
                );
                assert_eq!(
                    atom.deref(&ctx).get_result(0).get_type(&ctx),
                    value_ty,
                    "{case}"
                );
                if kind == Sub {
                    let negated = *body
                        .iter()
                        .rfind(|&&op| Operation::get_op::<llvm::SubOp>(op, &ctx).is_some())
                        .unwrap();
                    assert_eq!(negated.deref(&ctx).get_operand(1), operand, "{case}");
                    assert_eq!(
                        atom.deref(&ctx).get_operand(1),
                        negated.deref(&ctx).get_result(0),
                        "{case}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// The inline PTX of a system-scope update stays relaxed, between the same
/// fences as before.
#[test]
fn test_system_scope_rmw_keeps_the_split_fences() -> Result<(), anyhow::Error> {
    use dialect_mir::types::MirPtrType;
    use dialect_nvvm::ops::atomic::{AtomicOrdering, AtomicRmwKind, AtomicScope, NvvmAtomicRmwOp};
    use pliron::builtin::types::{IntegerType, Signedness};

    const ATOM: &str = "atom.relaxed.sys.or.b32 $0, [$1], $2; =r,l,r,~{memory}";
    const FENCE: &str = "fence.acq_rel.sys; ~{memory}";
    const MEMBAR: &str = "llvm_nvvm_membar_sys";
    for (ordering, want) in [
        (AtomicOrdering::Relaxed, vec![ATOM]),
        (AtomicOrdering::Acquire, vec![ATOM, FENCE]),
        (AtomicOrdering::Release, vec![FENCE, ATOM]),
        (AtomicOrdering::AcqRel, vec![FENCE, ATOM, FENCE]),
        (AtomicOrdering::SeqCst, vec![MEMBAR, ATOM, MEMBAR]),
    ] {
        let mut ctx = make_test_ctx();
        let u32_ty = IntegerType::get(&ctx, 32, Signedness::Unsigned);
        let storage = MirPtrType::get_global(&mut ctx, u32_ty.into(), true);
        let (module, entry) = build_test_kernel(&mut ctx, vec![storage.into(), u32_ty.into()]);
        let address = entry.deref(&ctx).get_argument(0);
        let value = entry.deref(&ctx).get_argument(1);
        NvvmAtomicRmwOp::build(
            &mut ctx,
            address,
            value,
            u32_ty.into(),
            AtomicRmwKind::Or,
            ordering.clone(),
            AtomicScope::System,
        )
        .get_operation()
        .insert_at_back(entry, &ctx);
        append_return(&mut ctx, entry);
        mir_lower::lower_mir_to_llvm(&mut ctx, module)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        assert_eq!(atomic_sequence(&ctx, module), want, "{ordering:?}");
    }
    Ok(())
}

/// PTX has one ordering for both outcomes of a compare-exchange. It must cover
/// the success and the failure ordering, and the scope must be `.sys`.
#[test]
fn test_system_scope_compare_exchange_lowers_to_scoped_ptx() -> Result<(), anyhow::Error> {
    use AtomicOrdering::*;
    use dialect_mir::types::MirPtrType;
    use dialect_nvvm::ops::atomic::{AtomicOrdering, AtomicScope, NvvmAtomicCmpxchgOp};
    use pliron::builtin::types::{IntegerType, Signedness};
    use pliron::r#type::TypeHandle;

    for (success, failure, want) in [
        (Relaxed, Relaxed, "atom.relaxed.sys"),
        (Relaxed, Acquire, "atom.acquire.sys"),
        (Relaxed, SeqCst, "fence.sc.sys; atom.acquire.sys"),
        (Acquire, Relaxed, "atom.acquire.sys"),
        (Acquire, Acquire, "atom.acquire.sys"),
        (Release, Relaxed, "atom.release.sys"),
        (Release, Acquire, "atom.acq_rel.sys"),
        (AcqRel, Relaxed, "atom.acq_rel.sys"),
        (AcqRel, Acquire, "atom.acq_rel.sys"),
        (SeqCst, Relaxed, "fence.sc.sys; atom.acquire.sys"),
        (SeqCst, SeqCst, "fence.sc.sys; atom.acquire.sys"),
    ] {
        for (width, pointer) in [(32, false), (64, false), (64, true)] {
            for scope in [AtomicScope::System, AtomicScope::Device, AtomicScope::Block] {
                let mut ctx = make_test_ctx();
                let integer: TypeHandle =
                    IntegerType::get(&ctx, width, Signedness::Unsigned).into();
                let ty = if pointer {
                    MirPtrType::get_generic(&mut ctx, integer, true).into()
                } else {
                    integer
                };
                let storage = MirPtrType::get_global(&mut ctx, ty, true);
                let (module, entry) = build_test_kernel(&mut ctx, vec![storage.into(), ty, ty]);
                let address = entry.deref(&ctx).get_argument(0);
                let expected = entry.deref(&ctx).get_argument(1);
                let replacement = entry.deref(&ctx).get_argument(2);
                NvvmAtomicCmpxchgOp::build(
                    &mut ctx,
                    address,
                    expected,
                    replacement,
                    ty,
                    success.clone(),
                    failure.clone(),
                    scope.clone(),
                )
                .get_operation()
                .insert_at_back(entry, &ctx);
                append_return(&mut ctx, entry);
                mir_lower::lower_mir_to_llvm(&mut ctx, module)
                    .map_err(|error| anyhow::anyhow!("{error}"))?;

                let register = if width == 32 { "r" } else { "l" };
                let want = match scope {
                    AtomicScope::System => format!(
                        "{want}.cas.b{width} $0, [$1], $2, $3; ={register},l,{register},{register},~{{memory}}"
                    ),
                    AtomicScope::Device => "cmpxchg device".to_string(),
                    AtomicScope::Block => "cmpxchg block".to_string(),
                };
                assert_eq!(
                    atomic_sequence(&ctx, module),
                    [want],
                    "{success:?} {failure:?} {scope:?}"
                );
                // Operand order: PTX `cas` compares with the second operand.
                if scope == AtomicScope::System {
                    let atom = lowered_kernel_body(&ctx, module)
                        .into_iter()
                        .find(|&op| Operation::get_op::<llvm::InlineAsmOp>(op, &ctx).is_some())
                        .unwrap();
                    assert_eq!(atom.deref(&ctx).get_operand(1), expected);
                    assert_eq!(atom.deref(&ctx).get_operand(2), replacement);
                }
            }
        }
    }
    Ok(())
}
