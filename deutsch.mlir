
// ===== raw quake =====
module attributes {cc.python_uniqued = "deutsch..0x7f59d77316d0", llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", quake.mangled_name_map = {__nvqpp__mlirgen__deutsch..0x7f59d77316d0 = "__nvqpp__mlirgen__deutsch..0x7f59d77316d0_PyKernelEntryPointRewrite"}} {
  func.func @__nvqpp__mlirgen__deutsch..0x7f59d77316d0(%arg0: !cc.stdvec<i64>) attributes {"cudaq-entrypoint", "cudaq-kernel"} {
    %c1_i64 = arith.constant 1 : i64
    %0 = quake.alloca !quake.ref
    %1 = quake.alloca !quake.ref
    quake.x %1 : (!quake.ref) -> ()
    quake.h %0 : (!quake.ref) -> ()
    quake.h %1 : (!quake.ref) -> ()
    %2 = cc.stdvec_data %arg0 : (!cc.stdvec<i64>) -> !cc.ptr<!cc.array<i64 x ?>>
    %3 = cc.cast %2 : (!cc.ptr<!cc.array<i64 x ?>>) -> !cc.ptr<i64>
    %4 = cc.load %3 : !cc.ptr<i64>
    %5 = arith.cmpi eq, %4, %c1_i64 : i64
    cc.if(%5) {
      quake.x [%0] %1 : (!quake.ref, !quake.ref) -> ()
      quake.x %1 : (!quake.ref) -> ()
    } else {
    }
    %6 = cc.stdvec_data %arg0 : (!cc.stdvec<i64>) -> !cc.ptr<!cc.array<i64 x ?>>
    %7 = cc.compute_ptr %6[1] : (!cc.ptr<!cc.array<i64 x ?>>) -> !cc.ptr<i64>
    %8 = cc.load %7 : !cc.ptr<i64>
    %9 = arith.cmpi eq, %8, %c1_i64 : i64
    cc.if(%9) {
      quake.x [%0] %1 : (!quake.ref, !quake.ref) -> ()
    } else {
    }
    quake.h %0 : (!quake.ref) -> ()
    %measOut = quake.mz %0 : (!quake.ref) -> !quake.measure
    quake.dealloc %0 : !quake.ref
    quake.dealloc %1 : !quake.ref
    return
  }
  func.func private @hybridLaunchKernel(!cc.ptr<i8>, !cc.ptr<i8>, !cc.ptr<i8>, i64, i64, !cc.ptr<i8>) -> !cc.struct<{!cc.ptr<i8>, i64}>
  func.func private @cudaqRegisterArgsCreator(!cc.ptr<i8>, !cc.ptr<i8>)
  llvm.func @cudaqRegisterLambdaName(!llvm.ptr<i8>, !llvm.ptr<i8>) attributes {sym_visibility = "private"}
  func.func private @__cudaq_registerLinkableKernel(!cc.ptr<i8>, !cc.ptr<i8>, !cc.ptr<i8>)
  func.func private @__cudaq_getLinkableKernelKey(!cc.ptr<i8>) -> i64
  func.func private @cudaqRegisterKernelName(!cc.ptr<i8>)
  func.func private @malloc(i64) -> !cc.ptr<i8>
  func.func private @free(!cc.ptr<i8>)
  func.func private @__nvqpp_initializer_list_to_vector_bool(!cc.ptr<none>, !cc.ptr<none>, i64)
  func.func private @__nvqpp_vector_bool_to_initializer_list(!cc.ptr<!cc.struct<{!cc.ptr<i1>, !cc.ptr<i1>, !cc.ptr<i1>}>>, !cc.ptr<!cc.struct<{!cc.ptr<i1>, !cc.array<i8 x 32>}>>, !cc.ptr<!cc.ptr<i8>>)
  func.func private @__nvqpp_vector_bool_free_temporary_initlists(!cc.ptr<i8>)
  func.func private @llvm.memcpy.p0i8.p0i8.i64(!cc.ptr<i8>, !cc.ptr<i8>, i64, i1)
  func.func private @llvm.memset.p0i8.i64(!cc.ptr<i8>, i8, i64, i1)
  func.func private @_ZNK5cudaq10pauli_word11_nvqpp_dataEv(!cc.ptr<i8>) -> !cc.ptr<i8>
  func.func private @__nvqpp_getStringData(!cc.ptr<i8>) -> !cc.ptr<i8>
  func.func private @__nvqpp_getStringSize(!cc.ptr<i8>) -> i64
  func.func private @_ZNK5cudaq10pauli_word11_nvqpp_sizeEv(!cc.ptr<i8>) -> i64
  func.func private @__nvqpp_cleanup_arrays()
}


// ===== quake op counts (raw) =====
// quake.x              4
// quake.h              3
// quake.mz             1
// cc.if                2
// cc.compare           0
// quake.alloca         2

// ===== qir (full pipeline applied internally by cudaq.translate) =====
// format=qir unavailable: Invalid number of arguments passed to translate. 0 given, 0 deduced, and 1 required.

// ===== qir-base (synth + canonicalize, base profile) =====
// format=qir-base unavailable: Invalid number of arguments passed to translate. 0 given, 0 deduced, and 1 required.

// ===== qir intrinsic counts (post-pipeline) =====
// __quantum__qis__h__body             0
// __quantum__qis__x__body             0
// __quantum__qis__cnot__body          0
// __quantum__qis__mz__body            0
