module attributes {cc.python_uniqued = "qpolicy..0x7f3f6efa16d0", llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", quake.mangled_name_map = {__nvqpp__mlirgen__qpolicy..0x7f3f6efa16d0 = "__nvqpp__mlirgen__qpolicy..0x7f3f6efa16d0_PyKernelEntryPointRewrite"}} {
  func.func @__nvqpp__mlirgen__qpolicy..0x7f3f6efa16d0(%arg0: !cc.stdvec<f64>, %arg1: !cc.stdvec<f64>, %arg2: !cc.stdvec<i64>, %arg3: i64 {quake.pylifted}, %arg4: i64 {quake.pylifted}) attributes {"cudaq-entrypoint", "cudaq-kernel"} {
    %c1_i64 = arith.constant 1 : i64
    %c0_i64 = arith.constant 0 : i64
    %0 = cc.undef f64
    %1 = cc.undef i64
    %2 = cc.undef i64
    %3 = cc.undef i64
    %4 = cc.undef i64
    %5 = quake.alloca !quake.veq<?>[%arg3 : i64]
    %6:2 = cc.loop while ((%arg5 = %c0_i64, %arg6 = %4) -> (i64, i64)) {
      %8 = arith.cmpi slt, %arg5, %arg3 : i64
      cc.condition %8(%arg5, %arg6 : i64, i64)
    } do {
    ^bb0(%arg5: i64, %arg6: i64):
      %8 = cc.stdvec_data %arg0 : (!cc.stdvec<f64>) -> !cc.ptr<!cc.array<f64 x ?>>
      %9 = cc.compute_ptr %8[%arg5] : (!cc.ptr<!cc.array<f64 x ?>>, i64) -> !cc.ptr<f64>
      %10 = cc.load %9 : !cc.ptr<f64>
      %11 = quake.extract_ref %5[%arg5] : (!quake.veq<?>, i64) -> !quake.ref
      quake.ry (%10) %11 : (f64, !quake.ref) -> ()
      cc.continue %arg5, %arg5 : i64, i64
    } step {
    ^bb0(%arg5: i64, %arg6: i64):
      %8 = arith.addi %arg5, %c1_i64 : i64
      cc.continue %8, %arg6 : i64, i64
    }
    %7:6 = cc.loop while ((%arg5 = %c0_i64, %arg6 = %3, %arg7 = %6#1, %arg8 = %2, %arg9 = %1, %arg10 = %0) -> (i64, i64, i64, i64, i64, f64)) {
      %8 = arith.cmpi slt, %arg5, %arg4 : i64
      cc.condition %8(%arg5, %arg6, %arg7, %arg8, %arg9, %arg10 : i64, i64, i64, i64, i64, f64)
    } do {
    ^bb0(%arg5: i64, %arg6: i64, %arg7: i64, %arg8: i64, %arg9: i64, %arg10: f64):
      %8:5 = cc.loop while ((%arg11 = %c0_i64, %arg12 = %arg7, %arg13 = %arg8, %arg14 = %arg9, %arg15 = %arg10) -> (i64, i64, i64, i64, f64)) {
        %11 = arith.cmpi slt, %arg11, %arg3 : i64
        cc.condition %11(%arg11, %arg12, %arg13, %arg14, %arg15 : i64, i64, i64, i64, f64)
      } do {
      ^bb0(%arg11: i64, %arg12: i64, %arg13: i64, %arg14: i64, %arg15: f64):
        %11 = arith.muli %arg5, %arg3 : i64
        %12 = arith.addi %11, %arg11 : i64
        %13 = cc.stdvec_data %arg2 : (!cc.stdvec<i64>) -> !cc.ptr<!cc.array<i64 x ?>>
        %14 = cc.compute_ptr %13[%12] : (!cc.ptr<!cc.array<i64 x ?>>, i64) -> !cc.ptr<i64>
        %15 = cc.load %14 : !cc.ptr<i64>
        %16 = cc.stdvec_data %arg1 : (!cc.stdvec<f64>) -> !cc.ptr<!cc.array<f64 x ?>>
        %17 = cc.compute_ptr %16[%12] : (!cc.ptr<!cc.array<f64 x ?>>, i64) -> !cc.ptr<f64>
        %18 = cc.load %17 : !cc.ptr<f64>
        %19 = arith.cmpi eq, %15, %c0_i64 : i64
        cc.if(%19) {
          %20 = quake.extract_ref %5[%arg11] : (!quake.veq<?>, i64) -> !quake.ref
          quake.rx (%18) %20 : (f64, !quake.ref) -> ()
        } else {
          %20 = arith.cmpi eq, %15, %c1_i64 : i64
          cc.if(%20) {
            %21 = quake.extract_ref %5[%arg11] : (!quake.veq<?>, i64) -> !quake.ref
            quake.ry (%18) %21 : (f64, !quake.ref) -> ()
          } else {
            %21 = quake.extract_ref %5[%arg11] : (!quake.veq<?>, i64) -> !quake.ref
            quake.rz (%18) %21 : (f64, !quake.ref) -> ()
          }
        }
        cc.continue %arg11, %arg11, %12, %15, %18 : i64, i64, i64, i64, f64
      } step {
      ^bb0(%arg11: i64, %arg12: i64, %arg13: i64, %arg14: i64, %arg15: f64):
        %11 = arith.addi %arg11, %c1_i64 : i64
        cc.continue %11, %arg12, %arg13, %arg14, %arg15 : i64, i64, i64, i64, f64
      }
      %9 = arith.subi %arg3, %c1_i64 : i64
      %10:2 = cc.loop while ((%arg11 = %c0_i64, %arg12 = %8#1) -> (i64, i64)) {
        %11 = arith.cmpi slt, %arg11, %9 : i64
        cc.condition %11(%arg11, %arg12 : i64, i64)
      } do {
      ^bb0(%arg11: i64, %arg12: i64):
        %11 = quake.extract_ref %5[%arg11] : (!quake.veq<?>, i64) -> !quake.ref
        %12 = arith.addi %arg11, %c1_i64 : i64
        %13 = quake.extract_ref %5[%12] : (!quake.veq<?>, i64) -> !quake.ref
        quake.z [%11] %13 : (!quake.ref, !quake.ref) -> ()
        cc.continue %arg11, %arg11 : i64, i64
      } step {
      ^bb0(%arg11: i64, %arg12: i64):
        %11 = arith.addi %arg11, %c1_i64 : i64
        cc.continue %11, %arg12 : i64, i64
      }
      cc.continue %arg5, %arg5, %10#1, %8#2, %8#3, %8#4 : i64, i64, i64, i64, i64, f64
    } step {
    ^bb0(%arg5: i64, %arg6: i64, %arg7: i64, %arg8: i64, %arg9: i64, %arg10: f64):
      %8 = arith.addi %arg5, %c1_i64 : i64
      cc.continue %8, %arg6, %arg7, %arg8, %arg9, %arg10 : i64, i64, i64, i64, i64, f64
    }
    quake.dealloc %5 : !quake.veq<?>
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
