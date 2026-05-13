; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"

%Array = type opaque
%Qubit = type opaque
%Result = type opaque

declare i8* @malloc(i64)

declare void @free(i8*)

define void @__nvqpp__mlirgen__deutsch..0x7f2f73778e90({ i64*, i64 } %0) {
  %2 = call %Array* @__quantum__rt__qubit_allocate_array(i64 2)
  %3 = alloca [2 x i64], align 8
  %4 = bitcast [2 x i64]* %3 to i64*
  store i64 0, i64* %4, align 8
  %5 = getelementptr [2 x i64], [2 x i64]* %3, i32 0, i32 1
  store i64 1, i64* %5, align 8
  %6 = call %Qubit** @__quantum__rt__array_get_element_ptr_1d(%Array* %2, i64 0)
  %7 = load %Qubit*, %Qubit** %6, align 8
  %8 = call %Qubit** @__quantum__rt__array_get_element_ptr_1d(%Array* %2, i64 1)
  %9 = load %Qubit*, %Qubit** %8, align 8
  call void @__quantum__qis__x(%Qubit* %9)
  call void @__quantum__qis__h(%Qubit* %7)
  call void @__quantum__qis__h(%Qubit* %9)
  %10 = bitcast [2 x i64]* %3 to i64*
  %11 = load i64, i64* %10, align 8
  %12 = icmp eq i64 %11, 1
  br i1 %12, label %13, label %16

13:                                               ; preds = %1
  %14 = bitcast %Qubit* %7 to i8*
  %15 = bitcast %Qubit* %9 to i8*
  call void (i64, i64, i64, i64, i8*, ...) @generalizedInvokeWithRotationsControlsTargets(i64 0, i64 0, i64 1, i64 1, i8* bitcast (void (%Array*, %Qubit*)* @__quantum__qis__x__ctl to i8*), i8* %14, i8* %15)
  call void @__quantum__qis__x(%Qubit* %9)
  br label %16

16:                                               ; preds = %13, %1
  %17 = getelementptr [2 x i64], [2 x i64]* %3, i32 0, i32 1
  %18 = load i64, i64* %17, align 8
  %19 = icmp eq i64 %18, 1
  br i1 %19, label %20, label %23

20:                                               ; preds = %16
  %21 = bitcast %Qubit* %7 to i8*
  %22 = bitcast %Qubit* %9 to i8*
  call void (i64, i64, i64, i64, i8*, ...) @generalizedInvokeWithRotationsControlsTargets(i64 0, i64 0, i64 1, i64 1, i8* bitcast (void (%Array*, %Qubit*)* @__quantum__qis__x__ctl to i8*), i8* %21, i8* %22)
  br label %23

23:                                               ; preds = %20, %16
  call void @__quantum__qis__h(%Qubit* %7)
  %24 = call %Result* @__quantum__qis__mz(%Qubit* %7)
  call void @__quantum__rt__qubit_release_array(%Array* %2)
  ret void
}

declare %Array* @__quantum__rt__qubit_allocate_array(i64)

declare void @__quantum__rt__qubit_release_array(%Array*)

declare %Qubit** @__quantum__rt__array_get_element_ptr_1d(%Array*, i64)

declare void @__quantum__qis__x__ctl(%Array*, %Qubit*)

declare void @generalizedInvokeWithRotationsControlsTargets(i64, i64, i64, i64, i8*, ...)

declare void @__quantum__qis__h(%Qubit*)

declare void @__quantum__qis__x(%Qubit*)

declare %Result* @__quantum__qis__mz(%Qubit*)

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
