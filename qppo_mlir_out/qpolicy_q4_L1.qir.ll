; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"

%Array = type opaque
%Qubit = type opaque

declare i8* @malloc(i64)

declare void @free(i8*)

define void @__nvqpp__mlirgen__qpolicy..0x7f3f6efa16d0({ double*, i64 } %0, { double*, i64 } %1, { i64*, i64 } %2, i64 %3, i64 %4) {
  %6 = call %Array* @__quantum__rt__qubit_allocate_array(i64 4)
  %7 = alloca [4 x i64], align 8
  %8 = bitcast [4 x i64]* %7 to i64*
  store i64 0, i64* %8, align 8
  %9 = getelementptr [4 x i64], [4 x i64]* %7, i32 0, i32 1
  store i64 1, i64* %9, align 8
  %10 = getelementptr [4 x i64], [4 x i64]* %7, i32 0, i32 2
  store i64 2, i64* %10, align 8
  %11 = getelementptr [4 x i64], [4 x i64]* %7, i32 0, i32 3
  store i64 0, i64* %11, align 8
  %12 = alloca [4 x double], align 8
  %13 = bitcast [4 x double]* %12 to double*
  store double 0.000000e+00, double* %13, align 8
  %14 = getelementptr [4 x double], [4 x double]* %12, i32 0, i32 1
  store double 0.000000e+00, double* %14, align 8
  %15 = getelementptr [4 x double], [4 x double]* %12, i32 0, i32 2
  store double 0.000000e+00, double* %15, align 8
  %16 = getelementptr [4 x double], [4 x double]* %12, i32 0, i32 3
  store double 0.000000e+00, double* %16, align 8
  %17 = alloca [4 x double], align 8
  %18 = bitcast [4 x double]* %17 to double*
  store double 1.000000e-01, double* %18, align 8
  %19 = getelementptr [4 x double], [4 x double]* %17, i32 0, i32 1
  store double 2.000000e-01, double* %19, align 8
  %20 = getelementptr [4 x double], [4 x double]* %17, i32 0, i32 2
  store double 0x3FD3333333333334, double* %20, align 8
  %21 = getelementptr [4 x double], [4 x double]* %17, i32 0, i32 3
  store double 4.000000e-01, double* %21, align 8
  %22 = bitcast [4 x double]* %17 to double*
  %23 = load double, double* %22, align 8
  %24 = call %Qubit** @__quantum__rt__array_get_element_ptr_1d(%Array* %6, i64 0)
  %25 = load %Qubit*, %Qubit** %24, align 8
  call void @__quantum__qis__ry(double %23, %Qubit* %25)
  %26 = getelementptr [4 x double], [4 x double]* %17, i32 0, i32 1
  %27 = load double, double* %26, align 8
  %28 = call %Qubit** @__quantum__rt__array_get_element_ptr_1d(%Array* %6, i64 1)
  %29 = load %Qubit*, %Qubit** %28, align 8
  call void @__quantum__qis__ry(double %27, %Qubit* %29)
  %30 = getelementptr [4 x double], [4 x double]* %17, i32 0, i32 2
  %31 = load double, double* %30, align 8
  %32 = call %Qubit** @__quantum__rt__array_get_element_ptr_1d(%Array* %6, i64 2)
  %33 = load %Qubit*, %Qubit** %32, align 8
  call void @__quantum__qis__ry(double %31, %Qubit* %33)
  %34 = getelementptr [4 x double], [4 x double]* %17, i32 0, i32 3
  %35 = load double, double* %34, align 8
  %36 = call %Qubit** @__quantum__rt__array_get_element_ptr_1d(%Array* %6, i64 3)
  %37 = load %Qubit*, %Qubit** %36, align 8
  call void @__quantum__qis__ry(double %35, %Qubit* %37)
  %38 = bitcast [4 x i64]* %7 to i64*
  %39 = load i64, i64* %38, align 8
  %40 = bitcast [4 x double]* %12 to double*
  %41 = load double, double* %40, align 8
  %42 = icmp eq i64 %39, 0
  br i1 %42, label %43, label %44

43:                                               ; preds = %5
  call void @__quantum__qis__rx(double %41, %Qubit* %25)
  br label %48

44:                                               ; preds = %5
  %45 = icmp eq i64 %39, 1
  br i1 %45, label %46, label %47

46:                                               ; preds = %44
  call void @__quantum__qis__ry(double %41, %Qubit* %25)
  br label %48

47:                                               ; preds = %44
  call void @__quantum__qis__rz(double %41, %Qubit* %25)
  br label %48

48:                                               ; preds = %43, %46, %47
  %49 = getelementptr [4 x i64], [4 x i64]* %7, i32 0, i32 1
  %50 = load i64, i64* %49, align 8
  %51 = getelementptr [4 x double], [4 x double]* %12, i32 0, i32 1
  %52 = load double, double* %51, align 8
  %53 = icmp eq i64 %50, 0
  br i1 %53, label %54, label %55

54:                                               ; preds = %48
  call void @__quantum__qis__rx(double %52, %Qubit* %29)
  br label %59

55:                                               ; preds = %48
  %56 = icmp eq i64 %50, 1
  br i1 %56, label %57, label %58

57:                                               ; preds = %55
  call void @__quantum__qis__ry(double %52, %Qubit* %29)
  br label %59

58:                                               ; preds = %55
  call void @__quantum__qis__rz(double %52, %Qubit* %29)
  br label %59

59:                                               ; preds = %54, %57, %58
  %60 = getelementptr [4 x i64], [4 x i64]* %7, i32 0, i32 2
  %61 = load i64, i64* %60, align 8
  %62 = getelementptr [4 x double], [4 x double]* %12, i32 0, i32 2
  %63 = load double, double* %62, align 8
  %64 = icmp eq i64 %61, 0
  br i1 %64, label %65, label %66

65:                                               ; preds = %59
  call void @__quantum__qis__rx(double %63, %Qubit* %33)
  br label %70

66:                                               ; preds = %59
  %67 = icmp eq i64 %61, 1
  br i1 %67, label %68, label %69

68:                                               ; preds = %66
  call void @__quantum__qis__ry(double %63, %Qubit* %33)
  br label %70

69:                                               ; preds = %66
  call void @__quantum__qis__rz(double %63, %Qubit* %33)
  br label %70

70:                                               ; preds = %65, %68, %69
  %71 = getelementptr [4 x i64], [4 x i64]* %7, i32 0, i32 3
  %72 = load i64, i64* %71, align 8
  %73 = getelementptr [4 x double], [4 x double]* %12, i32 0, i32 3
  %74 = load double, double* %73, align 8
  %75 = icmp eq i64 %72, 0
  br i1 %75, label %76, label %77

76:                                               ; preds = %70
  call void @__quantum__qis__rx(double %74, %Qubit* %37)
  br label %81

77:                                               ; preds = %70
  %78 = icmp eq i64 %72, 1
  br i1 %78, label %79, label %80

79:                                               ; preds = %77
  call void @__quantum__qis__ry(double %74, %Qubit* %37)
  br label %81

80:                                               ; preds = %77
  call void @__quantum__qis__rz(double %74, %Qubit* %37)
  br label %81

81:                                               ; preds = %76, %79, %80
  %82 = bitcast %Qubit* %25 to i8*
  %83 = bitcast %Qubit* %29 to i8*
  call void (i64, i64, i64, i64, i8*, ...) @generalizedInvokeWithRotationsControlsTargets(i64 0, i64 0, i64 1, i64 1, i8* bitcast (void (%Array*, %Qubit*)* @__quantum__qis__z__ctl to i8*), i8* %82, i8* %83)
  %84 = bitcast %Qubit* %29 to i8*
  %85 = bitcast %Qubit* %33 to i8*
  call void (i64, i64, i64, i64, i8*, ...) @generalizedInvokeWithRotationsControlsTargets(i64 0, i64 0, i64 1, i64 1, i8* bitcast (void (%Array*, %Qubit*)* @__quantum__qis__z__ctl to i8*), i8* %84, i8* %85)
  %86 = bitcast %Qubit* %33 to i8*
  %87 = bitcast %Qubit* %37 to i8*
  call void (i64, i64, i64, i64, i8*, ...) @generalizedInvokeWithRotationsControlsTargets(i64 0, i64 0, i64 1, i64 1, i8* bitcast (void (%Array*, %Qubit*)* @__quantum__qis__z__ctl to i8*), i8* %86, i8* %87)
  call void @__quantum__rt__qubit_release_array(%Array* %6)
  ret void
}

declare %Array* @__quantum__rt__qubit_allocate_array(i64)

declare void @__quantum__rt__qubit_release_array(%Array*)

declare %Qubit** @__quantum__rt__array_get_element_ptr_1d(%Array*, i64)

declare void @__quantum__qis__z__ctl(%Array*, %Qubit*)

declare void @generalizedInvokeWithRotationsControlsTargets(i64, i64, i64, i64, i8*, ...)

declare void @__quantum__qis__rx(double, %Qubit*)

declare void @__quantum__qis__ry(double, %Qubit*)

declare void @__quantum__qis__rz(double, %Qubit*)

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
