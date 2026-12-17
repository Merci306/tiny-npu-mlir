module @jit_train_step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  sdy.mesh @mesh = <["dp"=1, "tp"=1]> {stablehlo.mesh = {axes = [{name = "dp", size = 1 : i64}, {name = "tp", size = 1 : i64}]}}
  func.func public @main(%arg0: tensor<1024xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{}]>, tf.aliasing_output = 0 : i32}, %arg1: tensor<1024xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{}]>, tf.aliasing_output = 1 : i32}, %arg2: tensor<1024x8xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>, tf.aliasing_output = 2 : i32}, %arg3: tensor<8x1024x8192xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"dp"}, {}, {"tp"}]>, tf.aliasing_output = 3 : i32}, %arg4: tensor<8x8192x1024xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"dp"}, {"tp"}, {}]>, tf.aliasing_output = 4 : i32}, %arg5: tensor<16x64x1024xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"tp"}, {}, {}]>, tf.aliasing_output = 5 : i32}, %arg6: tensor<1024x3x16x64xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"tp"}, {}]>, tf.aliasing_output = 6 : i32}, %arg7: tensor<1024x8192xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"tp"}]>, tf.aliasing_output = 7 : i32}, %arg8: tensor<8192x1024xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"tp"}, {}]>, tf.aliasing_output = 8 : i32}, %arg9: tensor<1024xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{}]>, tf.aliasing_output = 9 : i32}, %arg10: tensor<1024xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{}]>, tf.aliasing_output = 10 : i32}, %arg11: tensor<1024x8xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>, tf.aliasing_output = 11 : i32}, %arg12: tensor<8x1024x8192xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"dp"}, {}, {"tp"}]>, tf.aliasing_output = 12 : i32}, %arg13: tensor<8x8192x1024xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"dp"}, {"tp"}, {}]>, tf.aliasing_output = 13 : i32}, %arg14: tensor<16x64x1024xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"tp"}, {}, {}]>, tf.aliasing_output = 14 : i32}, %arg15: tensor<1024x3x16x64xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"tp"}, {}]>, tf.aliasing_output = 15 : i32}, %arg16: tensor<1024x8192xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"tp"}]>, tf.aliasing_output = 16 : i32}, %arg17: tensor<8192x1024xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"tp"}, {}]>, tf.aliasing_output = 17 : i32}, %arg18: tensor<4x2048x1024xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"dp"}, {"tp"}, {}]>}, %arg19: tensor<4x2048x1024xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"dp"}, {"tp"}, {}]>}) -> (tensor<1024xbf16> {jax.result_info = "result[0]['layers'][0]['ln1']", sdy.sharding = #sdy.sharding<@mesh, [{}]>}, tensor<1024xbf16> {jax.result_info = "result[0]['layers'][0]['ln2']", sdy.sharding = #sdy.sharding<@mesh, [{}]>}, tensor<1024x8xbf16> {jax.result_info = "result[0]['layers'][0]['router']", sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}, tensor<8x1024x8192xbf16> {jax.result_info = "result[0]['layers'][0]['w1']", sdy.sharding = #sdy.sharding<@mesh, [{"dp"}, {}, {"tp"}]>}, tensor<8x8192x1024xbf16> {jax.result_info = "result[0]['layers'][0]['w2']", sdy.sharding = #sdy.sharding<@mesh, [{"dp"}, {"tp"}, {}]>}, tensor<16x64x1024xbf16> {jax.result_info = "result[0]['layers'][0]['wo']", sdy.sharding = #sdy.sharding<@mesh, [{"tp"}, {}, {}]>}, tensor<1024x3x16x64xbf16> {jax.result_info = "result[0]['layers'][0]['wqkv']", sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"tp"}, {}]>}, tensor<1024x8192xbf16> {jax.result_info = "result[0]['layers'][0]['ws1']", sdy.sharding = #sdy.sharding<@mesh, [{}, {"tp"}]>}, tensor<8192x1024xbf16> {jax.result_info = "result[0]['layers'][0]['ws2']", sdy.sharding = #sdy.sharding<@mesh, [{"tp"}, {}]>}, tensor<1024xbf16> {jax.result_info = "result[0]['layers'][1]['ln1']", sdy.sharding = #sdy.sharding<@mesh, [{}]>}, tensor<1024xbf16> {jax.result_info = "result[0]['layers'][1]['ln2']", sdy.sharding = #sdy.sharding<@mesh, [{}]>}, tensor<1024x8xbf16> {jax.result_info = "result[0]['layers'][1]['router']", sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}, tensor<8x1024x8192xbf16> {jax.result_info = "result[0]['layers'][1]['w1']", sdy.sharding = #sdy.sharding<@mesh, [{"dp"}, {}, {"tp"}]>}, tensor<8x8192x1024xbf16> {jax.result_info = "result[0]['layers'][1]['w2']", sdy.sharding = #sdy.sharding<@mesh, [{"dp"}, {"tp"}, {}]>}, tensor<16x64x1024xbf16> {jax.result_info = "result[0]['layers'][1]['wo']", sdy.sharding = #sdy.sharding<@mesh, [{"tp"}, {}, {}]>}, tensor<1024x3x16x64xbf16> {jax.result_info = "result[0]['layers'][1]['wqkv']", sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"tp"}, {}]>}, tensor<1024x8192xbf16> {jax.result_info = "result[0]['layers'][1]['ws1']", sdy.sharding = #sdy.sharding<@mesh, [{}, {"tp"}]>}, tensor<8192x1024xbf16> {jax.result_info = "result[0]['layers'][1]['ws2']", sdy.sharding = #sdy.sharding<@mesh, [{"tp"}, {}]>}, tensor<f32> {jax.result_info = "result[1]", sdy.sharding = #sdy.sharding<@mesh, []>}) {
    %0 = stablehlo.convert %arg18 : (tensor<4x2048x1024xbf16>) -> tensor<4x2048x1024xf32>
    %1 = stablehlo.multiply %0, %0 : tensor<4x2048x1024xf32>
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %2 = stablehlo.reduce(%1 init: %cst) applies stablehlo.add across dimensions = [2] : (tensor<4x2048x1024xf32>, tensor<f32>) -> tensor<4x2048xf32>
    %3 = stablehlo.broadcast_in_dim %2, dims = [0, 1] : (tensor<4x2048xf32>) -> tensor<4x2048x1xf32>
    %cst_0 = stablehlo.constant dense<1.024000e+03> : tensor<f32>
    %4 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<4x2048x1xf32>
    %5 = stablehlo.divide %3, %4 : tensor<4x2048x1xf32>
    %cst_1 = stablehlo.constant dense<9.99999997E-7> : tensor<f32>
    %6 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<4x2048x1xf32>
    %7 = stablehlo.add %5, %6 : tensor<4x2048x1xf32>
    %8 = stablehlo.rsqrt %7 : tensor<4x2048x1xf32>
    %9 = stablehlo.broadcast_in_dim %8, dims = [0, 1, 2] : (tensor<4x2048x1xf32>) -> tensor<4x2048x1024xf32>
    %10 = stablehlo.multiply %0, %9 : tensor<4x2048x1024xf32>
    %11 = stablehlo.convert %arg0 : (tensor<1024xbf16>) -> tensor<1024xf32>
    %12 = stablehlo.broadcast_in_dim %11, dims = [2] : (tensor<1024xf32>) -> tensor<1x1x1024xf32>
    %13 = stablehlo.broadcast_in_dim %12, dims = [0, 1, 2] : (tensor<1x1x1024xf32>) -> tensor<4x2048x1024xf32>
    %14 = stablehlo.multiply %10, %13 : tensor<4x2048x1024xf32>
    %15 = stablehlo.convert %14 : (tensor<4x2048x1024xf32>) -> tensor<4x2048x1024xbf16>
    %16 = stablehlo.dot_general %arg6, %15, contracting_dims = [0] x [2], precision = [DEFAULT, DEFAULT] : (tensor<1024x3x16x64xbf16>, tensor<4x2048x1024xbf16>) -> tensor<3x16x64x4x2048xbf16>
    %17 = stablehlo.transpose %16, dims = [0, 3, 4, 1, 2] : (tensor<3x16x64x4x2048xbf16>) -> tensor<3x4x2048x16x64xbf16>
    %18 = sdy.sharding_constraint %17 <@mesh, [{}, {"dp"}, {}, {"tp"}, {}]> : tensor<3x4x2048x16x64xbf16>
    %19 = stablehlo.slice %18 [0:1, 0:4, 0:2048, 0:16, 0:64] : (tensor<3x4x2048x16x64xbf16>) -> tensor<1x4x2048x16x64xbf16>
    %20 = stablehlo.reshape %19 : (tensor<1x4x2048x16x64xbf16>) -> tensor<4x2048x16x64xbf16>
    %21 = stablehlo.slice %18 [1:2, 0:4, 0:2048, 0:16, 0:64] : (tensor<3x4x2048x16x64xbf16>) -> tensor<1x4x2048x16x64xbf16>
    %22 = stablehlo.reshape %21 : (tensor<1x4x2048x16x64xbf16>) -> tensor<4x2048x16x64xbf16>
    %23 = stablehlo.slice %18 [2:3, 0:4, 0:2048, 0:16, 0:64] : (tensor<3x4x2048x16x64xbf16>) -> tensor<1x4x2048x16x64xbf16>
    %24 = stablehlo.reshape %23 : (tensor<1x4x2048x16x64xbf16>) -> tensor<4x2048x16x64xbf16>
    %25 = stablehlo.dot_general %20, %22, batching_dims = [0, 2] x [0, 2], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x16x64xbf16>, tensor<4x2048x16x64xbf16>) -> tensor<4x16x2048x2048xbf16>
    %26 = stablehlo.convert %25 : (tensor<4x16x2048x2048xbf16>) -> tensor<4x16x2048x2048xf32>
    %cst_2 = stablehlo.constant dense<8.000000e+00> : tensor<f32>
    %27 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<4x16x2048x2048xf32>
    %28 = stablehlo.divide %26, %27 : tensor<4x16x2048x2048xf32>
    %c = stablehlo.constant dense<true> : tensor<i1>
    %29 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i1>) -> tensor<2048x2048xi1>
    %30 = call @tril(%29) : (tensor<2048x2048xi1>) -> tensor<2048x2048xi1>
    %31 = stablehlo.broadcast_in_dim %30, dims = [2, 3] : (tensor<2048x2048xi1>) -> tensor<1x1x2048x2048xi1>
    %cst_3 = stablehlo.constant dense<-1.000000e+30> : tensor<f32>
    %32:2 = call @_where(%31, %28, %cst_3) : (tensor<1x1x2048x2048xi1>, tensor<4x16x2048x2048xf32>, tensor<f32>) -> (tensor<4x16x2048x2048xf32>, tensor<4x16x2048x2048xi1>)
    %cst_4 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %33 = stablehlo.reduce(%32#0 init: %cst_4) applies stablehlo.maximum across dimensions = [3] : (tensor<4x16x2048x2048xf32>, tensor<f32>) -> tensor<4x16x2048xf32>
    %cst_5 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %34 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<4x16x2048xf32>
    %35 = stablehlo.maximum %34, %33 : tensor<4x16x2048xf32>
    %36 = stablehlo.broadcast_in_dim %35, dims = [0, 1, 2] : (tensor<4x16x2048xf32>) -> tensor<4x16x2048x1xf32>
    %37 = stablehlo.broadcast_in_dim %36, dims = [0, 1, 2, 3] : (tensor<4x16x2048x1xf32>) -> tensor<4x16x2048x2048xf32>
    %38 = stablehlo.subtract %32#0, %37 : tensor<4x16x2048x2048xf32>
    %39 = stablehlo.exponential %38 : tensor<4x16x2048x2048xf32>
    %cst_6 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %40 = stablehlo.reduce(%39 init: %cst_6) applies stablehlo.add across dimensions = [3] : (tensor<4x16x2048x2048xf32>, tensor<f32>) -> tensor<4x16x2048xf32>
    %41 = stablehlo.broadcast_in_dim %40, dims = [0, 1, 2] : (tensor<4x16x2048xf32>) -> tensor<4x16x2048x1xf32>
    %42 = stablehlo.broadcast_in_dim %41, dims = [0, 1, 2, 3] : (tensor<4x16x2048x1xf32>) -> tensor<4x16x2048x2048xf32>
    %43 = stablehlo.divide %39, %42 : tensor<4x16x2048x2048xf32>
    %44 = stablehlo.convert %43 : (tensor<4x16x2048x2048xf32>) -> tensor<4x16x2048x2048xbf16>
    %45 = stablehlo.dot_general %24, %44, batching_dims = [0, 2] x [0, 1], contracting_dims = [1] x [3], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x16x64xbf16>, tensor<4x16x2048x2048xbf16>) -> tensor<4x16x64x2048xbf16>
    %46 = stablehlo.transpose %45, dims = [0, 3, 1, 2] : (tensor<4x16x64x2048xbf16>) -> tensor<4x2048x16x64xbf16>
    %47 = stablehlo.dot_general %46, %arg5, contracting_dims = [2, 3] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x16x64xbf16>, tensor<16x64x1024xbf16>) -> tensor<4x2048x1024xbf16>
    %48 = sdy.sharding_constraint %47 <@mesh, [{"dp"}, {"tp"}, {}]> : tensor<4x2048x1024xbf16>
    %49 = stablehlo.add %arg18, %48 : tensor<4x2048x1024xbf16>
    %50 = stablehlo.convert %49 : (tensor<4x2048x1024xbf16>) -> tensor<4x2048x1024xf32>
    %51 = stablehlo.multiply %50, %50 : tensor<4x2048x1024xf32>
    %cst_7 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %52 = stablehlo.reduce(%51 init: %cst_7) applies stablehlo.add across dimensions = [2] : (tensor<4x2048x1024xf32>, tensor<f32>) -> tensor<4x2048xf32>
    %53 = stablehlo.broadcast_in_dim %52, dims = [0, 1] : (tensor<4x2048xf32>) -> tensor<4x2048x1xf32>
    %cst_8 = stablehlo.constant dense<1.024000e+03> : tensor<f32>
    %54 = stablehlo.broadcast_in_dim %cst_8, dims = [] : (tensor<f32>) -> tensor<4x2048x1xf32>
    %55 = stablehlo.divide %53, %54 : tensor<4x2048x1xf32>
    %cst_9 = stablehlo.constant dense<9.99999997E-7> : tensor<f32>
    %56 = stablehlo.broadcast_in_dim %cst_9, dims = [] : (tensor<f32>) -> tensor<4x2048x1xf32>
    %57 = stablehlo.add %55, %56 : tensor<4x2048x1xf32>
    %58 = stablehlo.rsqrt %57 : tensor<4x2048x1xf32>
    %59 = stablehlo.divide %58, %57 : tensor<4x2048x1xf32>
    %cst_10 = stablehlo.constant dense<-5.000000e-01> : tensor<f32>
    %60 = stablehlo.broadcast_in_dim %cst_10, dims = [] : (tensor<f32>) -> tensor<4x2048x1xf32>
    %61 = stablehlo.multiply %60, %59 : tensor<4x2048x1xf32>
    %62 = stablehlo.broadcast_in_dim %58, dims = [0, 1, 2] : (tensor<4x2048x1xf32>) -> tensor<4x2048x1024xf32>
    %63 = stablehlo.multiply %50, %62 : tensor<4x2048x1024xf32>
    %64 = stablehlo.convert %arg1 : (tensor<1024xbf16>) -> tensor<1024xf32>
    %65 = stablehlo.broadcast_in_dim %64, dims = [2] : (tensor<1024xf32>) -> tensor<1x1x1024xf32>
    %66 = stablehlo.broadcast_in_dim %65, dims = [0, 1, 2] : (tensor<1x1x1024xf32>) -> tensor<4x2048x1024xf32>
    %67 = stablehlo.multiply %63, %66 : tensor<4x2048x1024xf32>
    %68 = stablehlo.convert %67 : (tensor<4x2048x1024xf32>) -> tensor<4x2048x1024xbf16>
    %69 = stablehlo.reshape %68 : (tensor<4x2048x1024xbf16>) -> tensor<8192x1024xbf16>
    %70 = stablehlo.dot_general %69, %arg2, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8192x1024xbf16>, tensor<1024x8xbf16>) -> tensor<8192x8xf32>
    %cst_11 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %71 = stablehlo.reduce(%70 init: %cst_11) applies stablehlo.maximum across dimensions = [1] : (tensor<8192x8xf32>, tensor<f32>) -> tensor<8192xf32>
    %cst_12 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %72 = stablehlo.broadcast_in_dim %cst_12, dims = [] : (tensor<f32>) -> tensor<8192xf32>
    %73 = stablehlo.maximum %72, %71 : tensor<8192xf32>
    %74 = stablehlo.broadcast_in_dim %73, dims = [0] : (tensor<8192xf32>) -> tensor<8192x1xf32>
    %75 = stablehlo.broadcast_in_dim %74, dims = [0, 1] : (tensor<8192x1xf32>) -> tensor<8192x8xf32>
    %76 = stablehlo.subtract %70, %75 : tensor<8192x8xf32>
    %77 = stablehlo.exponential %76 : tensor<8192x8xf32>
    %cst_13 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %78 = stablehlo.reduce(%77 init: %cst_13) applies stablehlo.add across dimensions = [1] : (tensor<8192x8xf32>, tensor<f32>) -> tensor<8192xf32>
    %79 = stablehlo.broadcast_in_dim %78, dims = [0] : (tensor<8192xf32>) -> tensor<8192x1xf32>
    %80 = stablehlo.broadcast_in_dim %79, dims = [0, 1] : (tensor<8192x1xf32>) -> tensor<8192x8xf32>
    %81 = stablehlo.divide %77, %80 : tensor<8192x8xf32>
    %values, %indices = chlo.top_k(%81, k = 2) : tensor<8192x8xf32> -> (tensor<8192x2xf32>, tensor<8192x2xi32>)
    %82 = stablehlo.reshape %indices : (tensor<8192x2xi32>) -> tensor<8192x2x1xi32>
    %cst_14 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %83 = stablehlo.reduce(%values init: %cst_14) applies stablehlo.add across dimensions = [1] : (tensor<8192x2xf32>, tensor<f32>) -> tensor<8192xf32>
    %84 = stablehlo.broadcast_in_dim %83, dims = [0] : (tensor<8192xf32>) -> tensor<8192x1xf32>
    %85 = stablehlo.broadcast_in_dim %84, dims = [0, 1] : (tensor<8192x1xf32>) -> tensor<8192x2xf32>
    %86 = stablehlo.divide %values, %85 : tensor<8192x2xf32>
    %87 = stablehlo.reshape %indices : (tensor<8192x2xi32>) -> tensor<16384xi32>
    %88 = call @_one_hot(%87) : (tensor<16384xi32>) -> tensor<16384x8xi32>
    %89 = call @cumsum(%88) : (tensor<16384x8xi32>) -> tensor<16384x8xi32>
    %90 = stablehlo.multiply %89, %88 : tensor<16384x8xi32>
    %c_15 = stablehlo.constant dense<0> : tensor<i32>
    %91 = stablehlo.reduce(%90 init: %c_15) applies stablehlo.add across dimensions = [1] : (tensor<16384x8xi32>, tensor<i32>) -> tensor<16384xi32>
    %c_16 = stablehlo.constant dense<1> : tensor<i32>
    %92 = stablehlo.convert %c_16 : tensor<i32>
    %93 = stablehlo.broadcast_in_dim %92, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %94 = stablehlo.subtract %91, %93 : tensor<16384xi32>
    %c_17 = stablehlo.constant dense<2560> : tensor<i32>
    %95 = stablehlo.convert %c_17 : tensor<i32>
    %96 = stablehlo.broadcast_in_dim %95, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %97 = stablehlo.compare LT, %94, %96, SIGNED : (tensor<16384xi32>, tensor<16384xi32>) -> tensor<16384xi1>
    %c_18 = stablehlo.constant dense<2560> : tensor<i32>
    %98 = call @_where_0(%97, %94, %c_18) : (tensor<16384xi1>, tensor<16384xi32>, tensor<i32>) -> tensor<16384xi32>
    %99 = stablehlo.broadcast_in_dim %69, dims = [0, 2] : (tensor<8192x1024xbf16>) -> tensor<8192x2x1024xbf16>
    %100 = stablehlo.reshape %99 : (tensor<8192x2x1024xbf16>) -> tensor<16384x1024xbf16>
    %cst_19 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %101 = stablehlo.broadcast_in_dim %cst_19, dims = [] : (tensor<bf16>) -> tensor<8x2560x1024xbf16>
    %c_20 = stablehlo.constant dense<0> : tensor<i32>
    %102 = stablehlo.convert %c_20 : tensor<i32>
    %103 = stablehlo.broadcast_in_dim %102, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %104 = stablehlo.compare LT, %87, %103, SIGNED : (tensor<16384xi32>, tensor<16384xi32>) -> tensor<16384xi1>
    %c_21 = stablehlo.constant dense<8> : tensor<i32>
    %105 = stablehlo.broadcast_in_dim %c_21, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %106 = stablehlo.add %87, %105 : tensor<16384xi32>
    %107 = stablehlo.select %104, %106, %87 : tensor<16384xi1>, tensor<16384xi32>
    %c_22 = stablehlo.constant dense<0> : tensor<i32>
    %108 = stablehlo.convert %c_22 : tensor<i32>
    %109 = stablehlo.broadcast_in_dim %108, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %110 = stablehlo.compare LT, %98, %109, SIGNED : (tensor<16384xi32>, tensor<16384xi32>) -> tensor<16384xi1>
    %c_23 = stablehlo.constant dense<2560> : tensor<i32>
    %111 = stablehlo.broadcast_in_dim %c_23, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %112 = stablehlo.add %98, %111 : tensor<16384xi32>
    %113 = stablehlo.select %110, %112, %98 : tensor<16384xi1>, tensor<16384xi32>
    %114 = stablehlo.broadcast_in_dim %107, dims = [0] : (tensor<16384xi32>) -> tensor<16384x1xi32>
    %115 = stablehlo.broadcast_in_dim %113, dims = [0] : (tensor<16384xi32>) -> tensor<16384x1xi32>
    %116 = stablehlo.concatenate %114, %115, dim = 1 : (tensor<16384x1xi32>, tensor<16384x1xi32>) -> tensor<16384x2xi32>
    %117 = stablehlo.iota dim = 0 : tensor<16384xui32>
    %118 = stablehlo.reshape %117 : (tensor<16384xui32>) -> tensor<16384x1xui32>
    %c_24 = stablehlo.constant dense<1> : tensor<ui32>
    %119 = stablehlo.broadcast_in_dim %c_24, dims = [] : (tensor<ui32>) -> tensor<16384x1024xui32>
    %120 = stablehlo.broadcast_in_dim %118, dims = [0, 1] : (tensor<16384x1xui32>) -> tensor<16384x1024xui32>
    %121 = stablehlo.add %120, %119 : tensor<16384x1024xui32>
    %c_25 = stablehlo.constant dense<0> : tensor<ui32>
    %122 = stablehlo.broadcast_in_dim %c_25, dims = [] : (tensor<ui32>) -> tensor<8x2560x1024xui32>
    %123 = "stablehlo.scatter"(%122, %116, %121) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 1>, unique_indices = false}> ({
    ^bb0(%arg20: tensor<ui32>, %arg21: tensor<ui32>):
      stablehlo.return %arg21 : tensor<ui32>
    }) : (tensor<8x2560x1024xui32>, tensor<16384x2xi32>, tensor<16384x1024xui32>) -> tensor<8x2560x1024xui32>
    %124 = "stablehlo.gather"(%123, %116) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1024>}> : (tensor<8x2560x1024xui32>, tensor<16384x2xi32>) -> tensor<16384x1024xui32>
    %c_26 = stablehlo.constant dense<0> : tensor<ui32>
    %125 = stablehlo.broadcast_in_dim %c_26, dims = [] : (tensor<ui32>) -> tensor<8x2560x1024xui32>
    %126 = stablehlo.compare EQ, %123, %125, UNSIGNED : (tensor<8x2560x1024xui32>, tensor<8x2560x1024xui32>) -> tensor<8x2560x1024xi1>
    %cst_27 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %127 = stablehlo.broadcast_in_dim %cst_27, dims = [] : (tensor<bf16>) -> tensor<8x2560x1024xbf16>
    %128 = stablehlo.select %126, %101, %127 : tensor<8x2560x1024xi1>, tensor<8x2560x1024xbf16>
    %129 = stablehlo.compare EQ, %121, %124, UNSIGNED : (tensor<16384x1024xui32>, tensor<16384x1024xui32>) -> tensor<16384x1024xi1>
    %cst_28 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %130 = stablehlo.broadcast_in_dim %cst_28, dims = [] : (tensor<bf16>) -> tensor<16384x1024xbf16>
    %131 = stablehlo.select %129, %100, %130 : tensor<16384x1024xi1>, tensor<16384x1024xbf16>
    %132 = stablehlo.compare EQ, %121, %124, UNSIGNED : (tensor<16384x1024xui32>, tensor<16384x1024xui32>) -> tensor<16384x1024xi1>
    %133 = "stablehlo.scatter"(%128, %116, %131) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 1>, unique_indices = false}> ({
    ^bb0(%arg20: tensor<bf16>, %arg21: tensor<bf16>):
      %885 = stablehlo.add %arg20, %arg21 : tensor<bf16>
      stablehlo.return %885 : tensor<bf16>
    }) : (tensor<8x2560x1024xbf16>, tensor<16384x2xi32>, tensor<16384x1024xbf16>) -> tensor<8x2560x1024xbf16>
    %134 = "stablehlo.all_gather"(%133) <{all_gather_dim = 1 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<0> : tensor<1x1xi64>, use_global_device_ids}> : (tensor<8x2560x1024xbf16>) -> tensor<8x2560x1024xbf16>
    %135 = stablehlo.dot_general %134, %arg3, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<8x2560x1024xbf16>, tensor<8x1024x8192xbf16>) -> tensor<8x2560x8192xbf16>
    %136 = stablehlo.multiply %135, %135 : tensor<8x2560x8192xbf16>
    %137 = stablehlo.multiply %136, %135 : tensor<8x2560x8192xbf16>
    %138 = stablehlo.multiply %135, %135 : tensor<8x2560x8192xbf16>
    %cst_29 = stablehlo.constant dense<3.000000e+00> : tensor<bf16>
    %139 = stablehlo.broadcast_in_dim %cst_29, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %140 = stablehlo.multiply %139, %138 : tensor<8x2560x8192xbf16>
    %cst_30 = stablehlo.constant dense<4.471500e-02> : tensor<f32>
    %141 = stablehlo.convert %cst_30 : (tensor<f32>) -> tensor<bf16>
    %142 = stablehlo.broadcast_in_dim %141, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %143 = stablehlo.multiply %142, %137 : tensor<8x2560x8192xbf16>
    %144 = stablehlo.add %135, %143 : tensor<8x2560x8192xbf16>
    %cst_31 = stablehlo.constant dense<7.968750e-01> : tensor<bf16>
    %145 = stablehlo.broadcast_in_dim %cst_31, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %146 = stablehlo.multiply %145, %144 : tensor<8x2560x8192xbf16>
    %147 = stablehlo.tanh %146 : tensor<8x2560x8192xbf16>
    %cst_32 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
    %148 = stablehlo.broadcast_in_dim %cst_32, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %149 = stablehlo.add %148, %147 : tensor<8x2560x8192xbf16>
    %cst_33 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
    %150 = stablehlo.broadcast_in_dim %cst_33, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %151 = stablehlo.subtract %150, %147 : tensor<8x2560x8192xbf16>
    %152 = stablehlo.multiply %149, %151 : tensor<8x2560x8192xbf16>
    %cst_34 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %153 = stablehlo.convert %cst_34 : (tensor<f32>) -> tensor<bf16>
    %154 = stablehlo.broadcast_in_dim %153, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %155 = stablehlo.add %154, %147 : tensor<8x2560x8192xbf16>
    %cst_35 = stablehlo.constant dense<5.000000e-01> : tensor<f32>
    %156 = stablehlo.convert %cst_35 : (tensor<f32>) -> tensor<bf16>
    %157 = stablehlo.broadcast_in_dim %156, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %158 = stablehlo.multiply %157, %155 : tensor<8x2560x8192xbf16>
    %159 = stablehlo.multiply %135, %158 : tensor<8x2560x8192xbf16>
    %160 = stablehlo.dot_general %159, %arg4, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<8x2560x8192xbf16>, tensor<8x8192x1024xbf16>) -> tensor<8x2560x1024xbf16>
    %161 = "stablehlo.reduce_scatter"(%160) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<0> : tensor<1x1xi64>, scatter_dimension = 1 : i64, use_global_device_ids}> ({
    ^bb0(%arg20: tensor<bf16>, %arg21: tensor<bf16>):
      %885 = stablehlo.add %arg20, %arg21 : tensor<bf16>
      stablehlo.return %885 : tensor<bf16>
    }) : (tensor<8x2560x1024xbf16>) -> tensor<8x2560x1024xbf16>
    %c_36 = stablehlo.constant dense<0> : tensor<i32>
    %162 = stablehlo.convert %c_36 : tensor<i32>
    %163 = stablehlo.broadcast_in_dim %162, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %164 = stablehlo.compare LT, %87, %163, SIGNED : (tensor<16384xi32>, tensor<16384xi32>) -> tensor<16384xi1>
    %c_37 = stablehlo.constant dense<8> : tensor<i32>
    %165 = stablehlo.broadcast_in_dim %c_37, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %166 = stablehlo.add %87, %165 : tensor<16384xi32>
    %167 = stablehlo.select %164, %166, %87 : tensor<16384xi1>, tensor<16384xi32>
    %c_38 = stablehlo.constant dense<0> : tensor<i32>
    %168 = stablehlo.convert %c_38 : tensor<i32>
    %169 = stablehlo.broadcast_in_dim %168, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %170 = stablehlo.compare LT, %98, %169, SIGNED : (tensor<16384xi32>, tensor<16384xi32>) -> tensor<16384xi1>
    %c_39 = stablehlo.constant dense<2560> : tensor<i32>
    %171 = stablehlo.broadcast_in_dim %c_39, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %172 = stablehlo.add %98, %171 : tensor<16384xi32>
    %173 = stablehlo.select %170, %172, %98 : tensor<16384xi1>, tensor<16384xi32>
    %174 = stablehlo.broadcast_in_dim %167, dims = [0] : (tensor<16384xi32>) -> tensor<16384x1xi32>
    %175 = stablehlo.broadcast_in_dim %173, dims = [0] : (tensor<16384xi32>) -> tensor<16384x1xi32>
    %176 = stablehlo.concatenate %174, %175, dim = 1 : (tensor<16384x1xi32>, tensor<16384x1xi32>) -> tensor<16384x2xi32>
    %c_40 = stablehlo.constant dense<[7, 2559]> : tensor<2xi32>
    %c_41 = stablehlo.constant dense<0> : tensor<i32>
    %177 = stablehlo.broadcast_in_dim %c_41, dims = [] : (tensor<i32>) -> tensor<16384x2xi32>
    %178 = stablehlo.compare GE, %176, %177, SIGNED : (tensor<16384x2xi32>, tensor<16384x2xi32>) -> tensor<16384x2xi1>
    %179 = stablehlo.broadcast_in_dim %c_40, dims = [1] : (tensor<2xi32>) -> tensor<1x2xi32>
    %180 = stablehlo.broadcast_in_dim %179, dims = [0, 1] : (tensor<1x2xi32>) -> tensor<16384x2xi32>
    %181 = stablehlo.compare LE, %176, %180, SIGNED : (tensor<16384x2xi32>, tensor<16384x2xi32>) -> tensor<16384x2xi1>
    %182 = stablehlo.and %178, %181 : tensor<16384x2xi1>
    %c_42 = stablehlo.constant dense<true> : tensor<i1>
    %183 = stablehlo.reduce(%182 init: %c_42) applies stablehlo.and across dimensions = [1] : (tensor<16384x2xi1>, tensor<i1>) -> tensor<16384xi1>
    %184 = "stablehlo.gather"(%161, %176) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1024>}> : (tensor<8x2560x1024xbf16>, tensor<16384x2xi32>) -> tensor<16384x1024xbf16>
    %185 = stablehlo.broadcast_in_dim %183, dims = [0] : (tensor<16384xi1>) -> tensor<16384x1024xi1>
    %cst_43 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %186 = stablehlo.broadcast_in_dim %cst_43, dims = [] : (tensor<bf16>) -> tensor<16384x1024xbf16>
    %187 = stablehlo.select %185, %184, %186 : tensor<16384x1024xi1>, tensor<16384x1024xbf16>
    %188 = stablehlo.reshape %187 : (tensor<16384x1024xbf16>) -> tensor<8192x2x1024xbf16>
    %189 = stablehlo.broadcast_in_dim %86, dims = [0, 1] : (tensor<8192x2xf32>) -> tensor<8192x2x1xf32>
    %190 = stablehlo.convert %189 : (tensor<8192x2x1xf32>) -> tensor<8192x2x1xbf16>
    %191 = stablehlo.broadcast_in_dim %190, dims = [0, 1, 2] : (tensor<8192x2x1xbf16>) -> tensor<8192x2x1024xbf16>
    %192 = stablehlo.multiply %188, %191 : tensor<8192x2x1024xbf16>
    %193 = stablehlo.convert %192 : (tensor<8192x2x1024xbf16>) -> tensor<8192x2x1024xf32>
    %cst_44 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %194 = stablehlo.reduce(%193 init: %cst_44) applies stablehlo.add across dimensions = [1] : (tensor<8192x2x1024xf32>, tensor<f32>) -> tensor<8192x1024xf32>
    %195 = stablehlo.convert %194 : (tensor<8192x1024xf32>) -> tensor<8192x1024xbf16>
    %196 = stablehlo.reshape %195 : (tensor<8192x1024xbf16>) -> tensor<4x2048x1024xbf16>
    %197 = stablehlo.broadcast_in_dim %141, dims = [] : (tensor<bf16>) -> tensor<1xbf16>
    %198 = stablehlo.broadcast_in_dim %cst_31, dims = [] : (tensor<bf16>) -> tensor<1xbf16>
    %199 = stablehlo.broadcast_in_dim %156, dims = [] : (tensor<bf16>) -> tensor<1xbf16>
    %200 = stablehlo.dot_general %68, %arg7, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x1024xbf16>, tensor<1024x8192xbf16>) -> tensor<4x2048x8192xbf16>
    %201 = sdy.sharding_constraint %200 <@mesh, [{"dp"}, {}, {"tp"}]> : tensor<4x2048x8192xbf16>
    %202 = stablehlo.multiply %201, %201 : tensor<4x2048x8192xbf16>
    %203 = stablehlo.multiply %202, %201 : tensor<4x2048x8192xbf16>
    %204 = stablehlo.multiply %201, %201 : tensor<4x2048x8192xbf16>
    %cst_45 = stablehlo.constant dense<3.000000e+00> : tensor<bf16>
    %205 = stablehlo.broadcast_in_dim %cst_45, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %206 = stablehlo.multiply %205, %204 : tensor<4x2048x8192xbf16>
    %cst_46 = stablehlo.constant dense<4.467770e-02> : tensor<bf16>
    %207 = stablehlo.broadcast_in_dim %cst_46, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %208 = stablehlo.multiply %207, %203 : tensor<4x2048x8192xbf16>
    %209 = stablehlo.add %201, %208 : tensor<4x2048x8192xbf16>
    %cst_47 = stablehlo.constant dense<7.968750e-01> : tensor<bf16>
    %210 = stablehlo.broadcast_in_dim %cst_47, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %211 = stablehlo.multiply %210, %209 : tensor<4x2048x8192xbf16>
    %212 = stablehlo.tanh %211 : tensor<4x2048x8192xbf16>
    %cst_48 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
    %213 = stablehlo.broadcast_in_dim %cst_48, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %214 = stablehlo.add %213, %212 : tensor<4x2048x8192xbf16>
    %cst_49 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
    %215 = stablehlo.broadcast_in_dim %cst_49, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %216 = stablehlo.subtract %215, %212 : tensor<4x2048x8192xbf16>
    %217 = stablehlo.multiply %214, %216 : tensor<4x2048x8192xbf16>
    %cst_50 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
    %218 = stablehlo.broadcast_in_dim %cst_50, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %219 = stablehlo.add %218, %212 : tensor<4x2048x8192xbf16>
    %cst_51 = stablehlo.constant dense<5.000000e-01> : tensor<bf16>
    %220 = stablehlo.broadcast_in_dim %cst_51, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %221 = stablehlo.multiply %220, %219 : tensor<4x2048x8192xbf16>
    %222 = stablehlo.multiply %201, %221 : tensor<4x2048x8192xbf16>
    %223 = stablehlo.dot_general %222, %arg8, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x8192xbf16>, tensor<8192x1024xbf16>) -> tensor<4x2048x1024xbf16>
    %224 = sdy.sharding_constraint %223 <@mesh, [{"dp"}, {"tp"}, {}]> : tensor<4x2048x1024xbf16>
    %225 = stablehlo.add %196, %224 : tensor<4x2048x1024xbf16>
    %226 = stablehlo.add %49, %225 : tensor<4x2048x1024xbf16>
    %227 = stablehlo.convert %226 : (tensor<4x2048x1024xbf16>) -> tensor<4x2048x1024xf32>
    %228 = stablehlo.multiply %227, %227 : tensor<4x2048x1024xf32>
    %cst_52 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %229 = stablehlo.reduce(%228 init: %cst_52) applies stablehlo.add across dimensions = [2] : (tensor<4x2048x1024xf32>, tensor<f32>) -> tensor<4x2048xf32>
    %230 = stablehlo.broadcast_in_dim %229, dims = [0, 1] : (tensor<4x2048xf32>) -> tensor<4x2048x1xf32>
    %cst_53 = stablehlo.constant dense<1.024000e+03> : tensor<f32>
    %231 = stablehlo.broadcast_in_dim %cst_53, dims = [] : (tensor<f32>) -> tensor<4x2048x1xf32>
    %232 = stablehlo.divide %230, %231 : tensor<4x2048x1xf32>
    %cst_54 = stablehlo.constant dense<9.99999997E-7> : tensor<f32>
    %233 = stablehlo.broadcast_in_dim %cst_54, dims = [] : (tensor<f32>) -> tensor<4x2048x1xf32>
    %234 = stablehlo.add %232, %233 : tensor<4x2048x1xf32>
    %235 = stablehlo.rsqrt %234 : tensor<4x2048x1xf32>
    %236 = stablehlo.divide %235, %234 : tensor<4x2048x1xf32>
    %cst_55 = stablehlo.constant dense<-5.000000e-01> : tensor<f32>
    %237 = stablehlo.broadcast_in_dim %cst_55, dims = [] : (tensor<f32>) -> tensor<4x2048x1xf32>
    %238 = stablehlo.multiply %237, %236 : tensor<4x2048x1xf32>
    %239 = stablehlo.broadcast_in_dim %235, dims = [0, 1, 2] : (tensor<4x2048x1xf32>) -> tensor<4x2048x1024xf32>
    %240 = stablehlo.multiply %227, %239 : tensor<4x2048x1024xf32>
    %241 = stablehlo.convert %arg9 : (tensor<1024xbf16>) -> tensor<1024xf32>
    %242 = stablehlo.broadcast_in_dim %241, dims = [2] : (tensor<1024xf32>) -> tensor<1x1x1024xf32>
    %243 = stablehlo.broadcast_in_dim %242, dims = [0, 1, 2] : (tensor<1x1x1024xf32>) -> tensor<4x2048x1024xf32>
    %244 = stablehlo.multiply %240, %243 : tensor<4x2048x1024xf32>
    %245 = stablehlo.convert %244 : (tensor<4x2048x1024xf32>) -> tensor<4x2048x1024xbf16>
    %246 = stablehlo.dot_general %arg15, %245, contracting_dims = [0] x [2], precision = [DEFAULT, DEFAULT] : (tensor<1024x3x16x64xbf16>, tensor<4x2048x1024xbf16>) -> tensor<3x16x64x4x2048xbf16>
    %247 = stablehlo.transpose %246, dims = [0, 3, 4, 1, 2] : (tensor<3x16x64x4x2048xbf16>) -> tensor<3x4x2048x16x64xbf16>
    %248 = sdy.sharding_constraint %247 <@mesh, [{}, {"dp"}, {}, {"tp"}, {}]> : tensor<3x4x2048x16x64xbf16>
    %249 = stablehlo.slice %248 [0:1, 0:4, 0:2048, 0:16, 0:64] : (tensor<3x4x2048x16x64xbf16>) -> tensor<1x4x2048x16x64xbf16>
    %250 = stablehlo.reshape %249 : (tensor<1x4x2048x16x64xbf16>) -> tensor<4x2048x16x64xbf16>
    %251 = stablehlo.slice %248 [1:2, 0:4, 0:2048, 0:16, 0:64] : (tensor<3x4x2048x16x64xbf16>) -> tensor<1x4x2048x16x64xbf16>
    %252 = stablehlo.reshape %251 : (tensor<1x4x2048x16x64xbf16>) -> tensor<4x2048x16x64xbf16>
    %253 = stablehlo.slice %248 [2:3, 0:4, 0:2048, 0:16, 0:64] : (tensor<3x4x2048x16x64xbf16>) -> tensor<1x4x2048x16x64xbf16>
    %254 = stablehlo.reshape %253 : (tensor<1x4x2048x16x64xbf16>) -> tensor<4x2048x16x64xbf16>
    %255 = stablehlo.dot_general %250, %252, batching_dims = [0, 2] x [0, 2], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x16x64xbf16>, tensor<4x2048x16x64xbf16>) -> tensor<4x16x2048x2048xbf16>
    %256 = stablehlo.convert %255 : (tensor<4x16x2048x2048xbf16>) -> tensor<4x16x2048x2048xf32>
    %cst_56 = stablehlo.constant dense<8.000000e+00> : tensor<f32>
    %257 = stablehlo.broadcast_in_dim %cst_56, dims = [] : (tensor<f32>) -> tensor<4x16x2048x2048xf32>
    %258 = stablehlo.divide %256, %257 : tensor<4x16x2048x2048xf32>
    %c_57 = stablehlo.constant dense<true> : tensor<i1>
    %259 = stablehlo.broadcast_in_dim %c_57, dims = [] : (tensor<i1>) -> tensor<2048x2048xi1>
    %260 = call @tril(%259) : (tensor<2048x2048xi1>) -> tensor<2048x2048xi1>
    %261 = stablehlo.broadcast_in_dim %260, dims = [2, 3] : (tensor<2048x2048xi1>) -> tensor<1x1x2048x2048xi1>
    %cst_58 = stablehlo.constant dense<-1.000000e+30> : tensor<f32>
    %262:2 = call @_where(%261, %258, %cst_58) : (tensor<1x1x2048x2048xi1>, tensor<4x16x2048x2048xf32>, tensor<f32>) -> (tensor<4x16x2048x2048xf32>, tensor<4x16x2048x2048xi1>)
    %cst_59 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %263 = stablehlo.reduce(%262#0 init: %cst_59) applies stablehlo.maximum across dimensions = [3] : (tensor<4x16x2048x2048xf32>, tensor<f32>) -> tensor<4x16x2048xf32>
    %cst_60 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %264 = stablehlo.broadcast_in_dim %cst_60, dims = [] : (tensor<f32>) -> tensor<4x16x2048xf32>
    %265 = stablehlo.maximum %264, %263 : tensor<4x16x2048xf32>
    %266 = stablehlo.broadcast_in_dim %265, dims = [0, 1, 2] : (tensor<4x16x2048xf32>) -> tensor<4x16x2048x1xf32>
    %267 = stablehlo.broadcast_in_dim %266, dims = [0, 1, 2, 3] : (tensor<4x16x2048x1xf32>) -> tensor<4x16x2048x2048xf32>
    %268 = stablehlo.subtract %262#0, %267 : tensor<4x16x2048x2048xf32>
    %269 = stablehlo.exponential %268 : tensor<4x16x2048x2048xf32>
    %cst_61 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %270 = stablehlo.reduce(%269 init: %cst_61) applies stablehlo.add across dimensions = [3] : (tensor<4x16x2048x2048xf32>, tensor<f32>) -> tensor<4x16x2048xf32>
    %271 = stablehlo.broadcast_in_dim %270, dims = [0, 1, 2] : (tensor<4x16x2048xf32>) -> tensor<4x16x2048x1xf32>
    %272 = stablehlo.broadcast_in_dim %271, dims = [0, 1, 2, 3] : (tensor<4x16x2048x1xf32>) -> tensor<4x16x2048x2048xf32>
    %273 = stablehlo.divide %269, %272 : tensor<4x16x2048x2048xf32>
    %274 = stablehlo.convert %273 : (tensor<4x16x2048x2048xf32>) -> tensor<4x16x2048x2048xbf16>
    %275 = stablehlo.dot_general %254, %274, batching_dims = [0, 2] x [0, 1], contracting_dims = [1] x [3], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x16x64xbf16>, tensor<4x16x2048x2048xbf16>) -> tensor<4x16x64x2048xbf16>
    %276 = stablehlo.transpose %275, dims = [0, 3, 1, 2] : (tensor<4x16x64x2048xbf16>) -> tensor<4x2048x16x64xbf16>
    %277 = stablehlo.dot_general %276, %arg14, contracting_dims = [2, 3] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x16x64xbf16>, tensor<16x64x1024xbf16>) -> tensor<4x2048x1024xbf16>
    %278 = sdy.sharding_constraint %277 <@mesh, [{"dp"}, {"tp"}, {}]> : tensor<4x2048x1024xbf16>
    %279 = stablehlo.add %226, %278 : tensor<4x2048x1024xbf16>
    %280 = stablehlo.convert %279 : (tensor<4x2048x1024xbf16>) -> tensor<4x2048x1024xf32>
    %281 = stablehlo.multiply %280, %280 : tensor<4x2048x1024xf32>
    %cst_62 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %282 = stablehlo.reduce(%281 init: %cst_62) applies stablehlo.add across dimensions = [2] : (tensor<4x2048x1024xf32>, tensor<f32>) -> tensor<4x2048xf32>
    %283 = stablehlo.broadcast_in_dim %282, dims = [0, 1] : (tensor<4x2048xf32>) -> tensor<4x2048x1xf32>
    %cst_63 = stablehlo.constant dense<1.024000e+03> : tensor<f32>
    %284 = stablehlo.broadcast_in_dim %cst_63, dims = [] : (tensor<f32>) -> tensor<4x2048x1xf32>
    %285 = stablehlo.divide %283, %284 : tensor<4x2048x1xf32>
    %cst_64 = stablehlo.constant dense<9.99999997E-7> : tensor<f32>
    %286 = stablehlo.broadcast_in_dim %cst_64, dims = [] : (tensor<f32>) -> tensor<4x2048x1xf32>
    %287 = stablehlo.add %285, %286 : tensor<4x2048x1xf32>
    %288 = stablehlo.rsqrt %287 : tensor<4x2048x1xf32>
    %289 = stablehlo.divide %288, %287 : tensor<4x2048x1xf32>
    %cst_65 = stablehlo.constant dense<-5.000000e-01> : tensor<f32>
    %290 = stablehlo.broadcast_in_dim %cst_65, dims = [] : (tensor<f32>) -> tensor<4x2048x1xf32>
    %291 = stablehlo.multiply %290, %289 : tensor<4x2048x1xf32>
    %292 = stablehlo.broadcast_in_dim %288, dims = [0, 1, 2] : (tensor<4x2048x1xf32>) -> tensor<4x2048x1024xf32>
    %293 = stablehlo.multiply %280, %292 : tensor<4x2048x1024xf32>
    %294 = stablehlo.convert %arg10 : (tensor<1024xbf16>) -> tensor<1024xf32>
    %295 = stablehlo.broadcast_in_dim %294, dims = [2] : (tensor<1024xf32>) -> tensor<1x1x1024xf32>
    %296 = stablehlo.broadcast_in_dim %295, dims = [0, 1, 2] : (tensor<1x1x1024xf32>) -> tensor<4x2048x1024xf32>
    %297 = stablehlo.multiply %293, %296 : tensor<4x2048x1024xf32>
    %298 = stablehlo.convert %297 : (tensor<4x2048x1024xf32>) -> tensor<4x2048x1024xbf16>
    %299 = stablehlo.reshape %298 : (tensor<4x2048x1024xbf16>) -> tensor<8192x1024xbf16>
    %300 = stablehlo.dot_general %299, %arg11, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8192x1024xbf16>, tensor<1024x8xbf16>) -> tensor<8192x8xf32>
    %cst_66 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %301 = stablehlo.reduce(%300 init: %cst_66) applies stablehlo.maximum across dimensions = [1] : (tensor<8192x8xf32>, tensor<f32>) -> tensor<8192xf32>
    %cst_67 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %302 = stablehlo.broadcast_in_dim %cst_67, dims = [] : (tensor<f32>) -> tensor<8192xf32>
    %303 = stablehlo.maximum %302, %301 : tensor<8192xf32>
    %304 = stablehlo.broadcast_in_dim %303, dims = [0] : (tensor<8192xf32>) -> tensor<8192x1xf32>
    %305 = stablehlo.broadcast_in_dim %304, dims = [0, 1] : (tensor<8192x1xf32>) -> tensor<8192x8xf32>
    %306 = stablehlo.subtract %300, %305 : tensor<8192x8xf32>
    %307 = stablehlo.exponential %306 : tensor<8192x8xf32>
    %cst_68 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %308 = stablehlo.reduce(%307 init: %cst_68) applies stablehlo.add across dimensions = [1] : (tensor<8192x8xf32>, tensor<f32>) -> tensor<8192xf32>
    %309 = stablehlo.broadcast_in_dim %308, dims = [0] : (tensor<8192xf32>) -> tensor<8192x1xf32>
    %310 = stablehlo.broadcast_in_dim %309, dims = [0, 1] : (tensor<8192x1xf32>) -> tensor<8192x8xf32>
    %311 = stablehlo.divide %307, %310 : tensor<8192x8xf32>
    %values_69, %indices_70 = chlo.top_k(%311, k = 2) : tensor<8192x8xf32> -> (tensor<8192x2xf32>, tensor<8192x2xi32>)
    %312 = stablehlo.reshape %indices_70 : (tensor<8192x2xi32>) -> tensor<8192x2x1xi32>
    %cst_71 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %313 = stablehlo.reduce(%values_69 init: %cst_71) applies stablehlo.add across dimensions = [1] : (tensor<8192x2xf32>, tensor<f32>) -> tensor<8192xf32>
    %314 = stablehlo.broadcast_in_dim %313, dims = [0] : (tensor<8192xf32>) -> tensor<8192x1xf32>
    %315 = stablehlo.broadcast_in_dim %314, dims = [0, 1] : (tensor<8192x1xf32>) -> tensor<8192x2xf32>
    %316 = stablehlo.divide %values_69, %315 : tensor<8192x2xf32>
    %317 = stablehlo.reshape %indices_70 : (tensor<8192x2xi32>) -> tensor<16384xi32>
    %318 = call @_one_hot(%317) : (tensor<16384xi32>) -> tensor<16384x8xi32>
    %319 = call @cumsum(%318) : (tensor<16384x8xi32>) -> tensor<16384x8xi32>
    %320 = stablehlo.multiply %319, %318 : tensor<16384x8xi32>
    %c_72 = stablehlo.constant dense<0> : tensor<i32>
    %321 = stablehlo.reduce(%320 init: %c_72) applies stablehlo.add across dimensions = [1] : (tensor<16384x8xi32>, tensor<i32>) -> tensor<16384xi32>
    %c_73 = stablehlo.constant dense<1> : tensor<i32>
    %322 = stablehlo.convert %c_73 : tensor<i32>
    %323 = stablehlo.broadcast_in_dim %322, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %324 = stablehlo.subtract %321, %323 : tensor<16384xi32>
    %c_74 = stablehlo.constant dense<2560> : tensor<i32>
    %325 = stablehlo.convert %c_74 : tensor<i32>
    %326 = stablehlo.broadcast_in_dim %325, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %327 = stablehlo.compare LT, %324, %326, SIGNED : (tensor<16384xi32>, tensor<16384xi32>) -> tensor<16384xi1>
    %c_75 = stablehlo.constant dense<2560> : tensor<i32>
    %328 = call @_where_0(%327, %324, %c_75) : (tensor<16384xi1>, tensor<16384xi32>, tensor<i32>) -> tensor<16384xi32>
    %329 = stablehlo.broadcast_in_dim %299, dims = [0, 2] : (tensor<8192x1024xbf16>) -> tensor<8192x2x1024xbf16>
    %330 = stablehlo.reshape %329 : (tensor<8192x2x1024xbf16>) -> tensor<16384x1024xbf16>
    %cst_76 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %331 = stablehlo.broadcast_in_dim %cst_76, dims = [] : (tensor<bf16>) -> tensor<8x2560x1024xbf16>
    %c_77 = stablehlo.constant dense<0> : tensor<i32>
    %332 = stablehlo.convert %c_77 : tensor<i32>
    %333 = stablehlo.broadcast_in_dim %332, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %334 = stablehlo.compare LT, %317, %333, SIGNED : (tensor<16384xi32>, tensor<16384xi32>) -> tensor<16384xi1>
    %c_78 = stablehlo.constant dense<8> : tensor<i32>
    %335 = stablehlo.broadcast_in_dim %c_78, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %336 = stablehlo.add %317, %335 : tensor<16384xi32>
    %337 = stablehlo.select %334, %336, %317 : tensor<16384xi1>, tensor<16384xi32>
    %c_79 = stablehlo.constant dense<0> : tensor<i32>
    %338 = stablehlo.convert %c_79 : tensor<i32>
    %339 = stablehlo.broadcast_in_dim %338, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %340 = stablehlo.compare LT, %328, %339, SIGNED : (tensor<16384xi32>, tensor<16384xi32>) -> tensor<16384xi1>
    %c_80 = stablehlo.constant dense<2560> : tensor<i32>
    %341 = stablehlo.broadcast_in_dim %c_80, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %342 = stablehlo.add %328, %341 : tensor<16384xi32>
    %343 = stablehlo.select %340, %342, %328 : tensor<16384xi1>, tensor<16384xi32>
    %344 = stablehlo.broadcast_in_dim %337, dims = [0] : (tensor<16384xi32>) -> tensor<16384x1xi32>
    %345 = stablehlo.broadcast_in_dim %343, dims = [0] : (tensor<16384xi32>) -> tensor<16384x1xi32>
    %346 = stablehlo.concatenate %344, %345, dim = 1 : (tensor<16384x1xi32>, tensor<16384x1xi32>) -> tensor<16384x2xi32>
    %347 = stablehlo.iota dim = 0 : tensor<16384xui32>
    %348 = stablehlo.reshape %347 : (tensor<16384xui32>) -> tensor<16384x1xui32>
    %c_81 = stablehlo.constant dense<1> : tensor<ui32>
    %349 = stablehlo.broadcast_in_dim %c_81, dims = [] : (tensor<ui32>) -> tensor<16384x1024xui32>
    %350 = stablehlo.broadcast_in_dim %348, dims = [0, 1] : (tensor<16384x1xui32>) -> tensor<16384x1024xui32>
    %351 = stablehlo.add %350, %349 : tensor<16384x1024xui32>
    %c_82 = stablehlo.constant dense<0> : tensor<ui32>
    %352 = stablehlo.broadcast_in_dim %c_82, dims = [] : (tensor<ui32>) -> tensor<8x2560x1024xui32>
    %353 = "stablehlo.scatter"(%352, %346, %351) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 1>, unique_indices = false}> ({
    ^bb0(%arg20: tensor<ui32>, %arg21: tensor<ui32>):
      stablehlo.return %arg21 : tensor<ui32>
    }) : (tensor<8x2560x1024xui32>, tensor<16384x2xi32>, tensor<16384x1024xui32>) -> tensor<8x2560x1024xui32>
    %354 = "stablehlo.gather"(%353, %346) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1024>}> : (tensor<8x2560x1024xui32>, tensor<16384x2xi32>) -> tensor<16384x1024xui32>
    %c_83 = stablehlo.constant dense<0> : tensor<ui32>
    %355 = stablehlo.broadcast_in_dim %c_83, dims = [] : (tensor<ui32>) -> tensor<8x2560x1024xui32>
    %356 = stablehlo.compare EQ, %353, %355, UNSIGNED : (tensor<8x2560x1024xui32>, tensor<8x2560x1024xui32>) -> tensor<8x2560x1024xi1>
    %cst_84 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %357 = stablehlo.broadcast_in_dim %cst_84, dims = [] : (tensor<bf16>) -> tensor<8x2560x1024xbf16>
    %358 = stablehlo.select %356, %331, %357 : tensor<8x2560x1024xi1>, tensor<8x2560x1024xbf16>
    %359 = stablehlo.compare EQ, %351, %354, UNSIGNED : (tensor<16384x1024xui32>, tensor<16384x1024xui32>) -> tensor<16384x1024xi1>
    %cst_85 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %360 = stablehlo.broadcast_in_dim %cst_85, dims = [] : (tensor<bf16>) -> tensor<16384x1024xbf16>
    %361 = stablehlo.select %359, %330, %360 : tensor<16384x1024xi1>, tensor<16384x1024xbf16>
    %362 = stablehlo.compare EQ, %351, %354, UNSIGNED : (tensor<16384x1024xui32>, tensor<16384x1024xui32>) -> tensor<16384x1024xi1>
    %363 = "stablehlo.scatter"(%358, %346, %361) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 1>, unique_indices = false}> ({
    ^bb0(%arg20: tensor<bf16>, %arg21: tensor<bf16>):
      %885 = stablehlo.add %arg20, %arg21 : tensor<bf16>
      stablehlo.return %885 : tensor<bf16>
    }) : (tensor<8x2560x1024xbf16>, tensor<16384x2xi32>, tensor<16384x1024xbf16>) -> tensor<8x2560x1024xbf16>
    %364 = "stablehlo.all_gather"(%363) <{all_gather_dim = 1 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<0> : tensor<1x1xi64>, use_global_device_ids}> : (tensor<8x2560x1024xbf16>) -> tensor<8x2560x1024xbf16>
    %365 = stablehlo.dot_general %364, %arg12, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<8x2560x1024xbf16>, tensor<8x1024x8192xbf16>) -> tensor<8x2560x8192xbf16>
    %366 = stablehlo.multiply %365, %365 : tensor<8x2560x8192xbf16>
    %367 = stablehlo.multiply %366, %365 : tensor<8x2560x8192xbf16>
    %368 = stablehlo.multiply %365, %365 : tensor<8x2560x8192xbf16>
    %cst_86 = stablehlo.constant dense<3.000000e+00> : tensor<bf16>
    %369 = stablehlo.broadcast_in_dim %cst_86, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %370 = stablehlo.multiply %369, %368 : tensor<8x2560x8192xbf16>
    %cst_87 = stablehlo.constant dense<4.471500e-02> : tensor<f32>
    %371 = stablehlo.convert %cst_87 : (tensor<f32>) -> tensor<bf16>
    %372 = stablehlo.broadcast_in_dim %371, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %373 = stablehlo.multiply %372, %367 : tensor<8x2560x8192xbf16>
    %374 = stablehlo.add %365, %373 : tensor<8x2560x8192xbf16>
    %cst_88 = stablehlo.constant dense<7.968750e-01> : tensor<bf16>
    %375 = stablehlo.broadcast_in_dim %cst_88, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %376 = stablehlo.multiply %375, %374 : tensor<8x2560x8192xbf16>
    %377 = stablehlo.tanh %376 : tensor<8x2560x8192xbf16>
    %cst_89 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
    %378 = stablehlo.broadcast_in_dim %cst_89, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %379 = stablehlo.add %378, %377 : tensor<8x2560x8192xbf16>
    %cst_90 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
    %380 = stablehlo.broadcast_in_dim %cst_90, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %381 = stablehlo.subtract %380, %377 : tensor<8x2560x8192xbf16>
    %382 = stablehlo.multiply %379, %381 : tensor<8x2560x8192xbf16>
    %cst_91 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %383 = stablehlo.convert %cst_91 : (tensor<f32>) -> tensor<bf16>
    %384 = stablehlo.broadcast_in_dim %383, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %385 = stablehlo.add %384, %377 : tensor<8x2560x8192xbf16>
    %cst_92 = stablehlo.constant dense<5.000000e-01> : tensor<f32>
    %386 = stablehlo.convert %cst_92 : (tensor<f32>) -> tensor<bf16>
    %387 = stablehlo.broadcast_in_dim %386, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %388 = stablehlo.multiply %387, %385 : tensor<8x2560x8192xbf16>
    %389 = stablehlo.multiply %365, %388 : tensor<8x2560x8192xbf16>
    %390 = stablehlo.dot_general %389, %arg13, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<8x2560x8192xbf16>, tensor<8x8192x1024xbf16>) -> tensor<8x2560x1024xbf16>
    %391 = "stablehlo.reduce_scatter"(%390) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<0> : tensor<1x1xi64>, scatter_dimension = 1 : i64, use_global_device_ids}> ({
    ^bb0(%arg20: tensor<bf16>, %arg21: tensor<bf16>):
      %885 = stablehlo.add %arg20, %arg21 : tensor<bf16>
      stablehlo.return %885 : tensor<bf16>
    }) : (tensor<8x2560x1024xbf16>) -> tensor<8x2560x1024xbf16>
    %c_93 = stablehlo.constant dense<0> : tensor<i32>
    %392 = stablehlo.convert %c_93 : tensor<i32>
    %393 = stablehlo.broadcast_in_dim %392, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %394 = stablehlo.compare LT, %317, %393, SIGNED : (tensor<16384xi32>, tensor<16384xi32>) -> tensor<16384xi1>
    %c_94 = stablehlo.constant dense<8> : tensor<i32>
    %395 = stablehlo.broadcast_in_dim %c_94, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %396 = stablehlo.add %317, %395 : tensor<16384xi32>
    %397 = stablehlo.select %394, %396, %317 : tensor<16384xi1>, tensor<16384xi32>
    %c_95 = stablehlo.constant dense<0> : tensor<i32>
    %398 = stablehlo.convert %c_95 : tensor<i32>
    %399 = stablehlo.broadcast_in_dim %398, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %400 = stablehlo.compare LT, %328, %399, SIGNED : (tensor<16384xi32>, tensor<16384xi32>) -> tensor<16384xi1>
    %c_96 = stablehlo.constant dense<2560> : tensor<i32>
    %401 = stablehlo.broadcast_in_dim %c_96, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %402 = stablehlo.add %328, %401 : tensor<16384xi32>
    %403 = stablehlo.select %400, %402, %328 : tensor<16384xi1>, tensor<16384xi32>
    %404 = stablehlo.broadcast_in_dim %397, dims = [0] : (tensor<16384xi32>) -> tensor<16384x1xi32>
    %405 = stablehlo.broadcast_in_dim %403, dims = [0] : (tensor<16384xi32>) -> tensor<16384x1xi32>
    %406 = stablehlo.concatenate %404, %405, dim = 1 : (tensor<16384x1xi32>, tensor<16384x1xi32>) -> tensor<16384x2xi32>
    %c_97 = stablehlo.constant dense<[7, 2559]> : tensor<2xi32>
    %c_98 = stablehlo.constant dense<0> : tensor<i32>
    %407 = stablehlo.broadcast_in_dim %c_98, dims = [] : (tensor<i32>) -> tensor<16384x2xi32>
    %408 = stablehlo.compare GE, %406, %407, SIGNED : (tensor<16384x2xi32>, tensor<16384x2xi32>) -> tensor<16384x2xi1>
    %409 = stablehlo.broadcast_in_dim %c_97, dims = [1] : (tensor<2xi32>) -> tensor<1x2xi32>
    %410 = stablehlo.broadcast_in_dim %409, dims = [0, 1] : (tensor<1x2xi32>) -> tensor<16384x2xi32>
    %411 = stablehlo.compare LE, %406, %410, SIGNED : (tensor<16384x2xi32>, tensor<16384x2xi32>) -> tensor<16384x2xi1>
    %412 = stablehlo.and %408, %411 : tensor<16384x2xi1>
    %c_99 = stablehlo.constant dense<true> : tensor<i1>
    %413 = stablehlo.reduce(%412 init: %c_99) applies stablehlo.and across dimensions = [1] : (tensor<16384x2xi1>, tensor<i1>) -> tensor<16384xi1>
    %414 = "stablehlo.gather"(%391, %406) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1024>}> : (tensor<8x2560x1024xbf16>, tensor<16384x2xi32>) -> tensor<16384x1024xbf16>
    %415 = stablehlo.broadcast_in_dim %413, dims = [0] : (tensor<16384xi1>) -> tensor<16384x1024xi1>
    %cst_100 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %416 = stablehlo.broadcast_in_dim %cst_100, dims = [] : (tensor<bf16>) -> tensor<16384x1024xbf16>
    %417 = stablehlo.select %415, %414, %416 : tensor<16384x1024xi1>, tensor<16384x1024xbf16>
    %418 = stablehlo.reshape %417 : (tensor<16384x1024xbf16>) -> tensor<8192x2x1024xbf16>
    %419 = stablehlo.broadcast_in_dim %316, dims = [0, 1] : (tensor<8192x2xf32>) -> tensor<8192x2x1xf32>
    %420 = stablehlo.convert %419 : (tensor<8192x2x1xf32>) -> tensor<8192x2x1xbf16>
    %421 = stablehlo.broadcast_in_dim %420, dims = [0, 1, 2] : (tensor<8192x2x1xbf16>) -> tensor<8192x2x1024xbf16>
    %422 = stablehlo.multiply %418, %421 : tensor<8192x2x1024xbf16>
    %423 = stablehlo.convert %422 : (tensor<8192x2x1024xbf16>) -> tensor<8192x2x1024xf32>
    %cst_101 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %424 = stablehlo.reduce(%423 init: %cst_101) applies stablehlo.add across dimensions = [1] : (tensor<8192x2x1024xf32>, tensor<f32>) -> tensor<8192x1024xf32>
    %425 = stablehlo.convert %424 : (tensor<8192x1024xf32>) -> tensor<8192x1024xbf16>
    %426 = stablehlo.reshape %425 : (tensor<8192x1024xbf16>) -> tensor<4x2048x1024xbf16>
    %427 = stablehlo.broadcast_in_dim %371, dims = [] : (tensor<bf16>) -> tensor<1xbf16>
    %428 = stablehlo.broadcast_in_dim %cst_88, dims = [] : (tensor<bf16>) -> tensor<1xbf16>
    %429 = stablehlo.broadcast_in_dim %386, dims = [] : (tensor<bf16>) -> tensor<1xbf16>
    %430 = stablehlo.dot_general %298, %arg16, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x1024xbf16>, tensor<1024x8192xbf16>) -> tensor<4x2048x8192xbf16>
    %431 = sdy.sharding_constraint %430 <@mesh, [{"dp"}, {}, {"tp"}]> : tensor<4x2048x8192xbf16>
    %432 = stablehlo.multiply %431, %431 : tensor<4x2048x8192xbf16>
    %433 = stablehlo.multiply %432, %431 : tensor<4x2048x8192xbf16>
    %434 = stablehlo.multiply %431, %431 : tensor<4x2048x8192xbf16>
    %cst_102 = stablehlo.constant dense<3.000000e+00> : tensor<bf16>
    %435 = stablehlo.broadcast_in_dim %cst_102, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %436 = stablehlo.multiply %435, %434 : tensor<4x2048x8192xbf16>
    %cst_103 = stablehlo.constant dense<4.467770e-02> : tensor<bf16>
    %437 = stablehlo.broadcast_in_dim %cst_103, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %438 = stablehlo.multiply %437, %433 : tensor<4x2048x8192xbf16>
    %439 = stablehlo.add %431, %438 : tensor<4x2048x8192xbf16>
    %cst_104 = stablehlo.constant dense<7.968750e-01> : tensor<bf16>
    %440 = stablehlo.broadcast_in_dim %cst_104, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %441 = stablehlo.multiply %440, %439 : tensor<4x2048x8192xbf16>
    %442 = stablehlo.tanh %441 : tensor<4x2048x8192xbf16>
    %cst_105 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
    %443 = stablehlo.broadcast_in_dim %cst_105, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %444 = stablehlo.add %443, %442 : tensor<4x2048x8192xbf16>
    %cst_106 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
    %445 = stablehlo.broadcast_in_dim %cst_106, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %446 = stablehlo.subtract %445, %442 : tensor<4x2048x8192xbf16>
    %447 = stablehlo.multiply %444, %446 : tensor<4x2048x8192xbf16>
    %cst_107 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
    %448 = stablehlo.broadcast_in_dim %cst_107, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %449 = stablehlo.add %448, %442 : tensor<4x2048x8192xbf16>
    %cst_108 = stablehlo.constant dense<5.000000e-01> : tensor<bf16>
    %450 = stablehlo.broadcast_in_dim %cst_108, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %451 = stablehlo.multiply %450, %449 : tensor<4x2048x8192xbf16>
    %452 = stablehlo.multiply %431, %451 : tensor<4x2048x8192xbf16>
    %453 = stablehlo.dot_general %452, %arg17, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x8192xbf16>, tensor<8192x1024xbf16>) -> tensor<4x2048x1024xbf16>
    %454 = sdy.sharding_constraint %453 <@mesh, [{"dp"}, {"tp"}, {}]> : tensor<4x2048x1024xbf16>
    %455 = stablehlo.add %426, %454 : tensor<4x2048x1024xbf16>
    %456 = stablehlo.add %279, %455 : tensor<4x2048x1024xbf16>
    %457 = stablehlo.convert %456 : (tensor<4x2048x1024xbf16>) -> tensor<4x2048x1024xf32>
    %458 = stablehlo.convert %arg19 : (tensor<4x2048x1024xbf16>) -> tensor<4x2048x1024xf32>
    %459 = stablehlo.subtract %457, %458 : tensor<4x2048x1024xf32>
    %460 = chlo.square %459 : tensor<4x2048x1024xf32> -> tensor<4x2048x1024xf32>
    %cst_109 = stablehlo.constant dense<2.000000e+00> : tensor<f32>
    %461 = stablehlo.broadcast_in_dim %cst_109, dims = [] : (tensor<f32>) -> tensor<4x2048x1024xf32>
    %462 = stablehlo.multiply %461, %459 : tensor<4x2048x1024xf32>
    %cst_110 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %463 = stablehlo.reduce(%460 init: %cst_110) applies stablehlo.add across dimensions = [0, 1, 2] : (tensor<4x2048x1024xf32>, tensor<f32>) -> tensor<f32>
    %cst_111 = stablehlo.constant dense<0x4B000000> : tensor<f32>
    %464 = stablehlo.divide %463, %cst_111 : tensor<f32>
    %cst_112 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %cst_113 = stablehlo.constant dense<0x4B000000> : tensor<f32>
    %465 = stablehlo.divide %cst_112, %cst_113 : tensor<f32>
    %466 = stablehlo.broadcast_in_dim %465, dims = [] : (tensor<f32>) -> tensor<4x2048x1024xf32>
    %467 = stablehlo.multiply %466, %462 : tensor<4x2048x1024xf32>
    %468 = stablehlo.convert %467 : (tensor<4x2048x1024xf32>) -> tensor<4x2048x1024xbf16>
    %469 = sdy.sharding_constraint %468 <@mesh, [{"dp"}, {"tp"}, {}]> : tensor<4x2048x1024xbf16>
    %470 = stablehlo.dot_general %469, %452, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x1024xbf16>, tensor<4x2048x8192xbf16>) -> tensor<1024x8192xbf16>
    %471 = stablehlo.transpose %470, dims = [1, 0] : (tensor<1024x8192xbf16>) -> tensor<8192x1024xbf16>
    %472 = stablehlo.dot_general %469, %arg17, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x1024xbf16>, tensor<8192x1024xbf16>) -> tensor<4x2048x8192xbf16>
    %473 = stablehlo.multiply %431, %472 : tensor<4x2048x8192xbf16>
    %474 = stablehlo.multiply %472, %451 : tensor<4x2048x8192xbf16>
    %cst_114 = stablehlo.constant dense<5.000000e-01> : tensor<bf16>
    %475 = stablehlo.broadcast_in_dim %cst_114, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %476 = stablehlo.multiply %475, %473 : tensor<4x2048x8192xbf16>
    %477 = stablehlo.multiply %476, %447 : tensor<4x2048x8192xbf16>
    %cst_115 = stablehlo.constant dense<7.968750e-01> : tensor<bf16>
    %478 = stablehlo.broadcast_in_dim %cst_115, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %479 = stablehlo.multiply %478, %477 : tensor<4x2048x8192xbf16>
    %480 = stablehlo.add %474, %479 : tensor<4x2048x8192xbf16>
    %cst_116 = stablehlo.constant dense<4.467770e-02> : tensor<bf16>
    %481 = stablehlo.broadcast_in_dim %cst_116, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %482 = stablehlo.multiply %481, %479 : tensor<4x2048x8192xbf16>
    %483 = stablehlo.multiply %482, %436 : tensor<4x2048x8192xbf16>
    %484 = stablehlo.add %480, %483 : tensor<4x2048x8192xbf16>
    %485 = sdy.sharding_constraint %484 <@mesh, [{"dp"}, {}, {"tp"}]> : tensor<4x2048x8192xbf16>
    %486 = stablehlo.dot_general %485, %298, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x8192xbf16>, tensor<4x2048x1024xbf16>) -> tensor<8192x1024xbf16>
    %487 = stablehlo.transpose %486, dims = [1, 0] : (tensor<8192x1024xbf16>) -> tensor<1024x8192xbf16>
    %488 = stablehlo.dot_general %485, %arg16, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x8192xbf16>, tensor<1024x8192xbf16>) -> tensor<4x2048x1024xbf16>
    %489 = stablehlo.reshape %427 : (tensor<1xbf16>) -> tensor<bf16>
    %490 = stablehlo.reshape %428 : (tensor<1xbf16>) -> tensor<bf16>
    %491 = stablehlo.reshape %429 : (tensor<1xbf16>) -> tensor<bf16>
    %492 = stablehlo.reshape %468 : (tensor<4x2048x1024xbf16>) -> tensor<8192x1024xbf16>
    %493 = stablehlo.convert %492 : (tensor<8192x1024xbf16>) -> tensor<8192x1024xf32>
    %494 = stablehlo.broadcast_in_dim %493, dims = [0, 2] : (tensor<8192x1024xf32>) -> tensor<8192x2x1024xf32>
    %495 = stablehlo.convert %494 : (tensor<8192x2x1024xf32>) -> tensor<8192x2x1024xbf16>
    %496 = stablehlo.multiply %418, %495 : tensor<8192x2x1024xbf16>
    %cst_117 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %497 = stablehlo.reduce(%496 init: %cst_117) applies stablehlo.add across dimensions = [2] : (tensor<8192x2x1024xbf16>, tensor<bf16>) -> tensor<8192x2xbf16>
    %498 = stablehlo.reshape %497 : (tensor<8192x2xbf16>) -> tensor<8192x2x1xbf16>
    %499 = stablehlo.broadcast_in_dim %420, dims = [0, 1, 2] : (tensor<8192x2x1xbf16>) -> tensor<8192x2x1024xbf16>
    %500 = stablehlo.multiply %495, %499 : tensor<8192x2x1024xbf16>
    %501 = stablehlo.convert %498 : (tensor<8192x2x1xbf16>) -> tensor<8192x2x1xf32>
    %cst_118 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %502 = stablehlo.reduce(%501 init: %cst_118) applies stablehlo.add across dimensions = [2] : (tensor<8192x2x1xf32>, tensor<f32>) -> tensor<8192x2xf32>
    %503 = stablehlo.reshape %500 : (tensor<8192x2x1024xbf16>) -> tensor<16384x1024xbf16>
    %cst_119 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %504 = stablehlo.broadcast_in_dim %cst_119, dims = [] : (tensor<bf16>) -> tensor<8x2560x1024xbf16>
    %505 = "stablehlo.scatter"(%504, %406, %503) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 1>, unique_indices = false}> ({
    ^bb0(%arg20: tensor<bf16>, %arg21: tensor<bf16>):
      %885 = stablehlo.add %arg20, %arg21 : tensor<bf16>
      stablehlo.return %885 : tensor<bf16>
    }) : (tensor<8x2560x1024xbf16>, tensor<16384x2xi32>, tensor<16384x1024xbf16>) -> tensor<8x2560x1024xbf16>
    %506 = "stablehlo.all_gather"(%505) <{all_gather_dim = 1 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<0> : tensor<1x1xi64>, use_global_device_ids}> : (tensor<8x2560x1024xbf16>) -> tensor<8x2560x1024xbf16>
    %507 = stablehlo.dot_general %506, %389, batching_dims = [0] x [0], contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<8x2560x1024xbf16>, tensor<8x2560x8192xbf16>) -> tensor<8x1024x8192xbf16>
    %508 = stablehlo.transpose %507, dims = [0, 2, 1] : (tensor<8x1024x8192xbf16>) -> tensor<8x8192x1024xbf16>
    %509 = stablehlo.dot_general %506, %arg13, batching_dims = [0] x [0], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<8x2560x1024xbf16>, tensor<8x8192x1024xbf16>) -> tensor<8x2560x8192xbf16>
    %510 = stablehlo.multiply %365, %509 : tensor<8x2560x8192xbf16>
    %511 = stablehlo.multiply %509, %388 : tensor<8x2560x8192xbf16>
    %512 = stablehlo.broadcast_in_dim %491, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %513 = stablehlo.multiply %512, %510 : tensor<8x2560x8192xbf16>
    %514 = stablehlo.multiply %513, %382 : tensor<8x2560x8192xbf16>
    %515 = stablehlo.broadcast_in_dim %490, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %516 = stablehlo.multiply %515, %514 : tensor<8x2560x8192xbf16>
    %517 = stablehlo.add %511, %516 : tensor<8x2560x8192xbf16>
    %518 = stablehlo.broadcast_in_dim %489, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %519 = stablehlo.multiply %518, %516 : tensor<8x2560x8192xbf16>
    %520 = stablehlo.multiply %519, %370 : tensor<8x2560x8192xbf16>
    %521 = stablehlo.add %517, %520 : tensor<8x2560x8192xbf16>
    %522 = stablehlo.dot_general %521, %364, batching_dims = [0] x [0], contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<8x2560x8192xbf16>, tensor<8x2560x1024xbf16>) -> tensor<8x8192x1024xbf16>
    %523 = stablehlo.transpose %522, dims = [0, 2, 1] : (tensor<8x8192x1024xbf16>) -> tensor<8x1024x8192xbf16>
    %524 = stablehlo.dot_general %521, %arg12, batching_dims = [0] x [0], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<8x2560x8192xbf16>, tensor<8x1024x8192xbf16>) -> tensor<8x2560x1024xbf16>
    %525 = "stablehlo.reduce_scatter"(%524) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<0> : tensor<1x1xi64>, scatter_dimension = 1 : i64, use_global_device_ids}> ({
    ^bb0(%arg20: tensor<bf16>, %arg21: tensor<bf16>):
      %885 = stablehlo.add %arg20, %arg21 : tensor<bf16>
      stablehlo.return %885 : tensor<bf16>
    }) : (tensor<8x2560x1024xbf16>) -> tensor<8x2560x1024xbf16>
    %c_120 = stablehlo.constant dense<[7, 2559]> : tensor<2xi32>
    %c_121 = stablehlo.constant dense<0> : tensor<i32>
    %526 = stablehlo.broadcast_in_dim %c_121, dims = [] : (tensor<i32>) -> tensor<16384x2xi32>
    %527 = stablehlo.compare GE, %346, %526, SIGNED : (tensor<16384x2xi32>, tensor<16384x2xi32>) -> tensor<16384x2xi1>
    %528 = stablehlo.broadcast_in_dim %c_120, dims = [1] : (tensor<2xi32>) -> tensor<1x2xi32>
    %529 = stablehlo.broadcast_in_dim %528, dims = [0, 1] : (tensor<1x2xi32>) -> tensor<16384x2xi32>
    %530 = stablehlo.compare LE, %346, %529, SIGNED : (tensor<16384x2xi32>, tensor<16384x2xi32>) -> tensor<16384x2xi1>
    %531 = stablehlo.and %527, %530 : tensor<16384x2xi1>
    %c_122 = stablehlo.constant dense<true> : tensor<i1>
    %532 = stablehlo.reduce(%531 init: %c_122) applies stablehlo.and across dimensions = [1] : (tensor<16384x2xi1>, tensor<i1>) -> tensor<16384xi1>
    %533 = "stablehlo.gather"(%525, %346) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1024>}> : (tensor<8x2560x1024xbf16>, tensor<16384x2xi32>) -> tensor<16384x1024xbf16>
    %534 = stablehlo.broadcast_in_dim %532, dims = [0] : (tensor<16384xi1>) -> tensor<16384x1024xi1>
    %cst_123 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %535 = stablehlo.broadcast_in_dim %cst_123, dims = [] : (tensor<bf16>) -> tensor<16384x1024xbf16>
    %536 = stablehlo.select %534, %533, %535 : tensor<16384x1024xi1>, tensor<16384x1024xbf16>
    %cst_124 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %537 = stablehlo.broadcast_in_dim %cst_124, dims = [] : (tensor<bf16>) -> tensor<16384x1024xbf16>
    %538 = stablehlo.select %362, %536, %537 : tensor<16384x1024xi1>, tensor<16384x1024xbf16>
    %539 = stablehlo.reshape %538 : (tensor<16384x1024xbf16>) -> tensor<8192x2x1024xbf16>
    %cst_125 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %540 = stablehlo.reduce(%539 init: %cst_125) applies stablehlo.add across dimensions = [1] : (tensor<8192x2x1024xbf16>, tensor<bf16>) -> tensor<8192x1024xbf16>
    %541 = stablehlo.broadcast_in_dim %314, dims = [0, 1] : (tensor<8192x1xf32>) -> tensor<8192x2xf32>
    %542 = stablehlo.divide %502, %541 : tensor<8192x2xf32>
    %543 = stablehlo.negate %542 : tensor<8192x2xf32>
    %544 = stablehlo.multiply %316, %543 : tensor<8192x2xf32>
    %cst_126 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %545 = stablehlo.reduce(%544 init: %cst_126) applies stablehlo.add across dimensions = [1] : (tensor<8192x2xf32>, tensor<f32>) -> tensor<8192xf32>
    %546 = stablehlo.reshape %545 : (tensor<8192xf32>) -> tensor<8192x1xf32>
    %cst_127 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %547 = stablehlo.reduce(%546 init: %cst_127) applies stablehlo.add across dimensions = [1] : (tensor<8192x1xf32>, tensor<f32>) -> tensor<8192xf32>
    %548 = stablehlo.broadcast_in_dim %547, dims = [0] : (tensor<8192xf32>) -> tensor<8192x2xf32>
    %549 = stablehlo.add %542, %548 : tensor<8192x2xf32>
    %cst_128 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %550 = stablehlo.broadcast_in_dim %cst_128, dims = [] : (tensor<f32>) -> tensor<8192x8xf32>
    %551 = "stablehlo.scatter"(%550, %312, %549) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [1], input_batching_dims = [0], scatter_indices_batching_dims = [0], scatter_dims_to_operand_dims = [1], index_vector_dim = 2>, unique_indices = false}> ({
    ^bb0(%arg20: tensor<f32>, %arg21: tensor<f32>):
      %885 = stablehlo.add %arg20, %arg21 : tensor<f32>
      stablehlo.return %885 : tensor<f32>
    }) : (tensor<8192x8xf32>, tensor<8192x2x1xi32>, tensor<8192x2xf32>) -> tensor<8192x8xf32>
    %552 = stablehlo.multiply %311, %551 : tensor<8192x8xf32>
    %553 = stablehlo.negate %552 : tensor<8192x8xf32>
    %cst_129 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %554 = stablehlo.reduce(%553 init: %cst_129) applies stablehlo.add across dimensions = [1] : (tensor<8192x8xf32>, tensor<f32>) -> tensor<8192xf32>
    %555 = stablehlo.reshape %554 : (tensor<8192xf32>) -> tensor<8192x1xf32>
    %cst_130 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %556 = stablehlo.reduce(%555 init: %cst_130) applies stablehlo.add across dimensions = [1] : (tensor<8192x1xf32>, tensor<f32>) -> tensor<8192xf32>
    %557 = stablehlo.broadcast_in_dim %556, dims = [0] : (tensor<8192xf32>) -> tensor<8192x8xf32>
    %558 = stablehlo.multiply %311, %557 : tensor<8192x8xf32>
    %559 = stablehlo.add %552, %558 : tensor<8192x8xf32>
    %560 = stablehlo.convert %559 : tensor<8192x8xf32>
    %561 = stablehlo.convert %299 : (tensor<8192x1024xbf16>) -> tensor<8192x1024xf32>
    %562 = stablehlo.dot_general %560, %561, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8192x8xf32>, tensor<8192x1024xf32>) -> tensor<8x1024xf32>
    %563 = stablehlo.transpose %562, dims = [1, 0] : (tensor<8x1024xf32>) -> tensor<1024x8xf32>
    %564 = stablehlo.convert %563 : (tensor<1024x8xf32>) -> tensor<1024x8xbf16>
    %565 = stablehlo.convert %559 : tensor<8192x8xf32>
    %566 = stablehlo.convert %arg11 : (tensor<1024x8xbf16>) -> tensor<1024x8xf32>
    %567 = stablehlo.dot_general %565, %566, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<8192x8xf32>, tensor<1024x8xf32>) -> tensor<8192x1024xf32>
    %568 = stablehlo.convert %567 : (tensor<8192x1024xf32>) -> tensor<8192x1024xbf16>
    %569 = "stablehlo.all_reduce"(%564) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<0> : tensor<1x1xi64>, use_global_device_ids}> ({
    ^bb0(%arg20: tensor<bf16>, %arg21: tensor<bf16>):
      %885 = stablehlo.add %arg20, %arg21 : tensor<bf16>
      stablehlo.return %885 : tensor<bf16>
    }) : (tensor<1024x8xbf16>) -> tensor<1024x8xbf16>
    %570 = stablehlo.add %540, %568 : tensor<8192x1024xbf16>
    %571 = stablehlo.reshape %570 : (tensor<8192x1024xbf16>) -> tensor<4x2048x1024xbf16>
    %572 = stablehlo.add %488, %571 : tensor<4x2048x1024xbf16>
    %573 = stablehlo.convert %572 : (tensor<4x2048x1024xbf16>) -> tensor<4x2048x1024xf32>
    %574 = stablehlo.multiply %293, %573 : tensor<4x2048x1024xf32>
    %cst_131 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %575 = stablehlo.reduce(%574 init: %cst_131) applies stablehlo.add across dimensions = [0, 1] : (tensor<4x2048x1024xf32>, tensor<f32>) -> tensor<1024xf32>
    %576 = stablehlo.reshape %575 : (tensor<1024xf32>) -> tensor<1x1x1024xf32>
    %577 = stablehlo.broadcast_in_dim %295, dims = [0, 1, 2] : (tensor<1x1x1024xf32>) -> tensor<4x2048x1024xf32>
    %578 = stablehlo.multiply %573, %577 : tensor<4x2048x1024xf32>
    %cst_132 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %579 = stablehlo.reduce(%576 init: %cst_132) applies stablehlo.add across dimensions = [0, 1] : (tensor<1x1x1024xf32>, tensor<f32>) -> tensor<1024xf32>
    %580 = stablehlo.convert %579 : (tensor<1024xf32>) -> tensor<1024xbf16>
    %581 = stablehlo.multiply %280, %578 : tensor<4x2048x1024xf32>
    %cst_133 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %582 = stablehlo.reduce(%581 init: %cst_133) applies stablehlo.add across dimensions = [2] : (tensor<4x2048x1024xf32>, tensor<f32>) -> tensor<4x2048xf32>
    %583 = stablehlo.reshape %582 : (tensor<4x2048xf32>) -> tensor<4x2048x1xf32>
    %584 = stablehlo.broadcast_in_dim %288, dims = [0, 1, 2] : (tensor<4x2048x1xf32>) -> tensor<4x2048x1024xf32>
    %585 = stablehlo.multiply %578, %584 : tensor<4x2048x1024xf32>
    %586 = stablehlo.multiply %583, %291 : tensor<4x2048x1xf32>
    %cst_134 = stablehlo.constant dense<1.024000e+03> : tensor<f32>
    %587 = stablehlo.broadcast_in_dim %cst_134, dims = [] : (tensor<f32>) -> tensor<4x2048x1xf32>
    %588 = stablehlo.divide %586, %587 : tensor<4x2048x1xf32>
    %cst_135 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %589 = stablehlo.reduce(%588 init: %cst_135) applies stablehlo.add across dimensions = [2] : (tensor<4x2048x1xf32>, tensor<f32>) -> tensor<4x2048xf32>
    %590 = stablehlo.broadcast_in_dim %589, dims = [0, 1] : (tensor<4x2048xf32>) -> tensor<4x2048x1024xf32>
    %591 = stablehlo.multiply %280, %590 : tensor<4x2048x1024xf32>
    %592 = stablehlo.multiply %590, %280 : tensor<4x2048x1024xf32>
    %593 = stablehlo.add %585, %592 : tensor<4x2048x1024xf32>
    %594 = stablehlo.add %593, %591 : tensor<4x2048x1024xf32>
    %595 = stablehlo.convert %594 : (tensor<4x2048x1024xf32>) -> tensor<4x2048x1024xbf16>
    %596 = stablehlo.add %468, %595 : tensor<4x2048x1024xbf16>
    %597 = sdy.sharding_constraint %596 <@mesh, [{"dp"}, {"tp"}, {}]> : tensor<4x2048x1024xbf16>
    %598 = stablehlo.dot_general %597, %276, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x1024xbf16>, tensor<4x2048x16x64xbf16>) -> tensor<1024x16x64xbf16>
    %599 = stablehlo.transpose %598, dims = [1, 2, 0] : (tensor<1024x16x64xbf16>) -> tensor<16x64x1024xbf16>
    %600 = stablehlo.dot_general %597, %arg14, contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x1024xbf16>, tensor<16x64x1024xbf16>) -> tensor<4x2048x16x64xbf16>
    %601 = stablehlo.transpose %600, dims = [0, 2, 3, 1] : (tensor<4x2048x16x64xbf16>) -> tensor<4x16x64x2048xbf16>
    %602 = stablehlo.dot_general %601, %254, batching_dims = [0, 1] x [0, 2], contracting_dims = [2] x [3], precision = [DEFAULT, DEFAULT] : (tensor<4x16x64x2048xbf16>, tensor<4x2048x16x64xbf16>) -> tensor<4x16x2048x2048xbf16>
    %603 = stablehlo.dot_general %601, %274, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<4x16x64x2048xbf16>, tensor<4x16x2048x2048xbf16>) -> tensor<4x16x64x2048xbf16>
    %604 = stablehlo.transpose %603, dims = [0, 3, 1, 2] : (tensor<4x16x64x2048xbf16>) -> tensor<4x2048x16x64xbf16>
    %605 = stablehlo.convert %602 : (tensor<4x16x2048x2048xbf16>) -> tensor<4x16x2048x2048xf32>
    %606 = stablehlo.multiply %273, %605 : tensor<4x16x2048x2048xf32>
    %607 = stablehlo.negate %606 : tensor<4x16x2048x2048xf32>
    %cst_136 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %608 = stablehlo.reduce(%607 init: %cst_136) applies stablehlo.add across dimensions = [3] : (tensor<4x16x2048x2048xf32>, tensor<f32>) -> tensor<4x16x2048xf32>
    %609 = stablehlo.reshape %608 : (tensor<4x16x2048xf32>) -> tensor<4x16x2048x1xf32>
    %cst_137 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %610 = stablehlo.reduce(%609 init: %cst_137) applies stablehlo.add across dimensions = [3] : (tensor<4x16x2048x1xf32>, tensor<f32>) -> tensor<4x16x2048xf32>
    %611 = stablehlo.broadcast_in_dim %610, dims = [0, 1, 2] : (tensor<4x16x2048xf32>) -> tensor<4x16x2048x2048xf32>
    %612 = stablehlo.multiply %273, %611 : tensor<4x16x2048x2048xf32>
    %613 = stablehlo.add %606, %612 : tensor<4x16x2048x2048xf32>
    %614 = call @_where_1(%262#1, %613) : (tensor<4x16x2048x2048xi1>, tensor<4x16x2048x2048xf32>) -> tensor<4x16x2048x2048xf32>
    %cst_138 = stablehlo.constant dense<8.000000e+00> : tensor<f32>
    %615 = stablehlo.broadcast_in_dim %cst_138, dims = [] : (tensor<f32>) -> tensor<4x16x2048x2048xf32>
    %616 = stablehlo.divide %614, %615 : tensor<4x16x2048x2048xf32>
    %617 = stablehlo.convert %616 : (tensor<4x16x2048x2048xf32>) -> tensor<4x16x2048x2048xbf16>
    %618 = stablehlo.dot_general %617, %250, batching_dims = [0, 1] x [0, 2], contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<4x16x2048x2048xbf16>, tensor<4x2048x16x64xbf16>) -> tensor<4x16x2048x64xbf16>
    %619 = stablehlo.transpose %618, dims = [0, 2, 1, 3] : (tensor<4x16x2048x64xbf16>) -> tensor<4x2048x16x64xbf16>
    %620 = stablehlo.dot_general %617, %252, batching_dims = [0, 1] x [0, 2], contracting_dims = [3] x [1], precision = [DEFAULT, DEFAULT] : (tensor<4x16x2048x2048xbf16>, tensor<4x2048x16x64xbf16>) -> tensor<4x16x2048x64xbf16>
    %621 = stablehlo.transpose %620, dims = [0, 2, 1, 3] : (tensor<4x16x2048x64xbf16>) -> tensor<4x2048x16x64xbf16>
    %622 = stablehlo.broadcast_in_dim %604, dims = [1, 2, 3, 4] : (tensor<4x2048x16x64xbf16>) -> tensor<1x4x2048x16x64xbf16>
    %cst_139 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %623 = stablehlo.pad %622, %cst_139, low = [2, 0, 0, 0, 0], high = [0, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x4x2048x16x64xbf16>, tensor<bf16>) -> tensor<3x4x2048x16x64xbf16>
    %624 = stablehlo.broadcast_in_dim %619, dims = [1, 2, 3, 4] : (tensor<4x2048x16x64xbf16>) -> tensor<1x4x2048x16x64xbf16>
    %cst_140 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %625 = stablehlo.pad %624, %cst_140, low = [1, 0, 0, 0, 0], high = [1, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x4x2048x16x64xbf16>, tensor<bf16>) -> tensor<3x4x2048x16x64xbf16>
    %626 = stablehlo.add %623, %625 : tensor<3x4x2048x16x64xbf16>
    %627 = stablehlo.broadcast_in_dim %621, dims = [1, 2, 3, 4] : (tensor<4x2048x16x64xbf16>) -> tensor<1x4x2048x16x64xbf16>
    %cst_141 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %628 = stablehlo.pad %627, %cst_141, low = [0, 0, 0, 0, 0], high = [2, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x4x2048x16x64xbf16>, tensor<bf16>) -> tensor<3x4x2048x16x64xbf16>
    %629 = stablehlo.add %626, %628 : tensor<3x4x2048x16x64xbf16>
    %630 = sdy.sharding_constraint %629 <@mesh, [{}, {"dp"}, {}, {"tp"}, {}]> : tensor<3x4x2048x16x64xbf16>
    %631 = stablehlo.transpose %630, dims = [0, 3, 4, 1, 2] : (tensor<3x4x2048x16x64xbf16>) -> tensor<3x16x64x4x2048xbf16>
    %632 = stablehlo.dot_general %631, %arg15, contracting_dims = [0, 1, 2] x [1, 2, 3], precision = [DEFAULT, DEFAULT] : (tensor<3x16x64x4x2048xbf16>, tensor<1024x3x16x64xbf16>) -> tensor<4x2048x1024xbf16>
    %633 = stablehlo.dot_general %631, %245, contracting_dims = [3, 4] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<3x16x64x4x2048xbf16>, tensor<4x2048x1024xbf16>) -> tensor<3x16x64x1024xbf16>
    %634 = stablehlo.transpose %633, dims = [3, 0, 1, 2] : (tensor<3x16x64x1024xbf16>) -> tensor<1024x3x16x64xbf16>
    %635 = stablehlo.convert %632 : (tensor<4x2048x1024xbf16>) -> tensor<4x2048x1024xf32>
    %636 = stablehlo.multiply %240, %635 : tensor<4x2048x1024xf32>
    %cst_142 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %637 = stablehlo.reduce(%636 init: %cst_142) applies stablehlo.add across dimensions = [0, 1] : (tensor<4x2048x1024xf32>, tensor<f32>) -> tensor<1024xf32>
    %638 = stablehlo.reshape %637 : (tensor<1024xf32>) -> tensor<1x1x1024xf32>
    %639 = stablehlo.broadcast_in_dim %242, dims = [0, 1, 2] : (tensor<1x1x1024xf32>) -> tensor<4x2048x1024xf32>
    %640 = stablehlo.multiply %635, %639 : tensor<4x2048x1024xf32>
    %cst_143 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %641 = stablehlo.reduce(%638 init: %cst_143) applies stablehlo.add across dimensions = [0, 1] : (tensor<1x1x1024xf32>, tensor<f32>) -> tensor<1024xf32>
    %642 = stablehlo.convert %641 : (tensor<1024xf32>) -> tensor<1024xbf16>
    %643 = stablehlo.multiply %227, %640 : tensor<4x2048x1024xf32>
    %cst_144 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %644 = stablehlo.reduce(%643 init: %cst_144) applies stablehlo.add across dimensions = [2] : (tensor<4x2048x1024xf32>, tensor<f32>) -> tensor<4x2048xf32>
    %645 = stablehlo.reshape %644 : (tensor<4x2048xf32>) -> tensor<4x2048x1xf32>
    %646 = stablehlo.broadcast_in_dim %235, dims = [0, 1, 2] : (tensor<4x2048x1xf32>) -> tensor<4x2048x1024xf32>
    %647 = stablehlo.multiply %640, %646 : tensor<4x2048x1024xf32>
    %648 = stablehlo.multiply %645, %238 : tensor<4x2048x1xf32>
    %cst_145 = stablehlo.constant dense<1.024000e+03> : tensor<f32>
    %649 = stablehlo.broadcast_in_dim %cst_145, dims = [] : (tensor<f32>) -> tensor<4x2048x1xf32>
    %650 = stablehlo.divide %648, %649 : tensor<4x2048x1xf32>
    %cst_146 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %651 = stablehlo.reduce(%650 init: %cst_146) applies stablehlo.add across dimensions = [2] : (tensor<4x2048x1xf32>, tensor<f32>) -> tensor<4x2048xf32>
    %652 = stablehlo.broadcast_in_dim %651, dims = [0, 1] : (tensor<4x2048xf32>) -> tensor<4x2048x1024xf32>
    %653 = stablehlo.multiply %227, %652 : tensor<4x2048x1024xf32>
    %654 = stablehlo.multiply %652, %227 : tensor<4x2048x1024xf32>
    %655 = stablehlo.add %647, %654 : tensor<4x2048x1024xf32>
    %656 = stablehlo.add %655, %653 : tensor<4x2048x1024xf32>
    %657 = stablehlo.convert %656 : (tensor<4x2048x1024xf32>) -> tensor<4x2048x1024xbf16>
    %658 = stablehlo.add %596, %657 : tensor<4x2048x1024xbf16>
    %659 = sdy.sharding_constraint %658 <@mesh, [{"dp"}, {"tp"}, {}]> : tensor<4x2048x1024xbf16>
    %660 = stablehlo.dot_general %659, %222, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x1024xbf16>, tensor<4x2048x8192xbf16>) -> tensor<1024x8192xbf16>
    %661 = stablehlo.transpose %660, dims = [1, 0] : (tensor<1024x8192xbf16>) -> tensor<8192x1024xbf16>
    %662 = stablehlo.dot_general %659, %arg8, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x1024xbf16>, tensor<8192x1024xbf16>) -> tensor<4x2048x8192xbf16>
    %663 = stablehlo.multiply %201, %662 : tensor<4x2048x8192xbf16>
    %664 = stablehlo.multiply %662, %221 : tensor<4x2048x8192xbf16>
    %cst_147 = stablehlo.constant dense<5.000000e-01> : tensor<bf16>
    %665 = stablehlo.broadcast_in_dim %cst_147, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %666 = stablehlo.multiply %665, %663 : tensor<4x2048x8192xbf16>
    %667 = stablehlo.multiply %666, %217 : tensor<4x2048x8192xbf16>
    %cst_148 = stablehlo.constant dense<7.968750e-01> : tensor<bf16>
    %668 = stablehlo.broadcast_in_dim %cst_148, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %669 = stablehlo.multiply %668, %667 : tensor<4x2048x8192xbf16>
    %670 = stablehlo.add %664, %669 : tensor<4x2048x8192xbf16>
    %cst_149 = stablehlo.constant dense<4.467770e-02> : tensor<bf16>
    %671 = stablehlo.broadcast_in_dim %cst_149, dims = [] : (tensor<bf16>) -> tensor<4x2048x8192xbf16>
    %672 = stablehlo.multiply %671, %669 : tensor<4x2048x8192xbf16>
    %673 = stablehlo.multiply %672, %206 : tensor<4x2048x8192xbf16>
    %674 = stablehlo.add %670, %673 : tensor<4x2048x8192xbf16>
    %675 = sdy.sharding_constraint %674 <@mesh, [{"dp"}, {}, {"tp"}]> : tensor<4x2048x8192xbf16>
    %676 = stablehlo.dot_general %675, %68, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x8192xbf16>, tensor<4x2048x1024xbf16>) -> tensor<8192x1024xbf16>
    %677 = stablehlo.transpose %676, dims = [1, 0] : (tensor<8192x1024xbf16>) -> tensor<1024x8192xbf16>
    %678 = stablehlo.dot_general %675, %arg7, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x8192xbf16>, tensor<1024x8192xbf16>) -> tensor<4x2048x1024xbf16>
    %679 = stablehlo.reshape %197 : (tensor<1xbf16>) -> tensor<bf16>
    %680 = stablehlo.reshape %198 : (tensor<1xbf16>) -> tensor<bf16>
    %681 = stablehlo.reshape %199 : (tensor<1xbf16>) -> tensor<bf16>
    %682 = stablehlo.reshape %658 : (tensor<4x2048x1024xbf16>) -> tensor<8192x1024xbf16>
    %683 = stablehlo.convert %682 : (tensor<8192x1024xbf16>) -> tensor<8192x1024xf32>
    %684 = stablehlo.broadcast_in_dim %683, dims = [0, 2] : (tensor<8192x1024xf32>) -> tensor<8192x2x1024xf32>
    %685 = stablehlo.convert %684 : (tensor<8192x2x1024xf32>) -> tensor<8192x2x1024xbf16>
    %686 = stablehlo.multiply %188, %685 : tensor<8192x2x1024xbf16>
    %cst_150 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %687 = stablehlo.reduce(%686 init: %cst_150) applies stablehlo.add across dimensions = [2] : (tensor<8192x2x1024xbf16>, tensor<bf16>) -> tensor<8192x2xbf16>
    %688 = stablehlo.reshape %687 : (tensor<8192x2xbf16>) -> tensor<8192x2x1xbf16>
    %689 = stablehlo.broadcast_in_dim %190, dims = [0, 1, 2] : (tensor<8192x2x1xbf16>) -> tensor<8192x2x1024xbf16>
    %690 = stablehlo.multiply %685, %689 : tensor<8192x2x1024xbf16>
    %691 = stablehlo.convert %688 : (tensor<8192x2x1xbf16>) -> tensor<8192x2x1xf32>
    %cst_151 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %692 = stablehlo.reduce(%691 init: %cst_151) applies stablehlo.add across dimensions = [2] : (tensor<8192x2x1xf32>, tensor<f32>) -> tensor<8192x2xf32>
    %693 = stablehlo.reshape %690 : (tensor<8192x2x1024xbf16>) -> tensor<16384x1024xbf16>
    %cst_152 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %694 = stablehlo.broadcast_in_dim %cst_152, dims = [] : (tensor<bf16>) -> tensor<8x2560x1024xbf16>
    %695 = "stablehlo.scatter"(%694, %176, %693) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 1>, unique_indices = false}> ({
    ^bb0(%arg20: tensor<bf16>, %arg21: tensor<bf16>):
      %885 = stablehlo.add %arg20, %arg21 : tensor<bf16>
      stablehlo.return %885 : tensor<bf16>
    }) : (tensor<8x2560x1024xbf16>, tensor<16384x2xi32>, tensor<16384x1024xbf16>) -> tensor<8x2560x1024xbf16>
    %696 = "stablehlo.all_gather"(%695) <{all_gather_dim = 1 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<0> : tensor<1x1xi64>, use_global_device_ids}> : (tensor<8x2560x1024xbf16>) -> tensor<8x2560x1024xbf16>
    %697 = stablehlo.dot_general %696, %159, batching_dims = [0] x [0], contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<8x2560x1024xbf16>, tensor<8x2560x8192xbf16>) -> tensor<8x1024x8192xbf16>
    %698 = stablehlo.transpose %697, dims = [0, 2, 1] : (tensor<8x1024x8192xbf16>) -> tensor<8x8192x1024xbf16>
    %699 = stablehlo.dot_general %696, %arg4, batching_dims = [0] x [0], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<8x2560x1024xbf16>, tensor<8x8192x1024xbf16>) -> tensor<8x2560x8192xbf16>
    %700 = stablehlo.multiply %135, %699 : tensor<8x2560x8192xbf16>
    %701 = stablehlo.multiply %699, %158 : tensor<8x2560x8192xbf16>
    %702 = stablehlo.broadcast_in_dim %681, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %703 = stablehlo.multiply %702, %700 : tensor<8x2560x8192xbf16>
    %704 = stablehlo.multiply %703, %152 : tensor<8x2560x8192xbf16>
    %705 = stablehlo.broadcast_in_dim %680, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %706 = stablehlo.multiply %705, %704 : tensor<8x2560x8192xbf16>
    %707 = stablehlo.add %701, %706 : tensor<8x2560x8192xbf16>
    %708 = stablehlo.broadcast_in_dim %679, dims = [] : (tensor<bf16>) -> tensor<8x2560x8192xbf16>
    %709 = stablehlo.multiply %708, %706 : tensor<8x2560x8192xbf16>
    %710 = stablehlo.multiply %709, %140 : tensor<8x2560x8192xbf16>
    %711 = stablehlo.add %707, %710 : tensor<8x2560x8192xbf16>
    %712 = stablehlo.dot_general %711, %134, batching_dims = [0] x [0], contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<8x2560x8192xbf16>, tensor<8x2560x1024xbf16>) -> tensor<8x8192x1024xbf16>
    %713 = stablehlo.transpose %712, dims = [0, 2, 1] : (tensor<8x8192x1024xbf16>) -> tensor<8x1024x8192xbf16>
    %714 = stablehlo.dot_general %711, %arg3, batching_dims = [0] x [0], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<8x2560x8192xbf16>, tensor<8x1024x8192xbf16>) -> tensor<8x2560x1024xbf16>
    %715 = "stablehlo.reduce_scatter"(%714) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<0> : tensor<1x1xi64>, scatter_dimension = 1 : i64, use_global_device_ids}> ({
    ^bb0(%arg20: tensor<bf16>, %arg21: tensor<bf16>):
      %885 = stablehlo.add %arg20, %arg21 : tensor<bf16>
      stablehlo.return %885 : tensor<bf16>
    }) : (tensor<8x2560x1024xbf16>) -> tensor<8x2560x1024xbf16>
    %c_153 = stablehlo.constant dense<[7, 2559]> : tensor<2xi32>
    %c_154 = stablehlo.constant dense<0> : tensor<i32>
    %716 = stablehlo.broadcast_in_dim %c_154, dims = [] : (tensor<i32>) -> tensor<16384x2xi32>
    %717 = stablehlo.compare GE, %116, %716, SIGNED : (tensor<16384x2xi32>, tensor<16384x2xi32>) -> tensor<16384x2xi1>
    %718 = stablehlo.broadcast_in_dim %c_153, dims = [1] : (tensor<2xi32>) -> tensor<1x2xi32>
    %719 = stablehlo.broadcast_in_dim %718, dims = [0, 1] : (tensor<1x2xi32>) -> tensor<16384x2xi32>
    %720 = stablehlo.compare LE, %116, %719, SIGNED : (tensor<16384x2xi32>, tensor<16384x2xi32>) -> tensor<16384x2xi1>
    %721 = stablehlo.and %717, %720 : tensor<16384x2xi1>
    %c_155 = stablehlo.constant dense<true> : tensor<i1>
    %722 = stablehlo.reduce(%721 init: %c_155) applies stablehlo.and across dimensions = [1] : (tensor<16384x2xi1>, tensor<i1>) -> tensor<16384xi1>
    %723 = "stablehlo.gather"(%715, %116) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1024>}> : (tensor<8x2560x1024xbf16>, tensor<16384x2xi32>) -> tensor<16384x1024xbf16>
    %724 = stablehlo.broadcast_in_dim %722, dims = [0] : (tensor<16384xi1>) -> tensor<16384x1024xi1>
    %cst_156 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %725 = stablehlo.broadcast_in_dim %cst_156, dims = [] : (tensor<bf16>) -> tensor<16384x1024xbf16>
    %726 = stablehlo.select %724, %723, %725 : tensor<16384x1024xi1>, tensor<16384x1024xbf16>
    %cst_157 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %727 = stablehlo.broadcast_in_dim %cst_157, dims = [] : (tensor<bf16>) -> tensor<16384x1024xbf16>
    %728 = stablehlo.select %132, %726, %727 : tensor<16384x1024xi1>, tensor<16384x1024xbf16>
    %729 = stablehlo.reshape %728 : (tensor<16384x1024xbf16>) -> tensor<8192x2x1024xbf16>
    %cst_158 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %730 = stablehlo.reduce(%729 init: %cst_158) applies stablehlo.add across dimensions = [1] : (tensor<8192x2x1024xbf16>, tensor<bf16>) -> tensor<8192x1024xbf16>
    %731 = stablehlo.broadcast_in_dim %84, dims = [0, 1] : (tensor<8192x1xf32>) -> tensor<8192x2xf32>
    %732 = stablehlo.divide %692, %731 : tensor<8192x2xf32>
    %733 = stablehlo.negate %732 : tensor<8192x2xf32>
    %734 = stablehlo.multiply %86, %733 : tensor<8192x2xf32>
    %cst_159 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %735 = stablehlo.reduce(%734 init: %cst_159) applies stablehlo.add across dimensions = [1] : (tensor<8192x2xf32>, tensor<f32>) -> tensor<8192xf32>
    %736 = stablehlo.reshape %735 : (tensor<8192xf32>) -> tensor<8192x1xf32>
    %cst_160 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %737 = stablehlo.reduce(%736 init: %cst_160) applies stablehlo.add across dimensions = [1] : (tensor<8192x1xf32>, tensor<f32>) -> tensor<8192xf32>
    %738 = stablehlo.broadcast_in_dim %737, dims = [0] : (tensor<8192xf32>) -> tensor<8192x2xf32>
    %739 = stablehlo.add %732, %738 : tensor<8192x2xf32>
    %cst_161 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %740 = stablehlo.broadcast_in_dim %cst_161, dims = [] : (tensor<f32>) -> tensor<8192x8xf32>
    %741 = "stablehlo.scatter"(%740, %82, %739) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [1], input_batching_dims = [0], scatter_indices_batching_dims = [0], scatter_dims_to_operand_dims = [1], index_vector_dim = 2>, unique_indices = false}> ({
    ^bb0(%arg20: tensor<f32>, %arg21: tensor<f32>):
      %885 = stablehlo.add %arg20, %arg21 : tensor<f32>
      stablehlo.return %885 : tensor<f32>
    }) : (tensor<8192x8xf32>, tensor<8192x2x1xi32>, tensor<8192x2xf32>) -> tensor<8192x8xf32>
    %742 = stablehlo.multiply %81, %741 : tensor<8192x8xf32>
    %743 = stablehlo.negate %742 : tensor<8192x8xf32>
    %cst_162 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %744 = stablehlo.reduce(%743 init: %cst_162) applies stablehlo.add across dimensions = [1] : (tensor<8192x8xf32>, tensor<f32>) -> tensor<8192xf32>
    %745 = stablehlo.reshape %744 : (tensor<8192xf32>) -> tensor<8192x1xf32>
    %cst_163 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %746 = stablehlo.reduce(%745 init: %cst_163) applies stablehlo.add across dimensions = [1] : (tensor<8192x1xf32>, tensor<f32>) -> tensor<8192xf32>
    %747 = stablehlo.broadcast_in_dim %746, dims = [0] : (tensor<8192xf32>) -> tensor<8192x8xf32>
    %748 = stablehlo.multiply %81, %747 : tensor<8192x8xf32>
    %749 = stablehlo.add %742, %748 : tensor<8192x8xf32>
    %750 = stablehlo.convert %749 : tensor<8192x8xf32>
    %751 = stablehlo.convert %69 : (tensor<8192x1024xbf16>) -> tensor<8192x1024xf32>
    %752 = stablehlo.dot_general %750, %751, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8192x8xf32>, tensor<8192x1024xf32>) -> tensor<8x1024xf32>
    %753 = stablehlo.transpose %752, dims = [1, 0] : (tensor<8x1024xf32>) -> tensor<1024x8xf32>
    %754 = stablehlo.convert %753 : (tensor<1024x8xf32>) -> tensor<1024x8xbf16>
    %755 = stablehlo.convert %749 : tensor<8192x8xf32>
    %756 = stablehlo.convert %arg2 : (tensor<1024x8xbf16>) -> tensor<1024x8xf32>
    %757 = stablehlo.dot_general %755, %756, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<8192x8xf32>, tensor<1024x8xf32>) -> tensor<8192x1024xf32>
    %758 = stablehlo.convert %757 : (tensor<8192x1024xf32>) -> tensor<8192x1024xbf16>
    %759 = "stablehlo.all_reduce"(%754) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<0> : tensor<1x1xi64>, use_global_device_ids}> ({
    ^bb0(%arg20: tensor<bf16>, %arg21: tensor<bf16>):
      %885 = stablehlo.add %arg20, %arg21 : tensor<bf16>
      stablehlo.return %885 : tensor<bf16>
    }) : (tensor<1024x8xbf16>) -> tensor<1024x8xbf16>
    %760 = stablehlo.add %730, %758 : tensor<8192x1024xbf16>
    %761 = stablehlo.reshape %760 : (tensor<8192x1024xbf16>) -> tensor<4x2048x1024xbf16>
    %762 = stablehlo.add %678, %761 : tensor<4x2048x1024xbf16>
    %763 = stablehlo.convert %762 : (tensor<4x2048x1024xbf16>) -> tensor<4x2048x1024xf32>
    %764 = stablehlo.multiply %63, %763 : tensor<4x2048x1024xf32>
    %cst_164 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %765 = stablehlo.reduce(%764 init: %cst_164) applies stablehlo.add across dimensions = [0, 1] : (tensor<4x2048x1024xf32>, tensor<f32>) -> tensor<1024xf32>
    %766 = stablehlo.reshape %765 : (tensor<1024xf32>) -> tensor<1x1x1024xf32>
    %767 = stablehlo.broadcast_in_dim %65, dims = [0, 1, 2] : (tensor<1x1x1024xf32>) -> tensor<4x2048x1024xf32>
    %768 = stablehlo.multiply %763, %767 : tensor<4x2048x1024xf32>
    %cst_165 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %769 = stablehlo.reduce(%766 init: %cst_165) applies stablehlo.add across dimensions = [0, 1] : (tensor<1x1x1024xf32>, tensor<f32>) -> tensor<1024xf32>
    %770 = stablehlo.convert %769 : (tensor<1024xf32>) -> tensor<1024xbf16>
    %771 = stablehlo.multiply %50, %768 : tensor<4x2048x1024xf32>
    %cst_166 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %772 = stablehlo.reduce(%771 init: %cst_166) applies stablehlo.add across dimensions = [2] : (tensor<4x2048x1024xf32>, tensor<f32>) -> tensor<4x2048xf32>
    %773 = stablehlo.reshape %772 : (tensor<4x2048xf32>) -> tensor<4x2048x1xf32>
    %774 = stablehlo.broadcast_in_dim %58, dims = [0, 1, 2] : (tensor<4x2048x1xf32>) -> tensor<4x2048x1024xf32>
    %775 = stablehlo.multiply %768, %774 : tensor<4x2048x1024xf32>
    %776 = stablehlo.multiply %773, %61 : tensor<4x2048x1xf32>
    %cst_167 = stablehlo.constant dense<1.024000e+03> : tensor<f32>
    %777 = stablehlo.broadcast_in_dim %cst_167, dims = [] : (tensor<f32>) -> tensor<4x2048x1xf32>
    %778 = stablehlo.divide %776, %777 : tensor<4x2048x1xf32>
    %cst_168 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %779 = stablehlo.reduce(%778 init: %cst_168) applies stablehlo.add across dimensions = [2] : (tensor<4x2048x1xf32>, tensor<f32>) -> tensor<4x2048xf32>
    %780 = stablehlo.broadcast_in_dim %779, dims = [0, 1] : (tensor<4x2048xf32>) -> tensor<4x2048x1024xf32>
    %781 = stablehlo.multiply %50, %780 : tensor<4x2048x1024xf32>
    %782 = stablehlo.multiply %780, %50 : tensor<4x2048x1024xf32>
    %783 = stablehlo.add %775, %782 : tensor<4x2048x1024xf32>
    %784 = stablehlo.add %783, %781 : tensor<4x2048x1024xf32>
    %785 = stablehlo.convert %784 : (tensor<4x2048x1024xf32>) -> tensor<4x2048x1024xbf16>
    %786 = stablehlo.add %658, %785 : tensor<4x2048x1024xbf16>
    %787 = sdy.sharding_constraint %786 <@mesh, [{"dp"}, {"tp"}, {}]> : tensor<4x2048x1024xbf16>
    %788 = stablehlo.dot_general %787, %46, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x1024xbf16>, tensor<4x2048x16x64xbf16>) -> tensor<1024x16x64xbf16>
    %789 = stablehlo.transpose %788, dims = [1, 2, 0] : (tensor<1024x16x64xbf16>) -> tensor<16x64x1024xbf16>
    %790 = stablehlo.dot_general %787, %arg5, contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<4x2048x1024xbf16>, tensor<16x64x1024xbf16>) -> tensor<4x2048x16x64xbf16>
    %791 = stablehlo.transpose %790, dims = [0, 2, 3, 1] : (tensor<4x2048x16x64xbf16>) -> tensor<4x16x64x2048xbf16>
    %792 = stablehlo.dot_general %791, %24, batching_dims = [0, 1] x [0, 2], contracting_dims = [2] x [3], precision = [DEFAULT, DEFAULT] : (tensor<4x16x64x2048xbf16>, tensor<4x2048x16x64xbf16>) -> tensor<4x16x2048x2048xbf16>
    %793 = stablehlo.dot_general %791, %44, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<4x16x64x2048xbf16>, tensor<4x16x2048x2048xbf16>) -> tensor<4x16x64x2048xbf16>
    %794 = stablehlo.transpose %793, dims = [0, 3, 1, 2] : (tensor<4x16x64x2048xbf16>) -> tensor<4x2048x16x64xbf16>
    %795 = stablehlo.convert %792 : (tensor<4x16x2048x2048xbf16>) -> tensor<4x16x2048x2048xf32>
    %796 = stablehlo.multiply %43, %795 : tensor<4x16x2048x2048xf32>
    %797 = stablehlo.negate %796 : tensor<4x16x2048x2048xf32>
    %cst_169 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %798 = stablehlo.reduce(%797 init: %cst_169) applies stablehlo.add across dimensions = [3] : (tensor<4x16x2048x2048xf32>, tensor<f32>) -> tensor<4x16x2048xf32>
    %799 = stablehlo.reshape %798 : (tensor<4x16x2048xf32>) -> tensor<4x16x2048x1xf32>
    %cst_170 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %800 = stablehlo.reduce(%799 init: %cst_170) applies stablehlo.add across dimensions = [3] : (tensor<4x16x2048x1xf32>, tensor<f32>) -> tensor<4x16x2048xf32>
    %801 = stablehlo.broadcast_in_dim %800, dims = [0, 1, 2] : (tensor<4x16x2048xf32>) -> tensor<4x16x2048x2048xf32>
    %802 = stablehlo.multiply %43, %801 : tensor<4x16x2048x2048xf32>
    %803 = stablehlo.add %796, %802 : tensor<4x16x2048x2048xf32>
    %804 = call @_where_1(%32#1, %803) : (tensor<4x16x2048x2048xi1>, tensor<4x16x2048x2048xf32>) -> tensor<4x16x2048x2048xf32>
    %cst_171 = stablehlo.constant dense<8.000000e+00> : tensor<f32>
    %805 = stablehlo.broadcast_in_dim %cst_171, dims = [] : (tensor<f32>) -> tensor<4x16x2048x2048xf32>
    %806 = stablehlo.divide %804, %805 : tensor<4x16x2048x2048xf32>
    %807 = stablehlo.convert %806 : (tensor<4x16x2048x2048xf32>) -> tensor<4x16x2048x2048xbf16>
    %808 = stablehlo.dot_general %807, %20, batching_dims = [0, 1] x [0, 2], contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<4x16x2048x2048xbf16>, tensor<4x2048x16x64xbf16>) -> tensor<4x16x2048x64xbf16>
    %809 = stablehlo.transpose %808, dims = [0, 2, 1, 3] : (tensor<4x16x2048x64xbf16>) -> tensor<4x2048x16x64xbf16>
    %810 = stablehlo.dot_general %807, %22, batching_dims = [0, 1] x [0, 2], contracting_dims = [3] x [1], precision = [DEFAULT, DEFAULT] : (tensor<4x16x2048x2048xbf16>, tensor<4x2048x16x64xbf16>) -> tensor<4x16x2048x64xbf16>
    %811 = stablehlo.transpose %810, dims = [0, 2, 1, 3] : (tensor<4x16x2048x64xbf16>) -> tensor<4x2048x16x64xbf16>
    %812 = stablehlo.broadcast_in_dim %794, dims = [1, 2, 3, 4] : (tensor<4x2048x16x64xbf16>) -> tensor<1x4x2048x16x64xbf16>
    %cst_172 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %813 = stablehlo.pad %812, %cst_172, low = [2, 0, 0, 0, 0], high = [0, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x4x2048x16x64xbf16>, tensor<bf16>) -> tensor<3x4x2048x16x64xbf16>
    %814 = stablehlo.broadcast_in_dim %809, dims = [1, 2, 3, 4] : (tensor<4x2048x16x64xbf16>) -> tensor<1x4x2048x16x64xbf16>
    %cst_173 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %815 = stablehlo.pad %814, %cst_173, low = [1, 0, 0, 0, 0], high = [1, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x4x2048x16x64xbf16>, tensor<bf16>) -> tensor<3x4x2048x16x64xbf16>
    %816 = stablehlo.add %813, %815 : tensor<3x4x2048x16x64xbf16>
    %817 = stablehlo.broadcast_in_dim %811, dims = [1, 2, 3, 4] : (tensor<4x2048x16x64xbf16>) -> tensor<1x4x2048x16x64xbf16>
    %cst_174 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %818 = stablehlo.pad %817, %cst_174, low = [0, 0, 0, 0, 0], high = [2, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x4x2048x16x64xbf16>, tensor<bf16>) -> tensor<3x4x2048x16x64xbf16>
    %819 = stablehlo.add %816, %818 : tensor<3x4x2048x16x64xbf16>
    %820 = sdy.sharding_constraint %819 <@mesh, [{}, {"dp"}, {}, {"tp"}, {}]> : tensor<3x4x2048x16x64xbf16>
    %821 = stablehlo.transpose %820, dims = [0, 3, 4, 1, 2] : (tensor<3x4x2048x16x64xbf16>) -> tensor<3x16x64x4x2048xbf16>
    %822 = stablehlo.dot_general %821, %arg6, contracting_dims = [0, 1, 2] x [1, 2, 3], precision = [DEFAULT, DEFAULT] : (tensor<3x16x64x4x2048xbf16>, tensor<1024x3x16x64xbf16>) -> tensor<4x2048x1024xbf16>
    %823 = stablehlo.dot_general %821, %15, contracting_dims = [3, 4] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<3x16x64x4x2048xbf16>, tensor<4x2048x1024xbf16>) -> tensor<3x16x64x1024xbf16>
    %824 = stablehlo.transpose %823, dims = [3, 0, 1, 2] : (tensor<3x16x64x1024xbf16>) -> tensor<1024x3x16x64xbf16>
    %825 = stablehlo.convert %822 : (tensor<4x2048x1024xbf16>) -> tensor<4x2048x1024xf32>
    %826 = stablehlo.multiply %10, %825 : tensor<4x2048x1024xf32>
    %cst_175 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %827 = stablehlo.reduce(%826 init: %cst_175) applies stablehlo.add across dimensions = [0, 1] : (tensor<4x2048x1024xf32>, tensor<f32>) -> tensor<1024xf32>
    %828 = stablehlo.reshape %827 : (tensor<1024xf32>) -> tensor<1x1x1024xf32>
    %cst_176 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %829 = stablehlo.reduce(%828 init: %cst_176) applies stablehlo.add across dimensions = [0, 1] : (tensor<1x1x1024xf32>, tensor<f32>) -> tensor<1024xf32>
    %830 = stablehlo.convert %829 : (tensor<1024xf32>) -> tensor<1024xbf16>
    %cst_177 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %831 = stablehlo.broadcast_in_dim %cst_177, dims = [] : (tensor<bf16>) -> tensor<1024xbf16>
    %832 = stablehlo.multiply %831, %830 : tensor<1024xbf16>
    %833 = stablehlo.subtract %arg0, %832 : tensor<1024xbf16>
    %cst_178 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %834 = stablehlo.broadcast_in_dim %cst_178, dims = [] : (tensor<bf16>) -> tensor<1024xbf16>
    %835 = stablehlo.multiply %834, %770 : tensor<1024xbf16>
    %836 = stablehlo.subtract %arg1, %835 : tensor<1024xbf16>
    %cst_179 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %837 = stablehlo.broadcast_in_dim %cst_179, dims = [] : (tensor<bf16>) -> tensor<1024x8xbf16>
    %838 = stablehlo.multiply %837, %759 : tensor<1024x8xbf16>
    %839 = stablehlo.subtract %arg2, %838 : tensor<1024x8xbf16>
    %cst_180 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %840 = stablehlo.broadcast_in_dim %cst_180, dims = [] : (tensor<bf16>) -> tensor<8x1024x8192xbf16>
    %841 = stablehlo.multiply %840, %713 : tensor<8x1024x8192xbf16>
    %842 = stablehlo.subtract %arg3, %841 : tensor<8x1024x8192xbf16>
    %cst_181 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %843 = stablehlo.broadcast_in_dim %cst_181, dims = [] : (tensor<bf16>) -> tensor<8x8192x1024xbf16>
    %844 = stablehlo.multiply %843, %698 : tensor<8x8192x1024xbf16>
    %845 = stablehlo.subtract %arg4, %844 : tensor<8x8192x1024xbf16>
    %cst_182 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %846 = stablehlo.broadcast_in_dim %cst_182, dims = [] : (tensor<bf16>) -> tensor<16x64x1024xbf16>
    %847 = stablehlo.multiply %846, %789 : tensor<16x64x1024xbf16>
    %848 = stablehlo.subtract %arg5, %847 : tensor<16x64x1024xbf16>
    %cst_183 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %849 = stablehlo.broadcast_in_dim %cst_183, dims = [] : (tensor<bf16>) -> tensor<1024x3x16x64xbf16>
    %850 = stablehlo.multiply %849, %824 : tensor<1024x3x16x64xbf16>
    %851 = stablehlo.subtract %arg6, %850 : tensor<1024x3x16x64xbf16>
    %cst_184 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %852 = stablehlo.broadcast_in_dim %cst_184, dims = [] : (tensor<bf16>) -> tensor<1024x8192xbf16>
    %853 = stablehlo.multiply %852, %677 : tensor<1024x8192xbf16>
    %854 = stablehlo.subtract %arg7, %853 : tensor<1024x8192xbf16>
    %cst_185 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %855 = stablehlo.broadcast_in_dim %cst_185, dims = [] : (tensor<bf16>) -> tensor<8192x1024xbf16>
    %856 = stablehlo.multiply %855, %661 : tensor<8192x1024xbf16>
    %857 = stablehlo.subtract %arg8, %856 : tensor<8192x1024xbf16>
    %cst_186 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %858 = stablehlo.broadcast_in_dim %cst_186, dims = [] : (tensor<bf16>) -> tensor<1024xbf16>
    %859 = stablehlo.multiply %858, %642 : tensor<1024xbf16>
    %860 = stablehlo.subtract %arg9, %859 : tensor<1024xbf16>
    %cst_187 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %861 = stablehlo.broadcast_in_dim %cst_187, dims = [] : (tensor<bf16>) -> tensor<1024xbf16>
    %862 = stablehlo.multiply %861, %580 : tensor<1024xbf16>
    %863 = stablehlo.subtract %arg10, %862 : tensor<1024xbf16>
    %cst_188 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %864 = stablehlo.broadcast_in_dim %cst_188, dims = [] : (tensor<bf16>) -> tensor<1024x8xbf16>
    %865 = stablehlo.multiply %864, %569 : tensor<1024x8xbf16>
    %866 = stablehlo.subtract %arg11, %865 : tensor<1024x8xbf16>
    %cst_189 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %867 = stablehlo.broadcast_in_dim %cst_189, dims = [] : (tensor<bf16>) -> tensor<8x1024x8192xbf16>
    %868 = stablehlo.multiply %867, %523 : tensor<8x1024x8192xbf16>
    %869 = stablehlo.subtract %arg12, %868 : tensor<8x1024x8192xbf16>
    %cst_190 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %870 = stablehlo.broadcast_in_dim %cst_190, dims = [] : (tensor<bf16>) -> tensor<8x8192x1024xbf16>
    %871 = stablehlo.multiply %870, %508 : tensor<8x8192x1024xbf16>
    %872 = stablehlo.subtract %arg13, %871 : tensor<8x8192x1024xbf16>
    %cst_191 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %873 = stablehlo.broadcast_in_dim %cst_191, dims = [] : (tensor<bf16>) -> tensor<16x64x1024xbf16>
    %874 = stablehlo.multiply %873, %599 : tensor<16x64x1024xbf16>
    %875 = stablehlo.subtract %arg14, %874 : tensor<16x64x1024xbf16>
    %cst_192 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %876 = stablehlo.broadcast_in_dim %cst_192, dims = [] : (tensor<bf16>) -> tensor<1024x3x16x64xbf16>
    %877 = stablehlo.multiply %876, %634 : tensor<1024x3x16x64xbf16>
    %878 = stablehlo.subtract %arg15, %877 : tensor<1024x3x16x64xbf16>
    %cst_193 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %879 = stablehlo.broadcast_in_dim %cst_193, dims = [] : (tensor<bf16>) -> tensor<1024x8192xbf16>
    %880 = stablehlo.multiply %879, %487 : tensor<1024x8192xbf16>
    %881 = stablehlo.subtract %arg16, %880 : tensor<1024x8192xbf16>
    %cst_194 = stablehlo.constant dense<9.994500e-04> : tensor<bf16>
    %882 = stablehlo.broadcast_in_dim %cst_194, dims = [] : (tensor<bf16>) -> tensor<8192x1024xbf16>
    %883 = stablehlo.multiply %882, %471 : tensor<8192x1024xbf16>
    %884 = stablehlo.subtract %arg17, %883 : tensor<8192x1024xbf16>
    return %833, %836, %839, %842, %845, %848, %851, %854, %857, %860, %863, %866, %869, %872, %875, %878, %881, %884, %464 : tensor<1024xbf16>, tensor<1024xbf16>, tensor<1024x8xbf16>, tensor<8x1024x8192xbf16>, tensor<8x8192x1024xbf16>, tensor<16x64x1024xbf16>, tensor<1024x3x16x64xbf16>, tensor<1024x8192xbf16>, tensor<8192x1024xbf16>, tensor<1024xbf16>, tensor<1024xbf16>, tensor<1024x8xbf16>, tensor<8x1024x8192xbf16>, tensor<8x8192x1024xbf16>, tensor<16x64x1024xbf16>, tensor<1024x3x16x64xbf16>, tensor<1024x8192xbf16>, tensor<8192x1024xbf16>, tensor<f32>
  }
  func.func private @tril(%arg0: tensor<2048x2048xi1>) -> tensor<2048x2048xi1> {
    %0 = stablehlo.iota dim = 0 : tensor<2048x2048xi32>
    %c = stablehlo.constant dense<0> : tensor<i32>
    %1 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i32>) -> tensor<2048x2048xi32>
    %2 = stablehlo.add %0, %1 : tensor<2048x2048xi32>
    %3 = stablehlo.iota dim = 1 : tensor<2048x2048xi32>
    %4 = stablehlo.compare GE, %2, %3, SIGNED : (tensor<2048x2048xi32>, tensor<2048x2048xi32>) -> tensor<2048x2048xi1>
    %c_0 = stablehlo.constant dense<false> : tensor<i1>
    %5 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i1>) -> tensor<2048x2048xi1>
    %6 = stablehlo.select %4, %arg0, %5 : tensor<2048x2048xi1>, tensor<2048x2048xi1>
    return %6 : tensor<2048x2048xi1>
  }
  func.func private @_where(%arg0: tensor<1x1x2048x2048xi1>, %arg1: tensor<4x16x2048x2048xf32>, %arg2: tensor<f32>) -> (tensor<4x16x2048x2048xf32>, tensor<4x16x2048x2048xi1>) {
    %0 = stablehlo.convert %arg2 : tensor<f32>
    %1 = stablehlo.broadcast_in_dim %arg0, dims = [0, 1, 2, 3] : (tensor<1x1x2048x2048xi1>) -> tensor<4x16x2048x2048xi1>
    %2 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4x16x2048x2048xf32>
    %3 = stablehlo.select %1, %arg1, %2 : tensor<4x16x2048x2048xi1>, tensor<4x16x2048x2048xf32>
    return %3, %1 : tensor<4x16x2048x2048xf32>, tensor<4x16x2048x2048xi1>
  }
  func.func private @_one_hot(%arg0: tensor<16384xi32>) -> tensor<16384x8xi32> {
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<16384xi32>) -> tensor<16384x1xi32>
    %1 = stablehlo.iota dim = 1 : tensor<1x8xi32>
    %2 = stablehlo.broadcast_in_dim %0, dims = [0, 1] : (tensor<16384x1xi32>) -> tensor<16384x8xi32>
    %3 = stablehlo.broadcast_in_dim %1, dims = [0, 1] : (tensor<1x8xi32>) -> tensor<16384x8xi32>
    %4 = stablehlo.compare EQ, %2, %3, SIGNED : (tensor<16384x8xi32>, tensor<16384x8xi32>) -> tensor<16384x8xi1>
    %5 = stablehlo.convert %4 : (tensor<16384x8xi1>) -> tensor<16384x8xi32>
    return %5 : tensor<16384x8xi32>
  }
  func.func private @cumsum(%arg0: tensor<16384x8xi32>) -> tensor<16384x8xi32> {
    %c = stablehlo.constant dense<0> : tensor<i32>
    %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i32>) -> tensor<8xi32>
    %1:2 = chlo.scan(%arg0) inits (%0) dimension=0  attributes {is_associative = true, is_reverse = false} {
    ^bb0(%input: tensor<8xi32>, %carry: tensor<8xi32>):
      %2 = stablehlo.add %input, %carry : tensor<8xi32>
      stablehlo.return %2, %2 : tensor<8xi32>, tensor<8xi32>
    } : (tensor<16384x8xi32>, tensor<8xi32>) -> (tensor<16384x8xi32>, tensor<8xi32>)
    return %1#0 : tensor<16384x8xi32>
  }
  func.func private @_where_0(%arg0: tensor<16384xi1>, %arg1: tensor<16384xi32>, %arg2: tensor<i32>) -> tensor<16384xi32> {
    %0 = stablehlo.convert %arg2 : tensor<i32>
    %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<i32>) -> tensor<16384xi32>
    %2 = stablehlo.select %arg0, %arg1, %1 : tensor<16384xi1>, tensor<16384xi32>
    return %2 : tensor<16384xi32>
  }
  func.func private @_where_1(%arg0: tensor<4x16x2048x2048xi1>, %arg1: tensor<4x16x2048x2048xf32>) -> tensor<4x16x2048x2048xf32> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x16x2048x2048xf32>
    %1 = stablehlo.select %arg0, %arg1, %0 : tensor<4x16x2048x2048xi1>, tensor<4x16x2048x2048xf32>
    return %1 : tensor<4x16x2048x2048xf32>
  }
}
