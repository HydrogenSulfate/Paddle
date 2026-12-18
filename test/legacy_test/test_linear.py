# Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest

import numpy as np
from op_test import get_device_place, get_places, is_custom_device

import paddle
import paddle.nn.functional as F
from paddle import base


class LinearTestCase(unittest.TestCase):
    def setUp(self):
        self.dtype = 'float32'
        self.input = np.ones((3, 1, 2)).astype(self.dtype)
        self.weight = np.ones((2, 2)).astype(self.dtype)
        self.bias = np.ones(2).astype(self.dtype)
        self.place = get_device_place()

    def functional(self, place):
        paddle.disable_static(place)
        input = paddle.to_tensor(self.input)
        weight = paddle.to_tensor(self.weight)
        bias = paddle.to_tensor(self.bias)
        out = F.linear(input, weight, bias)
        return out.numpy()

    def paddle_nn_layer(self, place):
        paddle.disable_static(place)
        input = paddle.to_tensor(self.input)
        weight_attr = base.ParamAttr(
            name="linear_weight",
            learning_rate=1.0,
            trainable=False,
            regularizer=None,
            initializer=paddle.nn.initializer.Constant(value=1.0),
        )
        bias_attr = base.ParamAttr(
            name="linear_bias",
            learning_rate=1.0,
            trainable=False,
            regularizer=None,
            initializer=paddle.nn.initializer.Constant(value=1.0),
        )
        linear = paddle.nn.Linear(
            2, 2, weight_attr=weight_attr, bias_attr=bias_attr
        )
        y = linear(input)
        return y.numpy()

    def numpy_cal(self):
        res = np.matmul(self.input, self.weight) + self.bias
        return res

    def test_error(self, place=paddle.CPUPlace()):
        res_f = self.functional(place)
        res_nn = self.paddle_nn_layer(place)
        res_np = self.numpy_cal()
        np.testing.assert_array_almost_equal(res_f, res_nn)
        np.testing.assert_array_almost_equal(res_nn, res_np)

    def test_weight_init(self):
        if not (paddle.is_compiled_with_cuda() or is_custom_device()):
            return
        paddle.seed(100)
        linear = paddle.nn.Linear(
            2, 3, weight_attr=paddle.nn.initializer.Normal(0, 1.0)
        )
        paddle.nn.utils._stride_column(linear.weight)
        expect = [
            [1.4349908, -0.8099171, -2.64788],
            [-1.4981681, -1.1784115, -0.023253186],
        ]
        np.testing.assert_allclose(linear.weight.numpy(), expect, rtol=1e-05)

        linear = paddle.nn.Linear(2, 3)
        expect = [
            [0.73261100, 0.43836895, 0.07908206],
            [0.85075015, -1.04724526, 0.64371765],
        ]
        np.testing.assert_allclose(linear.weight.numpy(), expect, rtol=1e-05)


class TestLinearAPI_ZeroSize(unittest.TestCase):
    def init_dtype(self):
        self.dtype = 'float32'

    def setUp(self):
        self.init_dtype()
        self.input = np.random.random((3, 2)).astype(self.dtype)
        self.weight = np.random.random((2, 0)).astype(self.dtype)
        self.place = get_places()

    # test dynamic graph api.
    def test_dygraph_api(self):
        def run(place):
            paddle.disable_static(place)
            input = paddle.to_tensor(self.input)
            input.stop_gradient = False
            weight = paddle.to_tensor(self.weight)
            weight.stop_gradient = False
            out = paddle.nn.functional.linear(input, weight)
            out_ref = np.random.random((3, 0)).astype(self.dtype)
            np.testing.assert_allclose(out_ref, out.numpy())
            paddle.sum(out).backward()
            np.testing.assert_allclose(input.grad.shape, input.shape)
            paddle.enable_static()

        for place in self.place:
            run(place)


class TestAccuracyCompatible(unittest.TestCase):
    def init_dtype(self):
        self.dtype = 'float32'

    def setUp(self):
        self.init_dtype()
        batch = 128
        input_features = 512
        output_features = 256
        paddle.set_flags({"FLAGS_use_accuracy_compatible_kernel": True})
        self.input = np.random.random((batch, input_features)).astype(
            self.dtype
        )
        self.weight = np.random.random(
            (input_features, output_features)
        ).astype(self.dtype)
        self.bias = np.random.random(output_features).astype(self.dtype)

    # test dynamic graph api.
    def test_compat(self):
        if (
            paddle.get_flags("FLAGS_use_legacy_linear")[
                "FLAGS_use_legacy_linear"
            ]
            or not paddle.is_compiled_with_cuda()
            or not paddle.framework.in_dynamic_or_pir_mode()
        ):
            # legacy_linear or non-cuda device does not support array equal.
            return
        else:
            input = paddle.to_tensor(self.input)
            weight = paddle.to_tensor(self.weight)
            bias = paddle.to_tensor(self.bias)
            # Assume that functional linear with FLAGS_use_legacy_linear=True
            # is array equal to compat linear with transposed weight
            compat_linear_result = paddle.compat.nn.functional.linear(
                input, weight.T.contiguous(), bias
            )
            func_linear_w_flag_result = paddle.nn.functional.linear(
                input, weight, bias
            )
            np.testing.assert_array_equal(
                compat_linear_result, func_linear_w_flag_result
            )


class TestLinearV2DoubleGrad(unittest.TestCase):
    def setUp(self):
        self._was_dynamic = paddle.in_dynamic_mode()
        paddle.disable_static()

    def tearDown(self):
        if not self._was_dynamic:
            paddle.enable_static()

    def _run_linear_double_grad_case(
        self,
        x_shape,
        w_shape,
        b_shape,
        use_gx,
        use_gw,
        use_gb,
        transpose_w=False,
    ):
        np.random.seed(42)
        x_np = np.random.randn(*x_shape).astype("float32")
        w_np = np.random.randn(*w_shape).astype("float32")
        b_np = np.random.randn(*b_shape).astype("float32")
        if transpose_w:
            out_shape = (*x_shape[:-1], w_shape[0])
        else:
            out_shape = (*x_shape[:-1], w_shape[-1])
        dout_np = np.random.randn(*out_shape).astype("float32")
        u_np = np.random.randn(*x_shape).astype("float32")
        v_np = np.random.randn(*w_shape).astype("float32")
        z_np = np.random.randn(*b_shape).astype("float32")

        def run_one(use_linear_v2):
            x = paddle.to_tensor(x_np, stop_gradient=False)
            w = paddle.to_tensor(w_np, stop_gradient=False)
            b = paddle.to_tensor(b_np, stop_gradient=False)
            dout = paddle.to_tensor(dout_np, stop_gradient=False)
            if use_linear_v2:
                y = paddle._C_ops.linear_v2(x, w, b, transpose_w)
            else:
                y = paddle.matmul(x, w, transpose_y=transpose_w) + b
            gx, gw, gb = paddle.grad(
                y, [x, w, b], grad_outputs=dout, create_graph=True
            )
            loss = 0
            if use_gx:
                loss = loss + (gx * paddle.to_tensor(u_np)).sum()
            if use_gw:
                loss = loss + (gw * paddle.to_tensor(v_np)).sum()
            if use_gb:
                loss = loss + (gb * paddle.to_tensor(z_np)).sum()
            return paddle.grad(loss, [x, w, dout], allow_unused=True)

        ref_grads = run_one(False)
        act_grads = run_one(True)
        for ref, act in zip(ref_grads, act_grads):
            if ref is None:
                if act is not None:
                    np.testing.assert_allclose(
                        act.numpy(), np.zeros_like(act.numpy()), atol=1e-6
                    )
            else:
                self.assertIsNotNone(act)
                self.assertEqual(list(act.shape), list(ref.shape))
                np.testing.assert_allclose(
                    act.numpy(), ref.numpy(), rtol=1e-5, atol=1e-5
                )

    def test_grad_input_and_grad_bias(self):
        self._run_linear_double_grad_case(
            [2, 3], [3, 4], [4], use_gx=True, use_gw=False, use_gb=True
        )

    def test_grad_weight_needs_input_buffer(self):
        self._run_linear_double_grad_case(
            [2, 3], [3, 4], [4], use_gx=False, use_gw=True, use_gb=False
        )

    def test_grad_bias_only(self):
        self._run_linear_double_grad_case(
            [2, 3], [3, 4], [4], use_gx=False, use_gw=False, use_gb=True
        )
        self._run_linear_double_grad_case(
            [3], [3, 4], [4], use_gx=False, use_gw=False, use_gb=True
        )
        self._run_linear_double_grad_case(
            [2, 3, 4], [4, 5], [5], use_gx=False, use_gw=False, use_gb=True
        )

    def test_all_three_and_3d_and_transpose(self):
        self._run_linear_double_grad_case(
            [2, 3, 4], [4, 5], [5], use_gx=True, use_gw=True, use_gb=True
        )
        self._run_linear_double_grad_case(
            [2, 3],
            [4, 3],
            [4],
            use_gx=True,
            use_gw=True,
            use_gb=True,
            transpose_w=True,
        )


if __name__ == "__main__":
    unittest.main()
