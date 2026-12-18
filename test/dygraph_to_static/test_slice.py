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

import os
import tempfile
import unittest

import numpy as np
from dygraph_to_static_utils import (
    Dy2StTestBase,
    enable_to_static_guard,
    static_guard,
    test_ast_only,
)

import paddle
from paddle.framework import core
from paddle.static import InputSpec

SEED = 2020
np.random.seed(SEED)


def test_slice_without_control_flow(x):
    # Python slice will not be transformed.
    x = paddle.to_tensor(x)
    a = [x]
    a[0] = paddle.full(shape=[2], fill_value=2, dtype="float32")
    return a[0]


def test_slice_in_if(x):
    x = paddle.to_tensor(x)
    a = []
    if x.numpy()[0] > 0:
        a.append(x)
    else:
        a.append(paddle.full(shape=[1, 2], fill_value=9, dtype="float32"))

    if x.numpy()[0] > 0:
        a[0] = x

    a[0] = x + 1
    out = a[0]
    return out


def test_slice_in_while_loop(x, iter_num=3):
    x = paddle.to_tensor(x)
    iter_num_var = paddle.full(shape=[1], fill_value=iter_num, dtype="int32")
    a = []
    i = 0

    while i < iter_num_var:
        a.append(x)
        i += 1

    i = 0
    while i < iter_num_var.numpy()[0]:
        a[i] = paddle.full(shape=[2], fill_value=2, dtype="float32")
        i += 1
    out = a[0:iter_num]
    return out[0]


def test_slice_in_for_loop(x, iter_num=3):
    x = paddle.to_tensor(x)
    a = []
    # Use `paddle.full` so that static analysis can analyze the type of iter_num is Tensor
    iter_num = paddle.full(
        shape=[1], fill_value=iter_num, dtype="int32"
    )  # TODO(liym27): Delete it if the type of parameter iter_num can be resolved

    for i in range(iter_num):
        a.append(x)

    for i in range(iter_num):
        a[i] = x
    out = a[2]
    return out


def test_set_value(x):
    x = paddle.to_tensor(x)
    x[0] = paddle.full(shape=[1], fill_value=2, dtype="float32")
    x[1:2, 0:1] = 10
    return x


class LayerWithSetValue(paddle.nn.Layer):
    def __init__(self, input_dim, hidden):
        super().__init__()
        self.linear = paddle.nn.Linear(input_dim, hidden)

    def forward(self, x):
        x = self.linear(x)
        x[0] = 1
        return x


class TestSliceBase(Dy2StTestBase):
    def setUp(self):
        self.init_input()
        self.dygraph_func = None

    def init_input(self):
        self.input = np.random.random(3).astype('float32')

    def init_dygraph_func(self):
        raise NotImplementedError(
            "For Enumerate test should implement set_test_func"
        )

    def run_dygraph_mode(self):
        return self._run(to_static=False)

    def _run(self, to_static):
        func = (
            paddle.jit.to_static(self.dygraph_func)
            if to_static
            else self.dygraph_func
        )
        res = func(self.input)
        return res.numpy()

    def run_static_mode(self):
        return self._run(to_static=True)


class TestSliceWithoutControlFlow(TestSliceBase):
    def init_dygraph_func(self):
        self.dygraph_func = test_slice_without_control_flow

    def test_transformed_static_result(self):
        self.init_dygraph_func()
        static_res = self.run_static_mode()
        dygraph_res = self.run_dygraph_mode()
        np.testing.assert_allclose(dygraph_res, static_res, rtol=1e-05)


class TestSliceInIf(TestSliceBase):
    def init_dygraph_func(self):
        self.dygraph_func = test_slice_in_if

    def test_transformed_static_result(self):
        self.init_dygraph_func()
        static_res = self.run_static_mode()
        dygraph_res = self.run_dygraph_mode()
        np.testing.assert_allclose(dygraph_res, static_res, rtol=1e-05)


class TestSliceInWhileLoop(TestSliceInIf):
    def init_dygraph_func(self):
        self.dygraph_func = test_slice_in_while_loop


class TestSliceInForLoop(TestSliceInIf):
    def init_dygraph_func(self):
        self.dygraph_func = test_slice_in_for_loop


class TestSetValue(TestSliceInIf):
    def init_input(self):
        self.input = np.full([3, 4, 5], 5).astype('float32')

    def init_dygraph_func(self):
        self.dygraph_func = test_set_value


class TestSetValueWithLayerAndSave(Dy2StTestBase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.model_path = os.path.join(
            self.temp_dir.name, "layer_use_set_value"
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    @test_ast_only
    def test_set_value_with_save(self):
        with enable_to_static_guard(True):
            model = paddle.jit.to_static(
                LayerWithSetValue(input_dim=10, hidden=1)
            )
            x = paddle.full(shape=[5, 10], fill_value=5.0, dtype="float32")
            paddle.jit.save(
                layer=model,
                path=self.model_path,
                input_spec=[x],
                output_spec=None,
            )


class TestSliceSupplementSpecialCase(Dy2StTestBase):
    # unittest for slice index which abs(step)>0. eg: x[::2]
    def test_static_slice_step(self):
        with (
            static_guard(),
            paddle.static.program_guard(paddle.static.Program()),
        ):
            array = np.arange(4**3).reshape((4, 4, 4)).astype('int64')

            x = paddle.static.data(name='x', shape=[4, 4, 4], dtype='int64')
            z1 = x[::2]
            z2 = x[::-2]

            place = paddle.CPUPlace()
            prog = paddle.static.default_main_program()
            exe = paddle.static.Executor(place)
            exe.run(paddle.static.default_startup_program())

            out = exe.run(prog, feed={'x': array}, fetch_list=[z1, z2])

        np.testing.assert_array_equal(out[0], array[::2])
        np.testing.assert_array_equal(out[1], array[::-2])

    def test_static_slice_step_dygraph2static(self):
        array = np.arange(4**2 * 5).reshape((5, 4, 4)).astype('int64')
        inps = paddle.to_tensor(array)

        def func(inps):
            return inps[::2], inps[::-2]

        origin_result = func(inps)
        sfunc = paddle.jit.to_static(
            func, input_spec=[InputSpec(shape=[None, 4, 4])]
        )
        static_result = sfunc(inps)

        np.testing.assert_array_equal(
            origin_result[0].numpy(), static_result[0].numpy()
        )
        np.testing.assert_array_equal(
            origin_result[1].numpy(), static_result[1].numpy()
        )


class TestPaddleStridedSlice(Dy2StTestBase):
    def test_compare_paddle_strided_slice_with_numpy(self):
        array = np.arange(5)
        pt = paddle.to_tensor(array)

        s1 = 3
        e1 = 1
        stride1 = -2
        sl = paddle.strided_slice(
            pt,
            axes=[0],
            starts=[s1],
            ends=[e1],
            strides=[stride1],
        )

        self.assertTrue(array[s1:e1:stride1], sl)

        array = np.arange(6 * 6).reshape((6, 6))
        pt = paddle.to_tensor(array)
        s2 = [8, -1]
        e2 = [1, -5]
        stride2 = [-2, -3]
        sl = paddle.strided_slice(
            pt, axes=[0, 1], starts=s2, ends=e2, strides=stride2
        )

        np.testing.assert_array_equal(
            sl.numpy(),
            array[s2[0] : e2[0] : stride2[0], s2[1] : e2[1] : stride2[1]],
        )

        array = np.arange(6 * 7 * 8).reshape((6, 7, 8))
        pt = paddle.to_tensor(array)
        s2 = [7, -1]
        e2 = [2, -5]
        stride2 = [-2, -3]
        sl = paddle.strided_slice(
            pt, axes=[0, 2], starts=s2, ends=e2, strides=stride2
        )

        array_slice = array[
            s2[0] : e2[0] : stride2[0], ::, s2[1] : e2[1] : stride2[1]
        ]
        np.testing.assert_array_equal(sl.numpy(), array_slice)


def slice_zero_shape_tensor(x):
    y = x[1:2]
    return y


class TestSliceZeroShapeTensor(Dy2StTestBase):
    def test_slice(self):
        x = paddle.ones([0, 0, 0, 0])
        y = slice_zero_shape_tensor(x)
        np.testing.assert_equal(y.shape, [0, 0, 0, 0])

        static_func = paddle.jit.to_static(slice_zero_shape_tensor)
        y = static_func(x)
        np.testing.assert_equal(y.shape, [0, 0, 0, 0])


class TestSliceGradDecomp(unittest.TestCase):
    def setUp(self):
        self._was_dynamic = paddle.in_dynamic_mode()
        self._orig_prim_eager = core._is_eager_prim_enabled()
        self._orig_prim_fwd = core._is_fwd_prim_enabled()
        self._orig_prim_bwd = core._is_bwd_prim_enabled()
        self._orig_skip_dynamic = paddle.get_flags(["FLAGS_prim_skip_dynamic"])[
            "FLAGS_prim_skip_dynamic"
        ]
        self._orig_enable_dynamic = paddle.get_flags(
            ["FLAGS_prim_enable_dynamic"]
        )["FLAGS_prim_enable_dynamic"]
        paddle.disable_static()
        core.set_prim_eager_enabled(False)
        core._set_prim_all_enabled(False)

    def tearDown(self):
        core.set_prim_eager_enabled(self._orig_prim_eager)
        core._set_prim_forward_enabled(self._orig_prim_fwd)
        core._set_prim_backward_enabled(self._orig_prim_bwd)
        paddle.set_flags(
            {
                "FLAGS_prim_skip_dynamic": self._orig_skip_dynamic,
                "FLAGS_prim_enable_dynamic": self._orig_enable_dynamic,
            }
        )
        if not self._was_dynamic:
            paddle.enable_static()

    def _get_train_op_names(self, static_func):
        return [
            op.name()
            for op in static_func.program_cache.last()[-1][-1]
            .train_program.program.global_block()
            .ops
        ]

    def _pir_backends(self):
        backends = [None]
        if (
            paddle.is_compiled_with_cinn()
            and paddle.is_compiled_with_cuda()
            and paddle.get_device().startswith("gpu")
        ):
            backends.append("CINN")
        return backends

    def test_0d_1d_and_2d_pir(self):
        def fn_1d(x):
            return x[1] * 5.0

        def fn_2d(x):
            return x[1, 2] * 5.0

        x1_e = paddle.to_tensor([10.0, 20.0, 30.0], stop_gradient=False)
        fn_1d(x1_e).backward()
        x2_e = paddle.randn([3, 4])
        x2_e.stop_gradient = False
        fn_2d(x2_e).backward()

        core._set_prim_all_enabled(True)
        for backend in self._pir_backends():
            sfn_1d = paddle.jit.to_static(
                fn_1d, backend=backend, full_graph=True
            )
            x1_s = paddle.to_tensor([10.0, 20.0, 30.0], stop_gradient=False)
            sfn_1d(x1_s).backward()
            self.assertNotIn(
                "pd_op.slice_grad", self._get_train_op_names(sfn_1d)
            )
            np.testing.assert_allclose(x1_s.grad.numpy(), x1_e.grad.numpy())

            sfn_2d = paddle.jit.to_static(
                fn_2d, backend=backend, full_graph=True
            )
            x2_s = x2_e.detach().clone()
            x2_s.stop_gradient = False
            sfn_2d(x2_s).backward()
            self.assertNotIn(
                "pd_op.slice_grad", self._get_train_op_names(sfn_2d)
            )
            np.testing.assert_allclose(x2_s.grad.numpy(), x2_e.grad.numpy())

    def test_0d_and_empty_slice_eager_prim(self):
        core.set_prim_eager_enabled(True)
        core._set_prim_all_enabled(True)

        x1 = paddle.to_tensor([10.0, 20.0, 30.0], stop_gradient=False)
        (x1[1] * 5.0).backward()
        np.testing.assert_allclose(x1.grad.numpy(), [0.0, 5.0, 0.0])

        x2 = paddle.ones([3, 4])
        x2.stop_gradient = False
        (x2[1, 2] * 7.0).backward()
        expected = np.zeros((3, 4), dtype="float32")
        expected[1, 2] = 7.0
        np.testing.assert_allclose(x2.grad.numpy(), expected)

        x3 = paddle.to_tensor([1.0, 2.0, 3.0, 4.0], stop_gradient=False)
        paddle.slice(x3, axes=[0], starts=[5], ends=[10]).sum().backward()
        np.testing.assert_allclose(x3.grad.numpy(), [0.0, 0.0, 0.0, 0.0])

        x4 = paddle.to_tensor([1.0, 2.0, 3.0, 4.0], stop_gradient=False)
        (
            paddle.slice(x4, axes=[0], starts=[0], ends=[4]) * 3.0
        ).sum().backward()
        np.testing.assert_allclose(x4.grad.numpy(), [3.0, 3.0, 3.0, 3.0])

    def test_empty_slice_start_gt_dim_pir(self):
        core._set_prim_all_enabled(True)

        def fn(x):
            return paddle.slice(x, axes=[0], starts=[5], ends=[10]).sum()

        sfn = paddle.jit.to_static(fn, backend=None, full_graph=True)
        x = paddle.to_tensor([1.0, 2.0, 3.0, 4.0], stop_gradient=False)
        sfn(x).backward()
        np.testing.assert_allclose(x.grad.numpy(), [0.0, 0.0, 0.0, 0.0])

    def test_dynamic_shape_slice_pir(self):
        paddle.set_flags(
            {"FLAGS_prim_skip_dynamic": False, "FLAGS_prim_enable_dynamic": True}
        )
        core._set_prim_all_enabled(True)

        def fn_range(x):
            return (x[:, 1:3] * 3.0).sum()

        def fn_dec(x):
            return (x[:, :, 1] * 4.0).sum()

        def fn_4d(x):
            return (x[:, 1:3, :, :] * 2.0).sum()

        def fn_empty(x):
            return paddle.slice(x, axes=[1], starts=[2], ends=[2]).sum()

        def fn_full(x):
            return (paddle.slice(x, axes=[1], starts=[0], ends=[4]) * 3.0).sum()

        def fn_dyn_axis(x):
            return (x[1:3, :] * 5.0).sum()

        x1_np = np.arange(8, dtype="float32").reshape(2, 4)
        expected1 = np.zeros_like(x1_np)
        expected1[:, 1:3] = 3.0
        x2_np = np.arange(24, dtype="float32").reshape(2, 3, 4)
        expected2 = np.zeros_like(x2_np)
        expected2[:, :, 1] = 4.0
        x4_np = np.arange(2 * 4 * 3 * 5, dtype="float32").reshape(2, 4, 3, 5)
        expected4 = np.zeros_like(x4_np)
        expected4[:, 1:3, :, :] = 2.0
        x5_np = np.arange(20, dtype="float32").reshape(5, 4)
        expected_dyn = np.zeros_like(x5_np)
        expected_dyn[1:3, :] = 5.0

        for backend in self._pir_backends():
            sfn_range = paddle.jit.to_static(
                fn_range,
                input_spec=[InputSpec([-1, 4], "float32")],
                backend=backend,
                full_graph=True,
            )
            x1 = paddle.to_tensor(x1_np, stop_gradient=False)
            sfn_range(x1).backward()
            self.assertNotIn(
                "pd_op.slice_grad", self._get_train_op_names(sfn_range)
            )
            np.testing.assert_allclose(x1.grad.numpy(), expected1)

        sfn_dec = paddle.jit.to_static(
            fn_dec,
            input_spec=[InputSpec([-1, -1, 4], "float32")],
            backend=None,
            full_graph=True,
        )
        x2 = paddle.to_tensor(x2_np, stop_gradient=False)
        sfn_dec(x2).backward()
        self.assertNotIn("pd_op.slice_grad", self._get_train_op_names(sfn_dec))
        np.testing.assert_allclose(x2.grad.numpy(), expected2)

        sfn_4d = paddle.jit.to_static(
            fn_4d,
            input_spec=[InputSpec([-1, 4, -1, 5], "float32")],
            backend=None,
            full_graph=True,
        )
        x4 = paddle.to_tensor(x4_np, stop_gradient=False)
        sfn_4d(x4).backward()
        self.assertNotIn("pd_op.slice_grad", self._get_train_op_names(sfn_4d))
        np.testing.assert_allclose(x4.grad.numpy(), expected4)

        sfn_empty = paddle.jit.to_static(
            fn_empty,
            input_spec=[InputSpec([-1, 4], "float32")],
            backend=None,
            full_graph=True,
        )
        xe = paddle.to_tensor(x5_np, stop_gradient=False)
        sfn_empty(xe).backward()
        self.assertNotIn(
            "pd_op.slice_grad", self._get_train_op_names(sfn_empty)
        )
        np.testing.assert_allclose(xe.grad.numpy(), np.zeros_like(x5_np))

        sfn_full = paddle.jit.to_static(
            fn_full,
            input_spec=[InputSpec([-1, 4], "float32")],
            backend=None,
            full_graph=True,
        )
        xf = paddle.to_tensor(x5_np, stop_gradient=False)
        sfn_full(xf).backward()
        self.assertNotIn("pd_op.slice_grad", self._get_train_op_names(sfn_full))
        np.testing.assert_allclose(xf.grad.numpy(), np.full_like(x5_np, 3.0))

        sfn_dyn_axis = paddle.jit.to_static(
            fn_dyn_axis,
            input_spec=[InputSpec([-1, 4], "float32")],
            backend=None,
            full_graph=True,
        )
        xd = paddle.to_tensor(x5_np, stop_gradient=False)
        sfn_dyn_axis(xd).backward()
        self.assertEqual(list(xd.grad.shape), [5, 4])
        np.testing.assert_allclose(xd.grad.numpy(), expected_dyn)


if __name__ == '__main__':
    unittest.main()
