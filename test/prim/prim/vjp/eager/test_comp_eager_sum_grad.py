# Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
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

import paddle
from paddle.base import core
from paddle.static import InputSpec


def actual(primal, cotangent, axis, keep_dim):
    core.set_prim_eager_enabled(False)
    x = paddle.to_tensor(primal, dtype='float32', stop_gradient=False)
    v = paddle.to_tensor(cotangent, dtype='float32', stop_gradient=False)
    y = paddle.sum(x, axis=axis, keepdim=keep_dim)
    x_cotangent = paddle.grad(y, x, v, create_graph=True, retain_graph=True)
    return x_cotangent[0]


def desired(primal, cotangent, axis, keep_dim):
    core.set_prim_eager_enabled(True)
    x = paddle.to_tensor(primal, dtype='float32', stop_gradient=False)
    v = paddle.to_tensor(cotangent, dtype='float32', stop_gradient=False)
    y = paddle.sum(x, axis=axis, keepdim=keep_dim)
    x_cotangent = paddle.grad(y, x, v, create_graph=True, retain_graph=True)
    return x_cotangent[0]


class TestSumGradComp(unittest.TestCase):
    def test_sum_grad_comp_1(self):
        self.primal = np.random.rand(10, 10)
        self.cotangent = np.array(np.random.rand())
        paddle.disable_static()

        np.testing.assert_allclose(
            actual=actual(self.primal, self.cotangent, [], False),
            desired=desired(self.primal, self.cotangent, [], False),
            rtol=1e-6,
            atol=0,
        )

    def test_sum_grad_comp_2(self):
        self.primal = np.random.rand(4, 3, 2)
        self.cotangent = np.random.rand(4, 2)
        paddle.disable_static()

        np.testing.assert_allclose(
            actual=actual(self.primal, self.cotangent, 1, False),
            desired=desired(self.primal, self.cotangent, 1, False),
            rtol=1e-6,
            atol=0,
        )

    def test_sum_grad_comp_3(self):
        self.primal = np.random.rand(4, 3, 2)
        self.cotangent = np.random.rand(4, 1, 2)
        paddle.disable_static()

        np.testing.assert_allclose(
            actual=actual(self.primal, self.cotangent, 1, True),
            desired=desired(self.primal, self.cotangent, 1, True),
            rtol=1e-6,
            atol=0,
        )

    def test_sum_grad_comp_4(self):
        self.primal = np.random.rand(4, 3, 2, 5)
        self.cotangent = np.random.rand(4, 1, 2, 1)
        paddle.disable_static()

        np.testing.assert_allclose(
            actual=actual(self.primal, self.cotangent, [1, 3], True),
            desired=desired(self.primal, self.cotangent, [1, 3], True),
            rtol=1e-6,
            atol=0,
        )

    def test_sum_grad_comp_5(self):
        self.primal = np.random.rand(4, 3, 2, 5)
        self.cotangent = np.random.rand(4, 2)
        paddle.disable_static()

        np.testing.assert_allclose(
            actual=actual(self.primal, self.cotangent, [1, 3], False),
            desired=desired(self.primal, self.cotangent, [1, 3], False),
            rtol=1e-6,
            atol=0,
        )

    def test_sum_grad_comp_6(self):
        self.primal = np.random.rand(3, 2, 5)
        self.cotangent = np.random.rand(3, 1, 1)
        paddle.disable_static()

        np.testing.assert_allclose(
            actual=actual(self.primal, self.cotangent, [-2, -1], True),
            desired=desired(self.primal, self.cotangent, [-2, -1], True),
            rtol=1e-6,
            atol=0,
        )


class TestSumGradDecompEdgeCases(unittest.TestCase):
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

    def test_unsorted_multi_axis_dynamic_and_eager_prim(self):
        paddle.set_flags(
            {"FLAGS_prim_skip_dynamic": False, "FLAGS_prim_enable_dynamic": True}
        )
        x_np = np.random.randn(2, 3, 4).astype("float32")

        for axes in [[1, 0], [-1, 0], [2, 0]]:
            def make_fn(ax):
                def fn(x):
                    return paddle.sum(x, axis=ax, keepdim=False)

                return fn

            fn = make_fn(axes)
            core.set_prim_eager_enabled(False)
            core._set_prim_all_enabled(False)
            x_e = paddle.to_tensor(x_np, stop_gradient=False)
            (fn(x_e) * 2.0).sum().backward()

            core._set_prim_all_enabled(True)
            backends = self._pir_backends() if axes == [1, 0] else [None]
            for backend in backends:
                sfn = paddle.jit.to_static(
                    fn,
                    input_spec=[InputSpec([-1, 3, 4], "float32")],
                    backend=backend,
                    full_graph=True,
                )
                x_s = paddle.to_tensor(x_np, stop_gradient=False)
                (sfn(x_s) * 2.0).sum().backward()
                self.assertNotIn("pd_op.sum_grad", self._get_train_op_names(sfn))
                np.testing.assert_allclose(x_s.grad.numpy(), x_e.grad.numpy())

            core.set_prim_eager_enabled(True)
            x_p = paddle.to_tensor(x_np, stop_gradient=False)
            (fn(x_p) * 2.0).sum().backward()
            np.testing.assert_allclose(x_p.grad.numpy(), x_e.grad.numpy())

    def test_0d_and_reduce_all_dynamic_pir_and_eager_prim(self):
        paddle.set_flags(
            {"FLAGS_prim_skip_dynamic": False, "FLAGS_prim_enable_dynamic": True}
        )

        for ax in [[0], [-1], None]:
            def make_0d_fn(a):
                def fn(x):
                    if a is None:
                        return paddle.sum(x) * 3.0
                    return paddle._C_ops.sum(x, a, None, False) * 3.0

                return fn

            fn = make_0d_fn(ax)
            core.set_prim_eager_enabled(False)
            core._set_prim_all_enabled(True)
            sfn = paddle.jit.to_static(fn, backend=None, full_graph=True)
            x_s = paddle.to_tensor(2.5, dtype="float32", stop_gradient=False)
            sfn(x_s).backward()
            self.assertEqual(list(x_s.grad.shape), [])
            np.testing.assert_allclose(x_s.grad.numpy(), 3.0)

            core.set_prim_eager_enabled(True)
            x_p = paddle.to_tensor(2.5, dtype="float32", stop_gradient=False)
            fn(x_p).backward()
            self.assertEqual(list(x_p.grad.shape), [])
            np.testing.assert_allclose(x_p.grad.numpy(), 3.0)

        def fn_all(x):
            return paddle.sum(x) * 2.0

        x_np = np.random.randn(2, 3, 4).astype("float32")
        core.set_prim_eager_enabled(False)
        core._set_prim_all_enabled(True)
        for backend in self._pir_backends():
            sfn_all = paddle.jit.to_static(
                fn_all,
                input_spec=[InputSpec([-1, -1, 4], "float32")],
                backend=backend,
                full_graph=True,
            )
            x_s = paddle.to_tensor(x_np, stop_gradient=False)
            sfn_all(x_s).backward()
            ops = self._get_train_op_names(sfn_all)
            self.assertNotIn("pd_op.sum_grad", ops)
            if backend is None:
                self.assertNotIn("pd_op.reshape", ops)
            np.testing.assert_allclose(
                x_s.grad.numpy(), np.full_like(x_np, 2.0)
            )


if __name__ == '__main__':
    unittest.main()
