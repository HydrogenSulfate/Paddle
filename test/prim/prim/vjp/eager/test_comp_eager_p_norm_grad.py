# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.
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
import parameterized as param

import paddle
from paddle.base import core
from paddle.static import InputSpec


@param.parameterized_class(
    ('shape', 'porder', 'axis', 'keepdim', 'dtype'),
    [
        [[], -float("inf"), -1, True, "float32"],
        [[], -float("inf"), -1, False, "float32"],
        [[], -float("inf"), 0, True, "float32"],
        [[], -float("inf"), 0, False, "float32"],
        [[], float("inf"), -1, True, "float32"],
        [[], float("inf"), -1, False, "float32"],
        [[], float("inf"), 0, True, "float32"],
        [[], float("inf"), 0, False, "float32"],
        [[], 0, -1, True, "float32"],
        [[], 0, -1, False, "float32"],
        [[], 0, 0, True, "float32"],
        [[], 0, 0, False, "float32"],
        [[], 1, -1, True, "float32"],
        [[], 1, -1, False, "float32"],
        [[], 1, 0, True, "float32"],
        [[], 1, 0, False, "float32"],
        [[], 2, -1, True, "float32"],
        [[], 2, -1, False, "float32"],
        [[], 2, 0, True, "float32"],
        [[], 2, 0, False, "float32"],
        [[], 0.3, -1, True, "float32"],
        [[], 0.3, -1, False, "float32"],
        [[], 0.3, 0, True, "float32"],
        [[], 0.3, 0, False, "float32"],
        [[], 1.5, -1, True, "float32"],
        [[], 1.5, -1, False, "float32"],
        [[], 1.5, 0, True, "float32"],
        [[], 1.5, 0, False, "float32"],
        [[], 3.7, -1, True, "float32"],
        [[], 3.7, -1, False, "float32"],
        [[], 3.7, 0, True, "float32"],
        [[], 3.7, 0, False, "float32"],
        [[1], -float("inf"), -1, True, "float32"],
        [[1], -float("inf"), -1, False, "float32"],
        [[1], -float("inf"), 0, True, "float32"],
        [[1], -float("inf"), 0, False, "float32"],
        [[1], float("inf"), -1, True, "float32"],
        [[1], float("inf"), -1, False, "float32"],
        [[1], float("inf"), 0, True, "float32"],
        [[1], float("inf"), 0, False, "float32"],
        [[1], 0, -1, True, "float32"],
        [[1], 0, -1, False, "float32"],
        [[1], 0, 0, True, "float32"],
        [[1], 0, 0, False, "float32"],
        [[1], 1, -1, True, "float32"],
        [[1], 1, -1, False, "float32"],
        [[1], 1, 0, True, "float32"],
        [[1], 1, 0, False, "float32"],
        [[1], 2, -1, True, "float32"],
        [[1], 2, -1, False, "float32"],
        [[1], 2, 0, True, "float32"],
        [[1], 2, 0, False, "float32"],
        [[1], 0.3, -1, True, "float32"],
        [[1], 0.3, -1, False, "float32"],
        [[1], 0.3, 0, True, "float32"],
        [[1], 0.3, 0, False, "float32"],
        [[1], 1.5, -1, True, "float32"],
        [[1], 1.5, -1, False, "float32"],
        [[1], 1.5, 0, True, "float32"],
        [[1], 1.5, 0, False, "float32"],
        [[1], 3.7, -1, True, "float32"],
        [[1], 3.7, -1, False, "float32"],
        [[1], 3.7, 0, True, "float32"],
        [[1], 3.7, 0, False, "float32"],
        [[100, 100], -float("inf"), -1, True, "float32"],
        [[100, 100], -float("inf"), -1, False, "float32"],
        [[100, 100], -float("inf"), 0, True, "float32"],
        [[100, 100], -float("inf"), 0, False, "float32"],
        [[100, 100], float("inf"), -1, True, "float32"],
        [[100, 100], float("inf"), -1, False, "float32"],
        [[100, 100], float("inf"), 0, True, "float32"],
        [[100, 100], float("inf"), 0, False, "float32"],
        [[100, 100], 0, -1, True, "float32"],
        [[100, 100], 0, -1, False, "float32"],
        [[100, 100], 0, 0, True, "float32"],
        [[100, 100], 0, 0, False, "float32"],
        [[100, 100], 1, -1, True, "float32"],
        [[100, 100], 1, -1, False, "float32"],
        [[100, 100], 1, 0, True, "float32"],
        [[100, 100], 1, 0, False, "float32"],
        [[100, 100], 2, -1, True, "float32"],
        [[100, 100], 2, -1, False, "float32"],
        [[100, 100], 2, 0, True, "float32"],
        [[100, 100], 2, 0, False, "float32"],
        [[100, 100], 0.3, -1, True, "float32"],
        [[100, 100], 0.3, -1, False, "float32"],
        [[100, 100], 0.3, 0, True, "float32"],
        [[100, 100], 0.3, 0, False, "float32"],
        [[100, 100], 1.5, -1, True, "float32"],
        [[100, 100], 1.5, -1, False, "float32"],
        [[100, 100], 1.5, 0, True, "float32"],
        [[100, 100], 1.5, 0, False, "float32"],
        [[100, 100], 3.7, -1, True, "float32"],
        [[100, 100], 3.7, -1, False, "float32"],
        [[100, 100], 3.7, 0, True, "float32"],
        [[100, 100], 3.7, 0, False, "float32"],
        [[3, 4, 5, 6, 8], -float("inf"), -1, True, "float32"],
        [[3, 4, 5, 6, 8], -float("inf"), -1, False, "float32"],
        [[3, 4, 5, 6, 8], -float("inf"), 0, True, "float32"],
        [[3, 4, 5, 6, 8], -float("inf"), 0, False, "float32"],
        [[3, 4, 5, 6, 8], float("inf"), -1, True, "float32"],
        [[3, 4, 5, 6, 8], float("inf"), -1, False, "float32"],
        [[3, 4, 5, 6, 8], float("inf"), 0, True, "float32"],
        [[3, 4, 5, 6, 8], float("inf"), 0, False, "float32"],
        [[3, 4, 5, 6, 8], 0, -1, True, "float32"],
        [[3, 4, 5, 6, 8], 0, -1, False, "float32"],
        [[3, 4, 5, 6, 8], 0, 0, True, "float32"],
        [[3, 4, 5, 6, 8], 0, 0, False, "float32"],
        [[3, 4, 5, 6, 8], 1, -1, True, "float32"],
        [[3, 4, 5, 6, 8], 1, -1, False, "float32"],
        [[3, 4, 5, 6, 8], 1, 0, True, "float32"],
        [[3, 4, 5, 6, 8], 1, 0, False, "float32"],
        [[3, 4, 5, 6, 8], 2, -1, True, "float32"],
        [[3, 4, 5, 6, 8], 2, -1, False, "float32"],
        [[3, 4, 5, 6, 8], 2, 0, True, "float32"],
        [[3, 4, 5, 6, 8], 2, 0, False, "float32"],
        [[3, 4, 5, 6, 8], 0.3, -1, True, "float32"],
        [[3, 4, 5, 6, 8], 0.3, -1, False, "float32"],
        [[3, 4, 5, 6, 8], 0.3, 0, True, "float32"],
        [[3, 4, 5, 6, 8], 0.3, 0, False, "float32"],
        [[3, 4, 5, 6, 8], 1.5, -1, True, "float32"],
        [[3, 4, 5, 6, 8], 1.5, -1, False, "float32"],
        [[3, 4, 5, 6, 8], 1.5, 0, True, "float32"],
        [[3, 4, 5, 6, 8], 1.5, 0, False, "float32"],
        [[3, 4, 5, 6, 8], 3.7, -1, True, "float32"],
        [[3, 4, 5, 6, 8], 3.7, -1, False, "float32"],
        [[3, 4, 5, 6, 8], 3.7, 0, True, "float32"],
        [[3, 4, 5, 6, 8], 3.7, 0, False, "float32"],
    ],
)
class TestPNormGradComp(unittest.TestCase):
    def test_p_norm_grad_comp(self):
        paddle.disable_static()
        ndim = len(self.shape)
        norm_axis = self.axis
        if norm_axis < 0:
            norm_axis += ndim

        # skip invalid case
        if 0 < norm_axis < ndim:
            primal = np.random.randn(*self.shape)
            cot_shape = list(self.shape)
            if self.keepdim:
                cot_shape[self.axis] = 1
            else:
                cot_shape.pop(self.axis)

            cotagent = np.random.randn(*cot_shape)
            np.testing.assert_allclose(
                actual=self.actual(
                    primal,
                    self.porder,
                    self.axis,
                    self.keepdim,
                    self.dtype,
                    cotagent,
                ),
                desired=self.desired(
                    primal,
                    self.porder,
                    self.axis,
                    self.keepdim,
                    self.dtype,
                    cotagent,
                ),
                rtol=1e-6,
                atol=0,
            )

    def actual(self, primal, porder, axis, keepdim, dtype, cotagent):
        core.set_prim_eager_enabled(False)
        x = paddle.to_tensor(primal, dtype=dtype, stop_gradient=False)
        y = paddle.norm(x, porder, axis, keepdim=keepdim)
        v = paddle.to_tensor(cotagent, dtype=dtype, stop_gradient=False)
        v.stop_gradient = False
        x_cotangent = paddle.grad(y, x, v)
        return x_cotangent[0]

    def desired(self, primal, porder, axis, keepdim, dtype, cotagent):
        core.set_prim_eager_enabled(True)
        x = paddle.to_tensor(primal, dtype=dtype, stop_gradient=False)
        y = paddle.norm(x, porder, axis, keepdim=keepdim)
        v = paddle.to_tensor(cotagent, dtype=dtype, stop_gradient=False)
        v.stop_gradient = False
        x_cotangent = paddle.grad(y, x, v)
        return x_cotangent[0]


class TestPNormDecompAndGradEdgeCases(unittest.TestCase):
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

    def _is_gpu(self):
        return paddle.is_compiled_with_cuda() and paddle.get_device().startswith(
            "gpu"
        )

    def _pir_backends(self):
        backends = [None]
        if paddle.is_compiled_with_cinn() and self._is_gpu():
            backends.append("CINN")
        return backends

    def test_p_inf_and_neg_inf_forward_pir(self):
        x_np = np.array([[-5.0, 1.0], [-2.0, -3.0]], dtype="float32")

        def fn(x):
            return (
                paddle.linalg.norm(x, p=float("inf"), axis=1),
                paddle.linalg.norm(x, p=float("-inf"), axis=1),
                paddle.linalg.norm(x, p=float("inf")),
                paddle.linalg.norm(x, p=float("-inf")),
            )

        x = paddle.to_tensor(x_np)
        ref = [t.numpy() for t in fn(x)]

        core._set_prim_all_enabled(True)
        for backend in self._pir_backends():
            sfn = paddle.jit.to_static(fn, backend=backend, full_graph=True)
            act = [t.numpy() for t in sfn(x)]
            for r, a in zip(ref, act):
                np.testing.assert_allclose(a, r)

    def test_p2_2nd_grad_zero_pir_static_and_dynamic(self):
        paddle.set_flags(
            {"FLAGS_prim_skip_dynamic": False, "FLAGS_prim_enable_dynamic": True}
        )
        x_np = np.array([[0.0, 0.0], [3.0, 4.0]], dtype="float32")
        expected = np.array([[0.0, 0.0], [0.032, -0.024]], dtype="float32")

        def fn(x):
            y = paddle.linalg.norm(x, p=2, axis=1)
            gx = paddle.grad(y.sum(), x, create_graph=True)[0]
            return gx.sum()

        core._set_prim_all_enabled(True)
        for backend in self._pir_backends():
            sfn_static = paddle.jit.to_static(
                fn, backend=backend, full_graph=True
            )
            x_s = paddle.to_tensor(x_np, stop_gradient=False)
            sfn_static(x_s).backward()
            self.assertFalse(np.isnan(x_s.grad.numpy()).any())
            np.testing.assert_allclose(x_s.grad.numpy(), expected, atol=1e-6)

        sfn_dyn = paddle.jit.to_static(
            fn,
            input_spec=[InputSpec([-1, 2], "float32")],
            backend=None,
            full_graph=True,
        )
        x_d = paddle.to_tensor(x_np, stop_gradient=False)
        sfn_dyn(x_d).backward()
        self.assertFalse(np.isnan(x_d.grad.numpy()).any())
        np.testing.assert_allclose(x_d.grad.numpy(), expected, atol=1e-6)

    def test_asvector_and_zero_2nd_grad_eager_prim(self):
        x_np = np.array([[3.0, 4.0], [0.0, 0.0]], dtype="float32")
        x_e = paddle.to_tensor(x_np, stop_gradient=False)
        paddle.linalg.norm(x_e, p=2).backward()

        core.set_prim_eager_enabled(True)
        core._set_prim_all_enabled(True)
        x_p = paddle.to_tensor(x_np, stop_gradient=False)
        paddle.linalg.norm(x_p, p=2).backward()
        np.testing.assert_allclose(
            x_p.grad.numpy(), x_e.grad.numpy(), rtol=1e-6, atol=1e-6
        )

        x_z = paddle.to_tensor([[0.0, 0.0], [3.0, 4.0]], stop_gradient=False)
        y = paddle.linalg.norm(x_z, p=2, axis=1)
        gx = paddle.grad(y.sum(), x_z, create_graph=True)[0]
        gx.sum().backward()
        self.assertFalse(np.isnan(x_z.grad.numpy()).any())
        np.testing.assert_allclose(
            x_z.grad.numpy(), [[0.0, 0.0], [0.032, -0.024]], atol=1e-6
        )

    def test_p_inf_asvector_ties_grad(self):
        x_np = np.array([[2.0, -2.0], [2.0, 1.0]], dtype="float32")
        expected = np.array(
            [[1.0 / 3.0, -1.0 / 3.0], [1.0 / 3.0, 0.0]], dtype="float32"
        )

        core.set_prim_eager_enabled(True)
        core._set_prim_all_enabled(True)
        x_p = paddle.to_tensor(x_np, stop_gradient=False)
        paddle.linalg.norm(x_p, p=float("inf")).backward()
        np.testing.assert_allclose(x_p.grad.numpy(), expected, atol=1e-6)

        core.set_prim_eager_enabled(False)
        core._set_prim_all_enabled(True)
        def fn_inf(x):
            return paddle.linalg.norm(x, p=float("inf"))
        sfn_inf = paddle.jit.to_static(fn_inf, backend=None, full_graph=True)
        x_s = paddle.to_tensor(x_np, stop_gradient=False)
        sfn_inf(x_s).backward()
        np.testing.assert_allclose(x_s.grad.numpy(), expected, atol=1e-6)

    def test_p2_fp16_overflow_subnormal_and_dynamic_shapes(self):
        paddle.set_flags(
            {"FLAGS_prim_skip_dynamic": False, "FLAGS_prim_enable_dynamic": True}
        )

        def fn_asvec(x):
            return paddle.linalg.norm(x, p=2)

        def fn_3d_mid(x):
            return paddle.linalg.norm(x, p=2, axis=1).sum()

        x2_np = np.array([[0.0, 0.0], [3.0, 4.0]], dtype="float32")
        x3_np = np.arange(1, 2 * 3 * 4 + 1, dtype="float32").reshape(2, 3, 4)

        x2_e = paddle.to_tensor(x2_np, stop_gradient=False)
        fn_asvec(x2_e).backward()
        x3_e = paddle.to_tensor(x3_np, stop_gradient=False)
        fn_3d_mid(x3_e).backward()

        core._set_prim_all_enabled(True)
        sfn_asvec = paddle.jit.to_static(
            fn_asvec,
            input_spec=[InputSpec([-1, 2], "float32")],
            backend=None,
            full_graph=True,
        )
        x2_s = paddle.to_tensor(x2_np, stop_gradient=False)
        sfn_asvec(x2_s).backward()
        np.testing.assert_allclose(
            x2_s.grad.numpy(), x2_e.grad.numpy(), rtol=1e-5, atol=1e-5
        )

        sfn_3d = paddle.jit.to_static(
            fn_3d_mid,
            input_spec=[InputSpec([-1, 3, -1], "float32")],
            backend=None,
            full_graph=True,
        )
        x3_s = paddle.to_tensor(x3_np, stop_gradient=False)
        sfn_3d(x3_s).backward()
        np.testing.assert_allclose(
            x3_s.grad.numpy(), x3_e.grad.numpy(), rtol=1e-5, atol=1e-5
        )

        if self._is_gpu():
            def fn_large(x):
                return (paddle.linalg.norm(x, p=2, axis=1) * 300.0).sum()

            def fn_small(x):
                return paddle.linalg.norm(x, p=2, axis=1).sum()

            x_large_np = np.array([[300.0, 400.0]], dtype="float16")
            x_small_np = np.array([[1e-5, 0.0]], dtype="float16")
            exp_large = np.array([[180.0, 240.0]], dtype="float16")
            exp_small = np.array([[1.0, 0.0]], dtype="float16")

            core.set_prim_eager_enabled(False)
            core._set_prim_all_enabled(True)
            for backend in self._pir_backends():
                sfn_l = paddle.jit.to_static(
                    fn_large, backend=backend, full_graph=True
                )
                xl = paddle.to_tensor(x_large_np, stop_gradient=False)
                sfn_l(xl).backward()
                self.assertTrue(np.isfinite(xl.grad.numpy()).all())
                np.testing.assert_allclose(
                    xl.grad.numpy(), exp_large, rtol=1e-2, atol=1.0
                )

                sfn_s = paddle.jit.to_static(
                    fn_small, backend=backend, full_graph=True
                )
                xs = paddle.to_tensor(x_small_np, stop_gradient=False)
                sfn_s(xs).backward()
                self.assertTrue(np.isfinite(xs.grad.numpy()).all())
                np.testing.assert_allclose(
                    xs.grad.numpy(), exp_small, rtol=1e-2, atol=1e-2
                )

            core.set_prim_eager_enabled(True)
            xl_p = paddle.to_tensor(x_large_np, stop_gradient=False)
            fn_large(xl_p).backward()
            self.assertTrue(np.isfinite(xl_p.grad.numpy()).all())
            np.testing.assert_allclose(
                xl_p.grad.numpy(), exp_large, rtol=1e-2, atol=1.0
            )

            xs_p = paddle.to_tensor(x_small_np, stop_gradient=False)
            fn_small(xs_p).backward()
            self.assertTrue(np.isfinite(xs_p.grad.numpy()).all())
            np.testing.assert_allclose(
                xs_p.grad.numpy(), exp_small, rtol=1e-2, atol=1e-2
            )


if __name__ == '__main__':
    unittest.main()
