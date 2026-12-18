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
import parameterized as param

import paddle
from paddle.base import core

core.set_prim_eager_enabled(True)


@param.parameterized_class(
    ('primal0', 'primal1', 'dtype'),
    [
        (
            np.random.rand(2, 3, 4),
            np.random.rand(2, 3, 4),
            np.float32,
        ),
        (
            np.random.rand(2, 3, 3, 4),
            np.random.rand(3, 1, 4),
            np.float32,
        ),
        (
            np.random.rand(2, 3, 3, 4),
            np.random.rand(3, 1, 1),
            np.float32,
        ),
        (
            np.random.rand(2, 3, 3, 4),
            np.random.rand(2, 3, 1, 4),
            np.float32,
        ),
        (
            np.random.rand(2, 3, 3, 4),
            np.random.rand(2, 3, 1, 1),
            np.float32,
        ),
    ],
)
class TestAddGradComp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.primal0 = cls.primal0.astype(cls.dtype)
        cls.primal1 = cls.primal1.astype(cls.dtype)

    def test_add_grad_comp(self):
        def actual(primal0, primal1):
            core.set_prim_eager_enabled(True)
            paddle.disable_static()
            x = paddle.to_tensor(primal0, dtype='float32', stop_gradient=False)
            y = paddle.to_tensor(primal1, dtype='float32', stop_gradient=False)
            x.stop_gradient = False
            y.stop_gradient = False
            out = paddle.add(x, y)
            res = paddle.grad(out, [x, y], create_graph=True, retain_graph=True)
            return res[0].numpy(), res[1].numpy()

        def desired(primal0, primal1):
            core.set_prim_eager_enabled(False)
            paddle.disable_static()
            x = paddle.to_tensor(primal0, dtype='float32', stop_gradient=False)
            y = paddle.to_tensor(primal1, dtype='float32', stop_gradient=False)
            x.stop_gradient = False
            y.stop_gradient = False
            out = paddle.add(x, y)
            res = paddle.grad(out, [x, y], create_graph=True, retain_graph=True)
            return res[0].numpy(), res[1].numpy()

        dx, dy = actual(self.primal0, self.primal1)

        ddx, ddy = desired(self.primal0, self.primal1)

        np.testing.assert_allclose(
            actual=dx,
            desired=ddx,
            rtol=1e-6,
            atol=0,
        )
        np.testing.assert_allclose(
            actual=dy,
            desired=ddy,
            rtol=1e-6,
            atol=0,
        )
        core.set_prim_eager_enabled(False)


class TestAddDoubleGradSingleBranchBroadcast(unittest.TestCase):
    def setUp(self):
        self._was_dynamic = paddle.in_dynamic_mode()
        self._orig_prim_eager = core._is_eager_prim_enabled()
        self._orig_prim_fwd = core._is_fwd_prim_enabled()
        self._orig_prim_bwd = core._is_bwd_prim_enabled()
        paddle.disable_static()

    def tearDown(self):
        core.set_prim_eager_enabled(self._orig_prim_eager)
        core._set_prim_forward_enabled(self._orig_prim_fwd)
        core._set_prim_backward_enabled(self._orig_prim_bwd)
        if not self._was_dynamic:
            paddle.enable_static()

    def test_single_branch_broadcast(self):
        cases = [
            ([4, 3], [3], False, True),
            ([3], [4, 3], True, False),
            ([4, 1], [4, 3], True, False),
            ([], [4, 3], True, False),
        ]
        # Test both toggling prim_eager on 2nd grad (direct add_double_grad
        # composite call) and full prim_eager enabled.
        for prim_1st, prim_2nd in [(False, False), (False, True), (True, True)]:
            for x_shape, y_shape, x_req, y_req in cases:
                core.set_prim_eager_enabled(prim_1st)
                core._set_prim_all_enabled(prim_1st)
                x = paddle.randn(x_shape)
                x.stop_gradient = not x_req
                y = paddle.randn(y_shape)
                y.stop_gradient = not y_req
                dout = paddle.randn([4, 3])
                dout.stop_gradient = False
                z = x + y
                target = x if x_req else y
                (dt,) = paddle.grad(
                    z, [target], grad_outputs=dout, create_graph=True
                )
                v = paddle.randn(list(target.shape))
                core.set_prim_eager_enabled(prim_2nd)
                (ddout,) = paddle.grad((dt * v).sum(), [dout])
                expected = np.broadcast_to(v.numpy(), [4, 3])
                self.assertEqual(list(ddout.shape), [4, 3])
                np.testing.assert_allclose(
                    ddout.numpy(), expected, rtol=1e-6, atol=1e-6
                )


if __name__ == '__main__':
    unittest.main()
