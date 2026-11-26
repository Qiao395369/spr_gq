"""直接 VMC 结构实验所需的主干顺序与按阶读出测试。

使用小构型检查真实前向、参数/坐标导数及 runner 接口，不进行预训练。
同一批模块按不同顺序执行时，参数量保持相同，但信息传播过程改变。
"""
import contextlib
import dataclasses
import io
import unittest
from unittest.mock import patch

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from absl import flags
from ml_collections.config_flags import config_flags

from so3_test._helpers import ROTATION, representation_matrix
from vmcnet.gaoqiao import dp, so3_utils as so3
from vmcnet.gaoqiao.build import _make_so3_config
from vmcnet.train.default_config import get_default_config


class BackboneLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ions = jnp.array(((0., 0., -.8), (.2, .1, .8)))
        cls.charges, cls.spins = jnp.array((2., 1.)), (2, 1)
        cls.electrons = jnp.array(((.3, .4, -.4), (-.5, .2, .1), (.4, -.3, .9)))
        cls.positions = jnp.concatenate((cls.electrons, cls.ions))
        cls.types = dp.ManyElectronSystem(cls.charges, cls.spins, "full").get_part_features()
        cls.config = so3.SO3Config(
            readout_mode="mlp", channels=2, lmax=2, conv_layers=1,
            wbn_layers=1, interleaved_layers=1, n_rbf=2,
            regularize_angular_origin=True, float_dtype=jnp.float64)

    def make_network(self, config):
        return so3.make_mlp_network(jax.random.PRNGKey(73), self.charges,
                                     self.spins, 2, self.types, config)

    def test_counts_and_inactive_parameters(self):
        # 闲置参数即使无效也不能影响当前模式；零层消融只允许 grouped。
        grouped = dataclasses.replace(self.config, conv_layers=0, wbn_layers=2,
                                      interleaved_layers=-9)
        interleaved = dataclasses.replace(self.config, backbone_layout="interleaved",
                                          interleaved_layers=2, conv_layers=-7, wbn_layers=-8)
        for config, expected in ((grouped, (0, 2)), (interleaved, (2, 2))):
            p = so3.init_so3_params(jax.random.PRNGKey(1), self.types.shape[-1], config)
            self.assertEqual((len(p["conv_layers"]), len(p["wbn"])), expected)
        conv_only = dataclasses.replace(self.config, wbn_layers=0)
        self.assertEqual(so3.backbone_layer_counts(conv_only), (1, 0))
        for changes in ({"conv_layers": 0, "wbn_layers": 0},
                        {"conv_layers": -1}, {"conv_layers": 1.5},
                        {"backbone_layout": "interleaved", "interleaved_layers": 0},
                        {"backbone_layout": "typo"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                so3.backbone_layer_counts(dataclasses.replace(self.config, **changes))

    def test_real_execution_order_with_identical_module_weights(self):
        grouped = dataclasses.replace(self.config, conv_layers=2, wbn_layers=2)
        interleaved = dataclasses.replace(grouped, backbone_layout="interleaved",
                                          interleaved_layers=2)
        original_conv, original_wbn = so3._convolution, so3._bilinear
        outputs, parameters = [], []
        for config, expected in ((grouped, "CCWW"), (interleaved, "CWCW")):
            events = []
            def conv(*args, **kwargs):
                events.append("C")
                return original_conv(*args, **kwargs)
            def wbn(*args, **kwargs):
                events.append("W")
                return original_wbn(*args, **kwargs)
            p = so3.init_so3_params(jax.random.PRNGKey(3), self.types.shape[-1], config)
            with patch.object(so3, "_convolution", side_effect=conv), \
                 patch.object(so3, "_bilinear", side_effect=wbn):
                result = so3.apply_so3_network(p, self.positions, self.types, config)
            self.assertEqual("".join(events), expected)
            outputs.append(result["y"][0])
            parameters.append(p)
        # 初始化相同数量模块时参数完全相同，确保比较只涉及执行顺序。
        for a, b in zip(jax.tree_util.tree_leaves(parameters[0]),
                        jax.tree_util.tree_leaves(parameters[1])):
            np.testing.assert_array_equal(a, b)
        self.assertGreater(float(jnp.max(jnp.abs(outputs[0] - outputs[1]))), 1e-7)

    def test_wbn_smooth_scale_only_changes_quadratic_term(self):
        # l=0、单位权重：输出为 (2h + h²/(1+mean_c(h²))) / sqrt(2)。
        h = jnp.array([[[0.], [0.]], [[3.], [4.]], [[-12.], [1.]]])
        eye = jnp.eye(2)
        params = {"self": {"0": eye}, "paths": {"0_0_0": dict(left=eye, right=eye, out=eye)}}
        cg = {(0, 0, 0): jnp.ones((1, 1, 1))}
        def apply(x, cfg):
            return so3._bilinear({0: x}, cg, params, cfg)[0]
        scaled = dataclasses.replace(self.config, wbn_smooth_scale=True)
        np.testing.assert_allclose(apply(h, self.config), (2*h + h*h) / np.sqrt(2.))
        power = jnp.mean(h*h, axis=1, keepdims=True)
        np.testing.assert_allclose(apply(h, scaled), (2*h + h*h/(1+power)) / np.sqrt(2.))
        hessian = jax.hessian(lambda x: apply(x, scaled).sum())(jnp.zeros_like(h))
        self.assertTrue(np.isfinite(hessian).all())

    def test_smooth_wbn_rotates_at_each_layer(self):
        for basis in ("real", "complex", "complex_to_real"):
            cfg = dataclasses.replace(self.config, basis=basis, wbn_layers=6, wbn_smooth_scale=True)
            params = so3.init_so3_params(jax.random.PRNGKey(4), self.types.shape[-1], cfg)
            recorded = []
            original_wbn = so3._bilinear
            def record(*args):
                result = original_wbn(*args)
                recorded.append(result)
                return result
            with patch.object(so3, "_bilinear", side_effect=record):
                for positions in (self.positions, self.positions @ ROTATION.T):
                    so3.apply_so3_network(params, positions, self.types, cfg)
            self.assertEqual(len(recorded), 12)
            for l in range(3):
                d = representation_matrix(l, "real" if basis == "real" else "complex")
                for original, rotated in zip(recorded[:6], recorded[6:]):
                    np.testing.assert_allclose(rotated[l], original[l] @ d.T,
                                               rtol=2e-9, atol=2e-9)

    def test_readout_parsing_and_complex_components(self):
        for value, expected in (("all", (0, 1, 2)), ("(0,)", (0,)),
                                ((2, 0), (0, 2)), ("[0,1]", (0, 1))):
            self.assertEqual(so3.readout_sectors(
                dataclasses.replace(self.config, readout_ls=value)), expected)
        for value in ((), "()", (0, 0), (-1,), (3,), (1.5,), (True,), "0", "bad"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                so3.readout_sectors(dataclasses.replace(self.config, readout_ls=value))
        # 用显式带虚部的数据证明选择阶数时保留全部实/虚分量。
        for basis in ("real", "complex", "complex_to_real"):
            config = dataclasses.replace(self.config, basis=basis, readout_ls=(0, 2))
            channels = 4 if basis == "complex_to_real" else 2
            y = {l: jnp.arange(3 * channels * (2*l+1), dtype=jnp.float64).reshape(
                (3, channels, 2*l+1)) + 10*l for l in range(3)}
            if basis == "complex":
                y = {l: values + 1j * (values + 100.) for l, values in y.items()}
            expected = []
            for l in (0, 2):
                flat = y[l].reshape((3, -1))
                expected.append(jnp.real(flat))
                if basis == "complex":
                    expected.append(jnp.imag(flat))
            np.testing.assert_array_equal(so3.flatten_particle_features(y, config),
                                          jnp.concatenate(expected, axis=-1))
            self.assertEqual(so3.flat_feature_dim(config), 12 if basis == "real" else 24)

    def test_six_readouts_keep_all_hidden_orders_and_exchange_symmetry(self):
        for layout in ("grouped", "interleaved"):
            for sectors, width in (((0,), 2), ((0, 1), 8), ("all", 18)):
                with self.subTest(layout=layout, sectors=sectors):
                    cfg = dataclasses.replace(self.config, backbone_layout=layout, readout_ls=sectors)
                    p, net, _, orbitals, _ = self.make_network(cfg)
                    self.assertEqual(p["orbital"][0]["w"].shape, (width, 6))
                    out = so3.evaluate_wavefunction(p, self.electrons, self.ions,
                                                     self.types, self.spins, 2, cfg)
                    self.assertEqual(set(out["backbone"]["y"]), {0, 1, 2})
                    matrix = orbitals(p, self.electrons, self.ions)[0]
                    permutation = np.array((1, 0, 2))
                    swapped = orbitals(p, self.electrons[permutation], self.ions)[0]
                    np.testing.assert_allclose(swapped, matrix[:, permutation], rtol=1e-9, atol=1e-10)
                    sign, log = net(p, self.electrons, self.ions)
                    signp, logp = net(p, self.electrons[permutation], self.ions)
                    self.assertTrue(bool(jnp.isfinite(log)))
                    self.assertEqual(float(signp), -float(sign))
                    self.assertAlmostEqual(float(logp), float(log), places=8)
                    if sectors == (0,):
                        rotated = orbitals(p, self.electrons @ ROTATION.T,
                                            self.ions @ ROTATION.T)[0]
                        np.testing.assert_allclose(rotated, matrix, rtol=1e-9, atol=1e-10)

    def test_interleaved_backbone_keeps_each_representation(self):
        # 连续两组更新才与 grouped 不同；同时覆盖旧等变读出与三种数域。
        for basis in ("real", "complex", "complex_to_real"):
            cfg = dataclasses.replace(self.config, basis=basis, backbone_layout="interleaved",
                                      interleaved_layers=2, readout_mode="equivariant")
            p = so3.init_so3_params(jax.random.PRNGKey(4), self.types.shape[-1], cfg)
            original = so3.apply_so3_network(p, self.positions, self.types, cfg)
            rotated = so3.apply_so3_network(p, self.positions @ ROTATION.T, self.types, cfg)
            for l in range(3):
                for name in ("h", "y", "A"):
                    selected_basis = "complex" if basis == "complex" or (
                        basis == "complex_to_real" and name == "h") else "real"
                    d = representation_matrix(l, selected_basis)
                    np.testing.assert_allclose(rotated[name][l], original[name][l] @ d.T,
                                               rtol=2e-9, atol=2e-9)

    def test_flags_and_runner_receive_new_options_without_pretraining(self):
        # all 的默认类型为 str；显式元组通过命令行也应得到正确选择。
        from vmcnet.train.runners import _get_gaoqiao_model
        for value, width in (("all", 18), ("(0,1)", 8), ("(0,)", 2)):
            argv = ["test", "--config.gq.type=so3", "--config.gq.ndet=2",
                    "--config.gq.so3_params.readout_mode=mlp",
                    "--config.gq.so3_params.backbone_layout=interleaved",
                    "--config.gq.so3_params.interleaved_layers=1",
                    "--config.gq.so3_params.conv_layers=0", "--config.gq.so3_params.wbn_layers=0",
                    "--config.gq.so3_params.channels=2", "--config.gq.so3_params.lmax=2",
                    "--config.gq.so3_params.n_rbf=2", "--config.dtype=float64",
                    "--config.pretrain.iterations=0", "--config.pretrain.teacher.enabled=False",
                    "--config.gq.so3_params.readout_ls=" + value]
            values = flags.FlagValues()
            config_flags.DEFINE_config_dict("config", get_default_config(), flag_values=values,
                                             lock_config=False, sys_argv=argv)
            values(argv)
            cfg = values.config
            self.assertEqual(cfg.pretrain.iterations, 0)
            self.assertFalse(cfg.pretrain.teacher.enabled)
            with contextlib.redirect_stdout(io.StringIO()):
                built = _get_gaoqiao_model(cfg.gq, jnp.float64, "gaoqiao", 3,
                                           self.charges, self.spins, jax.random.PRNGKey(5), False)
            self.assertEqual(built[6]["orbital"][0]["w"].shape, (width, 6))
            self.assertEqual(len(built[6]["so3"]["conv_layers"]), 1)
            self.assertTrue(bool(jnp.isfinite(built[2](built[6], self.ions, self.electrons))))

    def test_selected_scalar_readout_supports_vmc_derivatives(self):
        cfg = dataclasses.replace(self.config, backbone_layout="interleaved", readout_ls=(0,),
                                  lmax=1, readout_mlp_layers=2, readout_mlp_width=4)
        p, net, _, _, _ = self.make_network(cfg)
        g = jax.grad(lambda parameters: net(parameters, self.electrons, self.ions)[1])(p)
        self.assertTrue(all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(g)))
        logpsi = lambda x: net(p, x, self.ions)[1]
        gx, h = jax.grad(logpsi)(self.electrons), jax.hessian(logpsi)(self.electrons)
        kinetic = -.5 * (jnp.trace(h.reshape((9, 9))) + jnp.sum(gx * gx))
        self.assertTrue(bool(jnp.isfinite(kinetic)))

    def test_old_option_rename_is_explicit_and_preserves_parameters(self):
        options = dict(n_layers=1, wbn_layers=1, channels=2, lmax=2, target_ls=(0,),
                       readout_mode="mlp", n_rbf=2, regularize_angular_origin=True)
        before = dict(options)
        with self.assertLogs(level="WARNING") as logs:
            migrated = _make_so3_config(options, jnp.float64)
        self.assertEqual(options, before)
        self.assertIn("n_layers=1 -> conv_layers=1", "\n".join(logs.output))
        p1, _, _, _, _ = self.make_network(migrated)
        p2, _, _, _, _ = self.make_network(self.config)
        for a, b in zip(jax.tree_util.tree_leaves(p1), jax.tree_util.tree_leaves(p2)):
            np.testing.assert_array_equal(a, b)
        with self.assertRaisesRegex(ValueError, "冲突"):
            _make_so3_config(dict(n_layers=1, conv_layers=2))
        defaults = get_default_config()
        self.assertNotIn("n_layers", defaults.gq.so3_params)
        self.assertIn("n_layers", defaults.gq.so3_l0)

    def tearDown(self):
        jax.clear_caches()


if __name__ == "__main__":
    unittest.main()
