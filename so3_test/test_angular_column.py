"""单角动量列读出的数值、对称性及 VMC 接口。"""
import dataclasses
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from so3_test._helpers import ROTATION, analytic_representation_matrix
from vmcnet.gaoqiao import build, dp, so3_utils as so


class AngularColumnTest(unittest.TestCase):
    spins = (2, 1)
    x = jnp.array([[.6, -.1, .3], [-.4, .2, .1], [.1, .4, -.3]])
    ions = jnp.array([[0., 0., 0.]])
    charges = jnp.array([3.])
    cfg = so.SO3Config(readout_mode="angular_column", output_ls=(0, 1, 2), channels=3,
                       conv_layers=1, wbn_layers=0, n_rbf=2, float_dtype=jnp.float64)

    def construct(self, cfg):
        return build.build_network(3, self.charges, self.spins, jax.random.PRNGKey(17),
                                   2, 1, 4, 2, 2, False, gq_type="so3", dp_type="full",
                                   so3_params=cfg)

    def test_single_sectors_sum_and_exchange(self):
        params, net, distribution, orb, _ = self.construct(self.cfg)
        matrices = orb(params, self.x, self.ions)[0]
        self.assertEqual(matrices.shape, (6, 3, 3))
        direct = np.linalg.det(matrices)
        self.assertGreater(np.max(np.abs(direct)), 0.)
        s, log = net(params, self.x, self.ions)
        np.testing.assert_allclose(s * jnp.exp(log), direct.sum(), rtol=1e-10)
        np.testing.assert_allclose(jnp.exp(distribution(params, self.x, self.ions)),
                                   np.abs(direct) / np.abs(direct).sum())
        swapped, log_swapped = net(params, self.x[jnp.array([1, 0, 2])], self.ions)
        self.assertEqual(swapped, -s)
        np.testing.assert_allclose(log_swapped, log)
        for l in range(3):
            cfg = dataclasses.replace(self.cfg, output_ls=[l])
            p, single, _, _, _ = self.construct(cfg)
            self.assertEqual(set(p["orbital"]), {str(l)})
            s, log = single(p, self.x, self.ions)
            np.testing.assert_allclose(s * jnp.exp(log), direct[2*l:2*l+2].sum(), rtol=1e-9)

    def test_multiplet_rotation_and_exact_feature_selection(self):
        types = dp.ManyElectronSystem(self.charges, self.spins, "full").get_part_features()
        for basis in ("real", "complex", "complex_to_real"):
            cfg = dataclasses.replace(self.cfg, basis=basis)
            p, _, _, _, _ = self.construct(cfg)
            xyz = jnp.concatenate((self.x, self.ions))
            y = so.apply_so3_network(p["so3"], xyz, types, cfg)["y"]
            yr = so.apply_so3_network(p["so3"], xyz @ ROTATION.T, types, cfg)["y"]
            for l in (0, 1, 2):
                tag = str(l)
                def components(features, x):
                    return jnp.stack([jnp.linalg.det(so._column_sector_matrix(
                        features[l][:3], l, p["orbital"][tag], p["contractions"].get(tag),
                        p["envelope"][tag], x, self.ions, self.spins, cfg, m))
                        for m in range(-l, l + 1)])
                source = components(y, self.x)
                rotated = components(yr, self.x @ ROTATION.T)
                self.assertGreater(np.max(np.abs(source)), 0.)
                d = (np.eye(1) if l == 0 else analytic_representation_matrix(
                    l, "complex" if basis == "complex" else "real"))
                np.testing.assert_allclose(rotated, d @ source,
                                           atol=1e-9 * np.max(np.abs(source)))
                cfg_l = dataclasses.replace(cfg, output_ls=(l,), use_kato_jastrow=False)
                with patch.object(so, "apply_so3_network", return_value={"y": {l: y[l]}}):
                    out = so.evaluate_wavefunction(p, self.x, self.ions, types, self.spins, 2, cfg_l)
                np.testing.assert_allclose(out["phase"] * jnp.exp(out["logabs"]),
                                           source[l].sum(), rtol=1e-9)

    def test_one_electron_and_derivatives(self):
        cfg = dataclasses.replace(self.cfg, output_ls=(1,))
        spins = (0, 1)
        types = dp.ManyElectronSystem(self.charges, spins, "full").get_part_features()
        p, net, _, orb, _ = so.make_column_network(
            jax.random.PRNGKey(5), self.charges, spins, 1, types, cfg)
        self.assertFalse(p["contractions"])
        self.assertEqual(orb(p, self.x[0], self.ions)[0].shape, (1, 1, 1))
        params, net, _, _, _ = self.construct(self.cfg)
        def logpsi(p, x):
            return net(p, x, self.ions)[1]
        gradients = jax.jit(jax.grad(logpsi))(params, self.x)
        self.assertTrue(all(np.isfinite(v).all() for v in jax.tree_util.tree_leaves(gradients)))
        self.assertTrue(np.isfinite(jax.jit(jax.hessian(logpsi, 1))(params, self.x)).all())

    def tearDown(self):
        jax.clear_caches()
