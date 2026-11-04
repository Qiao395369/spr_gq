"""检查 teacher 轨道预训练与 VMC 的实际衔接。

除了入口选择，还用一个很小的 sym teacher checkpoint 真正采样、训练、
保存并加载三种 student；这不是正式分子实验。能量诊断只取两个点。
"""
import contextlib
import io as text_io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from ml_collections import ConfigDict

from vmcnet.train import pretrain_teacher_orbitals as orbital, runners
from vmcnet.train.default_config import get_default_config, get_default_reload_config
from vmcnet.train.pretrain_from_trained_net import (
    _save_student_checkpoint, validate_configs)
from vmcnet.utils import io


class RunnerOrbitalPretrainTest(unittest.TestCase):
    def test_config_adapter_preserves_settings_and_student_identity(self):
        config = get_default_config()
        config.gq.type = "so3"
        config.gq.so3_params.readout_mode = "mlp"
        config.initial_seed = 23
        teacher = config.pretrain.teacher
        teacher.checkpoint, teacher.config = "/teacher/model.npz", "/teacher/config.json"
        teacher.sample_count, teacher.sampler_chains = 24, 3
        teacher.loss_mode, teacher.test_energy = "fulldet", False
        before = config.to_json()
        with patch.object(orbital, "run_pretraining", return_value=Path("/out")) as run, \
             patch.object(orbital, "parse_args") as parse, \
             patch.object(orbital, "complete_config") as complete:
            result = orbital.pretrain_from_config(config, "/out")
        args, student = run.call_args.args
        self.assertIs(student, config)  # 同一个内存对象，没有 JSON 中转或默认值重建。
        self.assertEqual(result, Path("/out"))
        self.assertEqual(args.teacher_checkpoint, Path(teacher.checkpoint))
        for field in ("loss_mode", "sample_count", "sampler_chains", "batch_size",
                      "steps", "burn_in", "mcmc_steps", "proposal_std", "learning_rate",
                      "save_every", "test_energy", "energy_samples", "energy_burn_in"):
            self.assertEqual(getattr(args, field), teacher[field])
        self.assertEqual(args.seed, 23)
        self.assertEqual(config.to_json(), before)
        self.assertFalse(hasattr(args, "sampling_strategy"))
        self.assertFalse(hasattr(args, "student_fraction"))
        parse.assert_not_called()
        complete.assert_not_called()

    def test_supported_types_and_early_rejection(self):
        config = get_default_config()
        for name in ("ef_shrd_sym", "so3_l0", "so3"):
            config.gq.type = name
            config.gq.so3_params.readout_mode = "mlp"
            orbital.validate_vmc_student(config)
        config.gq.so3_params.readout_mode = "equivariant"
        with self.assertRaisesRegex(ValueError, "readout_mode='mlp'"):
            orbital.validate_vmc_student(config)
        config.gq.type = "unsupported"
        config.pretrain.teacher.enabled = True
        # 不支持的结构在建结果目录/补配置/采样之前就失败。
        with patch.object(runners.train.parse_config_flags, "parse_flags",
                          return_value=(get_default_reload_config(), config)), \
             patch.object(runners, "_get_logdir_and_save_config") as save, \
             patch.object(orbital, "complete_config") as complete:
            with self.assertRaisesRegex(ValueError, "student"):
                runners.run_molecule()
        save.assert_not_called()
        complete.assert_not_called()

    def test_fresh_vmc_uses_pretrained_weights_and_resume_skips_pretrain(self):
        config = get_default_config()
        config.gq.type = "ef_shrd_sym"
        config.pretrain.teacher.enabled = True
        config.pretrain.teacher.config = "/teacher/config.json"
        trained = {"w": jnp.ones((2,))}
        # 在 _setup_vmc 的边界停止，检查 runner 交付的参数，而不做正式 VMC。
        class StopAtSetup(Exception):
            pass
        for resume in (False, True):
            reload_config = get_default_reload_config()
            if resume:
                reload_config.logdir = "/existing"
                reload_config.use_checkpoint_file = True
            with patch.object(runners.train.parse_config_flags, "parse_flags",
                              return_value=(reload_config, config)), \
                 patch.object(runners.utils.io, "load_config_dict", return_value=config) as load, \
                 patch.object(runners, "_get_logdir_and_save_config", return_value="/run"), \
                 patch.object(runners, "show_devices"), \
                 patch.object(runners, "_get_electron_ion_config_as_arrays",
                              return_value=(None, None, None, None, None)), \
                 patch.object(runners, "_run_teacher_pretraining", return_value=trained) as pretrain, \
                 patch.object(runners, "_setup_vmc", side_effect=StopAtSetup) as setup:
                with self.assertRaises(StopAtSetup):
                    runners.run_molecule()
            self.assertEqual(setup.call_args.kwargs["reload_from_checkpoint"], resume)
            if resume:
                pretrain.assert_not_called()
                load.assert_not_called()
                self.assertIsNone(setup.call_args.kwargs["initial_params"])
            else:
                pretrain.assert_called_once_with(config, "/run")
                self.assertIs(setup.call_args.kwargs["initial_params"], trained)

    def test_small_checkpoint_to_fixed_orbitals_to_vmc_weights(self):
        teacher = get_default_config()
        teacher.dtype, teacher.wfn_type = "float64", "gaoqiao"
        teacher.gq.type, teacher.gq.ndet = "ef_shrd_sym", 2
        teacher.gq.wfn_depth, teacher.gq.h1, teacher.gq.h2, teacher.gq.nh = 2, 4, 2, 2
        teacher.gq.jastrow_type, teacher.gq.envelope_type = "null", "iso"
        teacher.problem.ion_pos = ((0., 0., -.8), (.2, .1, .8))
        teacher.problem.ion_charges = (2., 1.)
        teacher.problem.nspins = (2, 1)
        teacher.problem.single_nspins = ((1, 1), (1, 0))
        teacher.problem.atoms_symbol = ("He", "H")
        molecule = validate_configs(teacher, teacher)
        positions = jnp.array((
            ((.3, .4, -.4), (-.5, .2, .1), (.4, -.3, .9)),
            ((.1, .3, -.2), (-.4, .1, .3), (.6, -.2, .8))))
        tp, teacher_net, _ = orbital.construct_orbital_network(
            teacher, molecule, jax.random.PRNGKey(11))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            io.save_config_dict_to_json(teacher, str(root), "teacher")
            _save_student_checkpoint(root, "teacher.npz", teacher, molecule,
                                     teacher_net, tp, positions, jax.random.PRNGKey(12))
            for name in ("ef_shrd_sym", "so3_l0", "so3"):
                with self.subTest(student=name):
                    student = ConfigDict(teacher.to_dict())
                    student.gq.type = name
                    for config in (student.gq.so3_l0, student.gq.so3_params):
                        config.channels, config.lmax, config.n_rbf = 2, 1, 2
                        config.regularize_angular_origin = True
                    student.gq.so3_l0.n_layers = 1
                    student.gq.so3_params.conv_layers = 1
                    student.gq.so3_params.readout_mode = "mlp"
                    student.gq.so3_params.wbn_layers = 1
                    settings = student.pretrain.teacher
                    settings.enabled = True
                    settings.checkpoint, settings.config = str(root / "teacher.npz"), str(root / "teacher.json")
                    settings.sample_count, settings.sampler_chains, settings.batch_size = 4, 2, 2
                    settings.steps, settings.burn_in, settings.mcmc_steps, settings.save_every = 2, 1, 1, 2
                    settings.test_energy = name == "so3"
                    settings.energy_samples, settings.energy_burn_in = 2, 1
                    before = student.to_json()
                    directory = root / name
                    directory.mkdir()
                    # 真正执行 runner 调用的轨道预训练、checkpoint 加载链路。
                    with contextlib.redirect_stdout(text_io.StringIO()):
                        trained = runners._run_teacher_pretraining(student, str(directory))
                    self.assertEqual(student.to_json(), before)
                    output = directory / "teacher_pretrain"
                    self.assertTrue((output / "pretrained_student.npz").is_file())
                    self.assertTrue((output / "teacher_source" / "teacher.npz").is_file())
                    with np.load(output / "fixed_teacher_orbitals.npz") as data:
                        self.assertEqual(data["positions"].shape, (4, 3, 3))
                        self.assertEqual(data["teacher_orbitals"].shape, (4, 2, 3, 3))
                    metadata = json.loads((output / "pretrain_settings.json").read_text())
                    self.assertEqual(metadata["loss_mode"], "l2")
                    self.assertEqual(metadata["sample_count"], 4)
                    self.assertFalse((output / "calibration.json").exists())
                    initialized, network, _ = orbital.construct_orbital_network(
                        student, molecule, jax.random.PRNGKey(13))
                    vmc_params = runners._checked_pretrained_params(initialized, trained, False)
                    self.assertTrue(bool(jnp.isfinite(network(vmc_params, positions[0], molecule.ions)[1])))
                    if settings.test_energy:
                        energy = json.loads((output / "energy_summary.json").read_text())
                        self.assertEqual(energy["sample_count"], 2)
                        self.assertEqual(energy["nonfinite_count"], 0)
                    jax.clear_caches()


if __name__ == "__main__":
    unittest.main()
