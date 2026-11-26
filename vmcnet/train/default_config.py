"""Create configuration of hyperparameters."""

import os
from typing import Dict

from ml_collections import ConfigDict, FieldReference

from vmcnet.utils.checkpoint import DEFAULT_CHECKPOINT_FILE_NAME

NO_NAME = "NONE"
NO_PATH = "NONE"
NO_RELOAD_LOG_DIR = "NONE"
DEFAULT_CONFIG_FILE_NAME = "config.json"
DEFAULT_PRESETS_DIR = "preset_configs"


def _copy_all_dicts(config: Dict) -> Dict:
    """Recursively copy the top-level Dict and all sub-Dicts.

    This ensures that command line flags used to override fields of the config will only
    apply to the intended flag, even if the code used to generate the default values is
    shared among several different configuration flags. For example, the following code
    could be problematic:

    subconfig = {"val": 2}
    config = {
        "sub1": subconfig,
        "sub2": subconfig
    }

    If this config is used directly, setting a command line flag like
    --config.sub1.val=3 will override both config.sub1.val and config.sub2.val, which is
    not the intended behavior. Calling config=copy_all_dicts(config) before turning this
    into a ConfigDict solves the problem by making separate copies of both subconfigs.

    Note: using copy.deepcopy is not a valid replacement for this method, as deepcopy
    will not generate multiple copies of the same object if encountered multiple times.
    In the example above, deepcopy will make a single copy subconfig_copy of subconfig,
    and use it for both sub1 and sub2 in the returned copy. This does not solve the
    problem!
    """
    result = {}
    for key in config:
        if isinstance(config[key], Dict):
            result[key] = _copy_all_dicts(config[key])
        else:
            result[key] = config[key]
    return result


def get_default_reload_config() -> ConfigDict:
    """Make a default reload configuration (no logdir but valid defaults otherwise)."""
    return ConfigDict(
        {
            "logdir": NO_RELOAD_LOG_DIR,
            "use_config_file": True,
            "config_relative_file_path": DEFAULT_CONFIG_FILE_NAME,
            "use_checkpoint_file": True,
            "checkpoint_relative_file_path": DEFAULT_CHECKPOINT_FILE_NAME,
            "new_optimizer_state": False,
            "reburn": False,
            "append": True,
            "same_logdir": False,
            "to_pmap": False,
            "new_data": False,
            "nchains": 0,
            "end_epochs": 150000,
            "nburn":0,
            "down_sample_num": 0,
            "n_inner": 1,
        }
    )

def get_default_infer_config() -> ConfigDict:
    """Make a default reload configuration (no logdir but valid defaults otherwise)."""
    return ConfigDict(
        {
            "logdir": NO_RELOAD_LOG_DIR,
            "checkpoint_relative_file_path": DEFAULT_CHECKPOINT_FILE_NAME,
        }
    )


def get_default_config() -> ConfigDict:
    """Make a default configuration (single det FermiNet on LiH)."""
    config = ConfigDict(
        _copy_all_dicts(
            {
                "notes": "default",
                "problem": get_default_molecular_config(),
                "model": get_default_model_config(),
                "pretrain": get_default_pretrain_config(),
                "vmc": get_default_vmc_config(),
                "eval": get_default_eval_config(),
                "wfn_type":"gaoqiao",  #["gaoqiao","gq_ferminet","ll"]
                "gq": get_default_gq_config(),
                "logdir": os.path.join(
                    os.curdir,  # this will be relative to the calling script
                    "logs",
                ),
                # if save_to_current_datetime_subfolder=True, will log into a subfolder
                # named according to the datetime at start
                "save_to_current_datetime_subfolder": True,
                "subfolder_name": NO_NAME,
                "logging_level": "INFO",
                "dtype": "float64",  # 同时控制 SO(3) 的实数精度
                "distribute": False,
                "debug_nans": False,  # If true, OVERRIDES config.distribute to be False
                "initial_seed": 0,
                "wandb": {
                    "mode": "disabled",
                    "project": "default",
                    "name": "vmc-molecule_run",
                    "group": "default",
                },
            }
        )
    )
    config.base_logdir = config.logdir
    return config


def choose_model_type_in_model_config(model_config):
    """Given a model config with a specified type, select the specified model.

    The default config contains architecture hyperparameters for several types of models
    (in order to support command-line overwriting via absl.flags), but only one needs to
    be retained after the model type is chosen at the beginning of a run, so this
    function returns a ConfigDict with only the hyperparams associated with the model in
    model_config.type.
    """
    model_type = model_config.type
    model_config = model_config[model_type]
    model_config.type = model_type
    return model_config


def get_default_model_config() -> Dict:
    """Get a default model configuration from a model type."""
    orthogonal_init = {"type": "orthogonal", "scale": 1.0}
    normal_init = {"type": "normal"}

    # tie together the values of ferminet_backflow.cyclic_spins and
    # invariance.cyclic_spins
    cyclic_spins = FieldReference(False)

    input_streams = {
        "include_2e_stream": True,
        "include_ei_norm": True,
        "ei_norm_softening": 0.0,
        "include_ee_norm": True,
        "ee_norm_softening": 0.0,
    }

    base_backflow_config = {
        "kernel_init_unmixed": {"type": "orthogonal", "scale": 2.0},
        "kernel_init_mixed": orthogonal_init,
        "kernel_init_transformer": orthogonal_init,
        "kernel_init_2e_1e_stream": orthogonal_init,
        "kernel_init_2e_2e_stream": {"type": "orthogonal", "scale": 2.0},
        "bias_init_1e_stream": normal_init,
        "bias_init_2e_stream": normal_init,
        "bias_init_transformer": normal_init,
        "activation_fn": "tanh",
        "use_bias": True,
        "one_electron_skip": True,
        "one_electron_skip_scale": 1.0,
        "two_electron_skip": True,
        "two_electron_skip_scale": 1.0,
        "cyclic_spins": cyclic_spins,
        "use_transformer": False,
        "num_heads": 1,
    }

    ferminet_backflow = {
        "ndense_list": ((256, 16), (256, 16), (256, 16), (256,)),
        **base_backflow_config,
    }

    determinant_resnet = {
        "ndense": 10,
        "nlayers": 3,
        "activation": "gelu",
        "kernel_init": {"type": "orthogonal", "scale": 2.0},
        "bias_init": normal_init,
        "use_bias": True,
        "mode": "parallel_even",
    }

    base_ferminet_config = {
        "input_streams": input_streams,
        "backflow": ferminet_backflow,
        "ndeterminants": 16,
        "kernel_init_orbital_linear": {"type": "orthogonal", "scale": 2.0},
        "kernel_init_envelope_dim": {"type": "ones"},
        "kernel_init_envelope_ion": {"type": "ones"},
        "envelope_softening": 0.0,
        "bias_init_orbital_linear": normal_init,
        "orbitals_use_bias": True,
        "isotropic_decay": True,
        "use_det_resnet": False,
        "det_resnet": determinant_resnet,
        "determinant_fn_mode": "parallel_even",
        "full_det": False,
    }

    invariance_for_antieq = {
        "ndense_list": ((32,), (32,), (1,)),
        **base_backflow_config,
    }

    antieq_config = {
        "input_streams": input_streams,
        "backflow": ferminet_backflow,
        "kernel_init_orbital_linear": {"type": "orthogonal", "scale": 2.0},
        "kernel_init_envelope_dim": {"type": "ones"},
        "kernel_init_envelope_ion": {"type": "ones"},
        "bias_init_orbital_linear": normal_init,
        "orbitals_use_bias": True,
        "isotropic_decay": True,
        "use_products_covariance": True,
        "invariance": invariance_for_antieq,
        "products_covariance": {
            "kernel_init": {"type": "orthogonal", "scale": 2.0},
            "use_weights": False,
        },
        "multiply_by_eq_features": False,
    }

    config = {
        "type": "ferminet",
        "ferminet": base_ferminet_config,
        "embedded_particle_ferminet": {
            # NOTE (ggoldsh): mypy throws error on following line; no idea why.
            **base_ferminet_config,  # type: ignore
            "nhidden_fermions_per_spin": (2, 2),
            "invariance": {
                "input_streams": input_streams,
                "backflow": ferminet_backflow,
                "kernel_initializer": {"type": "orthogonal", "scale": 2.0},
                "bias_initializer": normal_init,
                "use_bias": True,
            },
        },
        "extended_orbital_matrix_ferminet": {
            **base_ferminet_config,
            "nhidden_fermions_per_spin": (2, 2),
            "use_separate_invariance_backflow": False,
            "invariance": {
                "backflow": ferminet_backflow,
                "kernel_initializer": {"type": "orthogonal", "scale": 2.0},
                "bias_initializer": normal_init,
                "use_bias": True,
            },
        },
        # TODO (ggoldsh): these two should probably be subtypes of a single
        # "antiequivariance" model type
        "orbital_cofactor_net": antieq_config,
        "per_particle_dets_net": antieq_config,
        "explicit_antisym": {
            "input_streams": input_streams,
            "backflow": ferminet_backflow,
            "antisym_type": "generic",  # factorized or generic
            "rank": 1,  # Only relevant for antisym_type=factorized
            "ndense_resnet": 64,
            "nlayers_resnet": 2,
            "kernel_init_resnet": {"type": "orthogonal", "scale": 2.0},
            "bias_init_resnet": normal_init,
            "activation_fn_resnet": "tanh",
            "resnet_use_bias": True,
            "jastrow": {
                # type must be a value in models.jastrow.VALID_JASTROW_TYPES
                "type": "backflow_based",
                "one_body_decay": {"kernel_init": {"type": "ones"}},
                "two_body_decay": {"init_ee_strength": 1.0, "trainable": True},
                "backflow_based": {
                    "use_separate_jastrow_backflow": True,
                    "backflow": {
                        "ndense_list": ((256, 16), (256, 16), (256, 16), (256,)),
                        "kernel_init_unmixed": orthogonal_init,
                        "kernel_init_transformer": orthogonal_init,
                        "kernel_init_mixed": orthogonal_init,
                        "kernel_init_2e_1e_stream": orthogonal_init,
                        "kernel_init_2e_2e_stream": orthogonal_init,
                        "bias_init_1e_stream": normal_init,
                        "bias_init_2e_stream": normal_init,
                        "bias_init_transformer": normal_init,
                        "activation_fn": "gelu",
                        "use_bias": True,
                        "one_electron_skip": True,
                        "one_electron_skip_scale": 1.0,
                        "two_electron_skip": True,
                        "two_electron_skip_scale": 1.0,
                        "cyclic_spins": cyclic_spins,
                        "use_transformer": False,
                        "num_heads": 1,
                    },
                },
            },
        },
    }
    return config


def get_default_molecular_config() -> Dict:
    """Get a default molecular configuration (LiH)."""
    problem_config = {
        "ion_pos": ((0.0, 0.0, -1.5069621), (0.0, 0.0, 1.5069621)),
        "ion_charges": (7.0, 7.0),
        "atoms_symbol" : ("N", "N"),
        "nspins": (7, 7),
        "single_nspins":((5,2),(2,5)),
        "ei_softening": 0.0,
        "ee_softening": 0.0,
    }
    return problem_config


def get_default_vmc_config() -> Dict:
    """Get a default VMC training configuration."""
    vmc_config = {
        "nchains": 1000,
        "repeat_single_mol": False,
        "repeat_single_molecule_walker": 0,
        "down_sample_num": 0,
        "down_sample_mode": "sto",
        "n_inner": 1,
        "acc_steps": 1,
        "nepochs": 200000,
        "nburn": 5000,
        "fwdlap_inner_size": 0,
        "det_penalty_weight": 1.0,
        "nsteps_per_param_update": 40,
        "nmoves_per_width_update": 100,
        "std_move": 0.25,
        "init_width":0.5,
        "checkpoint_every": 10000,
        "best_checkpoint_every": 10000,
        "checkpoint_dir": "checkpoints",
        "checkpoint_variance_scale": 10,
        "check_for_nans": True,
        "nhistory_max": 200,
        "record_amplitudes": False,
        "record_param_l1_norm": False,
        "diagnostics_enabled": False,
        "diagnostics_dense_range": "",
        "clip_threshold": 5.0,
        "clip_center": "mean",  # mean or median
        "nan_safe": True,
        "optimizer_type": "spring",
        "optimizer": {
            "kfac": {
                "l2_reg": 0.0,
                "norm_constraint": 0.001,
                "curvature_ema": 0.95,
                "inverse_update_period": 1,
                "min_damping": 1e-4,
                "register_only_generic": False,
                "estimation_mode": "fisher_exact",
                "damping": 0.001,
                "schedule_type": "inverse_time",  # constant or inverse_time
                "learning_rate": 5e-2,
                "learning_decay_rate": 1e-4,
            },
            "kfac_multi": {
                "l2_reg": 0.0,
                "norm_constraint": 0.001,
                "curvature_ema": 0.95,
                "inverse_update_period": 1,
                "min_damping": 1e-4,
                "register_only_generic": False,
                "estimation_mode": "fisher_exact",
                "damping": 0.001,
                "schedule_type": "inverse_time",  # constant or inverse_time
                "learning_rate": 5e-2,
                "learning_decay_rate": 1e-4,
            },
            "adam": {
                "b1": 0.9,
                "b2": 0.999,
                "eps": 1e-8,
                "eps_root": 0.0,
                "schedule_type": "inverse_time",  # constant or inverse_time
                "learning_rate": 5e-2,
                "learning_decay_rate": 1e-4,
            },
            "sgd": {
                "momentum": 0.0,
                "nesterov": False,
                "schedule_type": "inverse_time",  # constant or inverse_time
                "learning_rate": 5e-2,
                "learning_decay_rate": 1e-4,
            },
            "spring": {
                # Learning rate settings
                "schedule_type": "inverse_time",  # constant or inverse_time
                "learning_rate": 5e-3,
                "learning_decay_rate": 1e-4,
                # SPRING hyperparams
                "mu": 0.99,
                "damp_schedule_type": "inverse_time",  # constant or inverse_time
                "damping": 0.001,
                "constrain_norm": True,
                "norm_constraint": 0.001,
                "type": "2",
                "det_regularization_scale" :0,  #0.001
            },
            "spring_old": {
                "schedule_type": "inverse_time",  # constant or inverse_time
                "learning_rate": 5e-2,
                "learning_decay_rate": 1e-4,
                # SPRING hyperparams
                "mu": 0.99,
                "damping": 0.001,
                "constrain_norm": True,
                "norm_constraint": 0.001,
            },
            "gauss_newton": {
                # Learning rate settings
                "schedule_type": "inverse_time",  # constant or inverse_time
                "learning_rate": 1.0,
                "learning_decay_rate": 1e-4,
                # GN hyperparams
                "E": 0.0,  # target energy
                "damping": 0.001,
                "constrain_norm": True,
                "norm_constraint": 0.001,
                "clip_threshold": 1000.0,  # GN works best with cusp Jastrow and no clipping
            },
        },
    }
    return vmc_config

def get_default_pretrain_config() -> Dict:
    """Get a default VMC training configuration."""
    pretrain_config = {
        # "method": "hf_one", #choices=["hf_one", "hf_all"]
        "optim": "adam", #choices=["adam", "lamb"]
        # "sample_type": "half_wfn_and_hf", #choices=["half_wfn_and_hf", "hf", "wfn"]
        # "skip_burn": False,
        "nburn": 5000,
        "iterations": 1000,
        "nsteps_per_param_update": 20,
        "nmoves_per_width_update": 100,
        "loss_mode":'fulldet',  #choices=['fulldet', 'blockdiag', 'l1', 'l2]
        "eps":1e-4,
        "offblock_lambda":0.0,
        "hf_coeff":1,
        # 新 VMC 运行前用 teacher 的完整轨道预训练，启用后替代 HF 预训练。
        # 与独立 pretrain_teacher_orbitals 共用训练过程；所有采样点固定用于训练。
        # 原概率幅预训练仍可通过 pretrain_from_trained_net 独立调用。
        "teacher": {
            "enabled": False,
            "checkpoint": "",
            "config": "",
            "loss_mode": "l2",  # l2（逐轨道元素 MSE）或 fulldet（QR 列空间）
            "sample_count": 4096,  # 固定构型总数；全部训练，不划分验证集。
            "sampler_chains": 128,  # teacher 并行链数，与 Adam batch_size 分开。
            "steps": 2000,
            "batch_size": 128,
            "burn_in": 200,
            "mcmc_steps": 10,
            "proposal_std": 0.25,
            "learning_rate": 3.0e-4,  # 标准 Adam；与独立轨道入口默认值一致。
            "save_every": 200,
            "test_energy": False,
            "energy_samples": 16,
            "energy_burn_in": 100,
        },
    }
    return pretrain_config


def get_default_gq_config() -> Dict:
    """Get a default attention configuration."""
    gq_config = {
        "do_attn": False,
        "attn_nchnl": 16,
        "attn_nhead": 4,
        "attn_do_gate": False,
        "attn_do_lnorm": False,
        "do_trimul": False,
        "trimul_nchnl": 16,
        "trimul_mode": "both", #choices=["both", "incoming", "outgoing"]
        "det_mode": "det", 
        "feat_do_act": False,
        "feat_act_func": 'tanh',
        "feat_numb_divid": 1,
        "scale": 1.0,
        "dp_type":"full",  #["original", "charge", "full","element","element1"]
        "alpha": 1.0,
        "type":"ef_shrd_sym",  #["ef","fermi","shrd","ef_shrd","ef_shrd_sym","ef_shrd_sym_old","ef_shrd_sym_ablation"...]
        "envelope_type": "ds_hz_old", #["ds_hz","iso","ds_hz_old"]
        "ndet":16,
        "wfn_depth":4,
        "h1":64,
        "h2":16,
        "nh":16,
        "do_complex":False,
        "density_plot": False,
        "density_plot_filename": NO_PATH,
        "density_plot_nepochs": 0,
        "jastrow_type": "mlp_res", #choices=["mlp", "mlp_res", "simple_ee","none"]
        "jastrow_activation_type": "tanh",
        "jastrow_mlp_nlayer": 4,
        "jastrow_mlp_ndim": 32,
        "rescale_input": "all", #choices=["all", "all_eps", "e-a", "None"]
        "RHF": False,
        "activation_type": "silu", #choices=["tanh", "relu", "silu]
        "psiformer_multi": True, 
        "psiformer_num_layers": 4,
        "psiformer_num_heads": 4,
        "psiformer_heads_dim": 64,
        "psiformer_mlp_hidden_dims": 256,
        "ferminet_multi": False, 
        "lapnet_multi": False,
        "lapnet_num_layers": 4,
        "lapnet_num_heads": 4,
        "lapnet_mlp_hidden_dims": 256,
        # 独立 orbital-like SO(3)：每层 Conv+WBN，末层 WBN 仅输出 l=0。
        # 行列式总数直接使用上面的 gq.ndet；无 A、rank 或 target_ls。
        "so3_l0": {
            "lmax": 2,
            "channels": 16,
            "n_layers": 3,
            "n_rbf": 8,
            "radial_power": 1,  # 1: exp(-beta*r)；2: exp(-beta*r²)，beta 数值不变。
            "cutoff": None,
            "wbn_bottleneck": None,
            "basis": "real",  # 复主干模式最终也读出实标量轨道。
            "init_l1": True,
            "regularize_angular_origin": True,
            "eps": 1.0e-12,
            "use_envelope": True,
            "envelope_sigma_init": 1.0,
            "envelope_sigma_floor": 1.0e-6,
            "envelope_pi_init": 1.0,
            "use_kato_jastrow": True,
            "jastrow_b_init": 1.0,
        },
        "so3_params": {
        # equivariant：旧 A × 不变行列式结构；mlp：所有角分量逐电子展开。
        # mlp 不使用 A、rank、target_ls、det_bank_mode、output_projection 或 RMS 开关；
        # 总行列式数直接取 gq.ndet。层数包含输出层，设 1 就是直接线性映射。
        "readout_mode": "equivariant", #[mlp,equivariant,angular_column]
        "target_ls": (0, 1, 2),  # 必须显式包含 0；仅标量可设为 (0,)
        "output_ls": (0,),  # angular_column 专用，每阶 ndet 个行列式，取 M=0 后等权相加。
        "readout_ls": "all",  # all 或元组字符串，如 (0,)、(0,1)；仅影响 MLP 读出。
        "readout_mlp_layers": 1,
        "readout_mlp_width": 64,
        "readout_mlp_activation": "silu",
        # SO(3) backbone
        "lmax": 2,
        "channels": 16,
        "backbone_layout": "grouped",  # grouped：先 Conv 后 WBN；interleaved：交替。
        "conv_layers": 3,  # 仅 grouped 使用，允许 0。
        "interleaved_layers": 3,  # 仅 interleaved 使用，一层为 Conv + WBN。
        "n_rbf": 8,
        "radial_power": 1,  # 1: exp(-beta*r)；2: exp(-beta*r²)，beta 数值不变。
        "cutoff": None,
        "wbn_layers": 1,  # 仅 grouped 使用；与 conv_layers 不能同时为 0。
        "wbn_bottleneck": None,
        "wbn_smooth_scale": True,  # True 时，以 sqrt(1 + 同阶均方幅度) 缩放双线性分支输入。
        "basis": "real",  # real、complex、complex_to_real
        "init_l1": True,
        # 新实验可开启：使 l>0 边角向特征在粒子重合处趋于零。
        # 默认关闭，保证旧 checkpoint 的模型定义不变。
        "regularize_angular_origin": False,
        "eps": 1.0e-12,
        # Rank-R multiplet × scalar determinant expansion
        "det_rank": 2,
        # determinant bank 选择：
        #   "per_l"  = 之前的方法，每个 l 独立 R*K 个 determinant；
        #   "shared" = 新方法，所有 l 共用 R*K 个 determinant。
        "det_bank_mode": "shared",
        "use_invariant_orbital_features": True,

        # 现有 signed_network 必须返回一个 scalar。
        # "q0"：每个 l 取 q=0；推荐。
        # "sum"：固定等权求和所有 q，仅用于你确实想要这种投影的情况。
        "output_projection": "q0",

        # SO(3)-safe isotropic FermiNet-style nuclear envelope
        "use_envelope": True,
        "envelope_sigma_init": 1.0,
        "envelope_sigma_floor": 1.0e-6,
        "envelope_pi_init": 1.0,

        # Electron-electron Kato Padé Jastrow
        "use_kato_jastrow": True,
        "jastrow_b_init": 1.0,
    },
    }
    return gq_config

def get_default_eval_config() -> Dict:
    """Get a default evaluation configuration."""
    eval_config = {
        # None preserves the incoming RNG state; an integer starts fresh evaluation sampling.
        "seed": FieldReference(None, field_type=int),
        "nchains": 1000,
        "nburn": 5000,
        "nepochs": 20000,
        "repeat_single_mol": False,
        "repeat_single_molecule_walker": 0,
        "nsteps_per_param_update": 40,
        "nmoves_per_width_update": 100,
        "record_amplitudes": False,
        "std_move": 0.25,
        "init_width":0.5,
        # if use_data_from_training=True, nchains, nmoves_per_width_update, and
        # std_move are completely ignored, and the data output from training is
        # used as the initial positions instead
        "use_data_from_training": False,
        "record_local_energies": True,  # save local energies and compute statistics
        "nan_safe": False,
        "ion_pos": ((0.0, 0.0, -1.5069621), (0.0, 0.0, 1.5069621)),
        "ion_charges":(1.,1.),
        "single_nspins":((5,2),(2,5)),
        "nspins":(7,7),
    }
    return eval_config
