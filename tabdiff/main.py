import glob
import json
import os
import pickle
import random

import numpy as np
from tabdiff.metrics import TabMetrics
from tabdiff.modules.main_modules import UniModMLP
from tabdiff.modules.main_modules import Model
from tabdiff.models.unified_ctime_diffusion import UnifiedCtimeDiffusion
from tabdiff.trainer import Trainer
import src
import torch

from torch.utils.data import DataLoader
import argparse
import warnings

import wandb

from copy import deepcopy

from utils_train import TabDiffDataset

warnings.filterwarnings('ignore')


def main(args):
    device = args.device
    ordinal_enabled = getattr(args, 'ordinal', False)
    ordinal_cdf_only = getattr(args, 'ordinal_cdf_only', False)
    ordinal_loss_type = getattr(args, 'ordinal_loss_type', 'cdf')
    ordinal_loss_weight = getattr(args, 'ordinal_loss_weight', 0.1)
    ordinal_uniform_noise = getattr(args, 'ordinal_uniform_noise', False)
    ordinal_uniform_loss_type = getattr(args, 'ordinal_uniform_loss_type', 'replacement_weighted')
    ordinal_rank_noise = getattr(args, 'ordinal_rank_noise', False)
    ordinal_gaussian_noise = getattr(args, 'ordinal_gaussian_noise', False)
    ordinal_gaussian_tau = getattr(args, 'ordinal_gaussian_tau', 0.25)
    ordinal_gaussian_v2_noise = getattr(args, 'ordinal_gaussian_v2_noise', False)
    ordinal_gaussian_v2_tau = getattr(args, 'ordinal_gaussian_v2_tau', 1.0)
    ordinal_gaussian_v2_kernel = getattr(args, 'ordinal_gaussian_v2_kernel', 'gaussian')
    ordinal_rank_noise_weight = getattr(args, 'ordinal_rank_noise_weight', 1.0)
    ordinal_rank_kernel_scale = getattr(args, 'ordinal_rank_kernel_scale', 1.0)
    ordinal_rank_sampling_noise_multiplier = getattr(args, 'ordinal_rank_sampling_noise_multiplier', 1.0)
    ordinal_rank_sampling_churn_multiplier = getattr(args, 'ordinal_rank_sampling_churn_multiplier', 1.0)
    ordinal_rank_sampling_churn_mode = getattr(args, 'ordinal_rank_sampling_churn_mode', 'time')
    ordinal_rank_sampling_sigma_floor = getattr(args, 'ordinal_rank_sampling_sigma_floor', 0.0)
    ordinal_enabled = ordinal_enabled or ordinal_cdf_only or ordinal_rank_noise or ordinal_uniform_noise or ordinal_gaussian_noise or ordinal_gaussian_v2_noise
    noise_injection = getattr(args, 'noise_injection', False)
    noise_injection_sigma_multiplier = getattr(args, 'noise_injection_sigma_multiplier', 1.0)
    ordinal_noise_modes = [ordinal_uniform_noise, ordinal_rank_noise, ordinal_gaussian_noise, ordinal_gaussian_v2_noise]
    if sum(bool(mode) for mode in ordinal_noise_modes) > 1:
        raise ValueError("Ordinal noise modes are mutually exclusive")

    ## Disable scientific numerical format
    np.set_printoptions(suppress=True)
    torch.set_printoptions(sci_mode=False)

    ## Get data info
    dataname = args.dataname
    data_dir = f'data/{dataname}'
    info_path = f'data/{dataname}/info.json'
    with open(info_path, 'r') as f:
        info = json.load(f)
    
    ## Set up flags
    is_dcr = 'dcr' in dataname

    ## Set experiment name
    exp_name = args.exp_name
    if args.exp_name is None:
        exp_name = 'non_learnable_schedule' if args.non_learnable_schedule else 'learnable_schedule'
        if ordinal_cdf_only:
            exp_name = f'ordinal_cdf_only_{exp_name}'
        elif ordinal_gaussian_v2_noise:
            exp_name = f'ordinal_gaussian_v2_noise_{exp_name}'
        elif ordinal_gaussian_noise:
            exp_name = f'ordinal_gaussian_noise_{exp_name}'
        elif ordinal_uniform_noise:
            exp_name = f'ordinal_uniform_noise_{exp_name}'
        elif ordinal_rank_noise:
            exp_name = f'ordinal_rank_noise_{exp_name}'
        elif ordinal_enabled:
            exp_name = f'ordinal_cdf_{exp_name}'
    exp_name += '_y_only' if args.y_only else ''
    
    ## Load configs
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = f'{curr_dir}/configs/tabdiff_configs.toml'
    raw_config = src.load_config(config_path)
    
    print(f"{args.mode.capitalize()} Mode is Enabled")
    num_samples_to_generate = None
    ckpt_path = None
    if args.mode == 'train':
        ckpt_path = args.ckpt_path
        if ckpt_path is None:
            print("NEW training is started")
        else:
            print(f"Training is resumed from {ckpt_path}")
            config_path = os.path.join(os.path.dirname(ckpt_path), 'config.pkl')
            if os.path.exists(config_path):
                with open(config_path, 'rb') as f:
                    cached_raw_config = pickle.load(f)
                    print(f"Found cached config at {config_path}")
                raw_config = cached_raw_config
    elif args.mode == 'test':
        num_samples_to_generate = args.num_samples_to_generate
        ckpt_path = args.ckpt_path
        if ckpt_path is None:
            ckpt_parent_path = f"{curr_dir}/ckpt/{dataname}/{exp_name}"
            ckpt_path_arr = glob.glob(f"{ckpt_parent_path}/best_ema_model*")
            assert ckpt_path_arr, f"Cannot not infer ckpt_path from {ckpt_parent_path}, please make sure that you first train a model before testing!"
            ckpt_path = ckpt_path_arr[0]
        config_path = os.path.join(os.path.dirname(ckpt_path), 'config.pkl')
        if os.path.exists(config_path):
            with open(config_path, 'rb') as f:
                cached_raw_config = pickle.load(f)
                print(f"Found cached config at {config_path}")
        raw_config = cached_raw_config
    
    
    ## Creat model_save and result paths
    model_save_path, result_save_path = None, None
    if args.mode == 'train':
        model_save_path = 'debug/ckpt' if args.debug else f'{curr_dir}/ckpt/{dataname}/{exp_name}'
        result_save_path = model_save_path.replace('ckpt', 'result')  #i.e., f'{curr_dir}/results/{dataname}/{exp_name}'
    elif args.mode == 'test':
        if args.report:
            result_save_path = f"eval/report_runs/{exp_name}/{dataname}"
        else:
            result_save_path = os.path.dirname(ckpt_path).replace('ckpt', 'result')    # infer the exp_name from the ckpt_name
    raw_config['model_save_path'] = model_save_path
    raw_config['result_save_path'] = result_save_path
    if model_save_path is not None:
        if not os.path.exists(model_save_path):
            os.makedirs(model_save_path)
    if result_save_path is not None:
        if not os.path.exists(result_save_path):
            os.makedirs(result_save_path)
    
    ## Make everything determinstic if needed
    raw_config['deterministic'] = args.deterministic
    if args.deterministic:
        print("DETERMINISTIC MODE is enabled!!!")
        ## Set global random seeds
        torch.manual_seed(0)
        random.seed(0)
        np.random.seed(0)

        ## Ensure deterministic CUDA operations
        os.environ['PYTHONHASHSEED'] = '0'
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  # or ':16:8'
        torch.use_deterministic_algorithms(True)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(0)
            torch.cuda.manual_seed_all(0)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    
    ## Set debug mode parameters
    if args.debug:  # fast eval for DEBUG mode
        raw_config['train']['main']['steps'] = 2
        raw_config['train']['main']['check_val_every'] = 2
        raw_config['diffusion_params']['num_timesteps'] = 4
        raw_config['train']['main']['batch_size'] = 4096
        raw_config['sample']['batch_size'] = 10000
    if getattr(args, 'num_timesteps', None) is not None:
        if args.num_timesteps < 2:
            raise ValueError("num_timesteps must be at least 2")
        raw_config['diffusion_params']['num_timesteps'] = args.num_timesteps
        print(f"Sampling uses {args.num_timesteps} discrete time steps")
    if args.check_val_every_step is not None:
        raw_config['train']['main']['check_val_every_step'] = args.check_val_every_step
        print(f"Routine checkpoint/evaluation will run every {args.check_val_every_step} optimizer steps")
    if getattr(args, 'lr_scheduler', None) is not None:
        raw_config['train']['main']['lr_scheduler'] = args.lr_scheduler
        print(f"LR scheduler is overridden to {args.lr_scheduler}")
    if getattr(args, 'reduce_lr_patience', None) is not None:
        raw_config['train']['main']['reduce_lr_patience'] = args.reduce_lr_patience
        print(f"ReduceLROnPlateau patience is overridden to {args.reduce_lr_patience} epochs")

    if ordinal_enabled and args.mode == 'train':
        ordinal_col_idx_wrt_cat = info.get('ordinal_col_idx_wrt_cat', [])
        raw_config['diffusion_params']['ordinal_col_idx_wrt_cat'] = ordinal_col_idx_wrt_cat
        raw_config['diffusion_params']['ordinal_cdf_only'] = ordinal_cdf_only
        raw_config['diffusion_params']['ordinal_loss_type'] = ordinal_loss_type
        raw_config['diffusion_params']['ordinal_loss_weight'] = ordinal_loss_weight
        raw_config['diffusion_params']['ordinal_soft_label_tau'] = args.ordinal_soft_label_tau
        raw_config['diffusion_params']['ordinal_rank_loss_weight'] = args.ordinal_rank_loss_weight
        raw_config['diffusion_params']['ordinal_uniform_noise'] = ordinal_uniform_noise
        raw_config['diffusion_params']['ordinal_uniform_loss_type'] = ordinal_uniform_loss_type
        raw_config['diffusion_params']['ordinal_rank_noise'] = ordinal_rank_noise
        raw_config['diffusion_params']['ordinal_gaussian_noise'] = ordinal_gaussian_noise
        raw_config['diffusion_params']['ordinal_gaussian_tau'] = ordinal_gaussian_tau
        raw_config['diffusion_params']['ordinal_gaussian_v2_noise'] = ordinal_gaussian_v2_noise
        raw_config['diffusion_params']['ordinal_gaussian_v2_tau'] = ordinal_gaussian_v2_tau
        raw_config['diffusion_params']['ordinal_gaussian_v2_kernel'] = ordinal_gaussian_v2_kernel
        raw_config['diffusion_params']['ordinal_rank_noise_weight'] = ordinal_rank_noise_weight
        raw_config['diffusion_params']['ordinal_rank_kernel_scale'] = ordinal_rank_kernel_scale
        if ordinal_gaussian_v2_noise:
            print(
                f"Ordinal heat diffusion is enabled on categorical columns "
                f"{ordinal_col_idx_wrt_cat} with kernel={ordinal_gaussian_v2_kernel}, "
                f"scale={ordinal_gaussian_v2_tau} levels, and full CE"
            )
        elif ordinal_gaussian_noise:
            print(f"Ordinal Gaussian-neighbor diffusion is enabled on categorical columns {ordinal_col_idx_wrt_cat} with tau {ordinal_gaussian_tau}")
        elif ordinal_uniform_noise:
            print(
                f"Ordinal uniform diffusion is enabled on categorical columns {ordinal_col_idx_wrt_cat} "
                f"with {ordinal_uniform_loss_type} loss"
            )
        elif ordinal_rank_noise:
            print(f"Ordinal rank-noise diffusion is enabled on categorical columns {ordinal_col_idx_wrt_cat} with CE weight {ordinal_rank_noise_weight} and kernel scale {ordinal_rank_kernel_scale}")
        else:
            print(f"Ordinal {ordinal_loss_type} loss is enabled on categorical columns {ordinal_col_idx_wrt_cat} with weight {ordinal_loss_weight}")
        if ordinal_cdf_only:
            print("Ordinal columns will not use the absorbed categorical loss.")
    raw_config['diffusion_params']['cat_sampling_method'] = args.cat_sampling_method
    raw_config['diffusion_params'].setdefault('sampler_params', {})
    raw_config['diffusion_params']['sampler_params']['noise_injection'] = noise_injection
    raw_config['diffusion_params']['sampler_params']['noise_injection_sigma_multiplier'] = noise_injection_sigma_multiplier
    raw_config['diffusion_params']['sampler_params']['ordinal_rank_sampling_noise_multiplier'] = ordinal_rank_sampling_noise_multiplier
    raw_config['diffusion_params']['sampler_params']['ordinal_rank_sampling_churn_multiplier'] = ordinal_rank_sampling_churn_multiplier
    raw_config['diffusion_params']['sampler_params']['ordinal_rank_sampling_churn_mode'] = ordinal_rank_sampling_churn_mode
    raw_config['diffusion_params']['sampler_params']['ordinal_rank_sampling_sigma_floor'] = ordinal_rank_sampling_sigma_floor
    if noise_injection:
        if args.cat_sampling_method == 'heat_dfm':
            print(
                f"Heat-time noise injection is enabled with step multiplier "
                f"{noise_injection_sigma_multiplier}"
            )
        else:
            print(f"Sampling-time noise injection is enabled with sigma multiplier {noise_injection_sigma_multiplier}")
    if ordinal_rank_noise and ordinal_rank_sampling_noise_multiplier != 1.0:
        print(f"Ordinal rank sampling noise multiplier is set to {ordinal_rank_sampling_noise_multiplier}")
    if ordinal_rank_noise and ordinal_rank_sampling_churn_multiplier != 1.0:
        print(f"Ordinal rank sampling churn multiplier is set to {ordinal_rank_sampling_churn_multiplier}")
    if ordinal_rank_noise and ordinal_rank_sampling_churn_mode != 'time':
        print(f"Ordinal rank sampling churn mode is set to {ordinal_rank_sampling_churn_mode}")
    if ordinal_rank_noise and ordinal_rank_sampling_sigma_floor > 0:
        print(f"Ordinal rank sampling sigma floor is set to {ordinal_rank_sampling_sigma_floor}")

    ## Load training data
    batch_size = raw_config['train']['main']['batch_size']

    train_data = TabDiffDataset(dataname, data_dir, info, y_only=args.y_only, isTrain=True, dequant_dist=raw_config['data']['dequant_dist'], int_dequant_factor=raw_config['data']['int_dequant_factor'])
    train_loader = DataLoader(
        train_data,
        batch_size = batch_size,
        shuffle = True,
        num_workers = 4,
    )
    d_numerical, categories = train_data.d_numerical, train_data.categories
    
    val_data = TabDiffDataset(dataname, data_dir, info, y_only=args.y_only, isTrain=False, dequant_dist=raw_config['data']['dequant_dist'], int_dequant_factor=raw_config['data']['int_dequant_factor'])

    ## Load Metrics
    real_data_path = f'synthetic/{dataname}/real.csv'
    test_data_path = f'synthetic/{dataname}/test.csv'
    val_data_path = f'synthetic/{dataname}/val.csv'
    if not os.path.exists(val_data_path):
        print(f"{args.dataname} does not have its validation set. During MLE evaluation, a validation set will be splitted from the training set!")
        val_data_path = None
    if args.mode == 'train':
        metric_list = ["density"]
    else:
        if is_dcr:
            metric_list = ["dcr"]
        else:
            metric_list = [
                "density", 
                "mle", 
                "c2st",
                "ordinal",
            ]
    metrics = TabMetrics(real_data_path, test_data_path, val_data_path, info, device, metric_list=metric_list)
    
    ## Load the module and models
    raw_config['unimodmlp_params']['d_numerical'] = d_numerical
    raw_config['unimodmlp_params']['categories'] = (categories+1).tolist()  # add one for the mask category
    if args.y_only:
        raw_config['unimodmlp_params']['use_mlp'] = False     # drop the mlp when training the unconditional model
        raw_config['unimodmlp_params']['dim_t'] = 128   #reduce the size of the mlp
        main_model_path = args.ckpt_path
        if main_model_path is None:
            main_model_parent_path = f"{curr_dir}/ckpt/{dataname}/{exp_name.replace('_y_only', '')}"
            main_model_path_arr = glob.glob(f"{main_model_parent_path}/best_ema_model*")
            assert main_model_path_arr, f"Cannot not infer the main model's ckpt_path from {main_model_parent_path}, please make sure that you first train a main model before training the y_only model!"
            main_model_path = main_model_path_arr[0]
        main_model_configs = pickle.load(open(os.path.join(os.path.dirname(main_model_path), 'config.pkl'), 'rb'))
        if main_model_configs['diffusion_params']['scheduler'] == "power_mean_per_column": # if learnable schedule is enabled in the main model, we need to infer noise params of the target column from the main model ckpt and train the y_only model with those params
            from tabdiff.models.noise_schedule import PowerMeanNoise_PerColumn, LogLinearNoise_PerColumn
            if info['task_type'] == 'regression':
                noise_schedule = PowerMeanNoise_PerColumn(
                    num_numerical=main_model_configs['unimodmlp_params']['d_numerical'], 
                    **main_model_configs['diffusion_params']['noise_schedule_params']
                )
                raw_config['diffusion_params']['noise_schedule_params']['rho'] = noise_schedule.rho()[0].item()    # the target col is placed at the first position
            else:
                noise_schedule = LogLinearNoise_PerColumn(
                    num_categories=len(main_model_configs['unimodmlp_params']['categories']), 
                    **main_model_configs['diffusion_params']['noise_schedule_params']
                )
                raw_config['diffusion_params']['noise_schedule_params']['k'] = noise_schedule.k()[0].item()    # the target col is placed at the first position
            
    backbone = UniModMLP(
        **raw_config['unimodmlp_params']
    )
    model = Model(backbone, **raw_config['diffusion_params']['edm_params'])
    model.to(device)
    
    ## Create and load y_only_model for imputation
    y_only_model = None
    if args.impute:
        y_only_model_path = args.y_only_model_path
        if y_only_model_path is None:
            y_only_model_parent_path = f"{curr_dir}/ckpt/{dataname}/{exp_name}_y_only"
            y_only_model_path_arr = glob.glob(f"{y_only_model_parent_path}/best_ema_model*")
            assert y_only_model_path_arr, f"Cannot not infer y_only model's ckpt_path from {y_only_model_parent_path}, please make sure that you first train a y_only model before testing imputation!"
            y_only_model_path = y_only_model_path_arr[0]
        y_only_model_config_path = os.path.join(os.path.dirname(y_only_model_path), 'config.pkl')
        with open(y_only_model_config_path, 'rb') as f:
                y_only_model_config = pickle.load(f)
        y_only_model = UniModMLP(
            **y_only_model_config['unimodmlp_params']
        )
        y_only_model = Model(y_only_model, **y_only_model_config['diffusion_params']['edm_params'])
        y_only_model.to(device)
        # load weights
        state_dicts = torch.load(y_only_model_path, map_location=device)
        y_only_model.load_state_dict(state_dicts['denoise_fn'])

    if not args.y_only and not args.non_learnable_schedule:
        raw_config['diffusion_params']['scheduler'] = 'power_mean_per_column'
        raw_config['diffusion_params']['cat_scheduler'] = 'log_linear_per_column'
    diffusion = UnifiedCtimeDiffusion(
        num_classes=categories,
        num_numerical_features=d_numerical,
        denoise_fn=model,
        y_only_model=y_only_model,
        **raw_config['diffusion_params'],
        device=device,
    )
    num_params = sum(p.numel() for p in diffusion.parameters())
    print("The number of parameters = ", num_params)
    diffusion.to(device)
    diffusion.train()

    ## Print the configs
    printed_configs = json.dumps(raw_config, default=lambda x: int(x) if isinstance(x, np.int64) else x, indent=4)
    print(f"The config of the current run is : \n {printed_configs}")
    
    ## Enable Wandb
    project_name = f"tabdiff_{dataname}"
    raw_config['project_name'] = project_name
    logger = wandb.init(
        project=raw_config['project_name'], 
        name=exp_name,
        config=raw_config,
        mode='disabled' if args.debug or args.no_wandb else 'online',
    )

    ## Load Trainer
    sample_batch_size = raw_config['sample']['batch_size']
    trainer = Trainer(
        diffusion,
        train_loader,
        train_data,
        val_data,
        metrics,
        logger,
        **raw_config['train']['main'],
        sample_batch_size=sample_batch_size,
        num_samples_to_generate=num_samples_to_generate,
        model_save_path=raw_config['model_save_path'],
        result_save_path=raw_config['result_save_path'],
        device=device,
        ckpt_path=ckpt_path,
        y_only=args.y_only
    )
    if args.mode == 'test':
        if args.report:
            if  is_dcr:
                trainer.report_test_dcr(args.num_runs)
            else:
                trainer.report_test(args.num_runs)
        elif args.impute:
            imputed_sample_save_dir = f"impute/{dataname}/{exp_name}"
            trainer.test_impute(
                args.trial_start, args.trial_size, 
                args.resample_rounds, 
                args.impute_condition, 
                imputed_sample_save_dir,
                args.w_num,
                args.w_cat,
            )
        else:
            trainer.test()
    else:
        ## Save config
        config_save_path = raw_config['model_save_path']
        with open (os.path.join(config_save_path, 'config.pkl'), 'wb') as f:
            pickle.dump(raw_config, f)
        trainer.run_loop()



if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Training of TabDiff')

    parser.add_argument('--dataname', type=str, default='adult', help='Name of dataset.')
    parser.add_argument('--gpu', type=int, default=0, help='GPU index.')
    parser.add_argument('--check_val_every_step', type=int, default=None, help='Run routine checkpoint/evaluation every N optimizer steps instead of every check_val_every epochs')
    parser.add_argument('--lr_scheduler', type=str, default=None, choices=['reduce_lr_on_plateau', 'anneal', 'fixed'], help='Override the training LR scheduler')
    parser.add_argument('--reduce_lr_patience', type=int, default=None, help='Override ReduceLROnPlateau patience in epochs')
    parser.add_argument('--ordinal', action='store_true', help='Enable ordinal-aware categorical CDF loss for columns declared in data info')
    parser.add_argument('--ordinal_cdf_only', action='store_true', help='For ordinal categorical columns, replace the absorbed categorical loss with the ordinal CDF loss')
    parser.add_argument('--ordinal_loss_type', type=str, default='cdf', choices=['cdf', 'emd', 'soft_ce', 'expected_rank', 'soft_ce_rank'], help='Ordinal-aware loss type for ordinal categorical columns')
    parser.add_argument('--ordinal_loss_weight', type=float, default=0.1, help='Weight for the ordinal-aware categorical CDF loss')
    parser.add_argument('--ordinal_soft_label_tau', type=float, default=1.0, help='Temperature for distance-aware ordinal soft labels')
    parser.add_argument('--ordinal_rank_loss_weight', type=float, default=0.1, help='Auxiliary expected-rank loss weight when using soft_ce_rank')
    parser.add_argument('--ordinal_uniform_noise', action='store_true', help='Use uniform categorical diffusion for ordinal columns instead of mask corruption')
    parser.add_argument('--ordinal_uniform_loss_type', type=str, default='replacement_weighted', choices=['replacement_weighted', 'full_ce', 'noise_weighted_full_ce'], help='Training loss for ordinal columns using uniform diffusion')
    parser.add_argument('--ordinal_rank_noise', action='store_true', help='Use rank-distance categorical diffusion for ordinal columns instead of mask corruption')
    parser.add_argument('--ordinal_gaussian_noise', action='store_true', help='Use entropy-calibrated Gaussian-neighbor categorical diffusion for ordinal columns')
    parser.add_argument('--ordinal_gaussian_tau', type=float, default=0.25, help='Rank-space Gaussian kernel width for ordinal Gaussian-neighbor diffusion')
    parser.add_argument('--ordinal_gaussian_v2_noise', action='store_true', help='Use entropy-calibrated Gaussian heat-kernel diffusion for ordinal columns')
    parser.add_argument('--ordinal_gaussian_v2_tau', type=float, default=1.0, help='Gaussian V2 kernel width measured in ordinal levels')
    parser.add_argument('--ordinal_gaussian_v2_kernel', type=str, default='gaussian', choices=['gaussian', 'nearest_neighbor', 'laplace'], help='Base jump kernel for ordinal heat diffusion')
    parser.add_argument('--ordinal_rank_noise_weight', type=float, default=1.0, help='Clean-label CE weight for ordinal rank-noise columns')
    parser.add_argument('--ordinal_rank_kernel_scale', type=float, default=1.0, help='Scale factor for ordinal rank-distance kernel sigma in training and sampling')
    parser.add_argument('--ordinal_rank_sampling_noise_multiplier', type=float, default=1.0, help='Multiplier for sampling-time incremental rank noise on ordinal rank-noise columns')
    parser.add_argument('--ordinal_rank_sampling_churn_multiplier', type=float, default=1.0, help='Multiplier for the sampling-time ordinal rank-noise sigma_hat churn')
    parser.add_argument('--ordinal_rank_sampling_churn_mode', type=str, default='time', choices=['time', 'multiplicative'], help='How to construct sampling-time ordinal rank-noise churn')
    parser.add_argument('--ordinal_rank_sampling_sigma_floor', type=float, default=0.0, help='Minimum sigma_cur used by multiplicative ordinal rank-noise churn')
    parser.add_argument('--cat_sampling_method', type=str, default='mdlm', choices=['mdlm', 'dfm', 'heat_dfm'], help='Categorical sampler: MDLM, endpoint-path DFM ablation, or heat-path DFM')
    parser.add_argument('--num_timesteps', type=int, default=None, help='Override the number of sampling time steps')
    parser.add_argument('--noise_injection', action='store_true', help='Enable sampling-time Gaussian noise injection and categorical remasking')
    parser.add_argument('--noise_injection_sigma_multiplier', type=float, default=1.0, help='Noise-injection multiplier; heat_dfm applies it to the adjacent lambda step')

    args = parser.parse_args()

    # check cuda
    if args.gpu != -1 and torch.cuda.is_available():
        args.device = f'cuda:{args.gpu}'
    else:
        args.device = 'cpu'
