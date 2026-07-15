import torch
from tabdiff.main import main as tabdiff_main
import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Training of TabDiff')

    # General configs
    parser.add_argument('--dataname', type=str, default='adult', help='Name dataset, one of those in data/ dir')
    parser.add_argument('--mode', type=str, default='train', help='train or test')
    parser.add_argument('--method', type=str, default='tabdiff', help='Currently we only release our model TabDiff. Baselines will be released soon.')
    parser.add_argument('--gpu', type=int, default=0, help='GPU index')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--no_wandb', action='store_true', help='disable wandb')
    parser.add_argument('--exp_name', type=str, default=None, help='Experiment name, used to name log directories and the wandb run name')
    parser.add_argument('--deterministic', action='store_true', help='Whether to make the entire process deterministic, i.e., fix global random seeds')
    parser.add_argument('--check_val_every_step', type=int, default=None, help='Run routine checkpoint/evaluation every N optimizer steps instead of every check_val_every epochs')
    parser.add_argument('--lr_scheduler', type=str, default=None, choices=['reduce_lr_on_plateau', 'anneal', 'fixed'], help='Override the training LR scheduler')
    parser.add_argument('--reduce_lr_patience', type=int, default=None, help='Override ReduceLROnPlateau patience in epochs')
    
    # Configs for tabdiff
    parser.add_argument('--y_only', action='store_true', help='Train guidance model that only model the target column')
    parser.add_argument('--non_learnable_schedule', action='store_true', help='disable learnable noise schedule')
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
    
    # Configs for testing tabdiff
    parser.add_argument('--num_samples_to_generate', type=int, default=None, help='Number of samples to be generated while testing')
    parser.add_argument('--ckpt_path', type=str, default=None, help='Path to the model checkpoint to be tested')
    parser.add_argument('--report', action='store_true', help="Report testing mode: this mode sequentially runs <num_runs> test runs and report the avg and std")
    parser.add_argument('--num_runs', type=int, default=20, help="Number of runs to be averaged in the report testing mode")
    
    # Configs for imputation
    parser.add_argument('--impute', action='store_true')
    parser.add_argument('--trial_start', type=int, default=0)
    parser.add_argument('--trial_size', type=int, default=50)
    parser.add_argument('--resample_rounds', type=int, default=1)
    parser.add_argument('--impute_condition', type=str, default="x_t")
    parser.add_argument('--y_only_model_path', type=str, default=None, help="Path to the y_only model checkpoint that will be used as the unconditional guidance model")
    parser.add_argument('--w_num', type=float, default=0.6)
    parser.add_argument('--w_cat', type=float, default=0.6)

    args = parser.parse_args()

    # check cuda
    if args.gpu != -1 and torch.cuda.is_available():
        args.device = f'cuda:{args.gpu}'
    else:
        args.device = 'cpu'
    
    tabdiff_main(args)
