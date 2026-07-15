import torch.nn.functional as F
import torch
import math
import numpy as np
from tabdiff.models.noise_schedule import *
from tqdm import tqdm
from itertools import chain

"""
“Our implementation of the continuous-time masked diffusion is inspired by https://arxiv.org/abs/2406.07524's implementation at [https://github.com/kuleshov-group/mdlm], with modifications to support data distributions that include categorical dimensions of different sizes.”
"""

S_churn= 1
S_min=0
S_max=float('inf')
S_noise=1

class UnifiedCtimeDiffusion(torch.nn.Module):
    def __init__(
            self,
            num_classes: np.array,
            num_numerical_features: int,
            denoise_fn,
            y_only_model,
            num_timesteps=1000,
            scheduler='power_mean',
            cat_scheduler='log_linear',
            noise_dist='uniform',
            edm_params={},
            noise_dist_params={},
            noise_schedule_params={},
            sampler_params={},
            ordinal_col_idx_wrt_cat=None,
            ordinal_cdf_only=False,
            ordinal_loss_type='cdf',
            ordinal_loss_weight=0.1,
            ordinal_soft_label_tau=1.0,
            ordinal_rank_loss_weight=0.1,
            ordinal_uniform_noise=False,
            ordinal_uniform_loss_type='replacement_weighted',
            ordinal_rank_noise=False,
            ordinal_gaussian_noise=False,
            ordinal_gaussian_tau=0.25,
            ordinal_gaussian_v2_noise=False,
            ordinal_gaussian_v2_tau=1.0,
            ordinal_gaussian_v2_kernel='gaussian',
            ordinal_rank_noise_weight=1.0,
            ordinal_rank_kernel_scale=1.0,
            cat_sampling_method='mdlm',
            device=torch.device('cpu'),
            **kwargs
        ):

        super(UnifiedCtimeDiffusion, self).__init__()

        self.num_numerical_features = num_numerical_features
        self.num_classes = num_classes # it as a vector [K1, K2, ..., Km]
        self.num_classes_expanded = torch.from_numpy(
            np.concatenate([num_classes[i].repeat(num_classes[i]) for i in range(len(num_classes))])
        ).to(device) if len(num_classes)>0 else torch.tensor([]).to(device).int()
        self.mask_index = torch.tensor(self.num_classes).long().to(device)
        self.neg_infinity = -1000000.0 
        self.num_classes_w_mask = tuple(self.num_classes + 1)

        offsets = np.cumsum(self.num_classes)
        offsets = np.append([0], offsets)
        self.slices_for_classes = []
        for i in range(1, len(offsets)):
            self.slices_for_classes.append(np.arange(offsets[i - 1], offsets[i]))
        self.offsets = torch.from_numpy(offsets).to(device)
        
        offsets = np.cumsum(self.num_classes) + np.arange(1, len(self.num_classes)+1)
        offsets = np.append([0], offsets)
        self.slices_for_classes_with_mask = []
        for i in range(1, len(offsets)):
            self.slices_for_classes_with_mask.append(np.arange(offsets[i - 1], offsets[i]))

        self._denoise_fn = denoise_fn
        self.y_only_model = y_only_model
        self.num_timesteps = num_timesteps
        self.scheduler = scheduler
        self.cat_scheduler = cat_scheduler
        self.noise_dist = noise_dist
        self.edm_params = edm_params
        self.noise_dist_params = noise_dist_params
        self.sampler_params = sampler_params
        self.ordinal_col_idx_wrt_cat = [
            int(i) for i in (ordinal_col_idx_wrt_cat or [])
            if int(i) >= 0
        ]
        self.ordinal_cdf_only = ordinal_cdf_only
        if ordinal_loss_type not in ['cdf', 'emd', 'soft_ce', 'expected_rank', 'soft_ce_rank']:
            raise ValueError(f"Unknown ordinal loss type: {ordinal_loss_type}")
        self.ordinal_loss_type = ordinal_loss_type
        self.ordinal_loss_weight = ordinal_loss_weight
        self.ordinal_soft_label_tau = ordinal_soft_label_tau
        self.ordinal_rank_loss_weight = ordinal_rank_loss_weight
        self.ordinal_uniform_noise = bool(ordinal_uniform_noise)
        self.ordinal_uniform_loss_type = ordinal_uniform_loss_type
        if self.ordinal_uniform_loss_type not in {
            'replacement_weighted',
            'full_ce',
            'noise_weighted_full_ce',
        }:
            raise ValueError(
                f"Unsupported ordinal uniform loss type: {self.ordinal_uniform_loss_type}"
            )
        self.ordinal_rank_noise = bool(ordinal_rank_noise)
        self.ordinal_gaussian_noise = bool(ordinal_gaussian_noise)
        self.ordinal_gaussian_tau = max(float(ordinal_gaussian_tau), 1e-6)
        self.ordinal_gaussian_v2_noise = bool(ordinal_gaussian_v2_noise)
        self.ordinal_gaussian_v2_tau = max(float(ordinal_gaussian_v2_tau), 1e-3)
        if ordinal_gaussian_v2_kernel not in {'gaussian', 'nearest_neighbor', 'laplace'}:
            raise ValueError(
                f"Unsupported ordinal heat-kernel type: {ordinal_gaussian_v2_kernel}"
            )
        self.ordinal_gaussian_v2_kernel = ordinal_gaussian_v2_kernel
        self._ordinal_gaussian_v2_cache = {}
        self.ordinal_rank_noise_weight = ordinal_rank_noise_weight
        self.ordinal_rank_kernel_scale = max(float(ordinal_rank_kernel_scale), 1e-8)
        if cat_sampling_method not in ['mdlm', 'dfm', 'heat_dfm']:
            raise ValueError(f"Unknown categorical sampling method: {cat_sampling_method}")
        if cat_sampling_method == 'heat_dfm' and not self.ordinal_gaussian_v2_noise:
            raise ValueError("heat_dfm requires ordinal_gaussian_v2_noise")
        self.cat_sampling_method = cat_sampling_method
        if self.num_numerical_features == 0:
            self.sampler_params['stochastic_sampler'] = False
            self.sampler_params['second_order_correction'] = False
        
        self.w_num = 0.0
        self.w_cat = 0.0
        self.num_mask_idx = []
        self.cat_mask_idx = []
        
        self.device = device
        
        if self.scheduler == 'power_mean':
            self.num_schedule = PowerMeanNoise(**noise_schedule_params)
        elif self.scheduler == 'power_mean_per_column':
            self.num_schedule = PowerMeanNoise_PerColumn(num_numerical = num_numerical_features, **noise_schedule_params)
        else:
            raise NotImplementedError(f"The noise schedule--{self.scheduler}-- is not implemented for contiuous data at CTIME ")
        
        if self.cat_scheduler == 'log_linear':
            self.cat_schedule = LogLinearNoise(**noise_schedule_params)
        elif self.cat_scheduler == 'log_linear_per_column':
            self.cat_schedule = LogLinearNoise_PerColumn(num_categories = len(num_classes), **noise_schedule_params)
        else:
            raise NotImplementedError(f"The noise schedule--{self.cat_scheduler}-- is not implemented for discrete data at CTIME ")

        # Uniform ordinal V1 intentionally uses the simple linear information
        # path alpha(t) ~= 1-t. Hard categorical corruption cannot propagate a
        # useful gradient into k_raw, so make that fixed schedule explicit.
        if hasattr(self.cat_schedule, 'set_fixed_k'):
            fixed_linear_cols = self._ordinal_uniform_noise_cols() + self._ordinal_gaussian_v2_noise_cols()
            if fixed_linear_cols:
                self.cat_schedule.set_fixed_k(fixed_linear_cols, value=1.0)

    def mixed_loss(self, x):
        b = x.shape[0]
        device = x.device

        x_num = x[:, :self.num_numerical_features]
        x_cat = x[:, self.num_numerical_features:].long()
        # Sample noise level
        if self.noise_dist == "uniform_t":
            t = torch.rand(b, device=device, dtype=x_num.dtype)
            t = t[:, None]
            sigma_num = self.num_schedule.total_noise(t)
            sigma_cat = self.cat_schedule.total_noise(t)
            dsigma_cat = self.cat_schedule.rate_noise(t)
        else:
            sigma_num = self.sample_ctime_noise(x)       
            t = self.num_schedule.inverse_to_t(sigma_num)
            while torch.any((t < 0) + (t > 1)):     
                # restrict t to [0,1]
                # this iterative approach is equivalent to sampling from a truncated version of the orignal noise distribution
                invalid_idx = ((t < 0) + (t > 1)).nonzero().squeeze(-1)
                sigma_num[invalid_idx] = self.sample_ctime_noise(x[:len(invalid_idx)])
                t = self.num_schedule.inverse_to_t(sigma_num)
            assert not torch.any((t < 0) + (t > 1))
            sigma_cat = self.cat_schedule.total_noise(t)
        # Convert sigma_cat to the corresponding alpha and move_chance
        alpha = torch.exp(-sigma_cat)
        move_chance = -torch.expm1(-sigma_cat)      # torch.expm1 gives better numertical stability
            
        # Continuous forward diff
        x_num_t = x_num
        if x_num.shape[1] > 0:
            noise = torch.randn_like(x_num)
            x_num_t = x_num + noise * sigma_num
        
        # Discrete forward diff
        x_cat_t = x_cat
        x_cat_t_soft = x_cat # in the case where x_cat is empty, x_cat_t_soft will have the same shape as x_cat
        rank_noise_cols = self._ordinal_rank_noise_cols()
        uniform_noise_cols = self._ordinal_uniform_noise_cols()
        gaussian_noise_cols = self._ordinal_gaussian_noise_cols()
        gaussian_v2_noise_cols = self._ordinal_gaussian_v2_noise_cols()
        uniform_replace_mask = None
        free_noise_cols = sorted(set(
            rank_noise_cols + uniform_noise_cols + gaussian_noise_cols + gaussian_v2_noise_cols
        ))
        if x_cat.shape[1] > 0:
            is_learnable = self.cat_scheduler == 'log_linear_per_column'
            strategy = 'soft'if is_learnable else 'hard'
            x_cat_t, x_cat_t_soft = self.q_xt(x_cat, move_chance, strategy=strategy)
            if rank_noise_cols:
                x_cat_t = self._ordinal_rank_corrupt(x_cat, x_cat_t, sigma_cat, rank_noise_cols)
                x_cat_t_soft = self._replace_soft_columns_with_one_hot(x_cat_t_soft, x_cat_t, rank_noise_cols)
            if uniform_noise_cols:
                x_cat_t, uniform_replace_mask = self._ordinal_uniform_corrupt(
                    x_cat,
                    x_cat_t,
                    sigma_cat,
                    uniform_noise_cols,
                    return_replace_mask=True,
                )
                x_cat_t_soft = self._replace_soft_columns_with_one_hot(x_cat_t_soft, x_cat_t, uniform_noise_cols)
            if gaussian_noise_cols:
                x_cat_t = self._ordinal_gaussian_corrupt(x_cat, x_cat_t, sigma_cat, gaussian_noise_cols)
                x_cat_t_soft = self._replace_soft_columns_with_one_hot(x_cat_t_soft, x_cat_t, gaussian_noise_cols)
            if gaussian_v2_noise_cols:
                x_cat_t = self._ordinal_gaussian_v2_corrupt(
                    x_cat, x_cat_t, sigma_cat, gaussian_v2_noise_cols
                )
                x_cat_t_soft = self._replace_soft_columns_with_one_hot(
                    x_cat_t_soft, x_cat_t, gaussian_v2_noise_cols
                )

        # Predict orignal data (distribution)
        model_out_num, model_out_cat = self._denoise_fn(   
            x_num_t, x_cat_t_soft,
            t.squeeze(), sigma=sigma_num
        )

        d_loss = torch.zeros((1,)).float()
        c_loss = torch.zeros((1,)).float()

        if x_num.shape[1] > 0:
            c_loss = self._edm_loss(model_out_num, x_num, sigma_num)
        if x_cat.shape[1] > 0:
            logits = self._subs_parameterization(model_out_cat, x_cat_t, free_col_idx=free_noise_cols)    # log normalized probabilities, with the entry mask category being set to -inf
            d_loss = self._absorbed_closs(logits, x_cat, sigma_cat, dsigma_cat)
            if rank_noise_cols or uniform_noise_cols or gaussian_noise_cols or gaussian_v2_noise_cols:
                d_loss = d_loss.clone()
                d_loss[:, free_noise_cols] = 0
                if rank_noise_cols:
                    d_loss[:, rank_noise_cols] = (
                        self.ordinal_rank_noise_weight
                        * self._ordinal_clean_ce_loss_per_column(logits, x_cat, rank_noise_cols)
                    )
                if uniform_noise_cols:
                    d_loss[:, uniform_noise_cols] = self._ordinal_uniform_ce_loss(
                        logits,
                        x_cat,
                        sigma_cat,
                        dsigma_cat,
                        uniform_replace_mask,
                        uniform_noise_cols,
                    )
                if gaussian_noise_cols:
                    d_loss[:, gaussian_noise_cols] = self._ordinal_clean_ce_loss_per_column(
                        logits,
                        x_cat,
                        gaussian_noise_cols,
                    )
                if gaussian_v2_noise_cols:
                    d_loss[:, gaussian_v2_noise_cols] = self._ordinal_clean_ce_loss_per_column(
                        logits,
                        x_cat,
                        gaussian_v2_noise_cols,
                    )
            elif self.ordinal_col_idx_wrt_cat and self.ordinal_loss_weight > 0:
                if self.ordinal_cdf_only:
                    ordinal_idx = [j for j in self.ordinal_col_idx_wrt_cat if j < d_loss.shape[1]]
                    if ordinal_idx:
                        d_loss = d_loss.clone()
                        d_loss[:, ordinal_idx] = 0
                d_loss = d_loss + self.ordinal_loss_weight * self._ordinal_loss(logits, x_cat, x_cat_t)
            
        return d_loss.mean(), c_loss.mean()

    @torch.no_grad()
    def sample(self, num_samples):
        b = num_samples
        device = self.device
        dtype = torch.float32
        
        # Create the chain of t
        t = self._sampling_time_grid(dtype, device)
        t = t[:, None]
        
        # Compute the chains of sigma
        sigma_num_cur = self.num_schedule.total_noise(t)
        sigma_cat_cur = self.cat_schedule.total_noise(t)
        sigma_num_next = torch.zeros_like(sigma_num_cur)
        sigma_num_next[1:] = sigma_num_cur[0:-1]
        sigma_cat_next = torch.zeros_like(sigma_cat_cur)
        sigma_cat_next[1:] = sigma_cat_cur[0:-1]
        
        sigma_num_hat, sigma_cat_hat, t_hat = self._prepare_sigma_hat(
            t, sigma_num_cur, sigma_cat_cur, sigma_cat_next
        )
                
        # Sample priors for the continuous dimensions
        z_norm = torch.randn((b, self.num_numerical_features), device=device) * sigma_num_cur[-1] 
            
        # Sample priors for the discrete dimensions
        has_cat = len(self.num_classes) > 0
        z_cat = torch.zeros((b, 0), device=device).float()      # the default values for categorical sample if the dataset has no categorical entry
        if has_cat:
            z_cat = self._sample_mixed_prior(
                b,
                len(self.num_classes),
            )
        
        pbar = tqdm(reversed(range(0, self.num_timesteps)), total=self.num_timesteps)
        pbar.set_description(f"Sampling Progress")
        for i in pbar:                  
            z_norm, z_cat, q_xs = self.edm_update(
                z_norm, z_cat, i, 
                t[i], t[i-1] if i > 0 else None, t_hat[i],
                sigma_num_cur[i], sigma_num_next[i], sigma_num_hat[i], 
                sigma_cat_cur[i], sigma_cat_next[i], sigma_cat_hat[i],
            )
        
        if has_cat and self.cat_sampling_method == 'dfm' and torch.any(z_cat >= self.mask_index):
            z_cat = self._fill_remaining_masks(z_norm, z_cat)
        assert torch.all(z_cat < self.mask_index)
        sample = torch.cat([z_norm, z_cat], dim=1).cpu()
        return sample
    
    def sample_all(self, num_samples, batch_size, keep_nan_samples=False):        
        b = batch_size

        all_samples = []
        num_generated = 0
        while num_generated < num_samples:
            print(f"Samples left to generate: {num_samples-num_generated}")
            sample = self.sample(b)
            mask_nan = torch.any(sample.isnan(), dim=1)
            if keep_nan_samples:
                # If the sample instances that contains Nan are decided to be kept, the row with Nan will be foreced to all zeros
                sample = sample * (~mask_nan)[:, None]
            else:
                # Otherwise the instances with Nan will be eliminated
                sample = sample[~mask_nan]

            all_samples.append(sample)
            num_generated += sample.shape[0]

        x_gen = torch.cat(all_samples, dim=0)[:num_samples]

        return x_gen

    def _prepare_sigma_hat(self, t, sigma_num_cur, sigma_cat_cur, sigma_cat_next=None):
        sigma_num_hat = sigma_num_cur
        t_hat = t
        cat_noise_multiplier = 1.0

        # Prepare sigma_hat for stochastic sampling mode.
        if self.sampler_params['stochastic_sampler']:
            gamma = min(S_churn / self.num_timesteps, np.sqrt(2) - 1) * (S_min <= sigma_num_cur) * (sigma_num_cur <= S_max)
            sigma_num_hat = sigma_num_cur + gamma * sigma_num_cur
            t_hat = self.num_schedule.inverse_to_t(sigma_num_hat)
            t_hat = torch.min(t_hat, dim=-1, keepdim=True).values    # take the samllest t_hat induced by sigma_num
            zero_gamma = (gamma==0).any()
            t_hat[zero_gamma] = t[zero_gamma]
            out_of_bound = (t_hat > 1).squeeze()
            sigma_num_hat[out_of_bound] = sigma_num_cur[out_of_bound]
            t_hat[out_of_bound] = t[out_of_bound]

        if self.sampler_params.get('noise_injection', False):
            multiplier = float(self.sampler_params.get('noise_injection_sigma_multiplier', 1.0))
            cat_noise_multiplier = multiplier
            if multiplier > 1.0 and sigma_num_cur.shape[-1] > 0:
                injected_sigma = sigma_num_cur * multiplier
                sigma_num_hat = torch.maximum(sigma_num_hat, injected_sigma)
                t_hat = self.num_schedule.inverse_to_t(sigma_num_hat)
                t_hat = torch.min(t_hat, dim=-1, keepdim=True).values
                out_of_bound = (t_hat > 1).squeeze()
                sigma_num_hat[out_of_bound] = sigma_num_cur[out_of_bound]
                t_hat[out_of_bound] = t[out_of_bound]

        sigma_cat_hat = self.cat_schedule.total_noise(t_hat)
        if (
            cat_noise_multiplier > 1.0
            and self.cat_sampling_method == 'heat_dfm'
            and self.ordinal_gaussian_v2_noise
        ):
            cols = self._ordinal_gaussian_v2_noise_cols()
            reference_k = max(int(self.num_classes[j]) for j in cols)
            reference_col = cols[0]
            sigma_ref_cur = sigma_cat_cur[:, reference_col]
            if sigma_cat_next is None:
                sigma_ref_next = torch.zeros_like(sigma_ref_cur)
                sigma_ref_next[1:] = sigma_ref_cur[:-1]
            else:
                sigma_ref_next = sigma_cat_next[:, reference_col]
            lambda_cur = self._ordinal_gaussian_v2_lambda_from_sigma(
                reference_k, sigma_ref_cur
            )
            lambda_next = self._ordinal_gaussian_v2_lambda_from_sigma(
                reference_k, sigma_ref_next
            )
            lambda_hat = lambda_cur + (cat_noise_multiplier - 1) * (
                lambda_cur - lambda_next
            ).clamp_min(0)
            lambda_hat = torch.minimum(lambda_hat, lambda_cur[-1])
            eta_hat = self._ordinal_gaussian_v2_eta_from_lambda(
                reference_k, lambda_hat, t.device, t.dtype
            )
            eps_max = getattr(self.cat_schedule, 'eps_max', 1e-3)
            eps_min = getattr(self.cat_schedule, 'eps_min', 1e-5)
            t_cat_hat = (
                (eta_hat - eps_min) / (1 - eps_max - eps_min)
            ).clamp(0, 1)[:, None]
            sigma_cat_hat = torch.maximum(
                sigma_cat_hat, self.cat_schedule.total_noise(t_cat_hat)
            )
            t_hat = torch.maximum(t_hat, t_cat_hat)
        elif cat_noise_multiplier > 1.0 and (
            self.ordinal_rank_noise
            or self.ordinal_uniform_noise
            or self.ordinal_gaussian_noise
            or self.ordinal_gaussian_v2_noise
        ):
            injected_sigma_cat = sigma_cat_cur * cat_noise_multiplier
            t_cat_hat = self._cat_inverse_to_t(injected_sigma_cat).to(t_hat.device)
            t_cat_hat = torch.clamp(t_cat_hat, min=0.0, max=1.0)
            sigma_cat_hat = torch.maximum(sigma_cat_hat, self.cat_schedule.total_noise(t_cat_hat))
            t_hat = torch.maximum(t_hat, t_cat_hat)
        ordinal_rank_sampling_multiplier = float(
            self.sampler_params.get('ordinal_rank_sampling_noise_multiplier', 1.0)
        )
        ordinal_rank_churn_multiplier = float(
            self.sampler_params.get('ordinal_rank_sampling_churn_multiplier', 1.0)
        )
        ordinal_rank_churn_mode = self.sampler_params.get('ordinal_rank_sampling_churn_mode', 'time')
        if (
            self.ordinal_rank_noise
            and ordinal_rank_sampling_multiplier > 0
            and ordinal_rank_churn_multiplier > 0
            and ordinal_rank_churn_mode == 'time'
        ):
            gamma = min(S_churn / self.num_timesteps, np.sqrt(2) - 1) * ordinal_rank_churn_multiplier
            t_cat_hat = torch.clamp(t + gamma * (1 - t), max=1.0)
            sigma_cat_hat = torch.maximum(sigma_cat_hat, self.cat_schedule.total_noise(t_cat_hat))
            t_hat = torch.maximum(t_hat, t_cat_hat)
        return sigma_num_hat, sigma_cat_hat, t_hat

    def _cat_inverse_to_t(self, sigma_cat):
        eps_max = getattr(self.cat_schedule, 'eps_max', 1e-3)
        eps_min = getattr(self.cat_schedule, 'eps_min', 1e-5)
        denom = 1 - eps_max - eps_min
        noisy_prob = 1 - torch.exp(-sigma_cat)
        base = ((noisy_prob - eps_min) / denom).clamp(0.0, 1.0)

        if hasattr(self.cat_schedule, 'k'):
            k = self.cat_schedule.k().to(device=sigma_cat.device, dtype=sigma_cat.dtype)
            t_per_col = base.pow(1 / k)
            if t_per_col.ndim == 1:
                return t_per_col.max().reshape(1, 1)
            return t_per_col.max(dim=-1, keepdim=True).values

        return torch.zeros_like(sigma_cat[..., :1])

    def _sampling_time_grid(self, dtype, device):
        """Sampling grid, uniform in heat time for the heat-DFM sampler."""
        linear_t = torch.linspace(0, 1, self.num_timesteps, dtype=dtype, device=device)
        if self.cat_sampling_method != 'heat_dfm':
            return linear_t

        cols = self._ordinal_gaussian_v2_noise_cols()
        if not cols:
            return linear_t
        reference_k = max(int(self.num_classes[j]) for j in cols)
        endpoint_sigma = self.cat_schedule.total_noise(
            torch.tensor([[0.0], [1.0]], dtype=dtype, device=device)
        )[:, cols[0]]
        endpoint_eta = -torch.expm1(-endpoint_sigma)
        endpoint_lambda = self._ordinal_gaussian_v2_lambda_from_eta(
            reference_k, endpoint_eta, device, dtype
        )
        target_lambda = torch.linspace(
            endpoint_lambda[0].item(),
            endpoint_lambda[1].item(),
            self.num_timesteps,
            dtype=dtype,
            device=device,
        )

        eta = self._ordinal_gaussian_v2_eta_from_lambda(
            reference_k, target_lambda, device, dtype
        )

        eps_max = getattr(self.cat_schedule, 'eps_max', 1e-3)
        eps_min = getattr(self.cat_schedule, 'eps_min', 1e-5)
        t = ((eta - eps_min) / (1 - eps_max - eps_min)).clamp(0, 1)
        t[0] = 0
        t[-1] = 1
        return t

    def _ordinal_gaussian_v2_eta_from_lambda(self, K, lambdas, device, dtype):
        spectral = self._ordinal_gaussian_v2_spectral(K, device, dtype)
        lambda_grid = spectral['lambda_grid']
        eta_grid = spectral['eta_grid']
        lambdas = lambdas.reshape(-1).to(device=device, dtype=dtype)
        lambdas = lambdas.clamp(lambda_grid[0], lambda_grid[-1])
        upper = torch.searchsorted(lambda_grid, lambdas).clamp(1, len(lambda_grid) - 1)
        lower = upper - 1
        fraction = (
            (lambdas - lambda_grid[lower])
            / (lambda_grid[upper] - lambda_grid[lower]).clamp_min(1e-12)
        )
        return eta_grid[lower] + fraction * (eta_grid[upper] - eta_grid[lower])
    
    def q_xt(self, x, move_chance, strategy='hard'):
        """Computes the noisy sample xt.

        Args:
        x: int torch.Tensor with shape (batch_size,
            diffusion_model_input_length), input. 
        move_chance: float torch.Tensor with shape (batch_size, 1).
        """
        if strategy == 'hard':
            move_indices = torch.rand(
            * x.shape, device=x.device) < move_chance
            xt = torch.where(move_indices, self.mask_index, x)
            xt_soft = self.to_one_hot(xt).to(move_chance.dtype)
            return xt, xt_soft
        elif strategy == 'soft':
            bs = x.shape[0]
            xt_soft = torch.zeros(bs, torch.sum(self.mask_index+1), device=x.device)
            xt = torch.zeros_like(x)
            for i in range(len(self.num_classes)):
                slice_i = self.slices_for_classes_with_mask[i]
                # set the bernoulli probabilities, which determines the "coin flip" transition to the mask class
                prob_i = torch.zeros(bs, 2, device=x.device)
                prob_i[:,0] = 1-move_chance[:,i]
                prob_i[:,-1] = move_chance[:,i]
                log_prob_i = torch.log(prob_i)
                # draw soft samples and place them back to the corresponding columns
                soft_sample_i = F.gumbel_softmax(log_prob_i, tau=0.01, hard=True)
                idx = torch.stack((x[:,i]+slice_i[0], torch.ones_like(x[:,i])*slice_i[-1]), dim=-1)
                xt_soft[torch.arange(len(idx)).unsqueeze(1), idx] = soft_sample_i
                # retrieve the hard samples
                xt[:, i] = torch.where(soft_sample_i[:,1] > soft_sample_i[:,0], self.mask_index[i], x[:,i])
            return xt, xt_soft
    
    
    def _subs_parameterization(self, unormalized_prob, xt, free_col_idx=None):
        # log prob at the mask index = - infinity
        unormalized_prob = self.pad(unormalized_prob, self.neg_infinity)
        
        unormalized_prob[:, range(unormalized_prob.shape[1]), self.mask_index] += self.neg_infinity
        
        # Take log softmax on the unnormalized probabilities to the logits
        logits = unormalized_prob - torch.logsumexp(unormalized_prob, dim=-1,
                                        keepdim=True)
        # Apply updates directly in the logits matrix.
        # For the logits of the unmasked tokens, set all values
        # to -infinity except for the indices corresponding to
        # the unmasked tokens.
        free_col_idx = free_col_idx or []
        if free_col_idx:
            free_cols = torch.zeros(xt.shape[1], dtype=torch.bool, device=xt.device)
            free_cols[torch.tensor(free_col_idx, device=xt.device, dtype=torch.long)] = True
            unmasked_indices = (xt != self.mask_index) & (~free_cols[None, :])
        else:
            unmasked_indices = (xt != self.mask_index)    # (bs, K)
        logits[unmasked_indices] = self.neg_infinity 
        logits[unmasked_indices, xt[unmasked_indices]] = 0
        return logits
    
    def pad(self, x, pad_value):
        """
        Converts a concatenated tensor of class probabilities into a padded matrix, 
        where each sub-tensor is padded along the last dimension to match the largest 
        category size (max number of classes).

        Args:
            x (Tensor): The input tensor containing concatenated probabilities for all the categories in x_cat. 
                        [bs, sum(num_classes_w_mask)]
            pad_value (float): The value filled into the dummy entries, which are padded to ensure all sub-tensors have equal size 
                            along the last dimension.

        Returns:
            Tensor: A new tensorwith
                    [bs, len(num_classes_w_mask), max(num_classes_w_mask)), num_categories]
        """
        splited = torch.split(x, self.num_classes_w_mask, dim=-1)
        max_K = max(self.num_classes_w_mask)
        padded_ = [
            torch.cat((
                t, 
                pad_value*torch.ones(*(t.shape[:-1]), max_K-t.shape[-1], dtype=t.dtype, device=t.device)
            ), dim=-1) 
        for t in splited]
        out = torch.stack(padded_, dim=-2)
        return out
    
    def to_one_hot(self, x_cat):
        x_cat_oh = torch.cat(
            [F.one_hot(x_cat[:, i], num_classes=self.num_classes[i]+1,) for i in range(len(self.num_classes))], 
            dim=-1
        )
        return x_cat_oh
    
    def _absorbed_closs(self, model_output, x0, sigma, dsigma):
        """
            alpha: (bs,)
        """
        log_p_theta = torch.gather(
            model_output, -1, x0[:, :, None]
        ).squeeze(-1)
        alpha = torch.exp(-sigma)
        if self.cat_scheduler in ['log_linear_unified', 'log_linear_per_column']:
            elbo_weight = - dsigma / torch.expm1(sigma)
        else:
            elbo_weight = -1/(1-alpha)
        
        loss = elbo_weight * log_p_theta
        return loss

    def _ordinal_cdf_loss(self, logits, x0, xt):
        losses = []
        num_cat = x0.shape[1]
        for j in self.ordinal_col_idx_wrt_cat:
            if j >= num_cat:
                continue
            K = int(self.num_classes[j])
            masked = xt[:, j] == self.mask_index[j]
            if not masked.any():
                continue

            col_probs = logits[:, j, :K].exp()
            y = x0[:, j].long()
            ranks = torch.arange(K, device=x0.device)[None, :]
            cdf_pred = col_probs.cumsum(dim=-1)
            cdf_true = (ranks >= y[:, None]).to(cdf_pred.dtype)
            loss = ((cdf_pred - cdf_true) ** 2).mean(dim=-1)
            losses.append(loss[masked])

        if not losses:
            return torch.zeros((), device=x0.device, dtype=logits.dtype)
        return torch.cat(losses).mean()

    def _ordinal_loss(self, logits, x0, xt):
        if self.ordinal_loss_type in ['cdf', 'emd']:
            return self._ordinal_cdf_loss(logits, x0, xt)
        if self.ordinal_loss_type == 'soft_ce':
            return self._ordinal_soft_ce_loss(logits, x0, xt)
        if self.ordinal_loss_type == 'expected_rank':
            return self._ordinal_expected_rank_loss(logits, x0, xt)
        if self.ordinal_loss_type == 'soft_ce_rank':
            return (
                self._ordinal_soft_ce_loss(logits, x0, xt)
                + self.ordinal_rank_loss_weight * self._ordinal_expected_rank_loss(logits, x0, xt)
            )
        raise ValueError(f"Unknown ordinal loss type: {self.ordinal_loss_type}")

    def _ordinal_soft_ce_loss(self, logits, x0, xt):
        losses = []
        num_cat = x0.shape[1]
        tau = max(float(self.ordinal_soft_label_tau), 1e-6)
        for j in self.ordinal_col_idx_wrt_cat:
            if j >= num_cat:
                continue
            K = int(self.num_classes[j])
            masked = xt[:, j] == self.mask_index[j]
            if not masked.any():
                continue

            y = x0[:, j].long()
            ranks = torch.arange(K, device=x0.device, dtype=logits.dtype)[None, :]
            target = torch.exp(-torch.abs(ranks - y[:, None].to(logits.dtype)) / tau)
            target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            col_log_probs = logits[:, j, :K]
            loss = -(target * col_log_probs).sum(dim=-1)
            losses.append(loss[masked])

        if not losses:
            return torch.zeros((), device=x0.device, dtype=logits.dtype)
        return torch.cat(losses).mean()

    def _ordinal_expected_rank_loss(self, logits, x0, xt):
        losses = []
        num_cat = x0.shape[1]
        for j in self.ordinal_col_idx_wrt_cat:
            if j >= num_cat:
                continue
            K = int(self.num_classes[j])
            masked = xt[:, j] == self.mask_index[j]
            if not masked.any():
                continue

            probs = logits[:, j, :K].exp()
            ranks = torch.arange(K, device=x0.device, dtype=logits.dtype)
            pred_rank = (probs * ranks[None, :]).sum(dim=-1)
            true_rank = x0[:, j].to(logits.dtype)
            loss = ((pred_rank - true_rank) / max(K - 1, 1)) ** 2
            losses.append(loss[masked])

        if not losses:
            return torch.zeros((), device=x0.device, dtype=logits.dtype)
        return torch.cat(losses).mean()

    def _ordinal_rank_noise_cols(self):
        if not self.ordinal_rank_noise:
            return []
        return [
            j for j in self.ordinal_col_idx_wrt_cat
            if 0 <= j < len(self.num_classes)
        ]

    def _ordinal_uniform_noise_cols(self):
        if not self.ordinal_uniform_noise:
            return []
        return [
            j for j in self.ordinal_col_idx_wrt_cat
            if 0 <= j < len(self.num_classes)
        ]

    def _ordinal_gaussian_noise_cols(self):
        if not self.ordinal_gaussian_noise:
            return []
        return [
            j for j in self.ordinal_col_idx_wrt_cat
            if 0 <= j < len(self.num_classes)
        ]

    def _ordinal_gaussian_v2_noise_cols(self):
        if not self.ordinal_gaussian_v2_noise:
            return []
        return [
            j for j in self.ordinal_col_idx_wrt_cat
            if 0 <= j < len(self.num_classes)
        ]

    def _ordinal_rank_kernel_probs(self, K, center, sigma):
        if K <= 1:
            return torch.ones((center.shape[0], K), device=center.device, dtype=sigma.dtype)

        levels = torch.arange(K, device=center.device, dtype=sigma.dtype)
        ranks = levels / (K - 1)
        center_rank = center.to(sigma.dtype) / (K - 1)
        sigma = sigma.reshape(-1).to(sigma.dtype).clamp_min(1e-4)
        logits = -((ranks[None, :] - center_rank[:, None]) ** 2) / (2 * sigma[:, None] ** 2)
        return torch.softmax(logits, dim=-1)

    def _cat_sigma_for_col(self, sigma_cat, j):
        if sigma_cat.ndim == 0:
            return sigma_cat.reshape(1)
        if sigma_cat.ndim == 1:
            if sigma_cat.numel() == len(self.num_classes):
                return sigma_cat[j].reshape(1)
            return sigma_cat.reshape(-1)
        if sigma_cat.shape[1] == 1:
            return sigma_cat[:, 0]
        return sigma_cat[:, j]

    def _ordinal_rank_corrupt(self, x0, xt, sigma_cat, cols):
        xt = xt.clone()
        for j in cols:
            K = int(self.num_classes[j])
            sigma_j = self._cat_sigma_for_col(sigma_cat, j) * self.ordinal_rank_kernel_scale
            probs = self._ordinal_rank_kernel_probs(K, x0[:, j].long(), sigma_j)
            xt[:, j] = self._sample_categorical(probs)
        return xt

    def _ordinal_uniform_probs(self, K, center, sigma):
        sigma = sigma.reshape(-1).to(device=center.device, dtype=torch.float32)
        if sigma.numel() == 1 and center.shape[0] > 1:
            sigma = sigma.repeat(center.shape[0])
        alpha = torch.exp(-sigma).clamp(0.0, 1.0)
        probs = torch.full(
            (center.shape[0], K),
            1.0 / K,
            device=center.device,
            dtype=alpha.dtype,
        )
        probs = probs * (1 - alpha[:, None])
        probs[torch.arange(center.shape[0], device=center.device), center.long()] += alpha
        return probs

    def _ordinal_uniform_corrupt(
        self,
        x0,
        xt,
        sigma_cat,
        cols,
        return_replace_mask=False,
    ):
        xt = xt.clone()
        replace_mask = torch.zeros_like(x0, dtype=torch.bool)
        for j in cols:
            K = int(self.num_classes[j])
            sigma_j = self._cat_sigma_for_col(sigma_cat, j).to(x0.device)
            if sigma_j.numel() == 1 and x0.shape[0] > 1:
                sigma_j = sigma_j.repeat(x0.shape[0])
            replace_j = torch.rand(x0.shape[0], device=x0.device) < -torch.expm1(-sigma_j)
            uniform_j = torch.randint(K, (x0.shape[0],), device=x0.device)
            xt[:, j] = torch.where(replace_j, uniform_j, x0[:, j])
            replace_mask[:, j] = replace_j
        if return_replace_mask:
            return xt, replace_mask
        return xt

    def _ordinal_gaussian_kernel_matrix(self, K, device, dtype):
        if K <= 1:
            return torch.ones((K, K), device=device, dtype=dtype)
        levels = torch.arange(K, device=device, dtype=dtype)
        ranks = levels / (K - 1)
        tau = torch.tensor(self.ordinal_gaussian_tau, device=device, dtype=dtype)
        logits = -((ranks[:, None] - ranks[None, :]) ** 2) / (2 * tau ** 2)
        return torch.softmax(logits, dim=-1)

    def _ordinal_gaussian_transition_rows(self, K, centers, rho):
        device = centers.device
        dtype = rho.dtype
        gaussian = self._ordinal_gaussian_kernel_matrix(K, device, dtype)
        rows = gaussian[centers.long()]
        probs = rows * rho[:, None]
        probs[torch.arange(centers.shape[0], device=device), centers.long()] += 1 - rho
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def _ordinal_gaussian_entropy_from_rho(self, gaussian, rho):
        K = gaussian.shape[0]
        eye = torch.eye(K, device=gaussian.device, dtype=gaussian.dtype)
        transition = (1 - rho[:, None, None]) * eye[None, :, :] + rho[:, None, None] * gaussian[None, :, :]
        entropy = -(transition.clamp_min(1e-12) * transition.clamp_min(1e-12).log()).sum(dim=-1)
        return entropy.mean(dim=-1) / math.log(K)

    def _ordinal_gaussian_rho_from_eta(self, K, target_eta, device, dtype):
        target_eta = target_eta.reshape(-1).to(device=device, dtype=dtype).clamp(0.0, 1.0)
        if K <= 1:
            return torch.zeros_like(target_eta)

        gaussian = self._ordinal_gaussian_kernel_matrix(K, device, dtype)
        max_eta = self._ordinal_gaussian_entropy_from_rho(
            gaussian,
            torch.ones(1, device=device, dtype=dtype),
        )[0]
        clamped_eta = torch.minimum(target_eta, max_eta.expand_as(target_eta))
        lo = torch.zeros_like(clamped_eta)
        hi = torch.ones_like(clamped_eta)
        for _ in range(24):
            mid = (lo + hi) * 0.5
            eta_mid = self._ordinal_gaussian_entropy_from_rho(gaussian, mid)
            lo = torch.where(eta_mid < clamped_eta, mid, lo)
            hi = torch.where(eta_mid >= clamped_eta, mid, hi)
        rho = (lo + hi) * 0.5
        return torch.where(target_eta >= max_eta, torch.ones_like(rho), rho)

    def _ordinal_gaussian_probs(self, K, center, sigma):
        sigma = sigma.reshape(-1).to(device=center.device, dtype=torch.float32)
        if sigma.numel() == 1 and center.shape[0] > 1:
            sigma = sigma.repeat(center.shape[0])
        target_eta = -torch.expm1(-sigma)
        rho = self._ordinal_gaussian_rho_from_eta(K, target_eta, center.device, sigma.dtype)
        return self._ordinal_gaussian_transition_rows(K, center.long(), rho)

    def _ordinal_gaussian_corrupt(self, x0, xt, sigma_cat, cols):
        xt = xt.clone()
        for j in cols:
            K = int(self.num_classes[j])
            sigma_j = self._cat_sigma_for_col(sigma_cat, j)
            probs = self._ordinal_gaussian_probs(K, x0[:, j].long(), sigma_j)
            xt[:, j] = self._sample_categorical(probs)
        return xt

    def _ordinal_gaussian_v2_spectral(self, K, device, dtype):
        key = (
            K,
            str(device),
            dtype,
            self.ordinal_gaussian_v2_kernel,
            self.ordinal_gaussian_v2_tau,
        )
        cached = self._ordinal_gaussian_v2_cache.get(key)
        if cached is not None:
            return cached

        if K <= 1:
            cached = {
                'generator': torch.zeros((1, 1), device=device, dtype=dtype),
                'eigvals': torch.zeros(1, device=device, dtype=dtype),
                'eigvecs': torch.ones((1, 1), device=device, dtype=dtype),
                'lambda_grid': torch.tensor([0.0, 1.0], device=device, dtype=dtype),
                'eta_grid': torch.tensor([0.0, 0.0], device=device, dtype=dtype),
            }
            self._ordinal_gaussian_v2_cache[key] = cached
            return cached

        levels = torch.arange(K, device=device, dtype=dtype)
        distance = (levels[:, None] - levels[None, :]).abs()
        if self.ordinal_gaussian_v2_kernel == 'gaussian':
            rates = torch.exp(
                -(distance ** 2) / (2 * self.ordinal_gaussian_v2_tau ** 2)
            )
        elif self.ordinal_gaussian_v2_kernel == 'nearest_neighbor':
            rates = (distance == 1).to(dtype)
        else:
            rates = torch.exp(-distance / self.ordinal_gaussian_v2_tau)
        rates.fill_diagonal_(0)
        rates = rates / rates.sum(dim=-1).mean().clamp_min(1e-12)
        generator = rates.clone()
        generator.diagonal().copy_(-rates.sum(dim=-1))

        eigvals, eigvecs = torch.linalg.eigh(generator)
        eigvals = eigvals.clamp_max(0)

        def transition_for_lambda(lambdas):
            decay = torch.exp(lambdas[:, None] * eigvals[None, :])
            transition = torch.einsum('ik,bk,jk->bij', eigvecs, decay, eigvecs)
            transition = transition.clamp_min(0)
            return transition / transition.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        lambda_max = 1.0
        target_max_entropy = 1 - 1e-5
        for _ in range(20):
            transition = transition_for_lambda(
                torch.tensor([lambda_max], device=device, dtype=dtype)
            )[0]
            entropy = -(transition.clamp_min(1e-12) * transition.clamp_min(1e-12).log()).sum(dim=-1)
            normalized_entropy = entropy.mean() / math.log(K)
            if normalized_entropy >= target_max_entropy:
                break
            lambda_max *= 2

        grid_size = 2049
        lambda_grid = torch.expm1(torch.linspace(
            0,
            math.log1p(lambda_max),
            grid_size,
            device=device,
            dtype=dtype,
        ))
        transition_grid = transition_for_lambda(lambda_grid)
        entropy_grid = -(
            transition_grid.clamp_min(1e-12)
            * transition_grid.clamp_min(1e-12).log()
        ).sum(dim=-1)
        eta_grid = entropy_grid.mean(dim=-1) / math.log(K)
        eta_grid = torch.cummax(eta_grid, dim=0).values.clamp(0, 1)

        cached = {
            'generator': generator,
            'eigvals': eigvals,
            'eigvecs': eigvecs,
            'lambda_grid': lambda_grid,
            'eta_grid': eta_grid,
        }
        self._ordinal_gaussian_v2_cache[key] = cached
        return cached

    def _ordinal_gaussian_v2_lambda_from_eta(self, K, target_eta, device, dtype):
        target_eta = target_eta.reshape(-1).to(device=device, dtype=dtype).clamp(0, 1)
        if K <= 1:
            return torch.zeros_like(target_eta)

        spectral = self._ordinal_gaussian_v2_spectral(K, device, dtype)
        eta_grid = spectral['eta_grid']
        lambda_grid = spectral['lambda_grid']
        target_eta = torch.minimum(target_eta, eta_grid[-1].expand_as(target_eta))
        upper = torch.searchsorted(eta_grid, target_eta, right=False).clamp(1, len(eta_grid) - 1)
        lower = upper - 1
        eta_lo = eta_grid[lower]
        eta_hi = eta_grid[upper]
        fraction = (target_eta - eta_lo) / (eta_hi - eta_lo).clamp_min(1e-12)
        return lambda_grid[lower] + fraction * (lambda_grid[upper] - lambda_grid[lower])

    def _ordinal_gaussian_v2_transition(self, K, lambdas, device, dtype):
        if K <= 1:
            return torch.ones((lambdas.numel(), 1, 1), device=device, dtype=dtype)
        spectral = self._ordinal_gaussian_v2_spectral(K, device, dtype)
        lambdas = lambdas.reshape(-1).to(device=device, dtype=dtype).clamp_min(0)
        decay = torch.exp(lambdas[:, None] * spectral['eigvals'][None, :])
        transition = torch.einsum(
            'ik,bk,jk->bij',
            spectral['eigvecs'],
            decay,
            spectral['eigvecs'],
        )
        transition = transition.clamp_min(0)
        return transition / transition.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def _ordinal_gaussian_v2_lambda_from_sigma(self, K, sigma):
        sigma = sigma.reshape(-1).to(dtype=torch.float32)
        target_eta = -torch.expm1(-sigma)
        return self._ordinal_gaussian_v2_lambda_from_eta(
            K, target_eta, sigma.device, sigma.dtype
        )

    def _ordinal_gaussian_v2_probs(self, K, center, sigma):
        sigma = sigma.reshape(-1).to(device=center.device, dtype=torch.float32)
        if sigma.numel() == 1 and center.shape[0] > 1:
            sigma = sigma.repeat(center.shape[0])
        lambdas = self._ordinal_gaussian_v2_lambda_from_sigma(K, sigma)
        transition = self._ordinal_gaussian_v2_transition(
            K, lambdas, center.device, sigma.dtype
        )
        return transition[torch.arange(center.shape[0], device=center.device), center.long()]

    def _ordinal_gaussian_v2_corrupt(self, x0, xt, sigma_cat, cols):
        xt = xt.clone()
        for j in cols:
            K = int(self.num_classes[j])
            sigma_j = self._cat_sigma_for_col(sigma_cat, j)
            probs = self._ordinal_gaussian_v2_probs(K, x0[:, j].long(), sigma_j)
            xt[:, j] = self._sample_categorical(probs)
        return xt

    def _ordinal_uniform_incremental_corrupt(self, x, sigma_cat_cur, sigma_cat_hat, cols):
        xt = x.clone()
        for j in cols:
            K = int(self.num_classes[j])
            sigma_cur_j = self._cat_sigma_for_col(sigma_cat_cur, j).to(x.device)
            sigma_hat_j = self._cat_sigma_for_col(sigma_cat_hat, j).to(x.device)
            delta_sigma = (sigma_hat_j - sigma_cur_j).clamp_min(0)
            probs = self._ordinal_uniform_probs(K, x[:, j].long(), delta_sigma)
            xt[:, j] = self._sample_categorical(probs)
        return xt

    def _ordinal_gaussian_incremental_corrupt(self, x, sigma_cat_cur, sigma_cat_hat, cols):
        xt = x.clone()
        for j in cols:
            K = int(self.num_classes[j])
            sigma_cur_j = self._cat_sigma_for_col(sigma_cat_cur, j).to(x.device)
            sigma_hat_j = self._cat_sigma_for_col(sigma_cat_hat, j).to(x.device)
            eta_cur = -torch.expm1(-sigma_cur_j)
            eta_hat = -torch.expm1(-sigma_hat_j)
            delta_eta = (eta_hat - eta_cur).clamp_min(0)
            delta_sigma = -torch.log1p(-delta_eta.clamp(max=1 - 1e-7))
            probs = self._ordinal_gaussian_probs(K, x[:, j].long(), delta_sigma)
            xt[:, j] = self._sample_categorical(probs)
        return xt

    def _ordinal_gaussian_v2_incremental_corrupt(self, x, sigma_cat_cur, sigma_cat_hat, cols):
        xt = x.clone()
        for j in cols:
            K = int(self.num_classes[j])
            sigma_cur_j = self._cat_sigma_for_col(sigma_cat_cur, j).to(x.device)
            sigma_hat_j = self._cat_sigma_for_col(sigma_cat_hat, j).to(x.device)
            if sigma_cur_j.numel() == 1 and x.shape[0] > 1:
                sigma_cur_j = sigma_cur_j.repeat(x.shape[0])
            if sigma_hat_j.numel() == 1 and x.shape[0] > 1:
                sigma_hat_j = sigma_hat_j.repeat(x.shape[0])
            lambda_cur = self._ordinal_gaussian_v2_lambda_from_sigma(K, sigma_cur_j)
            lambda_hat = self._ordinal_gaussian_v2_lambda_from_sigma(K, sigma_hat_j)
            delta_lambda = (lambda_hat - lambda_cur).clamp_min(0)
            transition = self._ordinal_gaussian_v2_transition(
                K, delta_lambda, x.device, delta_lambda.dtype
            )
            probs = transition[
                torch.arange(x.shape[0], device=x.device),
                x[:, j].long(),
            ]
            xt[:, j] = self._sample_categorical(probs)
        return xt

    def _ordinal_rank_incremental_corrupt(self, x, sigma_cat_cur, sigma_cat_hat, cols):
        multiplier = float(self.sampler_params.get('ordinal_rank_sampling_noise_multiplier', 1.0))
        if multiplier <= 0:
            return x

        churn_mode = self.sampler_params.get('ordinal_rank_sampling_churn_mode', 'time')
        churn_multiplier = float(self.sampler_params.get('ordinal_rank_sampling_churn_multiplier', 1.0))
        sigma_floor = float(self.sampler_params.get('ordinal_rank_sampling_sigma_floor', 0.0))
        gamma = min(S_churn / self.num_timesteps, np.sqrt(2) - 1) * churn_multiplier

        xt = x.clone()
        for j in cols:
            K = int(self.num_classes[j])
            sigma_cur_j = self._cat_sigma_for_col(sigma_cat_cur, j).to(x.device)
            if churn_mode == 'multiplicative':
                sigma_cur_j = sigma_cur_j.clamp_min(sigma_floor)
                sigma_hat_j = sigma_cur_j * (1 + gamma)
            else:
                sigma_hat_j = self._cat_sigma_for_col(sigma_cat_hat, j).to(x.device)
            delta_sigma = (sigma_hat_j ** 2 - sigma_cur_j ** 2).clamp_min(0).sqrt()
            delta_sigma = delta_sigma * multiplier * self.ordinal_rank_kernel_scale
            probs = self._ordinal_rank_kernel_probs(K, x[:, j].long(), delta_sigma)
            xt[:, j] = self._sample_categorical(probs)
        return xt

    def _replace_soft_columns_with_one_hot(self, x_cat_soft, x_cat_t, cols):
        x_cat_soft = x_cat_soft.clone()
        for j in cols:
            slice_j = self.slices_for_classes_with_mask[j]
            one_hot = F.one_hot(
                x_cat_t[:, j].long(),
                num_classes=int(self.num_classes[j]) + 1,
            ).to(x_cat_soft.dtype)
            x_cat_soft[:, slice_j] = one_hot
        return x_cat_soft

    def _ordinal_clean_ce_loss_per_column(self, logits, x0, cols):
        losses = []
        for j in cols:
            K = int(self.num_classes[j])
            col_log_probs = logits[:, j, :K]
            losses.append(F.nll_loss(col_log_probs, x0[:, j].long(), reduction='none'))

        if not losses:
            return torch.zeros((x0.shape[0], 0), device=x0.device, dtype=logits.dtype)
        return torch.stack(losses, dim=1)

    def _ordinal_clean_ce_loss(self, logits, x0, cols):
        losses = self._ordinal_clean_ce_loss_per_column(logits, x0, cols)
        if losses.numel() == 0:
            return torch.zeros((), device=x0.device, dtype=logits.dtype)
        return losses.mean()

    def _ordinal_uniform_weighted_ce_loss(
        self,
        logits,
        x0,
        sigma_cat,
        dsigma_cat,
        replace_mask,
        cols,
    ):
        ce = self._ordinal_clean_ce_loss_per_column(logits, x0, cols)
        weights = []
        for j in cols:
            sigma_j = self._cat_sigma_for_col(sigma_cat, j).to(logits.device)
            dsigma_j = self._cat_sigma_for_col(dsigma_cat, j).to(logits.device)
            if sigma_j.numel() == 1 and x0.shape[0] > 1:
                sigma_j = sigma_j.repeat(x0.shape[0])
            if dsigma_j.numel() == 1 and x0.shape[0] > 1:
                dsigma_j = dsigma_j.repeat(x0.shape[0])
            weights.append(dsigma_j / torch.expm1(sigma_j).clamp_min(1e-12))
        elbo_weight = torch.stack(weights, dim=1).to(ce.dtype)
        replaced = replace_mask[:, cols].to(ce.dtype)
        return replaced * elbo_weight * ce

    def _ordinal_uniform_ce_loss(
        self,
        logits,
        x0,
        sigma_cat,
        dsigma_cat,
        replace_mask,
        cols,
    ):
        if self.ordinal_uniform_loss_type == 'replacement_weighted':
            return self._ordinal_uniform_weighted_ce_loss(
                logits,
                x0,
                sigma_cat,
                dsigma_cat,
                replace_mask,
                cols,
            )

        ce = self._ordinal_clean_ce_loss_per_column(logits, x0, cols)
        if self.ordinal_uniform_loss_type == 'full_ce':
            return ce

        weights = []
        for j in cols:
            sigma_j = self._cat_sigma_for_col(sigma_cat, j).to(logits.device)
            if sigma_j.numel() == 1 and x0.shape[0] > 1:
                sigma_j = sigma_j.repeat(x0.shape[0])
            weights.append(2 * -torch.expm1(-sigma_j))
        return ce * torch.stack(weights, dim=1).to(ce.dtype)

    def _ordinal_rank_ce_loss(self, logits, x0, cols):
        return self._ordinal_clean_ce_loss(logits, x0, cols)
    
    def _sample_masked_prior(self, *batch_dims):
        return self.mask_index[None,:] * torch.ones(    
        * batch_dims, dtype=torch.int64, device=self.mask_index.device)

    def _sample_mixed_prior(self, *batch_dims):
        z_cat = self._sample_masked_prior(*batch_dims)
        free_noise_cols = sorted(set(
            self._ordinal_rank_noise_cols()
            + self._ordinal_uniform_noise_cols()
            + self._ordinal_gaussian_noise_cols()
            + self._ordinal_gaussian_v2_noise_cols()
        ))
        for j in free_noise_cols:
            z_cat[:, j] = torch.randint(
                low=0,
                high=int(self.num_classes[j]),
                size=(z_cat.shape[0],),
                device=z_cat.device,
                dtype=z_cat.dtype,
            )
        return z_cat
        
    def _mdlm_update(self, log_p_x0, x, alpha_t, alpha_s):
        """
            # t: (bs,)
            log_p_x0: (bs, K, K_max)
            # alpha_t: (bs,)
            # alpha_s: (bs,)
            alpha_t: (bs, 1/K_cat)
            alpha_s: (bs,1/K_cat)
        """
        move_chance_t = 1 - alpha_t
        move_chance_s = 1 - alpha_s     
        move_chance_t = move_chance_t.unsqueeze(-1)
        move_chance_s = move_chance_s.unsqueeze(-1)
        assert move_chance_t.ndim == log_p_x0.ndim
        # Technically, this isn't q_xs since there's a division
        # term that is missing. This division term doesn't affect
        # the samples.
        # There is a noremalizing term is (1-\alpha_t) who's responsility is to ensure q_xs is normalized. 
        # However, omiting it won't make a difference for the Gumbel-max sampling trick in  _sample_categorical()
        q_xs = log_p_x0.exp() * (move_chance_t
                                - move_chance_s)
        q_xs[:, range(q_xs.shape[1]), self.mask_index] = move_chance_s[:, :, 0]
        
        # Important: make sure that prob of dummy classes are exactly 0
        dummy_mask = torch.tensor([[(1 if i <= mask_idx else 0) for i in range(max(self.mask_index+1))] for mask_idx in self.mask_index], device=q_xs.device)
        dummy_mask = torch.ones_like(q_xs) * dummy_mask
        q_xs *= dummy_mask
        
        _x = self._sample_categorical(q_xs)

        copy_flag = (x != self.mask_index).to(x.dtype)
        
        z_cat = copy_flag * x + (1 - copy_flag) * _x
        return copy_flag * x + (1 - copy_flag) * _x, q_xs

    def _dfm_update(self, log_p_x0, x, alpha_t, alpha_s):
        """
        Discrete Flow Matching categorical update for the masked-source path.

        With source x0=[MASK], target x1=data, and kappa=alpha=exp(-sigma),
        equation (24) of Discrete Flow Matching gives
            u = kappa_dot / (1-kappa) * (p_1|t - delta_x).
        Integrating this frozen-denoiser velocity from alpha_t to alpha_s yields
            p(x_s | x_t) = delta_x + ((alpha_s-alpha_t)/(1-alpha_t)) *
                           (p_1|t - delta_x).
        """
        p_x0 = log_p_x0.exp()
        alpha_t = alpha_t.unsqueeze(-1)
        alpha_s = alpha_s.unsqueeze(-1)
        jump_prob = (alpha_s - alpha_t) / (1 - alpha_t).clamp_min(1e-12)
        jump_prob = jump_prob.clamp(min=0.0, max=1.0)

        current = F.one_hot(x, num_classes=p_x0.shape[-1]).to(p_x0.dtype)
        q_xs = current + jump_prob * (p_x0 - current)

        dummy_mask = torch.tensor(
            [[(1 if i <= mask_idx else 0) for i in range(max(self.mask_index + 1))]
             for mask_idx in self.mask_index],
            device=q_xs.device,
            dtype=q_xs.dtype,
        )
        q_xs = q_xs * dummy_mask.unsqueeze(0)
        q_xs = q_xs / q_xs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        _x = self._sample_categorical(q_xs)
        return _x, q_xs

    def _ordinal_rank_reverse_update(self, log_p_x0, sigma_cat_next, cols):
        x_next = torch.empty(
            (log_p_x0.shape[0], len(cols)),
            device=log_p_x0.device,
            dtype=torch.long,
        )
        for out_idx, j in enumerate(cols):
            K = int(self.num_classes[j])
            p_x0 = log_p_x0[:, j, :K].exp()
            levels = torch.arange(K, device=log_p_x0.device, dtype=log_p_x0.dtype)
            if K <= 1:
                transition = torch.ones((K, K), device=log_p_x0.device, dtype=log_p_x0.dtype)
            else:
                ranks = levels / (K - 1)
                sigma_j = self._cat_sigma_for_col(sigma_cat_next, j)[0].to(log_p_x0.dtype)
                sigma_j = (sigma_j * self.ordinal_rank_kernel_scale).clamp_min(1e-4)
                transition_logits = -((ranks[:, None] - ranks[None, :]) ** 2) / (2 * sigma_j ** 2)
                transition = torch.softmax(transition_logits, dim=-1)
            probs = torch.matmul(p_x0, transition)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            x_next[:, out_idx] = self._sample_categorical(probs)
        return x_next

    def _ordinal_uniform_reverse_update_mdlm(self, log_p_x0, x_t, sigma_cat_t, sigma_cat_s, cols):
        x_next = torch.empty(
            (log_p_x0.shape[0], len(cols)),
            device=log_p_x0.device,
            dtype=torch.long,
        )
        for out_idx, j in enumerate(cols):
            probs = self._ordinal_uniform_reverse_probs_mdlm(
                log_p_x0,
                x_t,
                sigma_cat_t,
                sigma_cat_s,
                j,
            )
            x_next[:, out_idx] = self._sample_categorical(probs)
        return x_next

    def _ordinal_uniform_reverse_probs_mdlm(self, log_p_x0, x_t, sigma_cat_t, sigma_cat_s, j):
        """Exact q(x_s | x_t) for T_sigma = exp(-sigma) I + (1-exp(-sigma)) U."""
        K = int(self.num_classes[j])
        b = log_p_x0.shape[0]
        dtype = log_p_x0.dtype
        device = log_p_x0.device
        p_x0_given_xt = log_p_x0[:, j, :K].exp()

        alpha_t = torch.exp(-self._cat_sigma_for_col(sigma_cat_t, j).to(dtype)).reshape(-1)
        alpha_s = torch.exp(-self._cat_sigma_for_col(sigma_cat_s, j).to(dtype)).reshape(-1)
        if alpha_t.numel() == 1:
            alpha_t = alpha_t.repeat(b)
        if alpha_s.numel() == 1:
            alpha_s = alpha_s.repeat(b)
        alpha_delta = (alpha_t / alpha_s.clamp_min(1e-12)).clamp(0.0, 1.0)

        levels = torch.arange(K, device=device)
        xt = x_t[:, j].long()[:, None]

        # q(x_t | x_s)
        q_t_given_s = (1 - alpha_delta[:, None]) / K
        q_t_given_s = q_t_given_s + alpha_delta[:, None] * (levels[None, :] == xt).to(dtype)

        # q(x_s | x_0)
        same_level = levels[None, :, None] == levels[None, None, :]
        q_s_given_x0 = (1 - alpha_s[:, None, None]) / K
        q_s_given_x0 = q_s_given_x0 + alpha_s[:, None, None] * same_level.to(dtype)

        # The denoiser predicts p(x_0 | x_t), not p(x_0). Bayes therefore
        # requires division by q(x_t | x_0) before marginalizing x_0.
        q_t_given_x0 = (1 - alpha_t[:, None]) / K
        q_t_given_x0 = q_t_given_x0 + alpha_t[:, None] * (levels[None, :] == xt).to(dtype)
        x0_weights = p_x0_given_xt / q_t_given_x0.clamp_min(1e-12)

        probs = (
            x0_weights[:, :, None]
            * q_s_given_x0
            * q_t_given_s[:, None, :]
        ).sum(dim=1)
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def _ordinal_uniform_reverse_update_dfm(self, log_p_x0, x_t, sigma_cat_t, sigma_cat_s, cols):
        x_next = torch.empty(
            (log_p_x0.shape[0], len(cols)),
            device=log_p_x0.device,
            dtype=torch.long,
        )
        b = log_p_x0.shape[0]
        for out_idx, j in enumerate(cols):
            K = int(self.num_classes[j])
            p_x0 = log_p_x0[:, j, :K].exp()
            alpha_t = torch.exp(-self._cat_sigma_for_col(sigma_cat_t, j).to(log_p_x0.dtype)).reshape(-1)
            alpha_s = torch.exp(-self._cat_sigma_for_col(sigma_cat_s, j).to(log_p_x0.dtype)).reshape(-1)
            if alpha_t.numel() == 1:
                alpha_t = alpha_t.repeat(b)
            if alpha_s.numel() == 1:
                alpha_s = alpha_s.repeat(b)

            jump_prob = ((alpha_s - alpha_t) / (1 - alpha_t).clamp_min(1e-12)).clamp(0.0, 1.0)
            current = F.one_hot(x_t[:, j].long(), num_classes=K).to(log_p_x0.dtype)
            probs = current + jump_prob[:, None] * (p_x0 - current)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            x_next[:, out_idx] = self._sample_categorical(probs)
        return x_next

    def _ordinal_gaussian_reverse_update_mdlm(self, log_p_x0, x_t, sigma_cat_t, sigma_cat_s, cols):
        x_next = torch.empty(
            (log_p_x0.shape[0], len(cols)),
            device=log_p_x0.device,
            dtype=torch.long,
        )
        b = log_p_x0.shape[0]
        for out_idx, j in enumerate(cols):
            K = int(self.num_classes[j])
            p_x0 = log_p_x0[:, j, :K].exp()
            sigma_t = self._cat_sigma_for_col(sigma_cat_t, j).to(log_p_x0.device).reshape(-1)
            sigma_s = self._cat_sigma_for_col(sigma_cat_s, j).to(log_p_x0.device).reshape(-1)
            if sigma_t.numel() == 1:
                sigma_t = sigma_t.repeat(b)
            if sigma_s.numel() == 1:
                sigma_s = sigma_s.repeat(b)

            eta_t = -torch.expm1(-sigma_t.to(log_p_x0.dtype))
            eta_s = -torch.expm1(-sigma_s.to(log_p_x0.dtype))
            delta_eta = (eta_t - eta_s).clamp_min(0)
            rho_s = self._ordinal_gaussian_rho_from_eta(K, eta_s, log_p_x0.device, log_p_x0.dtype)
            rho_delta = self._ordinal_gaussian_rho_from_eta(K, delta_eta, log_p_x0.device, log_p_x0.dtype)

            gaussian = self._ordinal_gaussian_kernel_matrix(K, log_p_x0.device, log_p_x0.dtype)
            eye = torch.eye(K, device=log_p_x0.device, dtype=log_p_x0.dtype)
            q_s_given_x0 = (1 - rho_s[:, None, None]) * eye[None, :, :] + rho_s[:, None, None] * gaussian[None, :, :]

            levels = torch.arange(K, device=log_p_x0.device)
            xt = x_t[:, j].long()[:, None]
            gaussian_to_xt = gaussian[:, x_t[:, j].long()].T
            q_t_given_s = rho_delta[:, None] * gaussian_to_xt
            q_t_given_s = q_t_given_s + (1 - rho_delta[:, None]) * (levels[None, :] == xt).to(log_p_x0.dtype)

            probs = (p_x0[:, :, None] * q_s_given_x0 * q_t_given_s[:, None, :]).sum(dim=1)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            x_next[:, out_idx] = self._sample_categorical(probs)
        return x_next

    def _ordinal_gaussian_v2_reverse_probs_mdlm(
        self,
        log_p_x0,
        x_t,
        sigma_cat_t,
        sigma_cat_s,
        j,
    ):
        K = int(self.num_classes[j])
        b = log_p_x0.shape[0]
        dtype = log_p_x0.dtype
        device = log_p_x0.device
        p_x0_given_xt = log_p_x0[:, j, :K].exp()

        sigma_t = self._cat_sigma_for_col(sigma_cat_t, j).to(device).reshape(-1)
        sigma_s = self._cat_sigma_for_col(sigma_cat_s, j).to(device).reshape(-1)
        if sigma_t.numel() == 1:
            sigma_t = sigma_t.repeat(b)
        if sigma_s.numel() == 1:
            sigma_s = sigma_s.repeat(b)
        lambda_t = self._ordinal_gaussian_v2_lambda_from_sigma(K, sigma_t)
        lambda_s = self._ordinal_gaussian_v2_lambda_from_sigma(K, sigma_s)

        q_t_given_x0_matrix = self._ordinal_gaussian_v2_transition(
            K, lambda_t, device, dtype
        )
        q_s_given_x0 = self._ordinal_gaussian_v2_transition(
            K, lambda_s, device, dtype
        )
        q_t_given_s = self._ordinal_gaussian_v2_transition(
            K, (lambda_t - lambda_s).clamp_min(0), device, dtype
        )

        xt = x_t[:, j].long()
        xt_index = xt[:, None, None].expand(-1, K, 1)
        q_t_given_x0 = q_t_given_x0_matrix.gather(2, xt_index).squeeze(-1)
        x0_weights = p_x0_given_xt / q_t_given_x0.clamp_min(1e-12)
        bridge_to_xt = q_t_given_s.gather(2, xt_index).squeeze(-1)
        probs = (
            x0_weights[:, :, None]
            * q_s_given_x0
            * bridge_to_xt[:, None, :]
        ).sum(dim=1)
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def _ordinal_gaussian_v2_reverse_update_mdlm(
        self,
        log_p_x0,
        x_t,
        sigma_cat_t,
        sigma_cat_s,
        cols,
    ):
        x_next = torch.empty(
            (log_p_x0.shape[0], len(cols)),
            device=log_p_x0.device,
            dtype=torch.long,
        )
        for out_idx, j in enumerate(cols):
            probs = self._ordinal_gaussian_v2_reverse_probs_mdlm(
                log_p_x0,
                x_t,
                sigma_cat_t,
                sigma_cat_s,
                j,
            )
            x_next[:, out_idx] = self._sample_categorical(probs)
        return x_next

    def _ordinal_gaussian_v2_reverse_update_dfm(
        self,
        log_p_x0,
        x_t,
        sigma_cat_t,
        sigma_cat_s,
        cols,
    ):
        """Endpoint-DFM ablation; this is not the exact heat-kernel reverse process."""
        return self._ordinal_uniform_reverse_update_dfm(
            log_p_x0,
            x_t,
            sigma_cat_t,
            sigma_cat_s,
            cols,
        )

    def _ordinal_gaussian_v2_reverse_rates_heat_dfm(
        self,
        log_p_x0,
        x_t,
        sigma_cat_t,
        j,
    ):
        """Reverse heat-CTMC rates from DFM posterior marginalization.

        For T_lambda = exp(lambda Q), the endpoint-conditioned reverse rate is
        Q(y, x) T_lambda(x0, y) / T_lambda(x0, x). Marginalizing x0 with the
        denoiser posterior gives the model probability velocity at x_t=x.
        """
        K = int(self.num_classes[j])
        b = log_p_x0.shape[0]
        dtype = log_p_x0.dtype
        device = log_p_x0.device
        if K <= 1:
            return torch.zeros((b, K), device=device, dtype=dtype)

        sigma_t = self._cat_sigma_for_col(sigma_cat_t, j).to(device).reshape(-1)
        if sigma_t.numel() == 1:
            sigma_t = sigma_t.repeat(b)
        lambda_t = self._ordinal_gaussian_v2_lambda_from_sigma(K, sigma_t)
        transition_t = self._ordinal_gaussian_v2_transition(
            K, lambda_t, device, dtype
        )

        xt = x_t[:, j].long()
        xt_index = xt[:, None, None].expand(-1, K, 1)
        q_xt_given_x0 = transition_t.gather(2, xt_index).squeeze(-1)
        posterior_x0 = log_p_x0[:, j, :K].exp()
        density_ratio = torch.einsum(
            'bi,bij->bj',
            posterior_x0 / q_xt_given_x0.clamp_min(1e-12),
            transition_t,
        )

        generator = self._ordinal_gaussian_v2_spectral(K, device, dtype)['generator']
        incoming_rates = generator[:, xt].T.clamp_min(0)
        reverse_rates = incoming_rates * density_ratio.clamp_min(0)
        reverse_rates.scatter_(1, xt[:, None], 0)
        return reverse_rates

    def _ordinal_gaussian_v2_reverse_probs_heat_dfm(
        self,
        log_p_x0,
        x_t,
        sigma_cat_t,
        sigma_cat_s,
        j,
    ):
        """Exponential-Euler integration of the heat-path DFM velocity.

        Standard DFM Euler is delta_x + delta_lambda * rate. Replacing its
        linear jump mass by 1-exp(-delta_lambda * exit_rate) preserves the
        same first-order velocity while keeping probabilities valid on the
        relatively coarse sampling grids used by TabDiff.
        """
        K = int(self.num_classes[j])
        b = log_p_x0.shape[0]
        dtype = log_p_x0.dtype
        device = log_p_x0.device
        if K <= 1:
            return torch.ones((b, K), device=device, dtype=dtype)

        sigma_t = self._cat_sigma_for_col(sigma_cat_t, j).to(device).reshape(-1)
        sigma_s = self._cat_sigma_for_col(sigma_cat_s, j).to(device).reshape(-1)
        if sigma_t.numel() == 1:
            sigma_t = sigma_t.repeat(b)
        if sigma_s.numel() == 1:
            sigma_s = sigma_s.repeat(b)
        lambda_t = self._ordinal_gaussian_v2_lambda_from_sigma(K, sigma_t)
        lambda_s = self._ordinal_gaussian_v2_lambda_from_sigma(K, sigma_s)
        delta_lambda = (lambda_t - lambda_s).clamp_min(0).to(dtype)

        rates = self._ordinal_gaussian_v2_reverse_rates_heat_dfm(
            log_p_x0, x_t, sigma_cat_t, j
        )
        exit_rate = rates.sum(dim=-1)
        jump_mass = -torch.expm1(-delta_lambda * exit_rate)
        destinations = rates / exit_rate[:, None].clamp_min(1e-12)
        probs = jump_mass[:, None] * destinations
        xt = x_t[:, j].long()
        probs.scatter_add_(1, xt[:, None], (1 - jump_mass)[:, None])
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def _ordinal_gaussian_v2_reverse_update_heat_dfm(
        self,
        log_p_x0,
        x_t,
        sigma_cat_t,
        sigma_cat_s,
        cols,
    ):
        x_next = torch.empty(
            (log_p_x0.shape[0], len(cols)),
            device=log_p_x0.device,
            dtype=torch.long,
        )
        for out_idx, j in enumerate(cols):
            probs = self._ordinal_gaussian_v2_reverse_probs_heat_dfm(
                log_p_x0, x_t, sigma_cat_t, sigma_cat_s, j
            )
            x_next[:, out_idx] = self._sample_categorical(probs)
        return x_next

    def _ordinal_gaussian_reverse_update_dfm(self, log_p_x0, x_t, sigma_cat_t, sigma_cat_s, cols):
        x_next = torch.empty(
            (log_p_x0.shape[0], len(cols)),
            device=log_p_x0.device,
            dtype=torch.long,
        )
        b = log_p_x0.shape[0]
        for out_idx, j in enumerate(cols):
            K = int(self.num_classes[j])
            p_x0 = log_p_x0[:, j, :K].exp()
            sigma_t = self._cat_sigma_for_col(sigma_cat_t, j).to(log_p_x0.device).reshape(-1)
            sigma_s = self._cat_sigma_for_col(sigma_cat_s, j).to(log_p_x0.device).reshape(-1)
            if sigma_t.numel() == 1:
                sigma_t = sigma_t.repeat(b)
            if sigma_s.numel() == 1:
                sigma_s = sigma_s.repeat(b)
            eta_t = -torch.expm1(-sigma_t.to(log_p_x0.dtype))
            eta_s = -torch.expm1(-sigma_s.to(log_p_x0.dtype))
            jump_prob = ((eta_t - eta_s) / eta_t.clamp_min(1e-12)).clamp(0.0, 1.0)
            current = F.one_hot(x_t[:, j].long(), num_classes=K).to(log_p_x0.dtype)
            probs = current + jump_prob[:, None] * (p_x0 - current)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            x_next[:, out_idx] = self._sample_categorical(probs)
        return x_next

    def _fill_remaining_masks(self, x_num, x_cat):
        b = x_num.shape[0]
        masked = x_cat >= self.mask_index
        if not torch.any(masked):
            return x_cat

        t0 = torch.zeros(1, device=x_num.device, dtype=x_num.dtype)
        sigma_num = self.num_schedule.total_noise(t0[:, None]).repeat(b, 1)
        x_cat_oh = self.to_one_hot(x_cat).to(x_num.dtype)
        _, raw_logits = self._denoise_fn(
            x_num.float(),
            x_cat_oh,
            t0.repeat(b),
            sigma=sigma_num,
        )
        free_noise_cols = sorted(set(
            self._ordinal_rank_noise_cols()
            + self._ordinal_uniform_noise_cols()
            + self._ordinal_gaussian_noise_cols()
            + self._ordinal_gaussian_v2_noise_cols()
        ))
        logits = self._subs_parameterization(raw_logits, x_cat, free_col_idx=free_noise_cols)
        repaired = self._sample_categorical(logits.exp())
        return torch.where(masked, repaired, x_cat)

    def _sample_categorical(self, categorical_probs):
        gumbel_norm = (
            1e-10
            - (torch.rand_like(categorical_probs) + 1e-10).log())
        return (categorical_probs / gumbel_norm).argmax(dim=-1)
    
    def sample_ctime_noise(self, batch):
        if self.noise_dist == 'log_norm':
            rnd_normal = torch.randn(batch.shape[0], device=batch.device)
            sigma = (rnd_normal * self.noise_dist_params['P_std'] + self.noise_dist_params['P_mean']).exp()
        else:
            raise NotImplementedError(f"The noise distribution--{self.noise_dist}-- is not implemented for CTIME ")
        return sigma

    def _edm_loss(self, D_yn, y, sigma):
        weight = (sigma ** 2 + self.edm_params['sigma_data'] ** 2) / (sigma * self.edm_params['sigma_data']) ** 2
    
        target = y
        loss = weight * ((D_yn - target) ** 2)

        return loss
    
    def edm_update(
            self, x_num_cur, x_cat_cur, i, 
            t_cur, t_next, t_hat,
            sigma_num_cur, sigma_num_next, sigma_num_hat, 
            sigma_cat_cur, sigma_cat_next, sigma_cat_hat, 
        ):
        """
        i = T-1,...,0
        """
        cfg = self.y_only_model is not None
        
        b = x_num_cur.shape[0]
        has_cat = len(self.num_classes) > 0
        
        # Get x_num_hat by move towards the noise by a small step
        x_num_hat = x_num_cur + (sigma_num_hat ** 2 - sigma_num_cur ** 2).sqrt() * S_noise * torch.randn_like(x_num_cur)
        # Get x_cat_hat
        move_chance = -torch.expm1(sigma_cat_cur - sigma_cat_hat)    # the incremental move change is 1 - alpha_t/alpha_s = 1 - exp(sigma_s - sigma_t)
        x_cat_hat, _ = self.q_xt(x_cat_cur, move_chance) if has_cat else (x_cat_cur, x_cat_cur)
        rank_noise_cols = self._ordinal_rank_noise_cols()
        uniform_noise_cols = self._ordinal_uniform_noise_cols()
        gaussian_noise_cols = self._ordinal_gaussian_noise_cols()
        gaussian_v2_noise_cols = self._ordinal_gaussian_v2_noise_cols()
        free_noise_cols = sorted(set(
            rank_noise_cols + uniform_noise_cols + gaussian_noise_cols + gaussian_v2_noise_cols
        ))
        if rank_noise_cols or uniform_noise_cols or gaussian_noise_cols or gaussian_v2_noise_cols:
            x_cat_hat = x_cat_hat.clone()
            if rank_noise_cols:
                x_cat_hat[:, rank_noise_cols] = self._ordinal_rank_incremental_corrupt(
                    x_cat_cur,
                    sigma_cat_cur,
                    sigma_cat_hat,
                    rank_noise_cols,
                )[:, rank_noise_cols]
            if uniform_noise_cols:
                x_cat_hat[:, uniform_noise_cols] = self._ordinal_uniform_incremental_corrupt(
                    x_cat_cur,
                    sigma_cat_cur,
                    sigma_cat_hat,
                    uniform_noise_cols,
                )[:, uniform_noise_cols]
            if gaussian_noise_cols:
                x_cat_hat[:, gaussian_noise_cols] = self._ordinal_gaussian_incremental_corrupt(
                    x_cat_cur,
                    sigma_cat_cur,
                    sigma_cat_hat,
                    gaussian_noise_cols,
                )[:, gaussian_noise_cols]
            if gaussian_v2_noise_cols:
                x_cat_hat[:, gaussian_v2_noise_cols] = self._ordinal_gaussian_v2_incremental_corrupt(
                    x_cat_cur,
                    sigma_cat_cur,
                    sigma_cat_hat,
                    gaussian_v2_noise_cols,
                )[:, gaussian_v2_noise_cols]

        # Get predictions
        x_cat_hat_oh = self.to_one_hot(x_cat_hat).to(x_num_hat.dtype) if has_cat else x_cat_hat
        denoised, raw_logits = self._denoise_fn(
            x_num_hat.float(), x_cat_hat_oh,
            t_hat.squeeze().repeat(b), sigma=sigma_num_hat.unsqueeze(0).repeat(b,1)  # sigma accepts (bs, K_num)
        )
        
        # Apply cfg updates, if is in cfg mode
        is_bin_class = len(self.num_mask_idx) == 0
        is_learnable = self.scheduler=="power_mean_per_column"
        if cfg:
            if not is_learnable:
                sigma_cond = sigma_num_hat
            else:
                if is_bin_class:
                    sigma_cond = (0.002 ** (1/7) + t_hat * (80 ** (1/7) - 0.002 ** (1/7))).pow(7)
                else:
                    sigma_cond = sigma_num_hat[self.num_mask_idx]
            y_num_hat = x_num_hat.float()[:, self.num_mask_idx]
            idx = list(chain(*[self.slices_for_classes_with_mask[i] for i in self.cat_mask_idx]))
            y_cat_hat = x_cat_hat_oh[:,idx]
            y_only_denoised, y_only_raw_logits = self.y_only_model(
                y_num_hat, 
                y_cat_hat,
                t_hat.squeeze().repeat(b), sigma=sigma_cond.unsqueeze(0).repeat(b,1)  # sigma accepts (bs, K_num)
            )
            
            denoised[:, self.num_mask_idx] *= 1 + self.w_num
            denoised[:, self.num_mask_idx] -= self.w_num*y_only_denoised
            
            mask_logit_idx = [self.slices_for_classes_with_mask[i] for i in self.cat_mask_idx]
            mask_logit_idx = np.concatenate(mask_logit_idx) if len(mask_logit_idx)>0 else np.array([])
            
            raw_logits[:, mask_logit_idx] *= 1 + self.w_cat
            raw_logits[:, mask_logit_idx] -= self.w_cat*y_only_raw_logits
        
        # Euler step
        d_cur = (x_num_hat - denoised) / sigma_num_hat
        x_num_next = x_num_hat + (sigma_num_next - sigma_num_hat) * d_cur
        
        # Unmasking
        x_cat_next = x_cat_cur
        q_xs = torch.zeros_like(x_cat_cur).float()
        if has_cat:
            logits = self._subs_parameterization(raw_logits, x_cat_hat, free_col_idx=free_noise_cols)
            alpha_t = torch.exp(-sigma_cat_hat).unsqueeze(0).repeat(b,1)
            alpha_s = torch.exp(-sigma_cat_next).unsqueeze(0).repeat(b,1)
            if self.cat_sampling_method == 'dfm':
                x_cat_next, q_xs = self._dfm_update(logits, x_cat_hat, alpha_t, alpha_s)
            else:
                x_cat_next, q_xs = self._mdlm_update(logits, x_cat_hat, alpha_t, alpha_s)
            if rank_noise_cols:
                x_cat_next = x_cat_next.clone()
                x_cat_next[:, rank_noise_cols] = self._ordinal_rank_reverse_update(logits, sigma_cat_next, rank_noise_cols)
            if uniform_noise_cols:
                x_cat_next = x_cat_next.clone()
                if self.cat_sampling_method == 'dfm':
                    x_cat_next[:, uniform_noise_cols] = self._ordinal_uniform_reverse_update_dfm(
                        logits, x_cat_hat, sigma_cat_hat, sigma_cat_next, uniform_noise_cols
                    )
                else:
                    x_cat_next[:, uniform_noise_cols] = self._ordinal_uniform_reverse_update_mdlm(
                        logits, x_cat_hat, sigma_cat_hat, sigma_cat_next, uniform_noise_cols
                    )
            if gaussian_noise_cols:
                x_cat_next = x_cat_next.clone()
                if self.cat_sampling_method == 'dfm':
                    x_cat_next[:, gaussian_noise_cols] = self._ordinal_gaussian_reverse_update_dfm(
                        logits, x_cat_hat, sigma_cat_hat, sigma_cat_next, gaussian_noise_cols
                    )
                else:
                    x_cat_next[:, gaussian_noise_cols] = self._ordinal_gaussian_reverse_update_mdlm(
                        logits, x_cat_hat, sigma_cat_hat, sigma_cat_next, gaussian_noise_cols
                    )
            if gaussian_v2_noise_cols:
                x_cat_next = x_cat_next.clone()
                if self.cat_sampling_method == 'heat_dfm':
                    x_cat_next[:, gaussian_v2_noise_cols] = self._ordinal_gaussian_v2_reverse_update_heat_dfm(
                        logits,
                        x_cat_hat,
                        sigma_cat_hat,
                        sigma_cat_next,
                        gaussian_v2_noise_cols,
                    )
                elif self.cat_sampling_method == 'dfm':
                    x_cat_next[:, gaussian_v2_noise_cols] = self._ordinal_gaussian_v2_reverse_update_dfm(
                        logits,
                        x_cat_hat,
                        sigma_cat_hat,
                        sigma_cat_next,
                        gaussian_v2_noise_cols,
                    )
                else:
                    x_cat_next[:, gaussian_v2_noise_cols] = self._ordinal_gaussian_v2_reverse_update_mdlm(
                        logits,
                        x_cat_hat,
                        sigma_cat_hat,
                        sigma_cat_next,
                        gaussian_v2_noise_cols,
                    )
        
        # Apply 2nd order correction.
        if self.sampler_params['second_order_correction']:
            if i > 0:
                x_cat_hat_oh = self.to_one_hot(x_cat_hat).to(x_num_next.dtype) if has_cat else x_cat_hat
                denoised, raw_logits = self._denoise_fn(
                    x_num_next.float(), x_cat_hat_oh,
                    t_next.squeeze().repeat(b), sigma=sigma_num_next.unsqueeze(0).repeat(b,1)
                )
                if cfg:
                    if not is_learnable:
                        sigma_cond = sigma_num_next
                    else:
                        if is_bin_class:
                            sigma_cond = (0.002 ** (1/7) + t_next * (80 ** (1/7) - 0.002 ** (1/7))).pow(7)
                        else:
                            sigma_cond = sigma_num_next[self.num_mask_idx]
                    y_num_next = x_num_next.float()[:, self.num_mask_idx]
                    idx = list(chain(*[self.slices_for_classes_with_mask[i] for i in self.cat_mask_idx]))
                    y_cat_hat = x_cat_hat_oh[:, idx]
                    y_only_denoised, y_only_raw_logits = self.y_only_model(
                        y_num_next,
                        y_cat_hat,
                        t_next.squeeze().repeat(b), sigma=sigma_cond.unsqueeze(0).repeat(b,1)  # sigma accepts (bs, K_num)
                    )
                    denoised[:, self.num_mask_idx] *= 1 + self.w_num
                    denoised[:, self.num_mask_idx] -= self.w_num*y_only_denoised
                
                d_prime = (x_num_next - denoised) / sigma_num_next
                x_num_next = x_num_hat + (sigma_num_next - sigma_num_hat) * (0.5 * d_cur + 0.5 * d_prime)
        
        return x_num_next, x_cat_next, q_xs


    def sample_impute(self, x_num, x_cat, num_mask_idx, cat_mask_idx, resample_rounds, impute_condition, w_num, w_cat):
        self.w_num = w_num
        self.w_cat = w_cat
        self.num_mask_idx = num_mask_idx
        self.cat_mask_idx = cat_mask_idx
        
        b = x_num.size(0)
        device = self.device
        dtype = torch.float32

        # Create masks, true for the missing columns
        num_mask = [i in num_mask_idx for i in range(self.num_numerical_features)]
        cat_mask = [i in cat_mask_idx for i in range(len(self.num_classes))]
        num_mask = torch.tensor(num_mask).to(x_num.device).to(x_num.dtype)
        cat_mask = torch.tensor(cat_mask).to(x_cat.device).to(x_cat.dtype)

        # Create the chain of t
        t = torch.linspace(0,1,self.num_timesteps, dtype=dtype, device=device)      # times = 0.0,...,1.0
        t = t[:, None]
        
        # Compute the chains of sigma
        sigma_num_cur = self.num_schedule.total_noise(t)
        sigma_cat_cur = self.cat_schedule.total_noise(t)
        sigma_num_next = torch.zeros_like(sigma_num_cur)
        sigma_num_next[1:] = sigma_num_cur[0:-1]
        sigma_cat_next = torch.zeros_like(sigma_cat_cur)
        sigma_cat_next[1:] = sigma_cat_cur[0:-1]
        
        sigma_num_hat, sigma_cat_hat, t_hat = self._prepare_sigma_hat(
            t, sigma_num_cur, sigma_cat_cur, sigma_cat_next
        )

        # Sample priors for the continuous dimensions
        if impute_condition == "x_t":
            z_norm = x_num + torch.randn((b, self.num_numerical_features), device=device) * sigma_num_cur[-1]   # z_{t_max} = x_0(masked) + sigma_max*epsilon
        elif impute_condition == "x_0":
            z_norm = x_num
            
        # Sample priors for the discrete dimensions
        has_cat = len(self.num_classes) > 0
        z_cat = torch.zeros((b, 0), device=device).float()      # the default values for categorical sample if the dataset has no categorical entry
        if has_cat:
            if impute_condition == "x_t":
                z_cat = self._sample_masked_prior(
                    b,
                    len(self.num_classes),
                )   # z_{t_max} is still all pushed to [MASK]
            elif impute_condition == "x_0":
                z_cat = x_cat
        
        pbar = tqdm(reversed(range(0, self.num_timesteps)), total=self.num_timesteps)
        pbar.set_description(f"Sampling Progress")
        for i in pbar:
            for u in range (resample_rounds):
                # Get known parts by Forward Flow
                if impute_condition == "x_t":
                    z_norm_known = x_num + torch.randn((b, self.num_numerical_features), device=device) * sigma_num_next[i]
                    move_chance = 1 - torch.exp(-sigma_cat_next[i]) if i < (self.num_timesteps-1) else torch.ones_like(sigma_cat_next[i])     # force move_chance to be 1 for the first iteration
                    z_cat_known, _ = self.q_xt(x_cat, move_chance)
                elif impute_condition == "x_0":
                    z_norm_known = x_num
                    z_cat_known = x_cat
                
                # Get unknown by Reverse Step
                z_norm_unknown, z_cat_unknown, q_xs = self.edm_update(
                    z_norm, z_cat, i, 
                    t[i], t[i-1] if i > 0 else None, t_hat[i],
                    sigma_num_cur[i], sigma_num_next[i], sigma_num_hat[i], 
                    sigma_cat_cur[i], sigma_cat_next[i], sigma_cat_hat[i],
                )
                z_norm = (1 - num_mask)  * z_norm_known + num_mask * z_norm_unknown
                z_cat = (1 - cat_mask) * z_cat_known + cat_mask * z_cat_unknown

                # Resample x_t from x_{t-1} by Foward Step
                if u < resample_rounds-1:
                    z_norm = z_norm + (sigma_num_cur[i] ** 2 - sigma_num_next[i] ** 2).sqrt() * S_noise * torch.randn_like(z_norm)
                    move_chance = -torch.expm1(sigma_cat_next[i] - sigma_cat_cur[i])
                    z_cat, _ = self.q_xt(z_cat, move_chance)
        
        sample = torch.cat([z_norm, z_cat], dim=1).cpu()
        return sample
    
