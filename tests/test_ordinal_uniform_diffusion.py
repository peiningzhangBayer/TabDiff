import numpy as np
import torch
import unittest

from tabdiff.models.noise_schedule import LogLinearNoise_PerColumn
from tabdiff.models.unified_ctime_diffusion import UnifiedCtimeDiffusion


class _UnusedDenoiser(torch.nn.Module):
    def forward(self, *args, **kwargs):
        raise AssertionError("The denoiser is not used by these unit tests")


def _make_uniform_diffusion(K, loss_type='replacement_weighted'):
    return UnifiedCtimeDiffusion(
        num_classes=np.array([K]),
        num_numerical_features=0,
        denoise_fn=_UnusedDenoiser(),
        y_only_model=None,
        scheduler='power_mean_per_column',
        cat_scheduler='log_linear_per_column',
        noise_dist='uniform_t',
        noise_schedule_params={},
        ordinal_col_idx_wrt_cat=[0],
        ordinal_uniform_noise=True,
        ordinal_uniform_loss_type=loss_type,
    )


def _make_gaussian_v2_diffusion(
    K,
    tau=1.0,
    kernel='gaussian',
    sampling_method='mdlm',
    sampler_params=None,
):
    return UnifiedCtimeDiffusion(
        num_classes=np.array([K]),
        num_numerical_features=0,
        denoise_fn=_UnusedDenoiser(),
        y_only_model=None,
        scheduler='power_mean_per_column',
        cat_scheduler='log_linear_per_column',
        noise_dist='uniform_t',
        noise_schedule_params={},
        ordinal_col_idx_wrt_cat=[0],
        ordinal_gaussian_v2_noise=True,
        ordinal_gaussian_v2_tau=tau,
        ordinal_gaussian_v2_kernel=kernel,
        cat_sampling_method=sampling_method,
        sampler_params=sampler_params or {},
    )


def _uniform_transition(K, alpha, dtype=torch.float64):
    eye = torch.eye(K, dtype=dtype)
    return alpha * eye + (1 - alpha) * torch.full((K, K), 1 / K, dtype=dtype)


class OrdinalUniformDiffusionTest(unittest.TestCase):
    def test_uniform_schedule_is_exactly_linear_and_has_no_raw_k_gradient(self):
        schedule = LogLinearNoise_PerColumn(num_categories=3)
        schedule.set_fixed_k([0, 2], value=1.0)

        self.assertTrue(torch.equal(schedule.k()[[0, 2]], torch.ones(2)))
        schedule.total_noise(torch.tensor([[0.25], [0.75]])).sum().backward()

        self.assertEqual(schedule.k_raw.grad[0].item(), 0.0)
        self.assertEqual(schedule.k_raw.grad[2].item(), 0.0)
        self.assertGreater(schedule.k_raw.grad[1].abs().item(), 0.0)

    def test_uniform_transition_has_the_expected_semigroup(self):
        K = 9
        alpha_s = torch.tensor(0.63, dtype=torch.float64)
        alpha_delta = torch.tensor(0.41, dtype=torch.float64)
        q_s = _uniform_transition(K, alpha_s)
        q_delta = _uniform_transition(K, alpha_delta)
        q_t = _uniform_transition(K, alpha_s * alpha_delta)

        torch.testing.assert_close(q_s @ q_delta, q_t, atol=1e-12, rtol=1e-12)

    def test_uniform_weighted_ce_only_counts_replacement_events(self):
        diffusion = _make_uniform_diffusion(3)
        probs = torch.tensor([
            [[0.7, 0.2, 0.1]],
            [[0.1, 0.3, 0.6]],
        ])
        logits = probs.log()
        x0 = torch.tensor([[0], [2]])
        sigma = torch.tensor([[0.5], [1.0]])
        dsigma = torch.tensor([[2.0], [3.0]])
        replaced = torch.tensor([[True], [False]])

        actual = diffusion._ordinal_uniform_weighted_ce_loss(
            logits,
            x0,
            sigma,
            dsigma,
            replaced,
            [0],
        )
        expected = torch.tensor([
            [-torch.log(torch.tensor(0.7)) * 2.0 / torch.expm1(torch.tensor(0.5))],
            [0.0],
        ])
        torch.testing.assert_close(actual, expected)

    def test_uniform_replacement_weight_has_finite_expected_density(self):
        sigma = torch.tensor([0.1, 0.7, 2.0], dtype=torch.float64)
        dsigma = torch.tensor([1.2, 2.3, 4.5], dtype=torch.float64)
        replacement_probability = -torch.expm1(-sigma)

        expected_weight = replacement_probability * dsigma / torch.expm1(sigma)
        torch.testing.assert_close(expected_weight, dsigma * torch.exp(-sigma))

    def test_uniform_full_ce_counts_all_samples(self):
        diffusion = _make_uniform_diffusion(3, loss_type='full_ce')
        probs = torch.tensor([
            [[0.7, 0.2, 0.1]],
            [[0.1, 0.3, 0.6]],
        ])
        x0 = torch.tensor([[0], [2]])

        actual = diffusion._ordinal_uniform_ce_loss(
            probs.log(),
            x0,
            sigma_cat=torch.tensor([[0.5], [1.0]]),
            dsigma_cat=torch.ones(2, 1),
            replace_mask=torch.tensor([[True], [False]]),
            cols=[0],
        )
        expected = torch.tensor([[-torch.log(torch.tensor(0.7))], [-torch.log(torch.tensor(0.6))]])
        torch.testing.assert_close(actual, expected)

    def test_uniform_noise_weighted_full_ce_uses_noise_level_not_replacement_event(self):
        diffusion = _make_uniform_diffusion(3, loss_type='noise_weighted_full_ce')
        probs = torch.tensor([
            [[0.7, 0.2, 0.1]],
            [[0.1, 0.3, 0.6]],
        ])
        x0 = torch.tensor([[0], [2]])
        sigma = torch.tensor([[0.5], [1.0]])

        actual = diffusion._ordinal_uniform_ce_loss(
            probs.log(),
            x0,
            sigma_cat=sigma,
            dsigma_cat=torch.ones(2, 1),
            replace_mask=torch.tensor([[False], [True]]),
            cols=[0],
        )
        ce = torch.tensor([[-torch.log(torch.tensor(0.7))], [-torch.log(torch.tensor(0.6))]])
        expected = ce * (2 * -torch.expm1(-sigma))
        torch.testing.assert_close(actual, expected)

    def test_uniform_mdlm_reverse_matches_exact_bayes_posterior(self):
        torch.manual_seed(7)
        K = 7
        diffusion = _make_uniform_diffusion(K)
        dtype = torch.float64

        prior_x0 = torch.rand(K, dtype=dtype)
        prior_x0 = prior_x0 / prior_x0.sum()
        alpha_t = torch.tensor(0.21, dtype=dtype)
        alpha_s = torch.tensor(0.64, dtype=dtype)
        q_t = _uniform_transition(K, alpha_t)
        q_s = _uniform_transition(K, alpha_s)
        q_t_given_s = _uniform_transition(K, alpha_t / alpha_s)

        x_t = torch.arange(K, dtype=torch.long)[:, None]
        p_xt = prior_x0 @ q_t
        p_x0_given_xt = prior_x0[None, :] * q_t[:, x_t[:, 0]].T
        p_x0_given_xt = p_x0_given_xt / p_xt[:, None]
        log_p_x0 = p_x0_given_xt.log()[:, None, :]

        sigma_t = -alpha_t.log().reshape(1, 1)
        sigma_s = -alpha_s.log().reshape(1, 1)
        actual = diffusion._ordinal_uniform_reverse_probs_mdlm(
            log_p_x0,
            x_t,
            sigma_t,
            sigma_s,
            j=0,
        )

        exact = torch.empty_like(actual)
        for xt_value in range(K):
            joint_xs_xt = (
                prior_x0[:, None]
                * q_s
                * q_t_given_s[:, xt_value][None, :]
            ).sum(dim=0)
            exact[xt_value] = joint_xs_xt / p_xt[xt_value]

        torch.testing.assert_close(actual, exact, atol=1e-11, rtol=1e-11)


class OrdinalGaussianV2DiffusionTest(unittest.TestCase):
    def test_nearest_neighbor_generator_only_jumps_one_level(self):
        diffusion = _make_gaussian_v2_diffusion(9, kernel='nearest_neighbor')
        generator = diffusion._ordinal_gaussian_v2_spectral(
            9, torch.device('cpu'), torch.float64
        )['generator']
        distance = (
            torch.arange(9)[:, None] - torch.arange(9)[None, :]
        ).abs()

        self.assertTrue(torch.all(generator[distance > 1] == 0))
        self.assertTrue(torch.all(generator[distance == 1] > 0))
        torch.testing.assert_close(
            generator.sum(dim=-1), torch.zeros(9, dtype=torch.float64)
        )

    def test_laplace_generator_has_exponential_distance_ratio(self):
        scale = 1.4
        diffusion = _make_gaussian_v2_diffusion(11, tau=scale, kernel='laplace')
        generator = diffusion._ordinal_gaussian_v2_spectral(
            11, torch.device('cpu'), torch.float64
        )['generator']

        torch.testing.assert_close(
            generator[5, 7] / generator[5, 6],
            torch.tensor(np.exp(-1 / scale), dtype=torch.float64),
            atol=1e-12,
            rtol=1e-12,
        )
        self.assertGreater(generator[5, 8].item(), 0)
        torch.testing.assert_close(
            generator, generator.T, atol=1e-12, rtol=1e-12
        )

    def test_all_heat_base_kernels_have_semigroup(self):
        for kernel in ('gaussian', 'nearest_neighbor', 'laplace'):
            diffusion = _make_gaussian_v2_diffusion(10, kernel=kernel)
            left = diffusion._ordinal_gaussian_v2_transition(
                10, torch.tensor([0.29], dtype=torch.float64),
                torch.device('cpu'), torch.float64,
            )[0]
            right = diffusion._ordinal_gaussian_v2_transition(
                10, torch.tensor([0.71], dtype=torch.float64),
                torch.device('cpu'), torch.float64,
            )[0]
            combined = diffusion._ordinal_gaussian_v2_transition(
                10, torch.tensor([1.0], dtype=torch.float64),
                torch.device('cpu'), torch.float64,
            )[0]
            torch.testing.assert_close(
                left @ right, combined, atol=1e-10, rtol=1e-10
            )

    def test_heat_dfm_noise_injection_adds_fraction_of_lambda_step(self):
        diffusion = _make_gaussian_v2_diffusion(
            20,
            sampling_method='heat_dfm',
            sampler_params={
                'noise_injection': True,
                'noise_injection_sigma_multiplier': 1.3,
                'stochastic_sampler': False,
                'second_order_correction': False,
            },
        )
        diffusion.num_timesteps = 50
        t = diffusion._sampling_time_grid(torch.float32, torch.device('cpu'))[:, None]
        sigma_cur = diffusion.cat_schedule.total_noise(t)
        sigma_next = torch.zeros_like(sigma_cur)
        sigma_next[1:] = sigma_cur[:-1]
        empty_num_sigma = torch.zeros((diffusion.num_timesteps, 0))

        _, sigma_hat, t_hat = diffusion._prepare_sigma_hat(
            t, empty_num_sigma, sigma_cur, sigma_next
        )
        lambda_cur = diffusion._ordinal_gaussian_v2_lambda_from_sigma(
            20, sigma_cur[:, 0]
        )
        lambda_next = diffusion._ordinal_gaussian_v2_lambda_from_sigma(
            20, sigma_next[:, 0]
        )
        lambda_hat = diffusion._ordinal_gaussian_v2_lambda_from_sigma(
            20, sigma_hat[:, 0]
        )
        expected = lambda_cur + 0.3 * (lambda_cur - lambda_next).clamp_min(0)
        expected = torch.minimum(expected, lambda_cur[-1])

        torch.testing.assert_close(lambda_hat, expected, atol=2e-3, rtol=2e-4)
        self.assertTrue(torch.all(t_hat >= t))

    def test_heat_dfm_sampling_grid_is_uniform_in_reference_heat_time(self):
        diffusion = _make_gaussian_v2_diffusion(20, sampling_method='heat_dfm')
        diffusion.num_timesteps = 50
        t = diffusion._sampling_time_grid(torch.float32, torch.device('cpu'))
        sigma = diffusion.cat_schedule.total_noise(t[:, None])[:, 0]
        lambdas = diffusion._ordinal_gaussian_v2_lambda_from_sigma(20, sigma)
        delta = lambdas[1:] - lambdas[:-1]

        self.assertEqual(t[0].item(), 0.0)
        self.assertEqual(t[-1].item(), 1.0)
        self.assertTrue(torch.all(t[1:] > t[:-1]))
        self.assertLess((delta.max() - delta.min()).item(), 0.01)

    def test_heat_kernel_has_exact_semigroup(self):
        diffusion = _make_gaussian_v2_diffusion(11)
        dtype = torch.float64
        left = diffusion._ordinal_gaussian_v2_transition(
            11, torch.tensor([0.37], dtype=dtype), torch.device('cpu'), dtype
        )[0]
        right = diffusion._ordinal_gaussian_v2_transition(
            11, torch.tensor([0.81], dtype=dtype), torch.device('cpu'), dtype
        )[0]
        combined = diffusion._ordinal_gaussian_v2_transition(
            11, torch.tensor([1.18], dtype=dtype), torch.device('cpu'), dtype
        )[0]
        torch.testing.assert_close(left @ right, combined, atol=1e-10, rtol=1e-10)

    def test_entropy_calibration_matches_requested_noise_level(self):
        diffusion = _make_gaussian_v2_diffusion(13)
        dtype = torch.float64
        target = torch.tensor([0.1, 0.5, 0.9], dtype=dtype)
        lambdas = diffusion._ordinal_gaussian_v2_lambda_from_eta(
            13, target, torch.device('cpu'), dtype
        )
        transition = diffusion._ordinal_gaussian_v2_transition(
            13, lambdas, torch.device('cpu'), dtype
        )
        entropy = -(transition.clamp_min(1e-12) * transition.clamp_min(1e-12).log()).sum(dim=-1)
        actual = entropy.mean(dim=-1) / np.log(13)
        torch.testing.assert_close(actual, target, atol=2e-4, rtol=2e-4)

    def test_low_noise_transition_prefers_nearby_levels(self):
        diffusion = _make_gaussian_v2_diffusion(15, tau=1.0)
        dtype = torch.float64
        lambda_low = diffusion._ordinal_gaussian_v2_lambda_from_eta(
            15, torch.tensor([0.15], dtype=dtype), torch.device('cpu'), dtype
        )
        row = diffusion._ordinal_gaussian_v2_transition(
            15, lambda_low, torch.device('cpu'), dtype
        )[0, 7]
        self.assertGreater(row[6].item(), row[4].item())
        self.assertGreater(row[8].item(), row[11].item())
        self.assertGreater((row[6] + row[8]).item(), (row[:3].sum() + row[-3:].sum()).item())

    def test_mdlm_reverse_matches_exact_heat_kernel_bayes_posterior(self):
        torch.manual_seed(17)
        K = 7
        diffusion = _make_gaussian_v2_diffusion(K)
        dtype = torch.float32
        device = torch.device('cpu')

        prior_x0 = torch.rand(K, dtype=dtype)
        prior_x0 = prior_x0 / prior_x0.sum()
        eta_s = torch.tensor([0.32], dtype=dtype)
        eta_t = torch.tensor([0.73], dtype=dtype)
        lambda_s = diffusion._ordinal_gaussian_v2_lambda_from_eta(K, eta_s, device, dtype)
        lambda_t = diffusion._ordinal_gaussian_v2_lambda_from_eta(K, eta_t, device, dtype)
        q_s = diffusion._ordinal_gaussian_v2_transition(K, lambda_s, device, dtype)[0]
        q_t = diffusion._ordinal_gaussian_v2_transition(K, lambda_t, device, dtype)[0]
        q_delta = diffusion._ordinal_gaussian_v2_transition(
            K, lambda_t - lambda_s, device, dtype
        )[0]

        x_t = torch.arange(K, dtype=torch.long)[:, None]
        p_xt = prior_x0 @ q_t
        p_x0_given_xt = prior_x0[None, :] * q_t[:, x_t[:, 0]].T
        p_x0_given_xt = p_x0_given_xt / p_xt[:, None]
        log_p_x0 = p_x0_given_xt.log()[:, None, :]
        sigma_s = -torch.log1p(-eta_s).reshape(1, 1)
        sigma_t = -torch.log1p(-eta_t).reshape(1, 1)

        actual = diffusion._ordinal_gaussian_v2_reverse_probs_mdlm(
            log_p_x0, x_t, sigma_t, sigma_s, j=0
        )
        exact = torch.empty_like(actual)
        for xt_value in range(K):
            joint_xs_xt = (
                prior_x0[:, None]
                * q_s
                * q_delta[:, xt_value][None, :]
            ).sum(dim=0)
            exact[xt_value] = joint_xs_xt / p_xt[xt_value]

        torch.testing.assert_close(actual, exact, atol=2e-5, rtol=2e-5)

    def test_heat_dfm_rates_match_exact_time_reversal(self):
        torch.manual_seed(23)
        K = 8
        diffusion = _make_gaussian_v2_diffusion(K, tau=1.3)
        dtype = torch.float32
        device = torch.device('cpu')

        prior = torch.rand(K, dtype=dtype)
        prior = prior / prior.sum()
        eta_t = torch.tensor([0.61], dtype=dtype)
        sigma_t = -torch.log1p(-eta_t).reshape(1, 1)
        lambda_t = diffusion._ordinal_gaussian_v2_lambda_from_eta(
            K, eta_t, device, dtype
        )
        transition_t = diffusion._ordinal_gaussian_v2_transition(
            K, lambda_t, device, dtype
        )[0]
        marginal_t = prior @ transition_t

        x_t = torch.arange(K, dtype=torch.long)[:, None]
        posterior = prior[None, :] * transition_t[:, x_t[:, 0]].T
        posterior = posterior / marginal_t[:, None]
        rates = diffusion._ordinal_gaussian_v2_reverse_rates_heat_dfm(
            posterior.log()[:, None, :], x_t, sigma_t, j=0
        )

        generator = diffusion._ordinal_gaussian_v2_spectral(
            K, device, dtype
        )['generator']
        expected = generator.T * (marginal_t[None, :] / marginal_t[:, None])
        expected.fill_diagonal_(0)
        torch.testing.assert_close(rates, expected, atol=2e-5, rtol=2e-5)

        reverse_generator = rates.clone()
        reverse_generator.diagonal().copy_(-rates.sum(dim=-1))
        torch.testing.assert_close(
            marginal_t @ reverse_generator,
            -(marginal_t @ generator),
            atol=2e-5,
            rtol=2e-5,
        )

    def test_heat_dfm_exponential_euler_is_valid_and_first_order(self):
        torch.manual_seed(29)
        K = 7
        diffusion = _make_gaussian_v2_diffusion(K)
        dtype = torch.float32

        prior = torch.rand(K, dtype=dtype)
        prior = prior / prior.sum()
        eta_t = torch.tensor([0.55], dtype=dtype)
        eta_s = torch.tensor([0.54999], dtype=dtype)
        sigma_t = -torch.log1p(-eta_t).reshape(1, 1)
        sigma_s = -torch.log1p(-eta_s).reshape(1, 1)
        lambda_t = diffusion._ordinal_gaussian_v2_lambda_from_eta(
            K, eta_t, torch.device('cpu'), dtype
        )
        lambda_s = diffusion._ordinal_gaussian_v2_lambda_from_eta(
            K, eta_s, torch.device('cpu'), dtype
        )
        transition_t = diffusion._ordinal_gaussian_v2_transition(
            K, lambda_t, torch.device('cpu'), dtype
        )[0]
        marginal_t = prior @ transition_t
        x_t = torch.arange(K, dtype=torch.long)[:, None]
        posterior = prior[None, :] * transition_t[:, x_t[:, 0]].T
        posterior = posterior / marginal_t[:, None]
        log_p_x0 = posterior.log()[:, None, :]

        rates = diffusion._ordinal_gaussian_v2_reverse_rates_heat_dfm(
            log_p_x0, x_t, sigma_t, j=0
        )
        probs = diffusion._ordinal_gaussian_v2_reverse_probs_heat_dfm(
            log_p_x0, x_t, sigma_t, sigma_s, j=0
        )
        self.assertTrue(torch.all(probs >= 0))
        torch.testing.assert_close(probs.sum(dim=-1), torch.ones(K), atol=1e-6, rtol=1e-6)

        h = (lambda_t - lambda_s).item()
        off_diagonal = probs.clone()
        off_diagonal.diagonal().zero_()
        torch.testing.assert_close(
            off_diagonal / h,
            rates,
            atol=5e-5,
            rtol=5e-4,
        )


if __name__ == '__main__':
    unittest.main()
