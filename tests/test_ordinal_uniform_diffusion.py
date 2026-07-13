import numpy as np
import torch
import unittest

from tabdiff.models.noise_schedule import LogLinearNoise_PerColumn
from tabdiff.models.unified_ctime_diffusion import UnifiedCtimeDiffusion


class _UnusedDenoiser(torch.nn.Module):
    def forward(self, *args, **kwargs):
        raise AssertionError("The denoiser is not used by these unit tests")


def _make_uniform_diffusion(K):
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


if __name__ == '__main__':
    unittest.main()
