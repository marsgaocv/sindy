# Run report R20261228-024758-m7-baseline-smoke-draft-v0-candidate-df7c

- protocol: `m7-baseline-smoke-draft-v0` sha256 `3a24e19cd49b`
- adapter: `candidate` env `sindy-dev` freeze `26747457afa514f9`
- code: `{'commit': 'e72b546670082c4fe3334bae8fb8be31e05e7635', 'dirty': False, 'dirty_hash': None, 'branch': 'worktree-agent-a0a3e0546bbc2de1a'}`
- state: `completed` counts `{'completed': 3, 'unsupported': 1}`

| case | status | metrics | reason |
|---|---|---|---|
| forced_duffing/forecasting/s9401/r0/preset=selected-core/system.noise=0.05 | completed | support_precision=1, support_recall=1, support_f1=1, exact_recovery=1, n_active=5, n_true=5, false_pos=0, false_neg=0, coef_rel_error=0.04206, representable=1, deriv_nrmse=0.01373, deriv_finite=1, forecast_failure_rate=0, forecast_nrmse_h0.1=0.01811, forecast_nrmse_h0.25=0.04093, forecast_nrmse_h0.5=0.05519, forecast_nrmse_h1=0.05492, vpt_mean=19.99, vpt_censored_frac=1, t.fit_s_median=23.96, t.fit_repeats=1, t.fit_warmups=0, t.predict_s=0.001391, t.simulate_s=1.797, t.worker_total_s=25.77, t.harness_wall_s=45.51 |  |
| kdv/discovery/s9401/r0/preset=default-pde/system.noise=0.0 | completed | peak_rss_mb=89.39, fit_alloc_peak_mb=6.34, exact_recovery=0, support_f1=0.5, support_precision=0.3333, support_recall=1, n_active=6, false_pos=4, false_neg=0, coef_rel_error=0.428, representable=1, n_true=2, shared_model=0, deriv_nrmse=0.002181, deriv_finite=1, t.fit_s_median=0.1693, t.fit_repeats=1, t.fit_warmups=0, t.predict_s=0.03555, t.worker_total_s=0.5275, t.harness_wall_s=19.68 |  |
| kdv/discovery/s9401/r0/preset=selected-pde/system.noise=0.0 | unsupported | t.worker_total_s=0.07128, t.harness_wall_s=26.27 | NotImplementedError: tune=True is not implemented for PDE fields (grid=); select PDE settings explicitly (FEATURE_MATRIX |
| lorenz96/forecasting/s9401/r0/preset=default-core/system.noise=0.05 | completed | support_precision=1, support_recall=1, support_f1=1, exact_recovery=1, n_active=24, n_true=24, false_pos=0, false_neg=0, coef_rel_error=0.008993, representable=1, deriv_nrmse=0.01142, deriv_finite=1, forecast_failure_rate=0, forecast_nrmse_h0.1=0.02053, forecast_nrmse_h0.25=0.2177, forecast_nrmse_h0.5=0.8554, forecast_nrmse_h1=1.11, vpt_mean=2.54, vpt_censored_frac=0, t.fit_s_median=0.01138, t.fit_repeats=1, t.fit_warmups=0, t.predict_s=0.001731, t.simulate_s=0.5536, t.worker_total_s=0.5697, t.harness_wall_s=19.97 |  |
