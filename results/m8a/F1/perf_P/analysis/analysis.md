# perf_P: randomized multi-arm timing

Blocks 12; interfered blocks none; median run frequency 3411980.0966584394 kHz.

## vs M7: primary (all blocks)

| case | arm | n | geomean | 95% CI | p_holm | verdict | orig. rule |
|---|---|---|---|---|---|---|---|
| derivative | A4 | 12 | 0.957 | 0.872–1.026 | 1 | no_detectable_change |  |
| fit | A4 | 12 | 0.986 | 0.893–1.093 | 1 | no_detectable_change |  |
| library_build | A4 | 12 | 1.005 | 0.936–1.074 | 1 | no_detectable_change |  |
| pde_grid_X128 | A4 | 12 | 1.026 | 0.958–1.109 | 1 | no_detectable_change |  |
| pde_grid_X256 | A4 | 12 | 1.016 | 0.972–1.072 | 1 | no_detectable_change |  |
| pde_grid_X512 | A4 | 12 | 1.003 | 0.979–1.024 | 1 | no_detectable_change |  |
| pde_grid_X64 | A4 | 12 | 1.031 | 0.933–1.146 | 1 | no_detectable_change |  |
| predict_one | A4 | 12 | 1.060 | 1.008–1.126 | 1 | slower |  |
| rollout | A4 | 12 | 0.925 | 0.824–1.004 | 1 | no_detectable_change |  |
| solve | A4 | 12 | 0.905 | 0.811–0.995 | 1 | faster |  |
| sweep_features_deg2 | A4 | 12 | 1.033 | 0.978–1.116 | 1 | no_detectable_change |  |
| sweep_features_deg3 | A4 | 12 | 0.937 | 0.857–1.009 | 1 | no_detectable_change |  |
| sweep_features_deg4 | A4 | 12 | 0.985 | 0.938–1.032 | 1 | no_detectable_change |  |
| sweep_features_deg5 | A4 | 12 | 0.997 | 0.969–1.021 | 1 | no_detectable_change |  |
| sweep_length_T1000 | A4 | 12 | 1.042 | 0.988–1.130 | 1 | no_detectable_change |  |
| sweep_length_T16000 | A4 | 12 | 1.017 | 0.993–1.040 | 1 | no_detectable_change |  |
| sweep_length_T4000 | A4 | 12 | 1.032 | 0.980–1.115 | 1 | no_detectable_change |  |
| sweep_length_T64000 | A4 | 12 | 1.005 | 0.991–1.019 | 1 | no_detectable_change |  |
| sweep_state_dim_D12 | A4 | 12 | 1.002 | 0.974–1.027 | 1 | no_detectable_change |  |
| sweep_state_dim_D24 | A4 | 12 | 1.002 | 0.988–1.015 | 1 | no_detectable_change |  |
| sweep_state_dim_D48 | A4 | 12 | 1.004 | 0.981–1.024 | 1 | no_detectable_change |  |
| sweep_state_dim_D6 | A4 | 12 | 0.949 | 0.854–1.026 | 1 | no_detectable_change |  |
| sweep_systems_B1 | A4 | 12 | 1.051 | 0.993–1.140 | 1 | no_detectable_change |  |
| sweep_systems_B16 | A4 | 12 | 0.986 | 0.970–1.000 | 1 | no_detectable_change |  |
| sweep_systems_B4 | A4 | 12 | 1.048 | 1.000–1.137 | 1 | no_detectable_change |  |
| sweep_systems_B64 | A4 | 12 | 0.982 | 0.951–1.003 | 1 | no_detectable_change |  |
| tuning_grid | A4 | 12 | 1.004 | 0.977–1.025 | 1 | no_detectable_change |  |
| tuning_native | A4 | 12 | 1.016 | 1.005–1.031 | 0.557 | no_detectable_change |  |
| derivative | A5 | 12 | 0.389 | 0.345–0.437 | 0.041 | faster | faster |
| fit | A5 | 12 | 0.877 | 0.818–0.929 | 0.041 | faster | faster |
| library_build | A5 | 12 | 0.778 | 0.728–0.820 | 0.041 | faster | faster |
| pde_grid_X128 | A5 | 12 | 0.987 | 0.955–1.033 | 1 | no_detectable_change |  |
| pde_grid_X256 | A5 | 12 | 0.974 | 0.957–0.988 | 0.0908 | no_detectable_change |  |
| pde_grid_X512 | A5 | 12 | 0.968 | 0.948–0.986 | 0.0908 | no_detectable_change |  |
| pde_grid_X64 | A5 | 12 | 1.039 | 0.981–1.114 | 1 | no_detectable_change |  |
| predict_one | A5 | 12 | 0.793 | 0.782–0.804 | 0.041 | faster | faster |
| rollout | A5 | 12 | 0.928 | 0.830–1.004 | 1 | no_detectable_change |  |
| solve | A5 | 12 | 0.931 | 0.858–0.995 | 1 | faster |  |
| sweep_features_deg2 | A5 | 12 | 0.919 | 0.898–0.944 | 0.0635 | faster |  |
| sweep_features_deg3 | A5 | 12 | 0.934 | 0.835–1.041 | 1 | no_detectable_change |  |
| sweep_features_deg4 | A5 | 12 | 0.992 | 0.949–1.042 | 1 | no_detectable_change |  |
| sweep_features_deg5 | A5 | 12 | 1.019 | 0.970–1.104 | 1 | no_detectable_change |  |
| sweep_length_T1000 | A5 | 12 | 0.862 | 0.792–0.910 | 0.041 | faster | faster |
| sweep_length_T16000 | A5 | 12 | 0.971 | 0.894–1.052 | 1 | no_detectable_change |  |
| sweep_length_T4000 | A5 | 12 | 0.932 | 0.910–0.955 | 0.0635 | faster |  |
| sweep_length_T64000 | A5 | 12 | 0.974 | 0.945–1.014 | 1 | no_detectable_change |  |
| sweep_state_dim_D12 | A5 | 12 | 1.024 | 0.966–1.115 | 1 | no_detectable_change |  |
| sweep_state_dim_D24 | A5 | 12 | 0.968 | 0.960–0.976 | 0.041 | no_detectable_change |  |
| sweep_state_dim_D48 | A5 | 12 | 0.998 | 0.973–1.017 | 1 | no_detectable_change |  |
| sweep_state_dim_D6 | A5 | 12 | 0.930 | 0.848–0.998 | 1 | faster |  |
| sweep_systems_B1 | A5 | 12 | 0.892 | 0.885–0.899 | 0.041 | faster | faster |
| sweep_systems_B16 | A5 | 12 | 0.887 | 0.870–0.903 | 0.041 | faster | faster |
| sweep_systems_B4 | A5 | 12 | 0.921 | 0.880–0.998 | 1 | faster |  |
| sweep_systems_B64 | A5 | 12 | 0.886 | 0.858–0.907 | 0.041 | faster | faster |
| tuning_grid | A5 | 12 | 0.875 | 0.862–0.896 | 0.041 | faster | faster |
| tuning_native | A5 | 12 | 0.988 | 0.983–0.996 | 1 | no_detectable_change |  |
| derivative | F1 | 12 | 0.398 | 0.353–0.442 | 0.041 | faster | faster |
| fit | F1 | 12 | 0.939 | 0.859–1.038 | 1 | no_detectable_change |  |
| library_build | F1 | 12 | 0.765 | 0.724–0.803 | 0.041 | faster | faster |
| pde_grid_X128 | F1 | 12 | 1.014 | 0.976–1.066 | 1 | no_detectable_change |  |
| pde_grid_X256 | F1 | 12 | 0.986 | 0.969–1.005 | 1 | no_detectable_change |  |
| pde_grid_X512 | F1 | 12 | 1.000 | 0.986–1.014 | 1 | no_detectable_change |  |
| pde_grid_X64 | F1 | 12 | 0.999 | 0.945–1.077 | 1 | no_detectable_change |  |
| predict_one | F1 | 12 | 0.821 | 0.790–0.859 | 0.041 | faster | faster |
| rollout | F1 | 12 | 0.953 | 0.847–1.045 | 1 | no_detectable_change |  |
| solve | F1 | 12 | 0.921 | 0.798–1.054 | 1 | no_detectable_change |  |
| sweep_features_deg2 | F1 | 12 | 0.911 | 0.883–0.934 | 0.041 | faster | faster |
| sweep_features_deg3 | F1 | 12 | 0.891 | 0.821–0.958 | 0.951 | faster |  |
| sweep_features_deg4 | F1 | 12 | 0.943 | 0.905–0.982 | 1 | faster |  |
| sweep_features_deg5 | F1 | 12 | 0.953 | 0.927–0.972 | 0.041 | no_detectable_change |  |
| sweep_length_T1000 | F1 | 12 | 0.874 | 0.802–0.922 | 0.041 | faster | faster |
| sweep_length_T16000 | F1 | 12 | 0.921 | 0.856–0.989 | 1 | faster |  |
| sweep_length_T4000 | F1 | 12 | 1.006 | 0.927–1.107 | 1 | no_detectable_change |  |
| sweep_length_T64000 | F1 | 12 | 0.963 | 0.950–0.976 | 0.0635 | no_detectable_change |  |
| sweep_state_dim_D12 | F1 | 12 | 0.972 | 0.951–0.993 | 1 | no_detectable_change |  |
| sweep_state_dim_D24 | F1 | 12 | 0.983 | 0.961–1.010 | 1 | no_detectable_change |  |
| sweep_state_dim_D48 | F1 | 12 | 1.008 | 0.997–1.020 | 1 | no_detectable_change |  |
| sweep_state_dim_D6 | F1 | 12 | 0.916 | 0.807–1.038 | 1 | no_detectable_change |  |
| sweep_systems_B1 | F1 | 12 | 0.894 | 0.880–0.907 | 0.041 | faster | faster |
| sweep_systems_B16 | F1 | 12 | 0.921 | 0.878–0.994 | 1 | faster |  |
| sweep_systems_B4 | F1 | 12 | 0.932 | 0.887–1.017 | 1 | no_detectable_change |  |
| sweep_systems_B64 | F1 | 12 | 0.896 | 0.875–0.914 | 0.041 | faster | faster |
| tuning_grid | F1 | 12 | 0.862 | 0.837–0.880 | 0.041 | faster | faster |
| tuning_native | F1 | 12 | 1.004 | 0.985–1.030 | 1 | no_detectable_change |  |

## vs M7: sensitivity (12 clean blocks)

| case | arm | n | geomean | 95% CI | p_holm | verdict | orig. rule |
|---|---|---|---|---|---|---|---|
| derivative | A4 | 12 | 0.957 | 0.872–1.026 | 1 | no_detectable_change |  |
| fit | A4 | 12 | 0.986 | 0.893–1.093 | 1 | no_detectable_change |  |
| library_build | A4 | 12 | 1.005 | 0.936–1.074 | 1 | no_detectable_change |  |
| pde_grid_X128 | A4 | 12 | 1.026 | 0.958–1.109 | 1 | no_detectable_change |  |
| pde_grid_X256 | A4 | 12 | 1.016 | 0.972–1.072 | 1 | no_detectable_change |  |
| pde_grid_X512 | A4 | 12 | 1.003 | 0.979–1.024 | 1 | no_detectable_change |  |
| pde_grid_X64 | A4 | 12 | 1.031 | 0.933–1.146 | 1 | no_detectable_change |  |
| predict_one | A4 | 12 | 1.060 | 1.008–1.126 | 1 | slower |  |
| rollout | A4 | 12 | 0.925 | 0.824–1.004 | 1 | no_detectable_change |  |
| solve | A4 | 12 | 0.905 | 0.811–0.995 | 1 | faster |  |
| sweep_features_deg2 | A4 | 12 | 1.033 | 0.978–1.116 | 1 | no_detectable_change |  |
| sweep_features_deg3 | A4 | 12 | 0.937 | 0.857–1.009 | 1 | no_detectable_change |  |
| sweep_features_deg4 | A4 | 12 | 0.985 | 0.938–1.032 | 1 | no_detectable_change |  |
| sweep_features_deg5 | A4 | 12 | 0.997 | 0.969–1.021 | 1 | no_detectable_change |  |
| sweep_length_T1000 | A4 | 12 | 1.042 | 0.988–1.130 | 1 | no_detectable_change |  |
| sweep_length_T16000 | A4 | 12 | 1.017 | 0.993–1.040 | 1 | no_detectable_change |  |
| sweep_length_T4000 | A4 | 12 | 1.032 | 0.980–1.115 | 1 | no_detectable_change |  |
| sweep_length_T64000 | A4 | 12 | 1.005 | 0.991–1.019 | 1 | no_detectable_change |  |
| sweep_state_dim_D12 | A4 | 12 | 1.002 | 0.974–1.027 | 1 | no_detectable_change |  |
| sweep_state_dim_D24 | A4 | 12 | 1.002 | 0.988–1.015 | 1 | no_detectable_change |  |
| sweep_state_dim_D48 | A4 | 12 | 1.004 | 0.981–1.024 | 1 | no_detectable_change |  |
| sweep_state_dim_D6 | A4 | 12 | 0.949 | 0.854–1.026 | 1 | no_detectable_change |  |
| sweep_systems_B1 | A4 | 12 | 1.051 | 0.993–1.140 | 1 | no_detectable_change |  |
| sweep_systems_B16 | A4 | 12 | 0.986 | 0.970–1.000 | 1 | no_detectable_change |  |
| sweep_systems_B4 | A4 | 12 | 1.048 | 1.000–1.137 | 1 | no_detectable_change |  |
| sweep_systems_B64 | A4 | 12 | 0.982 | 0.951–1.003 | 1 | no_detectable_change |  |
| tuning_grid | A4 | 12 | 1.004 | 0.977–1.025 | 1 | no_detectable_change |  |
| tuning_native | A4 | 12 | 1.016 | 1.005–1.031 | 0.557 | no_detectable_change |  |
| derivative | A5 | 12 | 0.389 | 0.345–0.437 | 0.041 | faster | faster |
| fit | A5 | 12 | 0.877 | 0.818–0.929 | 0.041 | faster | faster |
| library_build | A5 | 12 | 0.778 | 0.728–0.820 | 0.041 | faster | faster |
| pde_grid_X128 | A5 | 12 | 0.987 | 0.955–1.033 | 1 | no_detectable_change |  |
| pde_grid_X256 | A5 | 12 | 0.974 | 0.957–0.988 | 0.0908 | no_detectable_change |  |
| pde_grid_X512 | A5 | 12 | 0.968 | 0.948–0.986 | 0.0908 | no_detectable_change |  |
| pde_grid_X64 | A5 | 12 | 1.039 | 0.981–1.114 | 1 | no_detectable_change |  |
| predict_one | A5 | 12 | 0.793 | 0.782–0.804 | 0.041 | faster | faster |
| rollout | A5 | 12 | 0.928 | 0.830–1.004 | 1 | no_detectable_change |  |
| solve | A5 | 12 | 0.931 | 0.858–0.995 | 1 | faster |  |
| sweep_features_deg2 | A5 | 12 | 0.919 | 0.898–0.944 | 0.0635 | faster |  |
| sweep_features_deg3 | A5 | 12 | 0.934 | 0.835–1.041 | 1 | no_detectable_change |  |
| sweep_features_deg4 | A5 | 12 | 0.992 | 0.949–1.042 | 1 | no_detectable_change |  |
| sweep_features_deg5 | A5 | 12 | 1.019 | 0.970–1.104 | 1 | no_detectable_change |  |
| sweep_length_T1000 | A5 | 12 | 0.862 | 0.792–0.910 | 0.041 | faster | faster |
| sweep_length_T16000 | A5 | 12 | 0.971 | 0.894–1.052 | 1 | no_detectable_change |  |
| sweep_length_T4000 | A5 | 12 | 0.932 | 0.910–0.955 | 0.0635 | faster |  |
| sweep_length_T64000 | A5 | 12 | 0.974 | 0.945–1.014 | 1 | no_detectable_change |  |
| sweep_state_dim_D12 | A5 | 12 | 1.024 | 0.966–1.115 | 1 | no_detectable_change |  |
| sweep_state_dim_D24 | A5 | 12 | 0.968 | 0.960–0.976 | 0.041 | no_detectable_change |  |
| sweep_state_dim_D48 | A5 | 12 | 0.998 | 0.973–1.017 | 1 | no_detectable_change |  |
| sweep_state_dim_D6 | A5 | 12 | 0.930 | 0.848–0.998 | 1 | faster |  |
| sweep_systems_B1 | A5 | 12 | 0.892 | 0.885–0.899 | 0.041 | faster | faster |
| sweep_systems_B16 | A5 | 12 | 0.887 | 0.870–0.903 | 0.041 | faster | faster |
| sweep_systems_B4 | A5 | 12 | 0.921 | 0.880–0.998 | 1 | faster |  |
| sweep_systems_B64 | A5 | 12 | 0.886 | 0.858–0.907 | 0.041 | faster | faster |
| tuning_grid | A5 | 12 | 0.875 | 0.862–0.896 | 0.041 | faster | faster |
| tuning_native | A5 | 12 | 0.988 | 0.983–0.996 | 1 | no_detectable_change |  |
| derivative | F1 | 12 | 0.398 | 0.353–0.442 | 0.041 | faster | faster |
| fit | F1 | 12 | 0.939 | 0.859–1.038 | 1 | no_detectable_change |  |
| library_build | F1 | 12 | 0.765 | 0.724–0.803 | 0.041 | faster | faster |
| pde_grid_X128 | F1 | 12 | 1.014 | 0.976–1.066 | 1 | no_detectable_change |  |
| pde_grid_X256 | F1 | 12 | 0.986 | 0.969–1.005 | 1 | no_detectable_change |  |
| pde_grid_X512 | F1 | 12 | 1.000 | 0.986–1.014 | 1 | no_detectable_change |  |
| pde_grid_X64 | F1 | 12 | 0.999 | 0.945–1.077 | 1 | no_detectable_change |  |
| predict_one | F1 | 12 | 0.821 | 0.790–0.859 | 0.041 | faster | faster |
| rollout | F1 | 12 | 0.953 | 0.847–1.045 | 1 | no_detectable_change |  |
| solve | F1 | 12 | 0.921 | 0.798–1.054 | 1 | no_detectable_change |  |
| sweep_features_deg2 | F1 | 12 | 0.911 | 0.883–0.934 | 0.041 | faster | faster |
| sweep_features_deg3 | F1 | 12 | 0.891 | 0.821–0.958 | 0.951 | faster |  |
| sweep_features_deg4 | F1 | 12 | 0.943 | 0.905–0.982 | 1 | faster |  |
| sweep_features_deg5 | F1 | 12 | 0.953 | 0.927–0.972 | 0.041 | no_detectable_change |  |
| sweep_length_T1000 | F1 | 12 | 0.874 | 0.802–0.922 | 0.041 | faster | faster |
| sweep_length_T16000 | F1 | 12 | 0.921 | 0.856–0.989 | 1 | faster |  |
| sweep_length_T4000 | F1 | 12 | 1.006 | 0.927–1.107 | 1 | no_detectable_change |  |
| sweep_length_T64000 | F1 | 12 | 0.963 | 0.950–0.976 | 0.0635 | no_detectable_change |  |
| sweep_state_dim_D12 | F1 | 12 | 0.972 | 0.951–0.993 | 1 | no_detectable_change |  |
| sweep_state_dim_D24 | F1 | 12 | 0.983 | 0.961–1.010 | 1 | no_detectable_change |  |
| sweep_state_dim_D48 | F1 | 12 | 1.008 | 0.997–1.020 | 1 | no_detectable_change |  |
| sweep_state_dim_D6 | F1 | 12 | 0.916 | 0.807–1.038 | 1 | no_detectable_change |  |
| sweep_systems_B1 | F1 | 12 | 0.894 | 0.880–0.907 | 0.041 | faster | faster |
| sweep_systems_B16 | F1 | 12 | 0.921 | 0.878–0.994 | 1 | faster |  |
| sweep_systems_B4 | F1 | 12 | 0.932 | 0.887–1.017 | 1 | no_detectable_change |  |
| sweep_systems_B64 | F1 | 12 | 0.896 | 0.875–0.914 | 0.041 | faster | faster |
| tuning_grid | F1 | 12 | 0.862 | 0.837–0.880 | 0.041 | faster | faster |
| tuning_native | F1 | 12 | 1.004 | 0.985–1.030 | 1 | no_detectable_change |  |

## vs A5: primary (all blocks)

| case | arm | n | geomean | 95% CI | p_holm | verdict | orig. rule |
|---|---|---|---|---|---|---|---|
| derivative | A4 | 12 | 2.461 | 2.273–2.598 | 0.041 | slower | slower |
| fit | A4 | 12 | 1.124 | 1.082–1.197 | 0.041 | slower | slower |
| library_build | A4 | 12 | 1.292 | 1.204–1.384 | 0.0625 | slower |  |
| pde_grid_X128 | A4 | 12 | 1.040 | 0.934–1.139 | 1 | no_detectable_change |  |
| pde_grid_X256 | A4 | 12 | 1.042 | 0.998–1.099 | 1 | no_detectable_change |  |
| pde_grid_X512 | A4 | 12 | 1.036 | 1.027–1.046 | 0.041 | no_detectable_change |  |
| pde_grid_X64 | A4 | 12 | 0.992 | 0.917–1.074 | 1 | no_detectable_change |  |
| predict_one | A4 | 12 | 1.337 | 1.271–1.422 | 0.041 | slower | slower |
| rollout | A4 | 12 | 0.997 | 0.985–1.010 | 1 | no_detectable_change |  |
| solve | A4 | 12 | 0.972 | 0.906–1.014 | 1 | no_detectable_change |  |
| sweep_features_deg2 | A4 | 12 | 1.124 | 1.066–1.218 | 0.0625 | slower |  |
| sweep_features_deg3 | A4 | 12 | 1.003 | 0.929–1.066 | 1 | no_detectable_change |  |
| sweep_features_deg4 | A4 | 12 | 0.993 | 0.938–1.044 | 1 | no_detectable_change |  |
| sweep_features_deg5 | A4 | 12 | 0.979 | 0.905–1.034 | 1 | no_detectable_change |  |
| sweep_length_T1000 | A4 | 12 | 1.209 | 1.120–1.349 | 0.041 | slower | slower |
| sweep_length_T16000 | A4 | 12 | 1.047 | 0.970–1.135 | 1 | no_detectable_change |  |
| sweep_length_T4000 | A4 | 12 | 1.108 | 1.051–1.200 | 0.0625 | slower |  |
| sweep_length_T64000 | A4 | 12 | 1.033 | 0.997–1.060 | 1 | no_detectable_change |  |
| sweep_state_dim_D12 | A4 | 12 | 0.979 | 0.900–1.045 | 1 | no_detectable_change |  |
| sweep_state_dim_D24 | A4 | 12 | 1.035 | 1.021–1.051 | 0.041 | no_detectable_change |  |
| sweep_state_dim_D48 | A4 | 12 | 1.006 | 0.997–1.014 | 1 | no_detectable_change |  |
| sweep_state_dim_D6 | A4 | 12 | 1.021 | 0.931–1.092 | 1 | no_detectable_change |  |
| sweep_systems_B1 | A4 | 12 | 1.178 | 1.114–1.277 | 0.041 | slower | slower |
| sweep_systems_B16 | A4 | 12 | 1.111 | 1.097–1.125 | 0.041 | slower | slower |
| sweep_systems_B4 | A4 | 12 | 1.139 | 1.024–1.273 | 1 | slower |  |
| sweep_systems_B64 | A4 | 12 | 1.108 | 1.100–1.116 | 0.041 | slower | slower |
| tuning_grid | A4 | 12 | 1.147 | 1.116–1.175 | 0.041 | slower | slower |
| tuning_native | A4 | 12 | 1.028 | 1.014–1.046 | 0.139 | no_detectable_change |  |
| derivative | F1 | 12 | 1.023 | 0.971–1.079 | 1 | no_detectable_change |  |
| fit | F1 | 12 | 1.070 | 1.002–1.165 | 1 | slower |  |
| library_build | F1 | 12 | 0.983 | 0.937–1.024 | 1 | no_detectable_change |  |
| pde_grid_X128 | F1 | 12 | 1.028 | 0.966–1.096 | 1 | no_detectable_change |  |
| pde_grid_X256 | F1 | 12 | 1.012 | 0.992–1.042 | 1 | no_detectable_change |  |
| pde_grid_X512 | F1 | 12 | 1.032 | 1.007–1.062 | 1 | no_detectable_change |  |
| pde_grid_X64 | F1 | 12 | 0.961 | 0.905–1.011 | 1 | no_detectable_change |  |
| predict_one | F1 | 12 | 1.036 | 0.998–1.082 | 1 | no_detectable_change |  |
| rollout | F1 | 12 | 1.027 | 1.003–1.064 | 1 | no_detectable_change |  |
| solve | F1 | 12 | 0.989 | 0.896–1.091 | 1 | no_detectable_change |  |
| sweep_features_deg2 | F1 | 12 | 0.991 | 0.954–1.025 | 1 | no_detectable_change |  |
| sweep_features_deg3 | F1 | 12 | 0.954 | 0.855–1.074 | 1 | no_detectable_change |  |
| sweep_features_deg4 | F1 | 12 | 0.950 | 0.898–1.005 | 1 | no_detectable_change |  |
| sweep_features_deg5 | F1 | 12 | 0.935 | 0.860–0.992 | 1 | faster |  |
| sweep_length_T1000 | F1 | 12 | 1.014 | 1.004–1.025 | 1 | no_detectable_change |  |
| sweep_length_T16000 | F1 | 12 | 0.948 | 0.876–1.038 | 1 | no_detectable_change |  |
| sweep_length_T4000 | F1 | 12 | 1.079 | 0.993–1.194 | 1 | no_detectable_change |  |
| sweep_length_T64000 | F1 | 12 | 0.989 | 0.958–1.013 | 1 | no_detectable_change |  |
| sweep_state_dim_D12 | F1 | 12 | 0.949 | 0.880–1.005 | 1 | no_detectable_change |  |
| sweep_state_dim_D24 | F1 | 12 | 1.015 | 0.991–1.049 | 1 | no_detectable_change |  |
| sweep_state_dim_D48 | F1 | 12 | 1.010 | 0.991–1.036 | 1 | no_detectable_change |  |
| sweep_state_dim_D6 | F1 | 12 | 0.985 | 0.879–1.072 | 1 | no_detectable_change |  |
| sweep_systems_B1 | F1 | 12 | 1.002 | 0.988–1.016 | 1 | no_detectable_change |  |
| sweep_systems_B16 | F1 | 12 | 1.038 | 0.988–1.125 | 1 | no_detectable_change |  |
| sweep_systems_B4 | F1 | 12 | 1.013 | 0.898–1.141 | 1 | no_detectable_change |  |
| sweep_systems_B64 | F1 | 12 | 1.011 | 0.999–1.025 | 1 | no_detectable_change |  |
| tuning_grid | F1 | 12 | 0.985 | 0.957–1.009 | 1 | no_detectable_change |  |
| tuning_native | F1 | 12 | 1.017 | 0.994–1.044 | 1 | no_detectable_change |  |
| derivative | M7 | 12 | 2.572 | 2.286–2.905 | 0.041 | slower | slower |
| fit | M7 | 12 | 1.140 | 1.077–1.222 | 0.041 | slower | slower |
| library_build | M7 | 12 | 1.286 | 1.218–1.374 | 0.041 | slower | slower |
| pde_grid_X128 | M7 | 12 | 1.013 | 0.968–1.047 | 1 | no_detectable_change |  |
| pde_grid_X256 | M7 | 12 | 1.027 | 1.013–1.044 | 0.0864 | no_detectable_change |  |
| pde_grid_X512 | M7 | 12 | 1.033 | 1.015–1.054 | 0.0864 | no_detectable_change |  |
| pde_grid_X64 | M7 | 12 | 0.962 | 0.896–1.019 | 1 | no_detectable_change |  |
| predict_one | M7 | 12 | 1.262 | 1.243–1.279 | 0.041 | slower | slower |
| rollout | M7 | 12 | 1.078 | 0.997–1.201 | 1 | no_detectable_change |  |
| solve | M7 | 12 | 1.074 | 1.006–1.166 | 1 | slower |  |
| sweep_features_deg2 | M7 | 12 | 1.088 | 1.060–1.113 | 0.0625 | slower |  |
| sweep_features_deg3 | M7 | 12 | 1.071 | 0.961–1.197 | 1 | no_detectable_change |  |
| sweep_features_deg4 | M7 | 12 | 1.008 | 0.959–1.053 | 1 | no_detectable_change |  |
| sweep_features_deg5 | M7 | 12 | 0.981 | 0.907–1.032 | 1 | no_detectable_change |  |
| sweep_length_T1000 | M7 | 12 | 1.160 | 1.099–1.264 | 0.041 | slower | slower |
| sweep_length_T16000 | M7 | 12 | 1.030 | 0.950–1.117 | 1 | no_detectable_change |  |
| sweep_length_T4000 | M7 | 12 | 1.073 | 1.047–1.098 | 0.0625 | slower |  |
| sweep_length_T64000 | M7 | 12 | 1.027 | 0.987–1.059 | 1 | no_detectable_change |  |
| sweep_state_dim_D12 | M7 | 12 | 0.977 | 0.898–1.035 | 1 | no_detectable_change |  |
| sweep_state_dim_D24 | M7 | 12 | 1.033 | 1.025–1.041 | 0.041 | no_detectable_change |  |
| sweep_state_dim_D48 | M7 | 12 | 1.002 | 0.983–1.028 | 1 | no_detectable_change |  |
| sweep_state_dim_D6 | M7 | 12 | 1.076 | 1.002–1.179 | 1 | slower |  |
| sweep_systems_B1 | M7 | 12 | 1.121 | 1.112–1.130 | 0.041 | slower | slower |
| sweep_systems_B16 | M7 | 12 | 1.127 | 1.108–1.149 | 0.041 | slower | slower |
| sweep_systems_B4 | M7 | 12 | 1.086 | 1.002–1.136 | 1 | slower |  |
| sweep_systems_B64 | M7 | 12 | 1.128 | 1.103–1.166 | 0.041 | slower | slower |
| tuning_grid | M7 | 12 | 1.143 | 1.116–1.160 | 0.041 | slower | slower |
| tuning_native | M7 | 12 | 1.012 | 1.004–1.018 | 1 | no_detectable_change |  |

## vs A5: sensitivity (12 clean blocks)

| case | arm | n | geomean | 95% CI | p_holm | verdict | orig. rule |
|---|---|---|---|---|---|---|---|
| derivative | A4 | 12 | 2.461 | 2.273–2.598 | 0.041 | slower | slower |
| fit | A4 | 12 | 1.124 | 1.082–1.197 | 0.041 | slower | slower |
| library_build | A4 | 12 | 1.292 | 1.204–1.384 | 0.0625 | slower |  |
| pde_grid_X128 | A4 | 12 | 1.040 | 0.934–1.139 | 1 | no_detectable_change |  |
| pde_grid_X256 | A4 | 12 | 1.042 | 0.998–1.099 | 1 | no_detectable_change |  |
| pde_grid_X512 | A4 | 12 | 1.036 | 1.027–1.046 | 0.041 | no_detectable_change |  |
| pde_grid_X64 | A4 | 12 | 0.992 | 0.917–1.074 | 1 | no_detectable_change |  |
| predict_one | A4 | 12 | 1.337 | 1.271–1.422 | 0.041 | slower | slower |
| rollout | A4 | 12 | 0.997 | 0.985–1.010 | 1 | no_detectable_change |  |
| solve | A4 | 12 | 0.972 | 0.906–1.014 | 1 | no_detectable_change |  |
| sweep_features_deg2 | A4 | 12 | 1.124 | 1.066–1.218 | 0.0625 | slower |  |
| sweep_features_deg3 | A4 | 12 | 1.003 | 0.929–1.066 | 1 | no_detectable_change |  |
| sweep_features_deg4 | A4 | 12 | 0.993 | 0.938–1.044 | 1 | no_detectable_change |  |
| sweep_features_deg5 | A4 | 12 | 0.979 | 0.905–1.034 | 1 | no_detectable_change |  |
| sweep_length_T1000 | A4 | 12 | 1.209 | 1.120–1.349 | 0.041 | slower | slower |
| sweep_length_T16000 | A4 | 12 | 1.047 | 0.970–1.135 | 1 | no_detectable_change |  |
| sweep_length_T4000 | A4 | 12 | 1.108 | 1.051–1.200 | 0.0625 | slower |  |
| sweep_length_T64000 | A4 | 12 | 1.033 | 0.997–1.060 | 1 | no_detectable_change |  |
| sweep_state_dim_D12 | A4 | 12 | 0.979 | 0.900–1.045 | 1 | no_detectable_change |  |
| sweep_state_dim_D24 | A4 | 12 | 1.035 | 1.021–1.051 | 0.041 | no_detectable_change |  |
| sweep_state_dim_D48 | A4 | 12 | 1.006 | 0.997–1.014 | 1 | no_detectable_change |  |
| sweep_state_dim_D6 | A4 | 12 | 1.021 | 0.931–1.092 | 1 | no_detectable_change |  |
| sweep_systems_B1 | A4 | 12 | 1.178 | 1.114–1.277 | 0.041 | slower | slower |
| sweep_systems_B16 | A4 | 12 | 1.111 | 1.097–1.125 | 0.041 | slower | slower |
| sweep_systems_B4 | A4 | 12 | 1.139 | 1.024–1.273 | 1 | slower |  |
| sweep_systems_B64 | A4 | 12 | 1.108 | 1.100–1.116 | 0.041 | slower | slower |
| tuning_grid | A4 | 12 | 1.147 | 1.116–1.175 | 0.041 | slower | slower |
| tuning_native | A4 | 12 | 1.028 | 1.014–1.046 | 0.139 | no_detectable_change |  |
| derivative | F1 | 12 | 1.023 | 0.971–1.079 | 1 | no_detectable_change |  |
| fit | F1 | 12 | 1.070 | 1.002–1.165 | 1 | slower |  |
| library_build | F1 | 12 | 0.983 | 0.937–1.024 | 1 | no_detectable_change |  |
| pde_grid_X128 | F1 | 12 | 1.028 | 0.966–1.096 | 1 | no_detectable_change |  |
| pde_grid_X256 | F1 | 12 | 1.012 | 0.992–1.042 | 1 | no_detectable_change |  |
| pde_grid_X512 | F1 | 12 | 1.032 | 1.007–1.062 | 1 | no_detectable_change |  |
| pde_grid_X64 | F1 | 12 | 0.961 | 0.905–1.011 | 1 | no_detectable_change |  |
| predict_one | F1 | 12 | 1.036 | 0.998–1.082 | 1 | no_detectable_change |  |
| rollout | F1 | 12 | 1.027 | 1.003–1.064 | 1 | no_detectable_change |  |
| solve | F1 | 12 | 0.989 | 0.896–1.091 | 1 | no_detectable_change |  |
| sweep_features_deg2 | F1 | 12 | 0.991 | 0.954–1.025 | 1 | no_detectable_change |  |
| sweep_features_deg3 | F1 | 12 | 0.954 | 0.855–1.074 | 1 | no_detectable_change |  |
| sweep_features_deg4 | F1 | 12 | 0.950 | 0.898–1.005 | 1 | no_detectable_change |  |
| sweep_features_deg5 | F1 | 12 | 0.935 | 0.860–0.992 | 1 | faster |  |
| sweep_length_T1000 | F1 | 12 | 1.014 | 1.004–1.025 | 1 | no_detectable_change |  |
| sweep_length_T16000 | F1 | 12 | 0.948 | 0.876–1.038 | 1 | no_detectable_change |  |
| sweep_length_T4000 | F1 | 12 | 1.079 | 0.993–1.194 | 1 | no_detectable_change |  |
| sweep_length_T64000 | F1 | 12 | 0.989 | 0.958–1.013 | 1 | no_detectable_change |  |
| sweep_state_dim_D12 | F1 | 12 | 0.949 | 0.880–1.005 | 1 | no_detectable_change |  |
| sweep_state_dim_D24 | F1 | 12 | 1.015 | 0.991–1.049 | 1 | no_detectable_change |  |
| sweep_state_dim_D48 | F1 | 12 | 1.010 | 0.991–1.036 | 1 | no_detectable_change |  |
| sweep_state_dim_D6 | F1 | 12 | 0.985 | 0.879–1.072 | 1 | no_detectable_change |  |
| sweep_systems_B1 | F1 | 12 | 1.002 | 0.988–1.016 | 1 | no_detectable_change |  |
| sweep_systems_B16 | F1 | 12 | 1.038 | 0.988–1.125 | 1 | no_detectable_change |  |
| sweep_systems_B4 | F1 | 12 | 1.013 | 0.898–1.141 | 1 | no_detectable_change |  |
| sweep_systems_B64 | F1 | 12 | 1.011 | 0.999–1.025 | 1 | no_detectable_change |  |
| tuning_grid | F1 | 12 | 0.985 | 0.957–1.009 | 1 | no_detectable_change |  |
| tuning_native | F1 | 12 | 1.017 | 0.994–1.044 | 1 | no_detectable_change |  |
| derivative | M7 | 12 | 2.572 | 2.286–2.905 | 0.041 | slower | slower |
| fit | M7 | 12 | 1.140 | 1.077–1.222 | 0.041 | slower | slower |
| library_build | M7 | 12 | 1.286 | 1.218–1.374 | 0.041 | slower | slower |
| pde_grid_X128 | M7 | 12 | 1.013 | 0.968–1.047 | 1 | no_detectable_change |  |
| pde_grid_X256 | M7 | 12 | 1.027 | 1.013–1.044 | 0.0864 | no_detectable_change |  |
| pde_grid_X512 | M7 | 12 | 1.033 | 1.015–1.054 | 0.0864 | no_detectable_change |  |
| pde_grid_X64 | M7 | 12 | 0.962 | 0.896–1.019 | 1 | no_detectable_change |  |
| predict_one | M7 | 12 | 1.262 | 1.243–1.279 | 0.041 | slower | slower |
| rollout | M7 | 12 | 1.078 | 0.997–1.201 | 1 | no_detectable_change |  |
| solve | M7 | 12 | 1.074 | 1.006–1.166 | 1 | slower |  |
| sweep_features_deg2 | M7 | 12 | 1.088 | 1.060–1.113 | 0.0625 | slower |  |
| sweep_features_deg3 | M7 | 12 | 1.071 | 0.961–1.197 | 1 | no_detectable_change |  |
| sweep_features_deg4 | M7 | 12 | 1.008 | 0.959–1.053 | 1 | no_detectable_change |  |
| sweep_features_deg5 | M7 | 12 | 0.981 | 0.907–1.032 | 1 | no_detectable_change |  |
| sweep_length_T1000 | M7 | 12 | 1.160 | 1.099–1.264 | 0.041 | slower | slower |
| sweep_length_T16000 | M7 | 12 | 1.030 | 0.950–1.117 | 1 | no_detectable_change |  |
| sweep_length_T4000 | M7 | 12 | 1.073 | 1.047–1.098 | 0.0625 | slower |  |
| sweep_length_T64000 | M7 | 12 | 1.027 | 0.987–1.059 | 1 | no_detectable_change |  |
| sweep_state_dim_D12 | M7 | 12 | 0.977 | 0.898–1.035 | 1 | no_detectable_change |  |
| sweep_state_dim_D24 | M7 | 12 | 1.033 | 1.025–1.041 | 0.041 | no_detectable_change |  |
| sweep_state_dim_D48 | M7 | 12 | 1.002 | 0.983–1.028 | 1 | no_detectable_change |  |
| sweep_state_dim_D6 | M7 | 12 | 1.076 | 1.002–1.179 | 1 | slower |  |
| sweep_systems_B1 | M7 | 12 | 1.121 | 1.112–1.130 | 0.041 | slower | slower |
| sweep_systems_B16 | M7 | 12 | 1.127 | 1.108–1.149 | 0.041 | slower | slower |
| sweep_systems_B4 | M7 | 12 | 1.086 | 1.002–1.136 | 1 | slower |  |
| sweep_systems_B64 | M7 | 12 | 1.128 | 1.103–1.166 | 0.041 | slower | slower |
| tuning_grid | M7 | 12 | 1.143 | 1.116–1.160 | 0.041 | slower | slower |
| tuning_native | M7 | 12 | 1.012 | 1.004–1.018 | 1 | no_detectable_change |  |

