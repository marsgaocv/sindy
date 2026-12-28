# Run report R20261227-171713-m5a-timing-rep-v1-m5a_batched-3224

- protocol: `m5a-timing-rep-v1` sha256 `4849fd14bd3b`
- adapter: `m5a_batched` env `sindy-dev` freeze `26747457afa514f9`
- code: `{'commit': '2d1c43ae6f2e357f10fdb247de69d48c342f4d21', 'dirty': False, 'dirty_hash': None, 'branch': 'worktree-agent-a3676dc11c9da3968'}`
- state: `completed` counts `{'completed': 8}`

| case | status | metrics | reason |
|---|---|---|---|
| m5a/batched/s0/r0/cell=t_mx_B1024 | completed | mismatches=0, speedup_median_pair=1.413, speedup_min_pair=1.156, speedup_ratio_of_medians=1.369, opt_speedup_median_pair=1.541, rss_increase_ratio=0, t.cell_s=103.8, t.worker_total_s=103.8, t.harness_wall_s=104.4 |  |
| m5a/batched/s0/r0/cell=t_mx_B128 | completed | mismatches=0, speedup_median_pair=1.389, speedup_min_pair=1.257, speedup_ratio_of_medians=1.552, opt_speedup_median_pair=1.512, rss_increase_ratio=0, t.cell_s=16.59, t.worker_total_s=16.59, t.harness_wall_s=17.14 |  |
| m5a/batched/s0/r0/cell=t_ns_B1024 | completed | mismatches=0, speedup_median_pair=1.393, speedup_min_pair=0.8582, speedup_ratio_of_medians=1.148, opt_speedup_median_pair=1.378, rss_increase_ratio=0, t.cell_s=158.2, t.worker_total_s=158.2, t.harness_wall_s=159.7 |  |
| m5a/batched/s0/r0/cell=t_ns_B128 | completed | mismatches=0, speedup_median_pair=1.24, speedup_min_pair=1.215, speedup_ratio_of_medians=1.238, opt_speedup_median_pair=1.336, rss_increase_ratio=0, t.cell_s=32.17, t.worker_total_s=32.17, t.harness_wall_s=32.94 |  |
| m5a/batched/s0/r0/cell=t_rd_B1024 | completed | mismatches=0, speedup_median_pair=1.12, speedup_min_pair=0.5561, speedup_ratio_of_medians=1.107, opt_speedup_median_pair=1.427, rss_increase_ratio=0, t.cell_s=101.5, t.worker_total_s=101.5, t.harness_wall_s=102.1 |  |
| m5a/batched/s0/r0/cell=t_rd_B128 | completed | mismatches=0, speedup_median_pair=1.257, speedup_min_pair=1.24, speedup_ratio_of_medians=1.259, opt_speedup_median_pair=1.449, rss_increase_ratio=0, t.cell_s=11.97, t.worker_total_s=11.97, t.harness_wall_s=12.53 |  |
| m5a/batched/s0/r0/cell=t_wc_B1024 | completed | mismatches=0, speedup_median_pair=1.671, speedup_min_pair=0.936, speedup_ratio_of_medians=2.286, opt_speedup_median_pair=2.016, rss_increase_ratio=0, t.cell_s=168.6, t.worker_total_s=168.6, t.harness_wall_s=170.5 |  |
| m5a/batched/s0/r0/cell=t_wc_B128 | completed | mismatches=0, speedup_median_pair=1.651, speedup_min_pair=1.604, speedup_ratio_of_medians=1.604, opt_speedup_median_pair=1.983, rss_increase_ratio=0, t.cell_s=14.9, t.worker_total_s=14.9, t.harness_wall_s=16.29 |  |
