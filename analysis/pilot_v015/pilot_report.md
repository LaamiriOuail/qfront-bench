# Pilot report: pilot_v015

## 1. Seed count (pre-registered rule, section 7.1)

- cells: 96 from 2 datasets and 8 seeds; mean Delta +0.03 pt (pilot only: not a result)
- seed SD of Delta: **0.49 pt** (14 degrees of freedom), 80 % upper bound **0.59 pt**; cell SD: 1.62 pt
- rule on the upper bound: <= 3.3 pt -> 10 seeds, 3.3-4.7 -> 20, > 4.7 -> 30 => **n_core = 10**
- on the simulated encodings only (Delta_sim): seed SD 0.52 pt
- power of the confirmatory H3 test (mean Delta < +1 pt, at the strictest Holm level 0.05/3; 21 effective datasets, n_core = 10, true gap 0, seed SD at its upper bound): 0.99 if the gap spread between datasets is 1 pt, 0.51 if 2 pt

## 2. Tuned values at the edge of their range

```
encoding model param  n  share_at_edge  low_edge  flag
      E1   fqk     s 96          0.073     0.010 False
      E1   fqk     C 96          0.052     0.010 False
      E1   pqk     s 96          0.052     0.010 False
      E1   pqk     C 96          0.094     0.000 False
      E1   pqk gamma 96          0.125     0.031  True
      E5   fqk     s 96          0.031     0.010 False
      E5   fqk     C 96          0.104     0.021  True
      E5   pqk     s 96          0.031     0.010 False
      E5   pqk     C 96          0.094     0.000 False
      E5   pqk gamma 96          0.104     0.000  True
      E6   fqk     s 96          0.000     0.000 False
      E6   fqk     C 96          0.125     0.021  True
      E6   pqk     s 96          0.010     0.000 False
      E6   pqk     C 96          0.167     0.021  True
      E6   pqk gamma 96          0.135     0.010  True
```

- **widen these ranges before the freeze:** E1/pqk gamma, E5/fqk C, E5/pqk gamma, E6/fqk C, E6/pqk C, E6/pqk gamma

## 2b. Tuning budget T

```
    family  runs  decides  mean_gain_U_pt  mean_gain_V_pt  flag
    fqk/E1    96     True           0.076           0.103 False
    fqk/E5    96     True           0.018           0.093 False
    fqk/E6    96     True           0.156           0.152 False
       gbt    96     True           0.050           0.031 False
linear_svm    96     True          -0.008          -0.004 False
     poly2    96    False           0.339           0.283 False
    pqk/E1    96     True           0.205           0.213 False
    pqk/E5    96     True           0.438           0.360  True
    pqk/E6    96     True           0.408           0.432  True
   rbf_svm    96     True           0.037           0.085 False
      twin   192    False           0.024           0.022 False
```

- **double T for every model:** pqk/E5, pqk/E6

## 2c. Failed cells, identity checks and lost metrics

- none

## 3. Time and memory per task

- the pilot ran a slice ({'dr': ['pca', 'nca', 'umap'], 'R': [2, 8], 'encoding': ['E1', 'E5', 'E6']}); full-task times below are the conservative extrapolation of `full_task_estimate` (median 22.2 min, longest 0.48 h, against 14.1 min measured)
- **not covered:** the DR arms ['kernel_pca', 'fastica', 'autoencoder', 'random_projection', 'mutual_info'] were not in the slice; their fit time (the autoencoder's 500 epochs in particular) must be checked before the time limit is fixed
- 48 finished tasks: median 22.2 min, longest 0.48 h
- peak memory: median 1.09 GB, largest 1.23 GB
- recommended Slurm: `--time=00:43:00`, `--mem=16G`
- Phase I at n_core = 10: 2480 tasks x median time x 1 CPUs = about **917 core-hours** (pilot datasets may not be typical; compare with the 27 000 requested)

### Time and memory per pipeline step

```
                      n  wall_h_total  wall_s_median  wall_s_max  cpu_efficiency_median  peak_rss_gb_max  share_of_time
step                                                                                                                   
quantum_tune        288         6.305         66.799     223.602                  0.174            1.234          0.571
classical_tune      288         1.538         22.968      55.934                  0.174            0.981          0.139
kernel_diagnostics  960         1.240          6.310      14.486                  0.176            1.100          0.112
surrogate_tune      288         1.199         14.301      36.367                  0.175            0.981          0.109
dr_fit               96         0.251          6.021      68.106                  0.172            0.981          0.023
dr_transform_scale   96         0.240          0.075      39.404                  0.169            0.981          0.022
split                48         0.164         12.480      22.807                  0.174            0.843          0.015
preservation         96         0.042          1.517       2.791                  0.177            0.981          0.004
load_data            48         0.031          1.496       7.010                  0.173            0.843          0.003
preprocess           48         0.026          1.300       5.301                  0.173            0.843          0.002
checkpoint_write     96         0.004          0.123       0.521                  0.147            0.981          0.000
features_write       96         0.001          0.013       0.104                    NaN            0.981          0.000
identity_check       96         0.000          0.008       0.184                    NaN            0.981          0.000
```

Quantum tuning, median wall seconds (rows: encoding; columns: R):

```
R          2.0    8.0
encoding             
E1        52.6  106.6
E5        31.9   99.3
E6        32.9  175.7
```

Quantum tuning, largest step peak memory in GB:

```
R          2.0   8.0
encoding            
E1        0.89  1.23
E5        0.91  0.98
E6        0.98  0.99
```
