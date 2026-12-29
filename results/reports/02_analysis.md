# Module 2: what two weeks with 40 simulated runs can and cannot settle

In-silico data throughout. The hidden truth in data/ground_truth.json is used only
to grade the analysis at the end, never to fit anything.

## 1. Audit before any model

- 40 runs, 16 protocol variants, 35 variant by line combinations
- 7 variants were run on all three lines; 5 variant by line pairs were repeated at all
- largest variance inflation factor: 264 (matrix_stiffness_kpa)
- 18 variable pairs correlate at |rho| >= 0.5 in the runs actually done
- 15 protocol variables collapse to 7 separable factors, about 5.7 runs per factor
- Pearson dispersion 19.87: run to run variation is far larger than binomial sampling of organoids (0.313 observed sd against 0.071 expected from counting alone)

Confounding between the nuisance factors (Cramer's V):

```
             line  batch  matrix_lot  operator  plate
line        1.000  0.361       0.193     0.154  0.388
batch       0.361  1.000       0.700     0.768  0.524
matrix_lot  0.193  0.700       1.000     0.657  0.607
operator    0.154  0.768       0.657     1.000  0.672
plate       0.388  0.524       0.607     0.672  1.000
```

Separable factors:

```
F1: wnt_dose, wnt_on_day, glucose_mm, plating_volume_ul
F2: wnt_duration, o2_percent, temperature_c
F3: rock_inhibitor_h
F4: matrix_stiffness_kpa, matrix_conc_pct
F5: media_change_interval_h, dissociation_min
F6: inhibitor_dose, seeding_density
F7: shaking_rpm
```

## 2. Validation scheme decides the answer

Brier score, lower is better. Nested: the penalty is chosen inside each training fold.

```
                   model  leave_one_batch_out  leave_one_line_out  random_kfold  inflation_batch  inflation_line
         glm_unpenalised               0.0586              0.0619        0.0449           0.0137          0.0170
          intercept_only               0.1060              0.0985        0.0982           0.0078          0.0004
            lasso_linear               0.0738              0.0584        0.0586           0.0152         -0.0001
        mixed_line_batch               0.0896              0.0501        0.0430           0.0466          0.0071
            ridge_linear               0.0702              0.0561        0.0592           0.0111         -0.0031
         ridge_quadratic               0.0723              0.0558        0.0565           0.0158         -0.0008
ridge_quadratic_adjusted               0.0306              0.0328        0.0243           0.0063          0.0085
```

Best model under leave-one-batch-out: ridge_quadratic_adjusted.
Random k-fold splits runs from the same batch across train and test, so it reports a
score the model cannot reproduce on a new batch. The size of that gap is the
inflation column.

## 3. Variable importance, and how wrong it is

Ridge with squared terms, penalty 0.01585 chosen by leave-one-batch-out,
500 bootstrap resamples taken over runs.

```
               variable  effect   lo95   hi95  excludes_zero     mu  mu_star  label
             wnt_on_day   0.507  0.234  0.689           True  0.595    0.598 driver
   matrix_stiffness_kpa   0.372  0.162  0.513           True  0.050    0.053  inert
media_change_interval_h  -0.346 -0.541 -0.083           True -0.140    0.142   weak
            shaking_rpm   0.343  0.114  0.503           True  0.017    0.018  inert
       dissociation_min   0.264  0.003  0.516           True -0.001    0.001  inert
             o2_percent  -0.252 -0.498  0.021          False -1.194    1.194 driver
           wnt_duration   0.244  0.043  0.403           True  0.475    0.603 driver
        matrix_conc_pct   0.132 -0.045  0.295          False  0.000    0.000  inert
      plating_volume_ul  -0.081 -0.241  0.076          False  0.000    0.000  inert
             glucose_mm   0.070 -0.115  0.255          False  0.390    0.390 driver
       rock_inhibitor_h   0.049 -0.183  0.241          False  0.008    0.008  inert
               wnt_dose  -0.034 -0.235  0.161          False  0.287    0.436 driver
         inhibitor_dose   0.025 -0.232  0.223          False -0.175    0.213   weak
          temperature_c   0.014 -0.184  0.196          False  0.000    0.000  inert
        seeding_density  -0.007 -0.221  0.195          False  0.183    0.242   weak
```

- rank correlation with the truth: 0.14
- true drivers recovered: ['wnt_duration', 'wnt_on_day']
- true drivers missed: ['glucose_mm', 'o2_percent', 'wnt_dose']
- variables with no true effect that were flagged: ['dissociation_min', 'matrix_stiffness_kpa', 'shaking_rpm']
- mean absolute error of the effect estimates: 0.245 in logit units

At factor level, where the design is not degenerate. Each factor is the signed mean
of its members, with signs taken from the first member listed, so a factor's sign is
only interpretable relative to that member:

```
variable                                             members  effect   lo95   hi95  excludes_zero  contains_true_driver
      F5           media_change_interval_h, dissociation_min  -0.622 -0.969 -0.213           True                 False
      F1 wnt_dose, wnt_on_day, glucose_mm, plating_volume_ul  -0.613 -0.933 -0.245           True                  True
      F4               matrix_stiffness_kpa, matrix_conc_pct   0.611  0.218  0.898           True                 False
      F7                                         shaking_rpm   0.534  0.172  0.835           True                 False
      F2             wnt_duration, o2_percent, temperature_c   0.400 -0.021  0.808          False                  True
      F6                     inhibitor_dose, seeding_density  -0.007 -0.487  0.409          False                 False
      F3                                    rock_inhibitor_h  -0.003 -0.445  0.332          False                 False
```

## 4. Single-cell subset

```
{
  "n_runs_with_scrna": 8,
  "lines_covered": [
    "LINE_A",
    "LINE_B",
    "LINE_C"
  ],
  "batches_covered": [
    "B01",
    "B03",
    "B04",
    "B05",
    "B07",
    "B08"
  ],
  "batches_in_full_dataset": 8,
  "pass_rate_range_subset": [
    0.127,
    0.919
  ],
  "pass_rate_range_full": [
    0.0,
    1.0
  ],
  "min_detectable_spearman_at_n8": 0.707,
  "comparisons_if_all_variables_tested": 60
}
```

Composition against pass rate, centered log ratio:

```
         component  spearman  p_value
          clr_stem     0.167   0.6932
    clr_progenitor    -0.262   0.5309
clr_differentiated    -0.048   0.9108
      clr_stressed    -0.024   0.9554
```

## 5. The only prospective number here

Fit on the 40 runs, then predict 12 runs generated afterwards with new protocol
variants, new batches, later passages and one cell line never seen.

```
                   model     subset  n_runs  brier  mae_pass_rate  logloss
          intercept_only        all      12 0.0400         0.1591   0.6371
          intercept_only seen_lines       9 0.0483         0.1813   0.6307
          intercept_only   new_line       3 0.0100         0.0793   0.6601
            ridge_linear        all      12 0.0264         0.1172   0.6077
            ridge_linear seen_lines       9 0.0326         0.1393   0.5950
            ridge_linear   new_line       3 0.0039         0.0377   0.6535
         ridge_quadratic        all      12 0.0276         0.1198   0.6094
         ridge_quadratic seen_lines       9 0.0342         0.1425   0.5977
         ridge_quadratic   new_line       3 0.0035         0.0383   0.6515
ridge_quadratic_adjusted        all      12 0.0557         0.1783   0.6670
ridge_quadratic_adjusted seen_lines       9 0.0710         0.2217   0.6746
ridge_quadratic_adjusted   new_line       3 0.0005         0.0220   0.6400
            lasso_linear        all      12 0.0259         0.1415   0.6126
            lasso_linear seen_lines       9 0.0289         0.1482   0.5912
            lasso_linear   new_line       3 0.0150         0.1174   0.6894
        mixed_line_batch        all      12 0.0829         0.2352   0.9252
        mixed_line_batch seen_lines       9 0.0794         0.2195   0.8329
        mixed_line_batch   new_line       3 0.0955         0.2917   1.2568
```

Held-out pass rates: {'mean_pass_rate': 0.278, 'sd_pass_rate': 0.116, 'range': [0.056, 0.417]}
Best model ridge_linear: mean absolute error 0.1172 against 0.1591 for predicting the training mean.
Gain 0.042, 95% paired bootstrap interval [-0.009, 0.105] over 12 runs.

Two things are worth saying plainly. First, ridge_quadratic_adjusted wins cross-validation and
then does worst of all the protocol models on the later runs, because the matrix lot,
operator and passage values it leans on are different in the new batches. A covariate
that helps within a dataset can hurt the moment the dataset moves. Second, the
new_line rows cover 3 runs. The apparently low error there is a property of those three
pass rates sitting near the overall mean, not evidence that the model transfers to a
new donor.

## 6. Conclusions I decline to draw from this dataset

1. No statement that a single named variable caused a change in pass rate. The largest variance inflation factor in this design is 264, and the 7 separable factors below bundle variables that were moved together: F1: wnt_dose, wnt_on_day, glucose_mm, plating_volume_ul; F2: wnt_duration, o2_percent, temperature_c; F6: inhibitor_dose, seeding_density; F5: media_change_interval_h, dissociation_min; F4: matrix_stiffness_kpa, matrix_conc_pct.
2. No statement about matrix lot. Lot and batch have Cramer's V 0.70 in this design, so a lot effect and a batch effect are the same column of the data.
3. No statement about passage number. Passage and batch order have Spearman 0.98, so passage drift, operator change and calendar drift cannot be told apart.
4. No p-value or interval computed as if organoids were independent. Pearson dispersion is 19.87, so the 1930 organoids carry roughly the information of 40 runs.
5. No variable treated as real on the strength of a bootstrap interval alone. In this run the method flagged dissociation_min, matrix_stiffness_kpa, shaking_rpm, which the simulator gives no effect at all, while missing glucose_mm, o2_percent, wnt_dose.
6. No line-specific recommendation. Only 7 of 16 protocol variants were run on all three lines, so a line by protocol interaction is not estimable for most variants.
7. No mechanism from the single-cell data. With 8 runs, only a Spearman correlation above 0.707 could reach p < 0.05, and testing every protocol variable against every cell state would be 60 comparisons.
8. No quoting of the random k-fold number. For ridge_quadratic_adjusted the Brier score rises by 0.006 when whole batches are held out instead of random runs, so random k-fold is measuring memory of the batch, not prediction.
9. No claim that the model predicts new runs usefully. On the 12 later runs the mean absolute error improves by 0.042 over predicting the training mean, 95% bootstrap interval [-0.009, 0.105], which includes zero.

## 7. What I would ask the lab for

In priority order, with the reason each one exists:

1. A noise floor. The same protocol repeated across at least three days, two matrix
   lots and two operators, on all three lines. Without it no effect size has a scale,
   and the current dispersion of 19.87 says run to run
   variation is the dominant term.
2. A blocked screen that breaks the correlations above. The pairs in
   results/tables/audit_correlated_pairs.csv were always moved together, so the design,
   not the biology, is what makes them inseparable.
3. One matrix lot held back and used across several batches, so lot stops being the
   same column as batch.
4. Every candidate variant run on all three lines before any line-specific claim.
5. Single-cell on paired high and low pass-rate runs from the same batch, rather than
   eight scattered runs, if the single-cell data is meant to answer anything causal.

Module 4 turns items 1 and 2 into an actual design and a sequential plan.
