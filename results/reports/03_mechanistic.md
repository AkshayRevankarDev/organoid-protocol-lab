# Module 3: mechanistic fitting, identifiability and the hybrid

In-silico throughout. The model being fitted has the same equations as the simulator
that made the data. That is the most favourable case a mechanistic model can be given,
and every number below should be read with that in mind.

## Fit

- 48 observations from 8 runs, five readouts per timepoint, 240 residuals
- 6 starts from deliberately wrong initial guesses; chi-square across starts: [181, 181, 181, 181, 181, 182]
- best chi-square 180.5 on 232 degrees of freedom (ratio 0.78)
- chi-square at the true parameters: 187.3
- lowest chi-square found anywhere during profiling: 180.3, which did not beat the multistart optimum

The optimiser does not reach the true parameters from a cold start even though the
model form is exactly right. The landscape has shallow valleys, which is the first
piece of evidence that some parameters are not separately identifiable.

## What the data can and cannot pin down

Profile likelihood, one parameter fixed on a grid and the rest re-optimised.

```
  param  estimate  profile_best  truth  ci_low  ci_high  width_factor  truth_in_ci       status  scanned_factor
     rS    0.7382        0.7382  0.750  0.7348   0.7413          1.01        False identifiable             5.0
    kSP    0.7094        0.7094  0.700  0.6632   0.7667          1.16         True identifiable             5.0
    kPD    0.7681        0.7681  0.750  0.7418   0.8068          1.09         True identifiable             5.0
   kOff    0.1195        0.1195  0.120  0.1043   0.1308          1.25         True identifiable             5.0
    muS    0.3075        0.3075  0.300  0.3007   0.3134          1.04        False identifiable             5.0
     KM    1.3183        1.3183  1.100  1.1339   1.5366          1.36        False identifiable             5.0
   kdeg    0.6623        0.6623  0.750  0.6106   0.7814          1.28         True identifiable             5.0
consume    0.0124        0.0124  0.012  0.0105   0.0143          1.37         True identifiable             5.0
```

Posterior from PyMC, DEMetropolisZ, 2 chains, 1000 tuning and 1000 draws:

```
  param  posterior_median  hdi_low  hdi_high  ess_bulk  r_hat  least_squares  hdi_width_factor
     rS            0.7400   0.7237    0.7583     115.0  1.046         0.7382              1.05
    kSP            0.7083   0.6454    0.7721      87.0  1.059         0.7094              1.20
    kPD            0.7689   0.7187    0.8236     110.0  1.018         0.7681              1.15
   kOff            0.1187   0.1064    0.1324      81.0  1.019         0.1195              1.24
    muS            0.3091   0.2952    0.3221      62.0  1.039         0.3075              1.09
     KM            1.2725   1.0532    1.5206     111.0  1.016         1.3183              1.44
   kdeg            0.6812   0.6026    0.7832     108.0  1.017         0.6623              1.30
consume            0.0122   0.0105    0.0139      36.0  1.078         0.0124              1.32
```

The chains are short and the effective sample sizes above say so. They are long enough
to show which parameters have wide posteriors, not to quote a precise interval.

Of the 8 parameters, 5 have a profile interval
that contains the value the simulator used. The ones that miss, miss narrowly and in the
direction of being too confident, which is the usual failure of a profile interval built
on a grid with a re-optimisation budget. The widest interval is on KM and kdeg, the pair
that governs how much morphogen activity a given dose produces; they trade against each
other because only their joint effect is observed.

Every parameter coming out identifiable here is a property of this setup, not a general
result. The model form is exactly right, the noise is small and there are 240
observations from 8 runs with dense sampling. Real time courses are shorter, noisier and
fitted with the wrong equations.

### What I would measure to tighten each parameter

- kSP (identifiable): a marker that separates committed progenitors from stem cells earlier than day 2, since kSP and KM trade against each other over the window observed here
- KM (identifiable): a direct readout of morphogen activity, for example a reporter line, instead of inferring M from its downstream effect
- kdeg (identifiable): a measurement of morphogen concentration after the pulse is switched off
- kOff (identifiable): a timepoint after day 14, since loss of differentiated cells is slowest to show
- consume (identifiable): medium sampling for glucose or lactate, which would measure consumption directly

## Mechanistic, data driven, or both

Mean absolute error in pass rate. The mechanistic feature is the quality the fitted ODE
predicts from protocol settings; it is fitted to time courses only and never sees a
pass rate.

```
                  model  leave_one_batch_out  leave_one_line_out  prospective_12_runs
    hybrid_mech_plus_ml               0.1500              0.1450               0.1190
         intercept_only               0.2783              0.2689               0.1591
       mechanistic_only               0.1409              0.1315               0.1210
ml_only_ridge_quadratic               0.2185              0.1936               0.1198
```

## SBML export

```
{
  "max_abs_difference": 8.855362913173792e-06,
  "max_relative_difference": 2.340779545208248e-05,
  "species": [
    "S",
    "P",
    "D",
    "M"
  ],
  "n_timepoints": 141,
  "sbml_bytes": 4543,
  "sbml_path": "data/organoid_commitment.xml",
  "left_out_of_the_sbml": [
    "the timed morphogen input (switched on and off by protocol settings)",
    "the nutrient balance with continuous feeding",
    "crowding and the oxygen response, which are not mass-action reactions"
  ]
}
```

## Which model form is justified when

- Lumped ODE: organoids below the critical radius in shaken culture. Critical radius by shaking speed at bulk nutrient 0.8: {'0_rpm': 0.134, '45_rpm': 0.284, '90_rpm': 0.345} mm.
- Radial reaction-diffusion: static culture, large organoids, or any time a necrotic
  core is visible in section. The lumped model cannot represent a gradient at all, so
  it will absorb the gradient into the death rate and give a parameter that does not
  transfer.
- Hybrid: when the mechanism is trusted for the part of the response it covers and the
  rest is empirical. It is also the only one of the three that degrades gracefully when
  the mechanism is wrong, because the regression term can absorb the error.
- Pure regression: when there is no mechanism worth writing down, or when the question
  is interpolation inside a region already sampled.

## Limitations of this module

- The fitted model and the generating model share their equations. In a real project
  the model is wrong in ways no identifiability analysis will reveal.
- The profile grid spans a factor of about five either side of the estimate. A
  parameter called identifiable here could still be unbounded further out.
- The posterior is sampled with a gradient-free sampler and short chains.
- The SBML export covers the commitment chain only. The timed morphogen input, the
  nutrient balance, crowding and the oxygen response are not reaction-network terms and
  were left out rather than forced into one.
