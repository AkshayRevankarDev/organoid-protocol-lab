# Module 3: mechanistic fitting, identifiability and the hybrid

In-silico throughout. The model being fitted has the same equations as the simulator
that made the data. That is the most favourable case a mechanistic model can be given,
and every number below should be read with that in mind.

## Fit

- 48 observations from 8 runs, five readouts per timepoint, 240 residuals
- 6 starts from deliberately wrong initial guesses; chi-square across starts: [180, 180, 180, 180, 180, 180]
- best chi-square 180.1 on 184 degrees of freedom (ratio 0.98)
- chi-square at the true parameters: 187.2

The fit scores slightly better than the true parameters, as any fit to noisy data
should. Degrees of freedom count two independent marker fractions per timepoint, not
three, because the fractions are renormalised to sum to one.

## What the data can and cannot pin down

Profile likelihood, one parameter fixed on a grid and the rest re-optimised.

```
  param  estimate  profile_best  truth  ci_low  ci_high  width_factor  truth_in_ci       status  scanned_factor
     rS    0.7381        0.7381  0.750  0.7203   0.7562          1.05         True identifiable             1.2
    kSP    0.7065        0.7065  0.700  0.6426   0.7827          1.22         True identifiable             1.8
    kPD    0.7679        0.7679  0.750  0.7143   0.8302          1.16         True identifiable             1.6
   kOff    0.1183        0.1183  0.120  0.1037   0.1338          1.29         True identifiable             2.2
    muS    0.3074        0.3074  0.300  0.2913   0.3237          1.11         True identifiable             1.4
     KM    1.2771        1.2771  1.100  1.0316   1.5833          1.53         True identifiable             3.7
   kdeg    0.6803        0.6803  0.750  0.5943   0.7848          1.32         True identifiable             2.3
consume    0.0124        0.0124  0.012  0.0103   0.0144          1.41         True identifiable             2.8
```

Posterior from PyMC, DEMetropolisZ, 4 chains of 5000 draws, 95% intervals:

```
  param  posterior_median  hdi_low  hdi_high  ess_bulk  r_hat  least_squares  hdi_width_factor
     rS            0.7380   0.7206    0.7548     894.0  1.003         0.7381              1.05
    kSP            0.7066   0.6401    0.7740     758.0  1.005         0.7065              1.21
    kPD            0.7687   0.7178    0.8291     777.0  1.006         0.7679              1.16
   kOff            0.1187   0.1055    0.1357     665.0  1.009         0.1183              1.29
    muS            0.3070   0.2908    0.3234     788.0  1.003         0.3074              1.11
     KM            1.2855   1.0437    1.5592     827.0  1.003         1.2771              1.49
   kdeg            0.6758   0.5965    0.7754     818.0  1.006         0.6803              1.30
consume            0.0123   0.0103    0.0145     698.0  1.003         0.0124              1.41
```

Smallest effective sample size 665, largest r-hat 1.009.

8 of the 8 profile intervals contain the value the simulator used. The widest are on
KM and consume.
KM and kdeg pull against each other because only their joint effect on commitment is
observed, never the morphogen itself.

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
    hybrid_mech_plus_ml               0.1501              0.1450               0.1185
         intercept_only               0.2783              0.2689               0.1591
       mechanistic_only               0.1409              0.1315               0.1207
ml_only_ridge_quadratic               0.2185              0.1936               0.1198
```

## SBML export

```
{
  "max_abs_difference": 9.535801607452044e-06,
  "max_relative_difference": 3.1271559664368146e-05,
  "species": [
    "S",
    "P",
    "D",
    "M"
  ],
  "n_timepoints": 141,
  "sbml_bytes": 4545,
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
  rest is empirical. The regression term should absorb some of the error when the
  mechanism is wrong, but that is an expectation: a wrong mechanism is not tested here.
- Pure regression: when there is no mechanism worth writing down, or when the question
  is interpolation inside a region already sampled.

## Limitations of this module

- The fitted model and the generating model share their equations. In a real project
  the model is wrong in ways no identifiability analysis will reveal.
- Each profile is scanned six standard errors either side of the estimate, at most a
  factor of 2.2. Behaviour further out is not examined.
- The SBML export covers the commitment chain only. The timed morphogen input, the
  nutrient balance, crowding and the oxygen response are not reaction-network terms and
  were left out rather than forced into one.
