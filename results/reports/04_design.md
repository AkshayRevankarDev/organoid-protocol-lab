# Module 4: designing the next experiments

In-silico throughout. A simulated lab executes every condition any method proposes,
and all three methods are charged the same budget.

## The practical limits this is designed inside

```
{
  "wells_on_plate": 96,
  "edge_wells_excluded": 36,
  "interior_wells": 60,
  "control_wells": 6,
  "wells_available_for_conditions": 54,
  "wells_per_condition": 6,
  "conditions_per_plate": 9
}
```

- 8 conditions per round, 6 wells each, 6 control wells on every plate
- 36 edge wells left empty rather than used and corrected
- 14 days per round, so 5 rounds is 70 days of calendar time
- 40 runs in total, the same budget the historical dataset used
- condition positions randomised within the interior wells, so a position effect cannot
  line up with a condition
- each round is one differentiation day, so a round is also a block

## Which variables to optimise

- chosen from the module 2 screen: ['wnt_on_day', 'matrix_stiffness_kpa', 'o2_percent', 'inhibitor_dose', 'rock_inhibitor_h', 'shaking_rpm']
- the variables the simulator actually uses: ['wnt_dose', 'wnt_on_day', 'wnt_duration', 'glucose_mm', 'o2_percent']
- overlap: ['o2_percent', 'wnt_on_day']

The second list is run only as a reference. A real project cannot have it. The gap
between the two regret curves is the cost of choosing a search space from 40
confounded runs.

## Regret after five rounds

Best achievable true pass rate inside each space: {'from_the_screen': 0.903, 'oracle_true_drivers': 0.989}

```
              space   method  mean_regret  sd_regret  best_regret  worst_regret  mean_pick_regret
    from_the_screen bayesopt       0.0449     0.0524       0.0006        0.1780            0.0961
    from_the_screen      doe       0.0354     0.0000       0.0354        0.0354            0.0569
    from_the_screen   random       0.0815     0.0341       0.0254        0.1566            0.1399
oracle_true_drivers bayesopt       0.0103     0.0235       0.0005        0.1304            0.0232
oracle_true_drivers      doe       0.0400     0.0087       0.0259        0.0580            0.0686
oracle_true_drivers   random       0.0211     0.0177       0.0039        0.0826            0.0406
```

mean_regret uses the best condition tried, which only the simulator can identify.
mean_pick_regret uses the condition with the best observed pass rate, which is the one a
lab would carry forward.

Paired differences in regret, same simulated lab at each seed, 95% t interval:

```
              space            comparison  mean_difference    lo95    hi95
    from_the_screen    bayesopt minus doe           0.0095 -0.0101  0.0290
    from_the_screen bayesopt minus random          -0.0367 -0.0624 -0.0109
oracle_true_drivers    bayesopt minus doe          -0.0297 -0.0397 -0.0197
oracle_true_drivers bayesopt minus random          -0.0108 -0.0197 -0.0019
```

An interval that includes zero means these seeds do not separate the two methods. Given
the true drivers, the sequential method beats both alternatives. Given the variables the
screen chose, it beats random search but is not separable from the fixed design, and its
spread across seeds is wider. The advantage of a sequential loop depends on the search
space it is handed, which is an argument for a blocked screen first.

A fractional factorial evaluates the same corner points every time, so its spread
across seeds comes only from which block each point lands in, not from the conditions
chosen. That is a real property of a fixed design, not a bug in the comparison.

Median runs before the remaining regret drops below one noise floor, among seeds that got there (0.173 in pass rate):

```
              space   method  median_runs_to_noise_floor  seeds_that_reached
    from_the_screen bayesopt                        16.0                  29
    from_the_screen      doe                         8.0                  30
    from_the_screen   random                        16.0                  30
oracle_true_drivers bayesopt                         8.0                  30
oracle_true_drivers      doe                         8.0                  30
oracle_true_drivers   random                         8.0                  30
```

## Noise floor

The same protocol repeated across days, matrix lots and operators.

```
{
  "runs": 18,
  "days": 6,
  "lots": [
    "LOT_1",
    "LOT_2",
    "LOT_3"
  ],
  "operators": [
    "OP_1",
    "OP_2"
  ],
  "mean_pass_rate": 0.267,
  "sd_across_all_runs": 0.1727,
  "sd_within_a_day": 0.1293,
  "sd_between_days": 0.1359,
  "sd_from_organoid_counting_alone": 0.0639
}
```

Smallest difference in pass rate a two-arm comparison can detect at 80% power,
counting runs as the unit:

```
 runs_per_arm  min_detectable_difference_in_pass_rate
            3                                   0.524
            4                                   0.409
            6                                   0.310
            8                                   0.260
           12                                   0.207
```

This is the number that decides whether a screen is worth running at all. With 0.173 run to run spread, a two-arm comparison with four runs each needs a true difference of about 0.41 to be detected reliably.

## Biological and technical replicates

Null experiment: both arms get the identical protocol, so every significant result is
a false positive. Nominal rate 0.05.

```
{
  "simulations": 300,
  "runs_per_arm": 6,
  "technical_replicates_per_run": 3,
  "nominal_alpha": 0.05,
  "false_positive_rate_organoids_pooled_separate_days": 0.64,
  "false_positive_rate_runs_separate_days": 0.353,
  "false_positive_rate_runs_interleaved_same_day": 0.007,
  "false_positive_rate_runs_interleaved_paired_by_line": 0.057,
  "false_positive_rate_technical_as_biological": 0.127
}
```

Reading those five numbers in order gives the whole rule:

- pooling organoids and testing counts: 64% false positives. Organoids in a run are not independent samples of the protocol.
- run-level test, but the two arms on different days: 35%. Using the right unit does not help when the arm is confounded with the plate day.
- run-level test, arms interleaved on one plate-day, unpaired: 1%. Blocking fixes the
  confounding, and leaving the line structure out of the test makes it conservative.
- the same experiment paired by cell line: 6%, which is the
  nominal rate.
- re-imaging each well three times and counting every image: 13%. Technical replicates
  shrink the standard error without adding information.

So: block the comparison inside a plate-day, treat the run as the unit, keep the line
in the model, and never let a technical replicate into the denominator.

## A disagreement I would expect, and the compromise

This section is hypothetical. It is written here because the question asks for one, and
it is not a record of anything that happened.

The tension I would expect is over how many conditions go on a plate. A sequential
method wants eight conditions a round, six wells each, to cover the space. The people
running the plates want three or four conditions with twelve wells each, because with
six wells a single pass rate has a standard error of about 0.06 from counting alone, and they have watched
a promising condition evaporate on repeat too many times.

Both sides are right about different things. The counting noise argument is correct and
the numbers above show it. The exploration argument is also correct: with six variables
and five rounds, three conditions a round is 15 points in six dimensions, which is not
enough to locate anything.

The compromise I would propose is to split the budget by round rather than argue about
the plate. Rounds one to three run eight conditions at six wells, treated as a screen
whose job is to rank, not to measure. Round four takes the best three conditions and
runs them at twelve wells on all three lines, treated as a measurement. Round five is
a confirmation of the single winner against the current protocol, interleaved on one
plate-day and paired by line, which is the only design above that holds its false
positive rate. Nothing from rounds one to three is reported as an effect size.

## Limitations

- The simulated lab has the same nuisance structure as the historical data, so the
  methods are compared under noise that is realistic in shape but not measured from a
  real assay.
- Regret is computed against the best point in the search space, found by dense random
  search on the simulator. That number does not exist in a real project.
- 30 seeds per method. The bands in the figures are 10th to 90th percentile
  across seeds, not confidence intervals on a mean.
- The Bayesian optimiser models the logit of the pass rate with a single-task GP and a
  shared noise term. It does not model the binomial count noise, which varies with the
  pass rate, and it does not model the donor effect at all.
