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

- chosen from the module 2 screen: ['media_change_interval_h', 'wnt_on_day', 'matrix_stiffness_kpa', 'shaking_rpm', 'o2_percent', 'inhibitor_dose']
- the variables the simulator actually uses: ['wnt_dose', 'wnt_on_day', 'wnt_duration', 'glucose_mm', 'o2_percent']
- overlap: ['o2_percent', 'wnt_on_day']

The second list is run only as a reference. A real project cannot have it. The gap
between the two regret curves is the cost of choosing a search space from 40
confounded runs.

## Regret after five rounds

Best achievable true pass rate inside each space: {'from_the_screen': 0.939, 'oracle_true_drivers': 0.989}

```
              space   method  mean_regret  sd_regret  best_regret  worst_regret  mean_best_pass_rate
    from_the_screen bayesopt       0.0917     0.0861       0.0010        0.2576               0.8475
    from_the_screen      doe       0.0531     0.0000       0.0531        0.0531               0.8861
    from_the_screen   random       0.1110     0.0582       0.0353        0.2072               0.8282
oracle_true_drivers bayesopt       0.0064     0.0053       0.0008        0.0185               0.9826
oracle_true_drivers      doe       0.0410     0.0088       0.0274        0.0566               0.9479
oracle_true_drivers   random       0.0195     0.0150       0.0039        0.0467               0.9695
```

Read across the two spaces rather than down one. Given the right five variables, the
sequential method wins clearly and the fixed design is the worst of the three. Given
the six variables the screen chose, the ordering reverses: the fixed design is best and
the sequential method is both worse on average and far more variable across seeds. The
sequential method commits early to a region, so it is the one that suffers most when
half the variables it is tuning do nothing. That is an argument for spending part of
the budget on a blocked screen before starting a sequential loop, not an argument
against sequential methods.

A fractional factorial evaluates the same corner points every time, so its spread
across seeds comes only from which block each point lands in, not from the conditions
chosen. That is a real property of a fixed design, not a bug in the comparison.

Runs needed before the remaining regret drops below one noise floor (0.173 in pass rate):

```
              space   method  runs_to_reach_noise_floor  seeds_that_reached
    from_the_screen bayesopt                          8                   8
    from_the_screen      doe                          8                  10
    from_the_screen   random                          8                   8
oracle_true_drivers bayesopt                          8                  10
oracle_true_drivers      doe                          8                  10
oracle_true_drivers   random                          8                  10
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

This is the number that decides whether a screen is worth running at all. With 0.173 run to run spread, a four-run arm cannot see a 0.36 point effect, let alone a smaller one.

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

Reading those four numbers in order gives the whole rule:

- pooling organoids and testing counts: 64% false positives. Organoids in a well are not independent samples of the protocol.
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
- 10 seeds per method. The bands in the figures are 10th to 90th percentile
  across seeds, not confidence intervals on a mean.
- The Bayesian optimiser models the logit of the pass rate with a single-task GP and a
  shared noise term. It does not model the binomial count noise, which varies with the
  pass rate, and it does not model the donor effect at all.
