# Module 5: catching artifacts that are not biology

Four artifacts are injected into a copy of the simulated data, each one with a known
size and a known location, and each detector is scored on how often it fires when the
artifact is present and how often it fires when it is not.

## What was injected

- plate edge effect: odds of passing multiplied by 0.55 in edge wells
- mislabelled cell line: one run of 40 given another line's label
- protocol drift: -0.18 logit units per batch, protocol unchanged
- bad matrix lot: -0.9 logit units on LOT_2

The well-level table used for the edge effect is built in data_qc/artifacts.py by
splitting each run's organoids across six wells of a full 96-well plate. The 40
historical runs were only ever recorded at run level, so this is a reconstruction, and
it assumes the historical plates used edge wells at all.

## Detection rates

```
                     artifact  repeats  detection_rate  false_alarm_rate_on_clean_data  detected_and_identified_the_right_run  detected_and_named_the_right_lot
            plate edge effect       40           0.875                           0.025                                    NaN                               NaN
        mislabelled cell line       40           0.075                           0.050                                    0.0                               NaN
protocol drift across batches       40           0.750                           0.000                                    NaN                               NaN
               bad matrix lot       40           0.400                           0.025                                    NaN                               0.4
```

The control dataset is not the 40 runs as recorded. Those already contain real batch,
lot, operator and passage structure, so a detector that fired on them would be right,
not wrong. The control is a rebuilt version of the same 40 protocol settings with the
same donor biology and none of that nuisance structure, which is what makes the false
alarm column mean something.

## Reading these numbers

- The edge effect is the easiest of the four, at 88%, because
  the comparison can be made inside a run. Edge and interior wells of one run share the
  protocol, the donor, the batch and the operator, so nothing else can explain the gap.
- The mislabelled line is detected 8% of the time and the
  right run is named 0% of the
  time, against a false alarm rate of 5% on data with no swap in it. That is
  no better than guessing. One swapped label moves one residual, and run to run
  variation is already large, so the swap is invisible. This detector should not be
  shipped. A label check belongs upstream in sample tracking, not downstream in the
  statistics.
- Drift is detected 75% of the time at 0.18 logit units per batch, which is a large drift. The detector
  needs the protocol to be adjusted for first, otherwise a protocol that happened to
  change over the same period produces the same trend.
- The bad lot is detected 40% of the time and the right lot is
  named 40% of the time. This is the
  detector to distrust most: module 2 showed lot and batch have Cramer's V around 0.7
  in this dataset, so a lot hit and a batch hit are close to the same event. The
  detector is a reason to pull the lot records and look, not evidence about the lot.

## The same detectors on the 40 runs as recorded

```
{
  "drift": {
    "detected": true,
    "slope_logit_per_batch": -0.3445,
    "p_value": 0.00041,
    "spearman_batch_means": -0.81,
    "max_abs_cusum": 2.944
  },
  "bad_lot": {
    "detected": true,
    "flagged_lot": "LOT_3",
    "mean_residual": -1.455,
    "p_value": 0.00028
  },
  "mislabel": {
    "detected": false,
    "flagged_run": "R0130",
    "margin": 0.593,
    "z_own_line": 1.349
  }
}
```

These are not false alarms. The historical data really does drift and really does have
a weak lot, because the simulator put them there. What the detectors cannot do is say
which of the two it is: module 2 measured Cramer's V around 0.7 between lot and batch
in this design, so the drift signal and the lot signal are largely the same evidence.

## What would make these easier

1. Record well positions. The edge detector only works because positions exist; the
   other three would all improve with a position column.
2. Run the same control condition on every plate. Drift detection on a fixed control is
   a one-line control chart and needs no protocol model at all.
3. Break the lot and batch confounding deliberately, by holding one lot back and using
   it across several weeks. Without that, no amount of statistics separates them.
4. Keep a sample manifest with line identity verified independently, for example by
   genotyping, rather than inferring a swap from residuals.
