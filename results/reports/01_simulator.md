# Module 1: simulator and datasets

Everything below comes from an in-silico simulator. There are no real organoids,
no real donors and no real experiments anywhere in this repository.

- runs.csv: 40 runs, 3 lines, 8 batches, 16 protocol variants
- pass rate across runs: min 0.00, median 0.34, max 1.00
- organoids per run: 25 to 72
- variants run on all three lines: 7 of 16
- matrix lots: 3, operators: 2, passage range 12 to 20

## Measured ground-truth importance

Morris elementary effects on the simulator itself, 24 random backgrounds,
25th to 75th percentile step, in logit(pass rate) units. Which variables matter
is measured here, not asserted.

```
                            mu  mu_star  sigma
o2_percent              -1.194    1.194  1.145
wnt_duration             0.475    0.603  0.884
wnt_on_day               0.595    0.598  0.758
wnt_dose                 0.287    0.436  0.603
glucose_mm               0.390    0.390  0.465
seeding_density          0.183    0.242  0.388
inhibitor_dose          -0.175    0.213  0.306
media_change_interval_h -0.140    0.142  0.276
matrix_stiffness_kpa     0.050    0.053  0.078
shaking_rpm              0.017    0.018  0.031
rock_inhibitor_h         0.008    0.008  0.007
dissociation_min        -0.001    0.001  0.001
matrix_conc_pct          0.000    0.000  0.000
plating_volume_ul        0.000    0.000  0.000
temperature_c            0.000    0.000  0.000
```

Drivers: ['wnt_dose', 'wnt_on_day', 'wnt_duration', 'glucose_mm', 'o2_percent']
Weak: ['inhibitor_dose', 'media_change_interval_h', 'seeding_density']
Inert: ['matrix_stiffness_kpa', 'matrix_conc_pct', 'rock_inhibitor_h', 'shaking_rpm', 'plating_volume_ul', 'dissociation_min', 'temperature_c']

## When the lumped ODE is not enough

Critical radius for a necrotic core at bulk nutrient 0.8: {'0 rpm': 0.134, '45 rpm': 0.284, '90 rpm': 0.345}.
A 30,000 cell organoid has radius 0.19 mm, which sits just under the
45 rpm threshold and above the static-culture threshold. So the lumped model is
defensible for shaken culture at this size and not defensible for static culture
or for larger organoids.

## Known approximations

- Periodic media changes are modelled as continuous replenishment at a rate set by
  the media change interval, not as discrete feeding events.
- The morphogen is a single effective activity, not separate ligand and receptor pools.
- Organoid-to-organoid variation inside a run is folded into binomial sampling of
  the pass count rather than simulated per organoid.
