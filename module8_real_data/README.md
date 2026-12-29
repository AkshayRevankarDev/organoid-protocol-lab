# Module 8: real data (not built)

This directory is a deliberate gap. A real-data module would connect the pipeline in
this repository to an actual dataset: real pass rates, real donor lines, real batch and
lot records.

It is not built here, and nothing in this repository reads, requests or touches any
real participant or patient data.

If it were built, it would need, in this order:

1. a data dictionary and a sample manifest, with line identity verified independently
2. the nuisance columns the analysis depends on: batch, plate, well position, matrix
   lot, operator, passage number
3. a noise-floor experiment, run before any screen, to give effect sizes a scale
4. an access and governance review, because none of the code here was written with
   controlled data in mind

The analysis code would mostly transfer. The simulator in `sim/` would not: in a real
project it would be replaced by the data, and the grading-against-truth sections of
`analysis/` would simply disappear, because there is no truth to grade against.
