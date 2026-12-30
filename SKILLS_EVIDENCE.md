# Skills evidence

One row per item on the skills checklist. "Used in a project" is claimed
only where this repository runs the tool in code, and the file path is given so the
claim can be checked. Everything else is "familiar" or "none".

This file is scoped to this repository. It is not a statement about everything
Akshay Revankar has ever used: several of these tools were used in work that is not
in this repo, and this table does not try to cover that.

| Item | This repo | Evidence |
|---|---|---|
| Python | used in a project | every module; Python 3.11, see `requirements.txt` |
| R | none | not used anywhere in this repo |
| Julia | none | not used anywhere in this repo |
| scikit-learn | used in a project | `analysis/models.py` (penalised logistic fits), `analysis/validation.py` (`KFold`, `GroupKFold`) |
| PyTorch | used in a project, as a tensor layer only | `design/strategies.py` builds `torch` tensors and bounds for BoTorch. No neural network is trained in this repo. |
| TensorFlow | none | not used anywhere in this repo |
| JAX | none | not used anywhere in this repo |
| ODE solvers | used in a project | `sim/core.py` (`scipy.integrate.solve_ivp`, LSODA, integration split at the protocol switch times), `mech/sbml.py` |
| PDE / spatial modelling | used in a project, hand written | `sim/rd.py` solves a 1D radial reaction-diffusion problem by method of lines with a Robin boundary condition. FEniCS: none. COMSOL: none. |
| Reaction-network / SBML | used in a project | `mech/sbml.py` builds an Antimony model with tellurium, exports SBML to `data/organoid_commitment.xml`, and checks it against the SciPy integration of the same equations |
| Agent-based / multicellular simulation | none | PhysiCell, CompuCell3D and Chaste are not used. The spatial model here is continuum, not agent based. |
| Bayesian optimisation | used in a project | `design/strategies.py` runs BoTorch `SingleTaskGP` with `qLogNoisyExpectedImprovement`, batch size 8, 5 rounds |
| Classical design of experiments | used in a project | `design/strategies.py` uses `pyDOE3.fracfact` for a fractional factorial with centre points, run in random blocks. JMP: none. R DoE.base/rsm: none. |
| Probabilistic modelling | used in a project (PyMC) | `mech/bayes.py` samples the ODE parameter posterior with PyMC and `DEMetropolisZ` through a black-box likelihood Op. Stan: none. |
| Deep learning on images or omics | none in this repo | the single-cell work here is compositional and descriptive, `analysis/scrna.py` |
| Docker | used here | `Dockerfile` and `.github/workflows/docker.yml`. The image is built on GitHub Actions (linux/amd64), and every module and the test suite run inside it. It has not been run on Apple Silicon. |
| Apptainer (Singularity) | none | not used |
| AWS / GCP / Azure | none in this repo | nothing here uses a cloud provider; the only hosted compute is the GitHub Actions build |

## Statistics and methods used, with file paths

| Method | Where |
|---|---|
| Binomial GLM, ridge and lasso | `analysis/models.py` |
| Binomial mixed model, random intercepts for line and batch | `analysis/mixed.py` |
| Nested cross-validation with grouped folds | `analysis/validation.py` |
| Bootstrap over runs for coefficient intervals | `analysis/importance.py` |
| Morris elementary effects screen | `sim/generate.py` |
| Variance inflation factors, Cramer's V, overdispersion | `analysis/audit.py` |
| Hierarchical clustering of a correlated design | `analysis/models.py` |
| Centered log ratio for compositions | `analysis/scrna.py` |
| Profile likelihood and identifiability | `mech/fitting.py` |
| Power and minimum detectable effect | `design/replicates.py` |
| Null-experiment false positive rates | `design/replicates.py` |
| Control chart on protocol-adjusted residuals | `data_qc/detectors.py` |
