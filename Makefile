PYTHON ?= .venv/bin/python
VENV := .venv
# Modules parallelise across processes, so keep each process to one BLAS thread.
export OMP_NUM_THREADS ?= 1

# requirements.txt is pinned for Python 3.11.
.PHONY: help setup all test clean docker docker-run sim analysis mech design qc

help:
	@echo "make setup    create .venv and install the pinned requirements"
	@echo "make all      run every module and regenerate data/ and results/"
	@echo "make test     run the test suite"
	@echo "make docker   build the image"
	@echo "make clean    remove generated data and results"
	@echo ""
	@echo "Individual modules: make sim analysis mech design qc"

setup:
	python3.11 -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

sim:
	$(PYTHON) -m sim.run

analysis:
	$(PYTHON) -m analysis.run

mech:
	$(PYTHON) -m mech.run

design:
	$(PYTHON) -m design.run

qc:
	$(PYTHON) -m data_qc.run

all: sim analysis mech design qc
	@echo "done. reports in results/reports, figures in results/figures, tables in results/tables"

test:
	$(PYTHON) -m pytest tests -q

clean:
	rm -rf results/figures results/tables results/reports
	rm -f data/runs.csv data/posthoc_runs.csv data/runs_truth.csv data/posthoc_truth.csv \
	      data/timecourses.csv data/scrna_composition.csv data/ground_truth.json \
	      data/design_correlation.csv data/mech_feature.csv \
	      data/organoid_commitment.xml data/organoid_commitment.ant

docker:
	docker build -t organoid-protocol-lab .

docker-run:
	docker run --rm -v "$(PWD)/results:/app/results" -v "$(PWD)/data:/app/data" \
	           organoid-protocol-lab make all
