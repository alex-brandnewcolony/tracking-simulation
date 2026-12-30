# make             build both modern programs into build/
# make original    build the 2009 code, with the one-line fix, into build/original/
# make check       compare them with each other and with the Haissinski equation
# make graphs      redraw the graphs from the numbers in results/
# make results     run everything again to get those numbers (a few minutes)
# make film        track, check and render the bunch in build/film/ (see tools/film.py)
# make dark        render the graphs, player and films on a dark background in build/dark/
NVCC ?= nvcc
ARCH ?= native
FLAGS = -O3 -std=c++17 -use_fast_math -arch=$(ARCH) $(NVCCFLAGS)
PYTHON ?= python3
export NVCC ARCH NVCCFLAGS

all: build/tracker build/simple
build/%: modern/%.cu modern/common.h
	@mkdir -p build
	$(NVCC) $(FLAGS) -o $@ $<
original: build/original/original
build/original/original: compare/build-original.sh compare/driver.cpp $(wildcard original/src/*)
	compare/build-original.sh build/original
check: all
	$(PYTHON) tools/check.py
results: all
	$(PYTHON) tools/results.py
graphs:
	$(PYTHON) tools/graphs.py
graphs-dark:
	$(PYTHON) tools/graphs.py --dark
film: build/simple
	$(PYTHON) tools/film.py
film-dark: build/simple
	$(PYTHON) tools/film.py --dark
dark: graphs-dark film-dark
check-film: build/simple
	$(PYTHON) tools/film.py --check
clean:
	rm -rf build
.PHONY: all original check results graphs graphs-dark film film-dark dark check-film clean
