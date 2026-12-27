# Atlas — every phase is resumable; CONFIG=laptop (10K real) or CONFIG=full (100K real).
CONFIG ?= laptop
PY := .venv/bin/python
JOBS ?= 8
# Models are pinned and cached after `make embed`; everything else runs without touching the HF Hub.
export HF_HUB_OFFLINE ?= 1

.PHONY: setup build test sanitize tsan smoke data embed index bench-native bench-micro offline traces train calibrate reference replay extras report demo serve ci

setup:            ## venv + pinned deps (needs network once)
	uv venv -p python3.12 .venv && uv pip install -p $(PY) -r requirements.lock

build:            ## native core, CLI, tests, microbench, Python module
	cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DATLAS_PYTHON=ON -DPython_EXECUTABLE=$(abspath $(PY))
	cmake --build build -j $(JOBS)

test: build       ## C++ (CTest) + Python tests
	ctest --test-dir build --output-on-failure -j $(JOBS)
	$(PY) -m pytest -q tests

sanitize:         ## ASan + UBSan debug build of the C++ suite
	cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DATLAS_SANITIZE=ON -DATLAS_BENCH=OFF
	cmake --build build-asan -j $(JOBS) && ctest --test-dir build-asan --output-on-failure -j $(JOBS)

tsan:             ## ThreadSanitizer build of the C++ suite
	cmake -S . -B build-tsan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DATLAS_TSAN=ON -DATLAS_BENCH=OFF
	cmake --build build-tsan -j $(JOBS) && TSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-tsan --output-on-failure

smoke: build      ## offline: 1K seeded synthetic vectors, no data or model downloads
	build/atlas_bench --n 1000 --dim 128 --nq 200 --data clustered --ef 16,32,64 --out results/smoke.json
	$(PY) -m pytest -q tests

data:             ## ESCI -> catalog/queries/qrels/manifest (raw parquet in data/raw)
	$(PY) -m atlas.data.prepare --config $(CONFIG)
embed:            ## bge-small embeddings (checkpointed)
	HF_HUB_OFFLINE=0 $(PY) -m atlas.data.embed --config $(CONFIG)  # first run downloads pinned models
index:            ## Tantivy BM25 + custom HNSW snapshot
	$(PY) -m atlas.build_index --config $(CONFIG)
bench-native:     ## custom vs FAISS sweep on identical vectors
	$(PY) experiments/bench_native.py --config $(CONFIG)
bench-micro: build
	build/atlas_microbench --benchmark_out=results/microbench.json --benchmark_out_format=json
offline:          ## unloaded relevance of every plan on every query
	$(PY) experiments/offline_eval.py --config $(CONFIG)
calibrate:
	$(PY) experiments/replay.py --config $(CONFIG) calibrate
traces:           ## planner training traces (train queries, several loads)
	$(PY) experiments/collect_traces.py --config $(CONFIG)
train:
	$(PY) experiments/train_planner.py --config $(CONFIG)
reference:        ## pick the fixed reference on validation queries
	$(PY) experiments/replay.py --config $(CONFIG) select-reference
replay:           ## primary burst trace, all policies, 3 runs, test queries
	$(PY) experiments/replay.py --config $(CONFIG) test --runs 3
extras:           ## QPS sweep, workloads, faults, ablations
	$(PY) experiments/replay.py --config $(CONFIG) extras
report:
	$(PY) experiments/report.py --config $(CONFIG)
demo:             ## five-minute demo (needs a completed replay)
	$(PY) experiments/demo.py --config $(CONFIG) search "dewalt 20v max battery"
	$(PY) experiments/demo.py --config $(CONFIG) load "gift for a dad who likes camping"
	$(PY) experiments/demo.py --config $(CONFIG) compare
serve:
	ATLAS_CONFIG=$(CONFIG) .venv/bin/uvicorn atlas.serve.app:app --port 8000
ci: build test smoke  ## offline after setup; tiny deterministic fixtures only
