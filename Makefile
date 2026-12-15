CXX = clang++
CXXFLAGS = -O3 -std=c++17 -framework Foundation -framework Metal

all: bin/bench_runner bin/ablation_runner bin/stream_slc_probe bin/metal4_tensor_probe bin/hardware_witness_probe

bin/bench_runner: src/bench_runner.mm src/kernels.metal
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/bench_runner.mm -o bin/bench_runner

bin/ablation_runner: src/ablation_runner.mm src/kernels.metal
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/ablation_runner.mm -o bin/ablation_runner

bin/stream_slc_probe: src/stream_slc_probe.mm src/stream_kernels.metal
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/stream_slc_probe.mm -o bin/stream_slc_probe

bin/metal4_tensor_probe: src/metal4_tensor_probe.mm src/metal4_kernels.metal
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/metal4_tensor_probe.mm -o bin/metal4_tensor_probe

bin/hardware_witness_probe: src/hardware_witness_probe.mm src/kernels.metal src/metal4_kernels.metal
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/hardware_witness_probe.mm -o bin/hardware_witness_probe

verify: bin/bench_runner bin/metal4_tensor_probe
	./bin/bench_runner --mode verify --k 4608 --n 4608 --group-size 64
	./bin/metal4_tensor_probe --mode verify

probe: bin/hardware_witness_probe bin/stream_slc_probe bin/metal4_tensor_probe bin/bench_runner
	@mkdir -p results
	./bin/hardware_witness_probe
	./bin/stream_slc_probe --mode sweep
	./bin/metal4_tensor_probe --mode sweep
	./bin/bench_runner --mode msweep

ggml: src/ggml_metal_bench.cpp
	@mkdir -p bin
	$(CXX) -O3 -std=c++17 -I/opt/homebrew/include -L/opt/homebrew/lib -lggml -lggml-base -Wl,-rpath,/opt/homebrew/lib src/ggml_metal_bench.cpp -o bin/ggml_metal_bench

plots: src/generate_plots.py
	python3 src/generate_plots.py

power-audit: all
	.venv/bin/python src/power_audit.py

sweep: bin/bench_runner
	@mkdir -p results
	./bin/bench_runner --mode sweep --k 4608 --n 4608 --iters 512 --csv results/sweep_gpu_timestamps_4608x4608.csv
	./bin/bench_runner --mode sweep --k 4096 --n 4096 --iters 512 --csv results/sweep_4096x4096.csv
	./bin/bench_runner --mode sweep --k 11008 --n 4096 --iters 512 --csv results/sweep_11008x4096.csv
	./bin/bench_runner --mode sweep --k 8192 --n 8192 --iters 256 --ring-size 16 --csv results/sweep_8192x8192.csv

ablation: bin/ablation_runner
	@mkdir -p results
	./bin/ablation_runner

warm-repeats: bin/ablation_runner
	@mkdir -p results
	./bin/ablation_runner warm-repeats
	python3 src/analyze_warm_slc.py

power: bin/bench_runner
	python3 src/power_rerun_confirmation.py
	python3 src/energy_stats.py
	python3 src/generate_plots.py

clean:
	rm -rf bin/bench_runner bin/ablation_runner bin/stream_slc_probe bin/metal4_tensor_probe bin/hardware_witness_probe bin/ggml_metal_bench
