# Finding Parallel GPU Thread Maps with Open Weight LLMs

Code and data to reproduce the experiments of the manuscript
*Finding Parallel GPU Thread Maps with Open Weight LLMs*, by Jose Maureira,
Cristóbal A. Navarro, Hector Ferrada, Luis Veas-Castillo and Guillermo Campos.

The pipeline samples the first points of a non-box-shaped domain, asks an
open-weight LLM for a function `map_to_coordinates(n)` that maps a linear
index to a coordinate of the domain, validates the function against complete
levels of the domain, and measures the resulting thread map as a CUDA kernel
against the bounding-box approach.

## Contents

```
prompt_template.txt     prompt shared by all models and domains
download_domains.sh     fetches the six ground-truth domains into domains/
inference/              the 1,188 inferences (Ollama)
responses/              the 1,188 model outputs, verbatim, failures included
evaluation/             syntactic repair, Correctness and Domain Coverage grader,
                        pass@k, tables
baselines/              symbolic-regression baseline (gplearn)
inference_energy/       energy of the LLM inference and its figure
gpu/                    CUDA block-level benchmark and power trace
data/                   results reported in the manuscript
```

### Domains

| File | Domain | Set |
|---|---|---|
| `2D_Triangular.txt` | 2D triangular | validation |
| `2D_Triangulo_Sierpinski.txt` | 2D Sierpinski gasket | validation |
| `2D_Alfombra_Sierpinski.txt` | 2D Sierpinski carpet | validation |
| `3D_Triangular.txt` | 3D pyramid (tetrahedral) | validation |
| `3D_Piramide_Sierpinski.txt` | 3D Sierpinski pyramid | exploration |
| `3D_Menger_Sponge.txt` | 3D Menger sponge | exploration |

Each file lists the points of the domain in order, one per line, as
`Thread  <n> -> Coordenadas: (x, y[, z])`: 10^6 points, except the 2D
Sierpinski gasket, which lists the 3^13 points of level 13 in recursive order
(`evaluation/make_gasket_domain.py` writes it). The first 20, 50 or 100 lines
are what the model sees. They are distributed as assets of the
[v2.0 release](../../releases/tag/v2.0):

```bash
bash download_domains.sh
```

### Responses

`responses/<domain>__<model>__st<samples>__<rep>.txt` is the text returned by
the model, untouched. There are 11 models x 6 domains x 3 sample counts = 198
cells, and each cell has six files: `1` to `5` are samples under the default
decoding parameters of the model and `greedy` is one pass at temperature 0.
Every output is kept, including those that are empty, contain only prose, do
not parse or return a wrong mapping. Of the 79 empty responses, 78 reached the
limit of 30,000 generated tokens while the model was still reasoning, and one
(`3D_Menger_Sponge__gpt-oss_20b__st50__greedy`) ended in an Ollama error
("error parsing tool call"). The prompt of a response is
`prompt_template.txt` with the first `<samples>` lines of the domain file in
place of `__MAPPING_DATA_HERE__`.

### Data

| File | Content |
|---|---|
| `data/passk_responses.csv` | verdict of each response before and after the syntactic repair, and its Domain Coverage |
| `data/passk_cells.csv` | correct samples out of 5, greedy pass, pass@k and best Domain Coverage per cell |
| `data/inference_energy.csv` | energy, mean power and time of the inference per cell |
| `data/sr_baseline_results.json` | output of the symbolic-regression baseline |
| `data/gpu_benchmark_A100_raw.txt` | output of the block-level benchmark on the A100 (checks and three runs) |
| `data/gpu_benchmark_summary.txt` | median and range of the three runs, per row |
| `data/gpu_benchmark_ref32_A100_raw.txt` | output of the benchmark of the 3D reference in 32 bits |
| `data/gpu_benchmark_ref32_summary.txt` | median and range of its three runs |
| `data/power_trace.csv` | power trace of the bounding box and the map, 2D triangular |

## Requirements

- Inference: NVIDIA GPUs and [Ollama](https://ollama.com) **0.12.6**. The
  manuscript used 4x A100 40 GB; `qwen3:235b` alone needs 142 GB.
- Evaluation: Python >= 3.9, standard library only.
- Figures and baseline: `pip install pandas matplotlib seaborn gplearn numpy`.
- GPU benchmark: CUDA Toolkit with `nvcc` and NVML. About 18 GB of GPU memory.

The `.sbatch` files are the SLURM jobs used on the Patagón supercomputer,
where every step runs inside a container. They are a reference: partition
names and resources will differ on another cluster.

## Reproduction

### 1. Inference

```bash
ollama pull deepseek-r1:70b && ollama pull gemma3:12b && ollama pull gemma3:27b
ollama pull gpt-oss:20b && ollama pull gpt-oss:120b && ollama pull llama3.3
ollama pull llama4 && ollama pull mistral-nemo && ollama pull nemotron:70b
ollama pull qwen3:32b && ollama pull qwen3:235b

python3 inference/make_payloads.py --all   # one request per inference in payloads/
sbatch inference/inference.sbatch          # or: ollama serve & bash inference/drive.sh
python3 inference/parse_raw.py             # raw/ -> responses/
```

Models run with the decoding parameters of their Ollama `Modelfile`. Every
request sets a context window of 32,768 tokens (`num_ctx`) and a limit of
30,000 generated tokens (`num_predict`); without them Ollama 0.12.6 uses a
context of 4,096 tokens (8,192 for `gpt-oss`), which the reasoning models
exceed. The greedy pass also sets `temperature = 0`. Sampling is stochastic,
so a new run gives different responses from those in `responses/`. Steps 2
and 3 work on the archived responses and do not need a GPU.

### 2. Evaluation

```bash
bash download_domains.sh
bash evaluation/grade_all.sh               # or: sbatch evaluation/evaluation.sbatch
```

This grades every response twice, with the code as the model emitted it and
after the syntactic repair, and rewrites `data/passk_*.csv`:

- **Correctness**: for every complete level of the domain, the set of points
  that `map_to_coordinates` produces for the indices of that level must be
  exactly the domain at that size: no repetitions, no omissions and no point
  outside. The order is not checked, since any bijection is a valid thread
  map. The levels are 36, 8,256 and 524,800 points for the 2D triangular;
  120, 11,480 and 573,800 for the 3D pyramid; 3^4, 3^8 and 3^12 for the
  gasket; 8^2, 8^4 and 8^6 for the carpet; 4^3, 4^6 and 4^9 for the 3D
  Sierpinski pyramid; and 20, 20^2, 20^3 and 20^4 for the Menger sponge.
- **Domain Coverage**: fraction of the points of the largest level that the
  function produces. It tells how far an incorrect response is from the domain.
- **Raw and repaired**: the raw code is the first fenced block of the
  response, or the whole response if it has none. The repair of
  `evaluation/repair.py` isolates the code from the surrounding prose,
  aliases the mapping function when it has another name and drops
  module-level test statements. It never alters an expression, a constant,
  an operator or the control flow.

A response that does not finish within 600 s is a failure (`TIME_LIMIT`, in
seconds, changes the limit). Each response may use up to 3 GB of memory.
The graded run gives 283 correct responses both before and after the repair.

Generated code is executed with `exec`. Run the grader in a container or a
disposable environment.

```bash
python3 evaluation/repair_summary.py       # verdicts before and after the repair
python3 evaluation/make_tables.py          # rows of the six per-domain accuracy tables
```

### 3. Symbolic-regression baseline

```bash
python3 baselines/sr_baseline.py
```

### 4. Energy of the inference

`inference_energy/energy.sh` runs one inference per cell, the first sample of
the cell, in the order of `inference_energy/order.txt`, while `nvidia-smi`
logs the power of every visible GPU every 100 ms. Before the measurement with
20 samples of each (model, domain) every model is unloaded, so that this
measurement includes loading the model. In the reported run the cells of a
domain go through the models in turn, so each 20-sample measurement loaded its
model as well. The per-inference logs of the reported run are in the release
asset `inference_energy_logs.tar.gz`.

```bash
sbatch inference_energy/energy.sbatch              # or: ollama serve & bash inference_energy/energy.sh
python3 inference_energy/aggregate_energy.py results   # -> data/inference_energy.csv
python3 inference_energy/plot_efficiency.py            # figure from data/inference_energy.csv
```

### 5. GPU benchmark

```bash
sbatch gpu/gpu_benchmark.sbatch
# or, in gpu/:
nvcc -O3 -std=c++14 -o bench bench.cu -lnvidia-ml
nvcc -O3 -std=c++14 -o bench_ref32 bench_ref32.cu -lnvidia-ml
nvcc -O3 -std=c++14 -o power_trace power_trace.cu -lnvidia-ml -lpthread
./bench check                 # checks every kernel
./bench > bench_results.txt   # one run (the manuscript reports the median of three)
./bench_ref32                 # 3D reference in 64 and 32 bits
./power_trace                 # writes power_trace.csv
python3 summarize.py bench_results.txt
python3 plot_power_trace.py power_trace.csv
```

`bench.cu` maps each domain at block level and compares each map with the
bounding box, which launches the full enclosing grid and discards the blocks
outside the domain. The dense domains have about 5x10^8 points: a 2D
triangle of side 31,616 with blocks of 16 x 16 threads (1,976 blocks per
side) and a 3D pyramid of side 1,440 with blocks of 8 x 8 x 8 (180 blocks per
side). The fractals are measured on a complete level: 3^17 elements for the
2D Sierpinski gasket, 8^10 for the 2D Sierpinski carpet, 4^11 for the 3D
Sierpinski pyramid and 20^7 for the 3D Menger sponge, with blocks of 16 x 16,
27 x 27, 8 x 8 x 8 and 9 x 9 x 9 threads, so that the side of a block is a
power of the base of the fractal. Before timing, every kernel is checked to
write exactly the cells of the domain, with no block repeated or missing.
Each row then runs 5 warm-up launches and launches its kernel for at least
3 s, and never fewer than 10 times, while NVML integrates the energy of the
GPU. Time and energy are per launch, and power is energy over time.

The kernels of the model rows are hand translations to CUDA of the Python
functions the models emitted, one per (model, samples) cell with a correct
response: the greedy pass if it is correct, else the first correct sample.
`gpu/cells.json` lists the response of each cell and `gpu/representatives.txt`
its code. Responses with the same algorithm share a kernel. The translations
keep the structure of the response (loops, searches, tables), so a map that
searches is measured as a search.

`bench_ref32.cu` is `bench.cu` with the 3D reference of Navarro et al. (2016)
also written with 32-bit integers, and only the 3D domain enabled; the
manuscript reports the 32-bit version. `power_trace.cu` runs the bounding box
and the map of the 2D triangular domain, at the size of `bench.cu`, 2,000
launches each, with idle intervals in between, sampling the power every 20 ms.

Timings and power depend on the GPU. The values of the manuscript were
measured on an A100 40 GB SXM4.

## Contact

Jose Maureira, Instituto de Informática, Universidad Austral de Chile.
