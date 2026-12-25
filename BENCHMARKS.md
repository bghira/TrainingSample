# Benchmarks

## Commands

Build the checkout with the project Rust toolchain and a discoverable native
OpenCV installation. The Python comparison uses the headless OpenCV wheel.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'maturin>=1.16,<2' opencv-python-headless
maturin develop --release --extras dev
```

Run the paired comparisons and save timings, IQRs and per-round data.

```bash
mkdir -p output
scripts/run_competitive_benchmarks.sh --benchmark-json=output/competitive.json
```

Run the performance suite:

```bash
.venv/bin/python -m pytest tests/test_performance_benchmarks.py -q -s
```

Run pytest-benchmark cases only:

```bash
.venv/bin/python -m pytest \
  tests/test_performance_benchmarks.py::TestDetailedBenchmarks \
  --benchmark-only
```

Save machine-readable results:

```bash
.venv/bin/python -m pytest \
  tests/test_performance_benchmarks.py::TestDetailedBenchmarks \
  --benchmark-only \
  --benchmark-json benchmark.json
```

Compare the native luminance entry points on deterministic RGB/RGBA images and
strided views:

```bash
cargo run --release --example luminance_benchmark > luminance.csv
```

This reports median, minimum, and maximum microseconds per call over eleven
rounds of twenty calls, after ten warmups. The RGB channel means are exactly
127.5 for every case, so the reported luminance should also be 127.5. Run before
and after a change on the same idle host; record the commit and CPU alongside
the CSV. To compare the fallback build, add `--no-default-features`.

## Measured operations

The competitive suite measures public Python calls on seeded, contiguous
`uint8` inputs. It checks outputs before each timed case. Image sizes below
use height × width.

| Case | Input and result | Reference |
|---|---|---|
| Crop | Four RGB images, owned 100×100 crops at (10, 10) | NumPy slice and copy |
| Resize | RGB images at 480×640, 1024×768, 256×256 and 128×512, all resized to 224×224 | Loop over `cv2.resize` with `INTER_LINEAR` |
| Luminance | Same four input images, one mean luminance per image | `cv2.cvtColor(COLOR_RGB2GRAY)` then `cv2.mean` |
| Pipeline | Resize the four images, then return their luminances | Same resize and luminance loops |
| Video resize | 30 RGB frames at 224×224, returned as one 112×112 clip | Loop over `cv2.resize` into slices of one newly allocated output |
| Add or remove alpha | One 1024×1024 RGB or RGBA image, added alpha 255 | `cv2.cvtColor` with `COLOR_RGB2RGBA` or `COLOR_RGBA2RGB` |

## Comparison constraints

| Topic | Constraint |
|---|---|
| Crop ownership | The competitive runner copies the NumPy crop to match TSR ownership. The older performance tests also time NumPy views. |
| Resize color order | Resize is applied directly to the same RGB byte arrays; no RGB/BGR conversion is included |
| Resize interpolation | Both resize paths use linear interpolation |
| Luminance input | Both paths interpret the input as RGB |
| Batch shape | Mixed-shape inputs are processed one image at a time by the OpenCV reference loop |
| Build mode | Measure release builds only |

NumPy view-returning crop timings do not measure the cost of producing owned,
contiguous output. Use `.copy()` when owned-output cost is the subject of the
comparison.

## Result metadata

Record these fields with timing results:

```text
git commit
operating system and architecture
CPU model
Python version
NumPy version
TrainingSample version
Rust OpenCV version and link mode
Python cv2 version
OpenCV thread count
input shapes and dtypes
batch size
target sizes
warm-up count
sample count
median and dispersion
```

## Test behavior

The performance file contains both benchmarks and assertions.

| Assertion type | Examples |
|---|---|
| Correctness | output count, shape, dtype, pixel equality, luminance tolerance |
| Resource behavior | repeated calls, concurrent calls, memory cleanup |
| Broad timing guard | completion limits and scaling bounds intended for CI |
| Statistical timing | pytest-benchmark cases in `TestDetailedBenchmarks` |

Single-run `time.perf_counter` output is diagnostic. It is not a stable result
across hosts or OpenCV builds.

The crop scaling check compares one batch of 16 images with 16 individual
calls on the same inputs. Both paths keep all 16 outputs alive for each pass
and verify the pixels against NumPy before timing. The test alternates the
order over seven rounds of 32 passes and requires the median batch time to
stay below 1.5 times the median time for the individual calls combined.

The large-image luminance scaling check uses deterministic inputs and validates
results against NumPy. It compares medians from seven interleaved timing rounds,
with five calls per batch size in each round. Its CI guard allows up to twice
the per-image cost as batches grow; it does not require a parallel speedup on
shared runners or across CPU cache sizes.

## Linux ARM64 batch scheduling on NVIDIA GB10

The GB10 host exposed ten Cortex-A725 and ten Cortex-X925 cores. Linux
reported CPU capacities of 718–731 and 997–1024 respectively. A short
batch sometimes took longer to distribute across both clusters than to
process on the calling thread.

When the lowest available capacity is at most 75% of the highest, the
calling thread handles linear resizes with up to 262,144 output pixels
and contiguous NEON luminance batches with up to 8,388,608 input pixels.
These cutoffs apply to the whole batch. The library reads the caller's
CPU affinity without changing it. With a single cluster or no usable
capacity data, the usual scheduling thresholds apply.

The table shows median µs per call over six fresh processes per build,
alternating the order of the two builds. Each process warmed up six times
and measured 13 rounds of 40 calls, or 10 calls for the 16-image case.
Both versions used Rust 1.89 release builds with SIMD and dynamically
linked OpenCV 4.11 on Ubuntu 24.04, CPython 3.12.3 and NumPy 2.5.5.
All 20 CPUs were available, with a container quota of 19.2 CPUs.

| Continuous workload | v0.5.2 | Revised scheduling |
|---|---:|---:|
| Four mixed images → 224² | 837 | 432 |
| Resize then luminance | 918 | 443 |
| Sixteen 512² images → 224² | 1038 | 999 |

The large-image luminance scaling check exceeded its timing limit in
14 of 36 baseline trials and 0 of 36 revised trials. With the process
restricted to the ten faster cores, the counts were 0 and 1 respectively.
The output checks passed in all trials.

Timing after a 5 ms pause varied. Four-image resize took 1338 → 1495 µs
in separate processes and 2005 → 648 µs in an interleaved test. The
continuous results are more consistent than the latency after a pause.

## CPU tuning on Xeon, Ryzen and M3 Max, 2026-12-24

Each cell gives the **baseline → tuned median in µs** per Python call,
including output allocation. The baseline was TrainingSample 0.5.1 at
`0dc5d29`. The tuned build combined three changes to
[alpha conversion and luminance](https://github.com/bghira/TrainingSample/commit/0b01d4cbbfb05120c0010646beae0889221d88f3),
[pixel grid analysis](https://github.com/bghira/TrainingSample/commit/db1eaf514589736ad97f340019704d5f6a84afdf) and
[image loading and resizing](https://github.com/bghira/TrainingSample/commit/e37d7a756d6537a00649fa2f78560a8be2c2c88d).

On four physical cores the tuned Ryzen took 121 µs for resize
then luminance, compared with 621 µs on the Xeon. Their respective gains
over the baseline on the same host were 2.06× and 1.40×.

| Operation | Xeon E5-2680 v4 | Ryzen 9 9900X | Apple M3 Max |
|---|---:|---:|---:|
| RGB → RGBA | 1744.57 → 182.87 | 383.08 → 31.97 | 183.17 → 180.90 |
| RGBA → RGB | 1015.39 → 150.35 | 238.17 → 32.83 | 146.32 → 139.49 |
| Mixed batch luminance | 572.73 → 141.65 | 246.87 → 31.85 | 86.30 → 47.42 |
| Mixed batch resize | 738.74 → 568.43 | 189.97 → 106.38 | 341.47 → 159.18 |
| Resize then luminance | 868.33 → 620.87 | 248.36 → 120.73 | 358.18 → 168.15 |
| Video resize to half size | 910.15 → 537.70 | 222.02 → 115.66 | 202.99 → 59.68 |
| Crop | 15.96 → 15.80 | 2.85 → 2.85 | 4.41 → 4.43 |
| 16 images, 512² → 224² | 3761.71 → 1811.30 | 928.69 → 340.75 | 1891.50 → 400.39 |
| 1024² grid, 8×8 cells with mismatch scores | 4521.39 → 393.23 | 1146.31 → 116.69 | 1807.96 → 217.67 |
| 512² noisy grid, 4×4 cells with mismatch scores | 1276.90 → 797.80 | 337.69 → 216.58 | 634.94 → 451.26 |
| Read one cached 256 KiB file | 97.07 → 52.00 | 20.97 → 9.37 | 30.39 → 15.92 |

Both Ubuntu 24.04 hosts used the same pair of Linux binaries, verified by
SHA-256, with CPU affinity limited to four distinct cores and four Rayon
workers. Both Linux builds omitted the trailing `AlgorithmHint` argument
for compatibility with dynamically linked OpenCV 4.6. The M3 Max used
macOS 15.7.7, static OpenCV 4.11 and default thread scheduling. Compare
before and after within each column, since the Mac had a different thread
budget and OpenCV build. All builds used Rust 1.89 release mode with SIMD,
OpenCV and Python bindings, CPython 3.12 and NumPy 2.5.5.

The paired harness checked matching outputs before timing. It rotated call
order over 15 rounds after four warmup calls, with ten calls per round for
the main cases, 100 for crop and three for the 16-image batch. Grid and
cached read cases used 13 alternating rounds. These measurements cover
warm workloads on individual hosts.

The CSVs contain [36 cases on all three hosts](docs/benchmarks/cpu-2026-12-24/comparison.csv)
and [34 additional M3 Max cases](docs/benchmarks/cpu-2026-12-24/m3-additional.csv).
Speedup divides the baseline time by the tuned time on the same host.
Reference times use Python OpenCV 5.1 or NumPy for crop. The last column
in the shared results divides the tuned Xeon time by the tuned Ryzen time.

**Limits.** Reading one cached 1 KiB file and analyzing a 1×47 grid took
up to 2.08 µs and 0.99 µs longer, respectively. Repeating one 224² image
on M3 showed slower Canny and HSV conversions. A separate control with 24
different images and six fresh processes per build put each within 1.3%
of baseline. The tuned Ryzen still took about 32–33 µs for alpha conversion
in either direction, versus about 23 µs for the Python OpenCV 5.1 wheel.

## Apple M3 Max measurements, 2026-11-21

TSR 0.4.0 from `86fe3a4` supplied the baseline. The working-tree build changed
the two format conversion loops. Both used Rust 1.89.0 in release mode with
SIMD enabled, dynamically linked to Homebrew OpenCV 5.0.0. The host ran macOS
15.7.7 arm64, CPython 3.12.15 and NumPy 2.5.5. The OpenCV thread count was 16.
The Python wheels were `opencv-python-headless` 5.0.0.93 and 5.1.0.95.

Timings are median µs per complete call, including output allocation, over
21 rounds of 10 calls after 3 warmup rounds of 10. Each column uses the first
complete run for that configuration. The TSR columns used the 5.0.0 Python
reference. Crop uses the same NumPy reference in both wheel configurations.

| Operation | TSR baseline | TSR optimized | Reference 5.0 | Reference 5.1 |
|---|---:|---:|---:|---:|
| Crop | 4.5 | 4.4 | 5.5 | 5.6 |
| Resize | 217.6 | 210.0 | 248.2 | 237.5 |
| Luminance | 81.7 | 90.2 | 166.6 | 186.5 |
| Resize then luminance | 228.7 | 220.7 | 292.1 | 279.6 |
| Video resize | 384.2 | 351.4 | 541.9 | 74.0 |
| RGB → RGBA | 509.2 | 182.6 | 217.3 | 221.8 |
| RGBA → RGB | 553.1 | 144.4 | 171.7 | 172.0 |

**Color conversion.** In exploratory 2-second native samples of the original
loops (Rust 1.97 release), 595 of 1,719 main-thread RGB → RGBA samples landed
in `memset`. The reverse conversion spent 1,689 top-of-stack samples inside
the inlined native call. The old loops filled every output byte with alpha or
repeatedly extended the destination by 24 bytes. Writing whole pixels into one
sized output reduced the medians by 2.79× and 3.83×. The respective IQRs after
the change were 9.8 and 8.7 µs. A second matched-version run gave 182.9 and
141.9 µs. Both conversions passed byte-for-byte comparison.

**Video resize.** In two paired runs with cv2 5.1, the 30-frame half-size resize
took 74–78 µs in cv2 and 346–360 µs in TSR. Native samples show the wheel using
`kleidicv::neon::resize_to_quarter_u8` while the Homebrew library uses
`kleidicv_resize_generic_stripe_u8` and TBB. In an interleaved control run,
changing the target from 112×112 to 111×111 or 113×113 brought cv2 to
502–535 µs and TSR to 381–383 µs. The next comparison is the TSR binding
linked to an OpenCV build with the same half-scale kernel. These results
measure one host and two independently built OpenCV distributions.

Raw pytest-benchmark JSON, native stack samples and the adjacent-size control
timings from this run are in the local `output/cv2-2026-11-21/` directory.
