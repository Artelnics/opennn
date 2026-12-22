# HIGGS dense CPU inference — low-memory reproduction

Liam Crain / Noesis. This supplementary benchmark makes two selected results of a Noesis-guided optimisation investigation independently testable. It is an experimental CPU benchmark driver, not a change to the OpenNN numerical library or a proposed replacement for its existing benchmark suite.

## Measured reference results

| Metric | Stock | D | S |
|---|---:|---:|---:|
| Whole-process peak RSS (MiB) | 207.57 | 96.08 | 43.06 |
| Peak RSS reduction | — | 53.71% | 79.26% |
| Peak RSS during timed inference (MiB) | 153.37 | 96.07 | 43.07 |
| Median reported throughput (samples/s) | 25,295 | 25,164 | 24,653 |
| Median end-to-end wall time (s) | 103.29 | 99.75 | 103.68 |
| Output agreement in separate audit | reference | bit-identical | bit-identical |

These are the original locally measured results. A fresh reproduction using this package’s unchanged executable patch and benchmarking scripts is reported below. External validation is still outstanding. One pinned logical CPU and one thread on a shared AMD EPYC 9V74 Linux x86-64 VM, GCC 14.2, Eigen 5.0.1, Release static library with native CPU flags and LTO. Network: 28 input features, two 1024-unit ReLU hidden layers and one output, FP32, 1,080,321 parameters, batch 4096. HIGGS data: normalised from the first 10.5 million rows, evaluated using the last 500,000 rows. Each pass evaluates 499,712 rows (122 full batches); the 288-row tail is not inferred, consistent with the stock driver.

D stores the feature matrix directly; S reads each complete batch as needed. Both use the same OpenNN forward computation. S's repeated reading and parsing are included in its timing window.

Timing results are medians over 3 stock, 2 D and 3 S launches, each with two warmups and three timed passes; one additional full-lifecycle memory run per configuration uses two warmups and one timed pass. The separate audit compares all 1,499,136 FP32 values from two warmups and one timed pass, including repeated inputs. The driver reports throughput using the median pass in each launch. The aggregate timed window median was 4.34% longer with S; paired changes were -4.24%, +4.34%, +8.96%. The shared host and small sample limit timing conclusions.

The OS file cache was not flushed. RSS measures the process, excluding unmapped page cache; this is not a claim about total machine RAM or faster neural kernels. These are HIGGS-specific proofs of concept. Other data formats, precisions, networks, GPU and thread counts are outside their validated scope.

## Reproduce

Requirements: Linux x86-64, Bash, Git, GCC 14.2 with C++20 and OpenMP, CMake 3.31 (upstream minimum may be lower), GNU Make, Python 3.12, curl, unzip, patch, taskset, sha256sum, and internet access to upstream dependencies and the public UCI HIGGS archive. Allow several GB of disk and enough RAM for compiling; lower JOBS if compilation is memory constrained. The download, source compilation, CSV preparation and runs can take considerable time.

From this directory:

```sh
JOBS=4 bash reproduce.sh /tmp/opennn-higgs-reproduction
```

Choose a new work directory outside Git. If Git or CMake does not recognise the system CA chain on a managed network, set GIT_SSL_CAINFO and CMAKE_TLS_CAINFO to the path of the appropriate trusted CA bundle before running. Do not disable TLS verification. The script fetches a public source archive at commit `73727a8d2b955785926df0b6a561b662c122e4fe` with standard HTTPS verification, checks its SHA-256, builds stock and experimental executables with the same static OpenNN library, fetches and verifies HIGGS, prepares the test CSV, runs numerical comparison, then timing and separate memory measurements. The source archive is a fresh TLS-verified retrieval. The original experiment archive was obtained with certificate verification disabled after a trust failure; its complete source tree has not been compared byte-for-byte against the fresh archive. The candidate patch matches the freshly retrieved pinned driver exactly. If the archive encoding changes, use a trusted checkout of the pinned commit with build.sh instead; do not silently substitute a different revision. Example, with absolute paths without spaces, from a separate working directory:

```sh
bash /path/to/higgs_low_memory/build.sh /path/to/pinned-opennn /path/to/build
# Download and verify HIGGS, then extract HIGGS.csv.gz (see reproduce.sh).
python3 /path/to/higgs_low_memory/prepare.py
python3 /path/to/higgs_low_memory/run.py
python3 /path/to/higgs_low_memory/memory.py
python3 /path/to/higgs_low_memory/report.py
```

Run only with the included workload and settings. The candidate is specialised to 500,000 rows, 28 features, label last, finite numeric fields, CPU FP32 and batch 4096. No other use is supported. It builds in the work directory from the exact given benchmark revision, leaving the existing source untouched. The comparison runner omits an earlier secondary control from the original campaign; stock and D/S run counts and relative order remain the same. Numerical comparison uses the fresh local stock output; cross-platform bit identity with historical dumps is not required.

Outputs: raw.json, memory.json, summary.txt and A/D/S.bin prediction dumps, all in the work directory. Keep generated files outside Git. Peak RSS uses observed Linux VmHWM with wait4 and sampled RSS cross-checks; timing uses sampled child RSS within the timing interval. The separate memory runner uses incremental hashing and a small launcher to avoid inherited high-water readings. The output check fails for non-finite values, wrong counts or differing bytes.

## Scope of contribution

The patch is the exact measured prototype, retained for a like-for-like reproduction; it replaces the inference path only in a separate candidate executable. The original benchmark remains intact. The reproduction bundle was checked against the pinned upstream source, then rebuilt and executed from scratch on the full HIGGS workload. The code and scripts are unchanged from that successfully tested bundle. Please measure locally and report results or discrepancies. General-purpose API design and integration can be discussed separately.

The patch derives from OpenNN's AGPL-3.0-only source and retains the upstream notices. This draft is intended for contribution under the project's applicable license and contributor terms.

## Clean-package reproduction, 22 December 2026

A fresh directory was populated solely by extracting the public release ZIP. Source, dependencies and data were downloaded publicly; the pinned source archive and driver, original HIGGS archive and prepared CSV matched their expected SHA-256 checksums. All three executables were compiled from scratch using GCC 14.2, Eigen 5.0.1, OpenNN 26.0.3 Release static library with native targeting and LTO, CPU-only. No original private package, source or binaries were used by the build or measurements.

The one-command wrapper initially stopped at GitLab TLS trust configuration. After pointing Git and CMake to the environment's trusted CA bundle, the unchanged component scripts ran successfully. The data download and preparation were staged alongside the build to save time; the actual benchmark runs started only after both were complete. No certificate verification was disabled.

| Metric | Fresh stock | Fresh D | Fresh S |
|---|---:|---:|---:|
| Peak whole-process RSS (MiB) | 207.680 | 96.230 | 43.086 |
| Peak RSS reduction | — | 53.664% | 79.254% |
| Timed inference peak RSS (MiB) | 153.453 | 96.041 | 43.199 |
| Inference RSS reduction | — | 37.41% | 71.85% |
| Median reported samples/s | 25,889 | 25,434 | 25,834 |
| Median reported throughput change | — | -1.76% | -0.21% |
| Median end-to-end wall time (s) | 97.085 | 102.203 | 100.328 |

All 1,499,136 outputs from each of A, D and S were finite and byte-identical, and their SHA-256 matched the original Experiment 07 audit:

`2ac3980a20ece7fdeb0c7b25c0c6fa6029a319a79b68c39d613d119e21393270`

The reference, D and S dumps each consisted of 5,996,544 bytes. Median aggregate timed window for S was 60.693 s vs stock 56.050 s (+8.28%); individual paired changes were +4.83%, +8.78%, +3.90%. The difference versus median reported samples/s reflects variation across passes. S median timed CPU consumption increased 8.38%. These are resource trade-offs: no speed improvement or guaranteed negligible runtime penalty is claimed. Warm-cache and shared-host limitations still apply. Peak RSS reductions were extremely close to the original 53.71% and 79.26%. This verifies local clean-package reproducibility; external results on other systems may differ. The executable patch and all scripts in this version are identical to the tested ZIP; only documentation was updated.
