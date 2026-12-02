# OnCue

OnCue runs LFM3-1.7B QAD Q4_0 on one Radeon RX 6700 XT through the pinned Windows x64 Vulkan build of llama.cpp. Python 3.10+ handles the local request loop, tool replay, and measurement using the standard library. The C++ runtime owns inference and the GPU kernels.

## Run on Windows

```powershell
py -3 oncue.py prepare
py -3 oncue.py doctor
py -3 oncue.py chat "Explain why the Moon has phases."
py -3 oncue.py benchmark --repetitions 3
```

The doctor checks the runtime, model file, and device. Before the runtime is installed it uses `vulkaninfo` when available. Prepare downloads and verifies the official runtime archive and approximately 1.05 GB model. The assets and logs live under `.oncue`. The benchmark requires the RX 6700 XT and exits with a diagnostic if Vulkan cannot see the card. Keep enough free disk space for a download and the installed assets.

The harness holds one project-wide inference lock. Its private local server has one slot, selects the RX 6700 XT explicitly, and requests full GPU layer offload with dynamic batching disabled. The context is 8,192 tokens with a 256-token prefill microbatch. The live slot can reuse compatible prompt state across tool rounds. Extra prompt-cache storage and context checkpoints are disabled for this baseline.

Plain chat starts directly with the answer. The recorded web workload enables model reasoning for tool use. Both commands allow up to 2,048 generated tokens per model round by default. Pass `--max-tokens` to change this limit. If a round stops at a token limit, OnCue reports it as incomplete.

## Plain chat benchmark

A fixed prompt asks the model to explain lunar phases. A new model server starts for this workload. Each trial begins with prompt reuse disabled.

## Recorded web benchmark

A separate model server runs the web workload. The model must call `web_search` and then `web_fetch`, report the bandwidth listed by AMD, and cite the fetched URL. Search uses a normalized saved result, and fetch uses a saved extract of the AMD page. The workload runs offline. It includes tool routing and the two additional model rounds. [Recorded source](https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6700-xt.html)

## Read the results

`benchmark-results.json` records each trial, median end-to-end latency, time to first streamed model delta, time to first final-answer text, and runtime-reported prefill and decode rates. Each rate divides the total tokens by the total time spent in that phase across the trial's model rounds. Tool execution time is also recorded. A streamed delta can contain more than one token. The harness verifies the model checksum before timing the workloads. Startup timings may reflect Windows filesystem caching.

Memory is measured for the runtime process. The report distinguishes load and request phases, sampled process working set, the Windows lifetime working-set high-water mark, and sampled dedicated GPU usage attributed to the runtime PID. GPU samples use Windows WDDM counters. Short spikes can fall between samples, and unavailable or zero-only counters produce a null peak with a status. The report preserves individual trials and links each workload to its server log. It reports `partial` when both workloads finish and a measurement is missing, and `blocked` when the adapter or its assets are unavailable.

Run the fixture and local HTTP streaming tests with `py -3 -m unittest -v`. These tests use recorded responses and need no GPU or model download.
