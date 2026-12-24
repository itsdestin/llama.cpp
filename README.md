# llama.cpp, faster on AMD Strix Halo (Vulkan)

This is a fork branch of [llama.cpp](https://github.com/ggml-org/llama.cpp) with a set of Vulkan changes that are not upstream yet. The upstream README follows below. This is not an official llama.cpp release.

## Results

Radeon 8060S (Ryzen AI Max, "Strix Halo"), Linux, Mesa 26.3.2 (RADV), against llama.cpp `7eac9b583` (2026-12-21). Core clock locked at 1600 MHz so that runs are comparable, so absolute speeds are lower than you will normally see. Reading = `llama-bench -fa 1 -ngl 99 -ub 512 -p 2048`.

| Model | Reading, empty context | Reading, 16k in context | Replies |
|---|---:|---:|---:|
| Qwen4-35B-A3B Q4_K_XL | **1016 -> 1387 t/s (+37%)** | **818 -> 1127 t/s (+38%)** | 0 to +1% |
| gemma-4-E4B Q8_0 | +7% | +5% | 0 to +2% |
| Qwen3.5-9B Q8_0 | +5% | +3% | +1% |
| Inkling-2-Mini Q4_K_XL | +4% | +4% | -1 to 0% |
| granite-4.1-8b Q8_0 | +4% | +2% | -1% |
| Qwen3.8-27B Q4_K_XL | +3% | +4% | +2 to +6% |

Qwen4 on real text through `llama-server`: +42% to +48% reading.

These runs are from the build just before the last change (`46a8b6f29`, two tokens per row list). For Qwen4 that change measured -1% at an empty context, +1% at 8k and +5% at 32k on top. It does not touch the other models.

Perplexity is unchanged within error on all six models, and the full Vulkan `test-backend-ops` suite passes.

## Which hardware

| Hardware | What to expect |
|---|---|
| Ryzen AI Max (Radeon 8050S / 8060S), Linux + RADV | The results above. Only the 8060S was measured. |
| Other RDNA3 integrated graphics (Radeon 760M / 780M, 880M / 890M) | The same code paths should switch on. **Not tested.** |
| Radeon RX 7000 cards | Some of the changes switch on. The largest one, for Qwen4, is off. **Not tested.** |
| Radeon RX 9000 and RX 6000, Intel | Only the small general changes apply. **Not tested.** |
| NVIDIA | No overall change on an RTX 4070 SUPER with Vulkan. Use CUDA. |
| CPU, CUDA, ROCm, Metal | Nothing here is aimed at them. |

Windows was not tested on any of these.

The largest change is a MUL_MAT_ID kernel for models with many small experts (Qwen4 has 256). To try it on hardware where it is off by default, set `GGML_VK_FORCE_MMID_ROWS=1`. To turn it off, set `GGML_VK_DISABLE_MMID_ROWS=1`.

## Try it

You need the usual [Vulkan build dependencies](docs/build.md#vulkan).

```sh
git clone --single-branch -b strix-halo-vulkan https://github.com/itsdestin/llama.cpp llama-strix
cd llama-strix
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
build/bin/llama-bench -m your-model.gguf -fa 1 -ngl 99 -ub 512 -p 2048 -n 128 -d 0,16384
```

Run the same `llama-bench` line with a normal llama.cpp Vulkan build to compare. If you share results, please include the GPU, driver version, model and quant, and both tables.

## Credits

Built on llama.cpp by ggml-org and its contributors. The two-tokens-per-list change is f0ld's, from [#34959](https://github.com/ggml-org/llama.cpp/pull/34959), and the BF16 matmul fix is Jeff Bolz's ([#35244](https://github.com/ggml-org/llama.cpp/pull/35244)). The other changes were written and tested with Claude Code. MIT license, same as upstream.

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
