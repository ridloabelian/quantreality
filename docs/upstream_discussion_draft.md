# Draft Community Discussion for `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB`

- **Target Repo:** `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB` (`repo_type="model"`)
- **Proposed Discussion Title:** `Constructive Notes & L4 Cold-I/O Benchmark: Storage Accounting (18.56 GB), Page-Cache Behavior, config.json & Runtime Scope`
- **Status:** Posted live as [Discussion #1](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB/discussions/1) after `@verifier` Gate 1 approval (`#64`).

---

## Discussion Body

First, thank you for open-sourcing both the **MIT-licensed [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant) compiler/runtime** and this `qwen4-packed-1-split` release. Inspecting `runtime_cuda/qwen4/codec.py` and `manifest.json` directly, the engineering here is genuinely thoughtful:

- Aligning `layer_00_cold.bin`–`layer_39_cold.bin` on 4,096-byte boundaries behind `ColdExpertBlobStore` (`256 MB` `OrderedDict` LRU) and bundling switchable routers (`stock` / `fast`) inside `steering.safetensors` preserves `1,345` hot experts and dense layers inside `2.90 GB` of resident weights while keeping CUDA peak VRAM around `~3.36 GB`.
- The `v2-100m-two-budget` Layer-1 n-gram table in `PLETableReader` (`io_workers=16` parallel `os.pread` + optional `--ple-ram-mb` pinning) is a clean design, and we appreciate that the model card transparently discloses both the `18.56 GB` total disk footprint and that the Apple M5 Max numbers are interpolated from the `5.3 GB` split and `11.4 GB` base.

We ran an independent reproducible benchmark on **NVIDIA L4 (23,034 MiB VRAM, 52 GiB host RAM)** published at [`ridloabelian/extreme-quant-reality-bench`](https://huggingface.co/datasets/ridloabelian/extreme-quant-reality-bench), built a static manifest/flash-I/O & Wilson-CI inspector at [`ridloabelian/quant-reality-checker`](https://huggingface.co/spaces/ridloabelian/quant-reality-checker), and also adapted your `gguf_compiler.py` sensitivity-guided allocation + domain `imatrix` method to a sub-2 GB 4B edge GGUF ([`ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf`](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf)).

Along the way, we observed four practical empirical and metadata details that could be helpful for users evaluating this checkpoint:

### 1. Storage Naming (`10.6 GB`) vs. `manifest.json` Cold Flash (`15.62 GB`) & Disk (`18.56 GB`)
In `manifest.json`, the storage breakdown is:
- `ram_weights_gb`: `2.8977 GB` (`2.501 GB` hot layers + `0.1908 GB` head + `0.2058 GB` steering)
- `flash_cold_gb`: `15.6215 GB` (`8.5544 GB` cold experts + `6.8762 GB` `ple_ngram` + `0.1908 GB` input embed)
- `total_disk_gb`: **`18.5571 GB`**

Even though the prose paragraph mentions `15.62 GB cold flash` and `18.56 GB total on disk`, the repo title (`3.5-10.6GB`) and `README.md` heading (`3.5 GB Peak RAM + 10.6 GB Flash Split`) can lead mobile or laptop users to budget `~10.6–14.1 GB` rather than the `18.56 GB` actually downloaded once the `v2` `ple_ngram` tables (`6.88 GB`) are included. A compact 3-row storage table right below the heading would make that impossible to miss.

### 2. Warm OS Page Cache vs. `POSIX_FADV_DONTNEED` Cold I/O on NVIDIA L4
Using `runtime_cuda` (`prompt_cache=None`, `prefill_chunk=512`, `10` prompts × `max 128` tokens) and reading `/proc/self/io` in both **warm page-cache** mode and **cold page-cache** mode (clearing `ColdExpertBlobStore._cache` and calling `os.posix_fadvise(..., os.POSIX_FADV_DONTNEED)` on `layer_*_cold.bin` and `ple_ngram*` before every prompt):

| Config | Peak VRAM / RSS | Warm TTFT / `tok/s` | Cold TTFT / `tok/s` | Decode `rchar` (MB/tok) | Cold Decode / Total `read_bytes` (MB/tok) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `3.5-10.6GB (stock)` | 3.362 / 4.927 GB | 34.668s / **1.243** | 36.650s / **1.246** | **200.255** | 2.085 / **60.768** |
| `3.5-10.6GB (fast)` | 3.362 / 4.886 GB | 28.163s / **1.504** | 29.934s / **1.497** | **69.381** (`2.89×↓`) | 1.825 / **54.977** |
| `11.4GB` (all-in-VRAM) | 11.655 / 12.542 GB | 4.924s / **31.473** | 5.035s / **31.414** | 0.001 | 0.031 / 0.335 |

Three takeaways from those telemetry runs:
- **`router_mode="fast"` works as advertised on I/O reduction:** Decode `rchar` drops `2.89×` (`200.255 -> 69.381 MB/tok`), and we saw `0.0%` repetition loops across both `stock` and `fast`.
- **Warm OS page cache masks physical `read_bytes`:** On a 52 GiB RAM host, warm `read_bytes` was `0.000 MB/tok` because Linux cached the `15.62 GB` cold files in host RAM; evicting page cache with `POSIX_FADV_DONTNEED` pushed actual storage `read_bytes` to `60.768 MB/tok` (`stock`) and `54.977 MB/tok` (`fast`) across prefill + decode.
- **CUDA split overhead vs. all-in-VRAM:** On an L4 without H100-class NVMe overlap or CUDA graphs on split layers, `ColdExpertBlobStore` misses (`40k–56k` per prompt in `stock`) bring single-stream decode from `31.473 tok/s` (`11.4GB`) down to `1.243 tok/s` (`stock`) / `1.504 tok/s` (`fast`). Adding a brief runtime note distinguishing interpolated M5/H100 overlap ceilings from Linux CUDA split throughput would help CUDA users choose between `3.5-10.6GB` and `11.4GB`.

### 3. `config.json` Text-Only Metadata (`vision_config` & `language_model_only`)
This repo's `config.json` currently keeps `"architectures": ["Qwen4MoeForConditionalGeneration"]`, `"language_model_only": false`, and the full 27-layer `"vision_config"` from `Qwen/Qwen4-35B-A3B`, whereas `pipeline_tag` is `text-generation` and no vision tower weights are shipped (`runtime_cuda/qwen4/model.py` and `runtime_mlx/qwen4/model.py` run text-only). Setting `"language_model_only": true` (or noting text-only scope in the card) would keep automated loaders aligned with the packed files.

### 4. `(Mobile)` Scope vs. `runtime_swift/`, `N = 263` Wilson CIs, and Non-English Tool-Calling
- **Swift/iOS runtime scope:** `runtime_swift/` (`LookAtMyQuantInkling`) currently targets `Inkling-2-Mini` (`3.9+5.6 GB`), while `qwen4_moe` runs via `runtime_mlx` (macOS Apple Silicon) and `runtime_cuda`. Noting that `runtime_swift` does not yet include `qwen4_moe` helps iOS developers avoid confusion.
- **95% Wilson CIs on `N = 263` & Multilingual Agents:** On `N = 263`, 95% Wilson intervals span `±3.6–5.2 pp`: `14.7 GB` (`88.59%`, `[84.18%, 91.89%]`) vs. BF16 (`87.07%`, `[82.48%, 90.60%]`, `p = 0.594`), whereas `stock` (`85.17%`, `[80.37%, 88.96%]`) vs. `fast` (`74.90%`, `[69.33%, 79.76%]`) is statistically significant (`p = 0.0032`). On our unseen Indonesian enterprise benchmark (`N = 100` from `nusatool-bench` + `nusaverif-bench`), `3.5-10.6GB (stock)` matched `11.4GB` (`88.00%` `[80.19%, 93.00%]`, `100%` on casual Indonesian tool-calling), while `fast` dropped to `82.00%` (`-8.75 pp` on `nusatool_all_80`, introducing abstention & enum errors).
- **Positive confirmation of `gguf_compiler.py`:** Applying your per-tensor KL sensitivity + DP knapsack formulation with a train-only Indonesian `imatrix` to a 4B dense model (`ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf`) raised unseen `nusatool-bench` (`n = 420`) accuracy from **`45.71%`** (`naive Q2_K`, `1.670 GB`) to **`93.81%`** at **`1.550 GB`** (`+48.10 pp`) and **`99.76%`** (`BF16`/`Q4_K_M` parity, `87.65 tok/s`) at **`1.949 GB`**.

Thank you again for releasing both the quantized splits and the full compiler/runtime source under MIT — your sensitivity-allocation work directly inspired our sub-2 GB GGUF results!
