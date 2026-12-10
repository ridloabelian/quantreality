/* Local LLM & Flash-Offload Reality Checker - Pure client-side engine + UI */
(function (root) {
  "use strict";

  const CONTEXT_STOPS = [
    { label: "2K", tokens: 2048 },
    { label: "8K", tokens: 8192 },
    { label: "32K", tokens: 32768 },
    { label: "128K", tokens: 131072 },
    { label: "256K", tokens: 262144 },
    { label: "1M", tokens: 1048576 },
  ];

  const DEVICES = [
    {
      id: "budget_android_6gb",
      name: "Budget Android (6 GB · UFS 2.2)",
      category: "Mobile",
      totalMemGB: 6.0,
      osReservedGB: 2.6,
      flashRandomMBs: 220,
      flashSeqMBs: 850,
      ramBwTokS: { small_dense: 16, moe_3b: 9, moe_5b: 6 },
      thermalClass: "mobile_passive",
      notes: "LMK kills background processes early; UFS 2.2 random pread bottlenecks heavy flash offload.",
    },
    {
      id: "mid_android_8gb",
      name: "Mid Android (8 GB · UFS 3.1)",
      category: "Mobile",
      totalMemGB: 8.0,
      osReservedGB: 3.0,
      flashRandomMBs: 450,
      flashSeqMBs: 1800,
      ramBwTokS: { small_dense: 26, moe_3b: 15, moe_5b: 10 },
      thermalClass: "mobile_passive",
      notes: "5.0 GB usable AI RAM; UFS 3.1 random reads saturate around ~3.2 tok/s at 141 MB/token.",
    },
    {
      id: "flagship_android_12gb",
      name: "Flagship Android (12 GB · UFS 4.0)",
      category: "Mobile",
      totalMemGB: 12.0,
      osReservedGB: 3.5,
      flashRandomMBs: 950,
      flashSeqMBs: 4000,
      ramBwTokS: { small_dense: 38, moe_3b: 22, moe_5b: 15 },
      thermalClass: "mobile_passive",
      notes: "8.5 GB usable AI ceiling; UFS 4.0 still throttles under sustained >50 GB/1K-token reads.",
    },
    {
      id: "iphone_8gb",
      name: "iPhone 16 / Air (8 GB · NVMe · ~5.2 GB Jetsam)",
      category: "iOS",
      totalMemGB: 8.0,
      osReservedGB: 2.8,
      flashRandomMBs: 1600,
      flashSeqMBs: 3200,
      ramBwTokS: { small_dense: 45, moe_3b: 26, moe_5b: 16 },
      thermalClass: "mobile_passive",
      notes: "iOS Jetsam hard ceiling ~5.2 GB even with increased-memory-limit entitlement.",
    },
    {
      id: "iphone_pro_12gb",
      name: "iPhone Pro (12 GB · NVMe · ~8.5 GB Jetsam)",
      category: "iOS",
      totalMemGB: 12.0,
      osReservedGB: 3.5,
      flashRandomMBs: 2200,
      flashSeqMBs: 3800,
      ramBwTokS: { small_dense: 52, moe_3b: 30, moe_5b: 19 },
      thermalClass: "mobile_passive",
      notes: "Requires increased-memory-limit + extended-virtual-addressing entitlements on iOS 18+.",
    },
    {
      id: "macbook_air_8gb",
      name: "MacBook Air (8 GB Unified · Apple NVMe)",
      category: "Laptop",
      totalMemGB: 8.0,
      osReservedGB: 2.67,
      flashRandomMBs: 1800,
      flashSeqMBs: 3000,
      ramBwTokS: { small_dense: 55, moe_3b: 32, moe_5b: 22 },
      thermalClass: "fanless_laptop",
      notes: "macOS 2/3 unified memory wire pool gives ~5.33 GB safe AI ceiling before compressed swap thrash.",
    },
    {
      id: "macbook_air_16gb",
      name: "MacBook Air (16 GB Unified · Apple NVMe)",
      category: "Laptop",
      totalMemGB: 16.0,
      osReservedGB: 3.5,
      flashRandomMBs: 2400,
      flashSeqMBs: 3300,
      ramBwTokS: { small_dense: 62, moe_3b: 38, moe_5b: 26 },
      thermalClass: "fanless_laptop",
      notes: "~12.5 GB practical AI ceiling; 11.4 GB checkpoint fits at short context, 14.7 GB swaps/OOMs.",
    },
    {
      id: "macbook_pro_24gb",
      name: "MacBook Pro (24 GB M4/M5 Max · Unified NVMe)",
      category: "Workstation Laptop",
      totalMemGB: 24.0,
      osReservedGB: 4.0,
      flashRandomMBs: 3500,
      flashSeqMBs: 6500,
      ramBwTokS: { small_dense: 125, moe_3b: 75, moe_5b: 54 },
      thermalClass: "active_cooled",
      notes: "20.0 GB usable GPU/Unified ceiling; fits 14.7 GB sweetspot in RAM with headroom for long KV.",
    },
    {
      id: "desktop_rtx4060_8gb",
      name: "Desktop RTX 4060 (8 GB VRAM · PCIe 4.0 NVMe)",
      category: "Desktop GPU",
      totalMemGB: 8.0,
      osReservedGB: 0.8,
      flashRandomMBs: 2600,
      flashSeqMBs: 6800,
      ramBwTokS: { small_dense: 85, moe_3b: 45, moe_5b: 32 },
      thermalClass: "active_cooled",
      notes: "7.2 GB usable VRAM after CUDA/display reserve; 3.5 GB split leaves headroom, 11.4 GB spills.",
    },
    {
      id: "workstation_rtx4090_24gb",
      name: "Workstation RTX 4090 (24 GB VRAM · PCIe 4/5 NVMe)",
      category: "Workstation GPU",
      totalMemGB: 24.0,
      osReservedGB: 1.2,
      flashRandomMBs: 4200,
      flashSeqMBs: 10500,
      ramBwTokS: { small_dense: 195, moe_3b: 115, moe_5b: 82 },
      thermalClass: "active_cooled",
      notes: "22.8 GB usable VRAM; runs 14.7 GB sweetspot all-in-VRAM at full memory bandwidth.",
    },
  ];

  const PRESETS = {
    "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB": {
      repoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB",
      shortLabel: "Qwen4 3.5-10.6GB Split",
      family: "qwen4_moe",
      architecture: "Qwen4MoeForConditionalGeneration",
      format: "qwen4-packed-1-split",
      headlineDiskGB: 10.6,
      ramWeightsGB: 2.8977,
      coldExpertsGB: 8.5544,
      pleGB: 6.8762,
      embedGB: 0.1908,
      flashColdGB: 15.6215,
      totalDiskGB: 18.5571,
      lruDefaultGB: 0.256,
      runtimeOverheadGB: 0.20,
      activeParamClass: "moe_3b",
      maxContext: 1048576,
      routerModes: {
        stock: { label: "stock (85.17% pub / 88.0% ID100 · 141.0 MB/t claim, 200.3 MB/t L4 rchar)", coldMBPerTok: 141.0, acc263: 0.8517 },
        fast: { label: "fast (74.90% pub / 82.0% ID100 · 59.3 MB/t claim, 69.4 MB/t L4 rchar)", coldMBPerTok: 59.3, acc263: 0.7490 },
      },
      defaultRouterMode: "stock",
      artifacts: [{ label: "Packed Split Repo (18.56 GB total disk)", ramGB: 2.8977 }],
      tags: ["trellis", "qwen4_moe", "lookatmyquant", "flash-offload", "mobile", "mlx", "cuda", "en"],
      pipelineTag: "text-generation",
      hasVisionConfig: true,
      hasVisionWeights: false,
      mobileRuntimeSupport: "none_qwen4",
      vocabSize: 248320,
      kvSpec: {
        kind: "hybrid_deltanet",
        totalLayers: 40,
        linearLayers: 30,
        fullAttentionLayers: 10,
        kvHeads: 2,
        headDim: 256,
        constantStateGB: 0.064,
        indexerBudget: 2048,
      },
    },
    "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.4GB": {
      repoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.4GB",
      shortLabel: "Qwen4 11.4GB 2-Bit",
      family: "qwen4_moe",
      architecture: "Qwen4MoeForConditionalGeneration",
      format: "qwen4-packed-1",
      headlineDiskGB: 11.4,
      ramWeightsGB: 11.354,
      coldExpertsGB: 0.0,
      pleGB: 6.8762,
      embedGB: 0.1908,
      flashColdGB: 7.067,
      totalDiskGB: 18.4451,
      lruDefaultGB: 0.0,
      runtimeOverheadGB: 0.25,
      activeParamClass: "moe_3b",
      maxContext: 1048576,
      routerModes: {
        default: { label: "default (all experts in VRAM, 0.001 MB/t rchar, 31.5 tok/s L4)", coldMBPerTok: 0.001, acc263: 0.8517 },
      },
      defaultRouterMode: "default",
      artifacts: [{ label: "Distilled 2-bit Packed (11.35 GB RAM + 7.07 GB PLE)", ramGB: 11.354 }],
      tags: ["trellis", "qwen4_moe", "lookatmyquant", "mlx", "cuda", "en"],
      pipelineTag: "text-generation",
      hasVisionConfig: true,
      hasVisionWeights: false,
      mobileRuntimeSupport: "none_qwen4",
      vocabSize: 248320,
      kvSpec: {
        kind: "hybrid_deltanet",
        totalLayers: 40,
        linearLayers: 30,
        fullAttentionLayers: 10,
        kvHeads: 2,
        headDim: 256,
        constantStateGB: 0.064,
        indexerBudget: 2048,
      },
    },
    "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB": {
      repoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
      shortLabel: "Qwen4 14.7GB Sweetspot",
      family: "qwen4_moe",
      architecture: "Qwen4MoeForConditionalGeneration",
      format: "qwen4-packed-1",
      headlineDiskGB: 14.7,
      ramWeightsGB: 14.6003,
      coldExpertsGB: 0.0,
      pleGB: 6.8762,
      embedGB: 0.1908,
      flashColdGB: 7.067,
      totalDiskGB: 21.6914,
      lruDefaultGB: 0.0,
      runtimeOverheadGB: 0.25,
      activeParamClass: "moe_3b",
      maxContext: 1048576,
      routerModes: {
        default: { label: "default (all experts in RAM, ~0 MB/tok expert I/O)", coldMBPerTok: 0.001, acc263: 0.8859 },
      },
      defaultRouterMode: "default",
      artifacts: [{ label: "Sweetspot Packed (14.60 GB RAM + 7.07 GB PLE)", ramGB: 14.6003 }],
      tags: ["trellis", "qwen4_moe", "lookatmyquant", "mlx", "cuda", "en"],
      pipelineTag: "text-generation",
      hasVisionConfig: true,
      hasVisionWeights: false,
      mobileRuntimeSupport: "none_qwen4",
      vocabSize: 248320,
      kvSpec: {
        kind: "hybrid_deltanet",
        totalLayers: 40,
        linearLayers: 30,
        fullAttentionLayers: 10,
        kvHeads: 2,
        headDim: 256,
        constantStateGB: 0.064,
        indexerBudget: 2048,
      },
    },
    "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB": {
      repoId: "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB",
      shortLabel: "Inkling-2-Mini 3.9+5.6GB",
      family: "inkling2_loop",
      architecture: "Inkling2LoopForConditionalGeneration",
      format: "inkling2-packed-v1-sqyfr",
      headlineDiskGB: 9.5,
      ramWeightsGB: 3.36,
      coldExpertsGB: 5.3724,
      pleGB: 0.2292,
      embedGB: 0.4613,
      flashColdGB: 5.6016,
      totalDiskGB: 9.4644,
      lruDefaultGB: 0.256,
      runtimeOverheadGB: 0.22,
      activeParamClass: "moe_5b",
      maxContext: 1048576,
      routerModes: {
        fast: { label: "he / auto fast router (33.8 MB/tok · 78.78%)", coldMBPerTok: 33.8, acc762: 0.7878 },
        stock: { label: "effort0 unmodified router (100.7 MB/tok · 79.16%)", coldMBPerTok: 100.7, acc762: 0.7916 },
      },
      defaultRouterMode: "fast",
      artifacts: [{ label: "Inkling-2-Mini Flash Split (3.36 GB RAM + 5.60 GB Flash)", ramGB: 3.36 }],
      tags: ["trellis", "inkling2_loop", "lookatmyquant", "flash-offload", "mlx", "multilingual"],
      pipelineTag: "text-generation",
      hasVisionConfig: true,
      hasVisionWeights: false,
      mobileRuntimeSupport: "ios_swift_only",
      vocabSize: 200058,
      kvSpec: {
        kind: "hybrid_swa_loop",
        totalLayers: 24,
        swaLayers: 20,
        swaWindow: 1024,
        globalLayers: 4,
        kvHeads: 8,
        headDim: 128,
        constantStateGB: 0.0,
      },
    },
    "ridloabelian/nusaagent-qwen3-4b-gguf": {
      repoId: "ridloabelian/nusaagent-qwen3-4b-gguf",
      shortLabel: "NusaAgent-4B GGUF",
      family: "qwen3",
      architecture: "Qwen3ForCausalLM",
      format: "gguf",
      headlineDiskGB: 2.50,
      ramWeightsGB: 2.4973,
      coldExpertsGB: 0.0,
      pleGB: 0.0,
      embedGB: 0.0,
      flashColdGB: 0.0,
      totalDiskGB: 2.4973,
      lruDefaultGB: 0.0,
      runtimeOverheadGB: 0.22,
      activeParamClass: "small_dense",
      maxContext: 262144,
      routerModes: {
        default: { label: "all-in-RAM (0.0 MB/tok flash · 100.0% ID100 · 99.76% N=420)", coldMBPerTok: 0.0 },
      },
      defaultRouterMode: "default",
      artifacts: [
        { label: "nusaagent-qwen3-4b-v1-Q4_K_M.gguf (2.50 GB)", ramGB: 2.4973, diskGB: 2.4973 },
        { label: "nusaagent-qwen3-4b-v1-Q8_0.gguf (4.28 GB)", ramGB: 4.2804, diskGB: 4.2804 },
      ],
      tags: ["gguf", "nusastack", "indonesian", "ollama", "qwen3", "id", "en"],
      pipelineTag: "text-generation",
      hasVisionConfig: false,
      hasVisionWeights: false,
      mobileRuntimeSupport: "universal_gguf",
      vocabSize: 151936,
      kvSpec: {
        kind: "standard_gqa",
        totalLayers: 36,
        kvHeads: 8,
        headDim: 128,
        constantStateGB: 0.0,
      },
    },
    "ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf": {
      repoId: "ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf",
      shortLabel: "NusaAgent-4B MixedQuant",
      family: "qwen3",
      architecture: "Qwen3ForCausalLM",
      format: "gguf-mixedquant",
      headlineDiskGB: 1.95,
      ramWeightsGB: 1.9492,
      coldExpertsGB: 0.0,
      pleGB: 0.0,
      embedGB: 0.0,
      flashColdGB: 0.0,
      totalDiskGB: 1.9492,
      lruDefaultGB: 0.0,
      runtimeOverheadGB: 0.22,
      activeParamClass: "small_dense",
      maxContext: 262144,
      routerModes: {
        default: { label: "all-in-RAM LAMQ mixed GGUF (0.0 MB/tok · 99.76% @ 1.95 GB)", coldMBPerTok: 0.0 },
      },
      defaultRouterMode: "default",
      artifacts: [
        { label: "nusaagent-qwen3-4b-lamq-mixed-3_2bpw.gguf (1.95 GB · 99.76%)", ramGB: 1.9492, diskGB: 1.9492 },
        { label: "nusaagent-qwen3-4b-lamq-mixed-2_6bpw.gguf (1.55 GB · 93.81%)", ramGB: 1.5496, diskGB: 1.5496 },
      ],
      tags: ["gguf", "mixedquant", "nusastack", "indonesian", "qwen3"],
      pipelineTag: "text-generation",
      hasVisionConfig: false,
      hasVisionWeights: false,
      mobileRuntimeSupport: "universal_gguf",
      vocabSize: 151936,
      pendingV2: false,
      kvSpec: {
        kind: "standard_gqa",
        totalLayers: 36,
        kvHeads: 8,
        headDim: 128,
        constantStateGB: 0.0,
      },
    },
  };

  const CI_PRESETS = [
    {
      label: "ID100: NusaAgent-4B vs Qwen4 Split (N=100)",
      a: { label: "NusaAgent-4B Q4_K_M", acc: 100.0, n: 100 },
      b: { label: "Qwen4 3.5-10.6GB (stock)", acc: 88.0, n: 100 },
      c: { label: "Qwen4 3.5-10.6GB (fast)", acc: 82.0, n: 100 },
    },
    {
      label: "NusaAgent Mixed 2.6bpw vs Naive Q2_K (N=420)",
      a: { label: "LAMQ Mixed 2.6bpw (1.55GB)", acc: 93.81, n: 420 },
      b: { label: "Naive Q2_K (1.67GB)", acc: 45.71, n: 420 },
      c: { label: "LAMQ Mixed 3.2bpw (1.95GB)", acc: 99.76, n: 420 },
    },
    {
      label: "Qwen4 14.7GB vs BF16 (N=263)",
      a: { label: "Qwen4 14.7GB", acc: 88.59, n: 263 },
      b: { label: "Qwen4 BF16 Ref", acc: 87.07, n: 263 },
      c: { label: "3.5-10.6GB (fast)", acc: 74.90, n: 263 },
    },
    {
      label: "3.5-10.6GB stock vs fast (N=263)",
      a: { label: "3.5-10.6GB stock", acc: 85.17, n: 263 },
      b: { label: "3.5-10.6GB fast", acc: 74.90, n: 263 },
      c: { label: "BF16 Ref", acc: 87.07, n: 263 },
    },
    {
      label: "Qwen4 11.4GB vs Unsloth IQ2 (N=263)",
      a: { label: "LAMQ 11.4GB", acc: 85.17, n: 263 },
      b: { label: "Unsloth UD-IQ2_XXS", acc: 79.85, n: 263 },
      c: { label: "LAMQ 14.7GB", acc: 88.59, n: 263 },
    },
    {
      label: "NusaAgent-4B vs Base (N=420)",
      a: { label: "NusaAgent-4B LoRA", acc: 99.76, n: 420 },
      b: { label: "Untuned Qwen3-4B", acc: 49.52, n: 420 },
      c: { label: "NusaAgent Mixed (Est)", acc: 99.76, n: 420 },
    },
    {
      label: "Inkling 3.9+5.6GB vs BF16 (N=762)",
      a: { label: "Inkling 3.9+5.6GB", acc: 78.78, n: 762 },
      b: { label: "Inkling BF16 Ref", acc: 81.66, n: 762 },
      c: { label: "All-in-RAM 3.9GB", acc: 46.68, n: 762 },
    },
  ];

  // --- Pure Mathematical & Physical Engines (exported for verify_space.py via Node) ---

  function wilsonCI(accPct, n, z = 1.959963984540054) {
    const nSafe = Math.max(1, Math.round(Number(n) || 0));
    const p = Math.min(1, Math.max(0, Number(accPct) / 100));
    const k = Math.round(p * nSafe);
    const z2 = z * z;
    const denom = 1 + z2 / nSafe;
    const center = (p + z2 / (2 * nSafe)) / denom;
    const halfWidth = (z * Math.sqrt((p * (1 - p) + z2 / (4 * nSafe)) / nSafe)) / denom;
    const lower = Math.max(0, center - halfWidth);
    const upper = Math.min(1, center + halfWidth);
    return {
      n: nSafe,
      k,
      p,
      center,
      halfWidth,
      lower,
      upper,
      lowerPct: lower * 100,
      upperPct: upper * 100,
      halfWidthPct: halfWidth * 100,
    };
  }

  function erfcApprox(x) {
    // Abramowitz and Stegun 7.1.26 approximation (max error ~1.5e-7)
    const absX = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * absX);
    const poly =
      ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    const res = poly * Math.exp(-absX * absX);
    return x >= 0 ? res : 2 - res;
  }

  function twoPropZTest(accPctA, nA, accPctB, nB) {
    const na = Math.max(1, Math.round(nA));
    const nb = Math.max(1, Math.round(nB));
    const pa = Math.min(1, Math.max(0, accPctA / 100));
    const pb = Math.min(1, Math.max(0, accPctB / 100));
    const ka = Math.round(pa * na);
    const kb = Math.round(pb * nb);
    const pPool = (ka + kb) / (na + nb);
    const se = Math.sqrt(Math.max(1e-12, pPool * (1 - pPool) * (1 / na + 1 / nb)));
    const zStat = (pa - pb) / se;
    const pValue = erfcApprox(Math.abs(zStat) / Math.SQRT2);
    return { zStat, pValue };
  }

  function estimateContextMemory(model, ctxTokens, kvPrecision, lruCacheGB) {
    const spec = (model && model.kvSpec) || {
      kind: "standard_gqa",
      totalLayers: 32,
      kvHeads: 8,
      headDim: 128,
      constantStateGB: 0,
    };
    const kvFactor = kvPrecision === "Q8_0" ? 0.55 : 1.0;
    const bytesPerElem = 2; // FP16/BF16 baseline
    let kvBytes = 0;
    let formulaDesc = "";

    if (spec.kind === "hybrid_deltanet") {
      // Only full_attention layers allocate KV cache; linear_attention layers hold fixed DeltaNet state
      const fullLayers = Number(spec.fullAttentionLayers || 10);
      const kvBytesPerTok = 2 * fullLayers * spec.kvHeads * spec.headDim * bytesPerElem * kvFactor;
      kvBytes = kvBytesPerTok * ctxTokens;
      formulaDesc = `${spec.linearLayers || 30} DeltaNet (const ${(spec.constantStateGB || 0.064).toFixed(3)} GB) + ${fullLayers} Full Attn (${(kvBytesPerTok / 1024).toFixed(1)} KB/tok)`;
    } else if (spec.kind === "hybrid_swa_loop") {
      const swaLayers = Number(spec.swaLayers || 20);
      const globalLayers = Number(spec.globalLayers || 4);
      const swaTokens = Math.min(ctxTokens, Number(spec.swaWindow || 1024));
      const perLayerBytesPerTok = 2 * spec.kvHeads * spec.headDim * bytesPerElem * kvFactor;
      kvBytes = (swaLayers * swaTokens + globalLayers * ctxTokens) * perLayerBytesPerTok;
      formulaDesc = `${swaLayers} SWA (win ${spec.swaWindow || 1024}) + ${globalLayers} Global (${((globalLayers * perLayerBytesPerTok) / 1024).toFixed(1)} KB/tok)`;
    } else {
      const layers = Number(spec.totalLayers || 36);
      const kvBytesPerTok = 2 * layers * spec.kvHeads * spec.headDim * bytesPerElem * kvFactor;
      kvBytes = kvBytesPerTok * ctxTokens;
      formulaDesc = `${layers} Full GQA layers (${(kvBytesPerTok / 1024).toFixed(1)} KB/tok)`;
    }

    const kvGB = kvBytes / 1e9;
    const constantStateGB = Number(spec.constantStateGB || 0);
    const kvAndStateGB = kvGB + constantStateGB;
    const lruGB = model.flashColdGB > 0 ? Math.max(0, Number(lruCacheGB || 0)) : 0;
    const runtimeOverheadGB = Number(model.runtimeOverheadGB || 0.22);
    const peakRamGB = Number(model.ramWeightsGB || 0) + lruGB + runtimeOverheadGB + kvAndStateGB;

    return {
      kvGB,
      constantStateGB,
      kvAndStateGB,
      lruGB,
      runtimeOverheadGB,
      peakRamGB,
      formulaDesc,
      exceedsModelMaxCtx: ctxTokens > Number(model.maxContext || 262144),
    };
  }

  function simulateFlashPhysics(model, device, coldMBPerTok, cacheHitPct, ctxTokens, kvPrecision, lruCacheGB) {
    const usableCeilingGB = Math.max(0.1, device.totalMemGB - device.osReservedGB);
    const mem = estimateContextMemory(model, ctxTokens, kvPrecision, lruCacheGB);
    const marginGB = usableCeilingGB - mem.peakRamGB;

    const hitFrac = Math.min(0.95, Math.max(0, Number(cacheHitPct || 0) / 100));
    const effectiveMBPerTok = Math.max(0, Number(coldMBPerTok || 0)) * (1 - hitFrac);
    const ioMsPerTok = effectiveMBPerTok > 0 ? (effectiveMBPerTok / device.flashRandomMBs) * 1000 : 0;
    const ioCeilingTokS = effectiveMBPerTok > 0 ? device.flashRandomMBs / effectiveMBPerTok : Infinity;

    const paramClass = model.activeParamClass || "small_dense";
    const computeTokS = (device.ramBwTokS && device.ramBwTokS[paramClass]) || 25;
    const computeMsPerTok = 1000 / computeTokS;
    const wallTokS = 1000 / (computeMsPerTok + ioMsPerTok);

    // 1 MB = 10^6 bytes, 1 GB = 10^9 bytes -> 1,000 tokens * M MB/tok = M GB
    const gbPer1kTokens = effectiveMBPerTok;
    const gbPer14kThinking = effectiveMBPerTok * 14.336;

    let status = "RUNS IN RAM";
    if (marginGB < 0 || mem.exceedsModelMaxCtx) {
      status = "OOM / JETSAM KILL";
    } else if (effectiveMBPerTok >= 0.5) {
      status = "FLASH-IO BOTTLENECKED";
    }

    const thermalAlerts = [];
    if (status === "OOM / JETSAM KILL") {
      thermalAlerts.push({
        level: "bad",
        title: `Memory Overflow (${Math.abs(marginGB).toFixed(2)} GB over ${usableCeilingGB.toFixed(2)} GB ceiling)`,
        detail: mem.exceedsModelMaxCtx
          ? `Requested context (${ctxTokens.toLocaleString()}) exceeds model max_position_embeddings (${Number(model.maxContext).toLocaleString()}).`
          : `Peak memory ${mem.peakRamGB.toFixed(2)} GB exceeds ${device.name} usable pool (${usableCeilingGB.toFixed(2)} GB after ${device.osReservedGB.toFixed(2)} GB OS/Jetsam reserve). Triggers OS kill or swap thrashing.`,
      });
    }
    if (gbPer1kTokens >= 50) {
      thermalAlerts.push({
        level: "bad",
        title: `Severe Flash Read Amplification (${gbPer1kTokens.toFixed(1)} GB / 1,000 tokens)`,
        detail: `Every 1K-token reply reads ${gbPer1kTokens.toFixed(1)} GB of random uncached NAND pages (or ${gbPer14kThinking.toFixed(0)} GB for a 14.3K reasoning trace), causing ${device.thermalClass === "mobile_passive" ? "SoC thermal throttling & rapid battery drain" : "sustained NVMe controller heat"} despite read-only pread.`,
      });
    } else if (gbPer1kTokens >= 10) {
      thermalAlerts.push({
        level: "warn",
        title: `Moderate Flash Streaming (${gbPer1kTokens.toFixed(1)} GB / 1,000 tokens)`,
        detail: `Random-I/O latency (${ioMsPerTok.toFixed(1)} ms/tok) limits decode throughput to ${wallTokS.toFixed(1)} tok/s (${ioCeilingTokS.toFixed(1)} tok/s I/O ceiling).`,
      });
    } else {
      thermalAlerts.push({
        level: "ok",
        title: "Zero Cold Expert Flash Traffic (RAM/VRAM Resident)",
        detail: `All active weights fit inside memory with ~${Math.max(0, marginGB).toFixed(2)} GB headroom. Decode runs at full memory bandwidth (~${wallTokS.toFixed(1)} tok/s).`,
      });
    }

    return {
      usableCeilingGB,
      marginGB,
      effectiveMBPerTok,
      ioMsPerTok,
      ioCeilingTokS,
      computeTokS,
      wallTokS,
      gbPer1kTokens,
      gbPer14kThinking,
      status,
      thermalAlerts,
      mem,
    };
  }

  function computeCapabilityDiff(model, codecOverride) {
    const flags = [];

    if (model.hasVisionConfig && !model.hasVisionWeights) {
      flags.push({
        level: "bad",
        title: "Silent Vision Tower Strip -> Text-Only Model",
        detail: `config.json still retains vision_config / multimodal architecture (${model.architecture}) with language_model_only=false, but packed repo files contain 0 vision weights and pipeline_tag="${model.pipelineTag || "text-generation"}". Image/video prompts will fail.`,
      });
    } else if (!model.hasVisionConfig) {
      flags.push({
        level: "ok",
        title: "Honest Text-Only Config",
        detail: `Architecture (${model.architecture}) accurately reflects text-only capabilities with no phantom vision_config.`,
      });
    }

    if (model.mobileRuntimeSupport === "none_qwen4") {
      flags.push({
        level: "bad",
        title: "No iOS (runtime_swift) or Android Runtime for qwen4_moe",
        detail: `Repo carries tag "mobile", yet LookAtMyQuant runtime_swift (LookAtMyQuantInkling) supports Inkling-2-Mini only, and no Android runtime exists. Execution is limited to macOS MLX and Linux CUDA.`,
      });
    } else if (model.mobileRuntimeSupport === "ios_swift_only") {
      flags.push({
        level: "warn",
        title: "iOS/macOS Swift Only (No Android Runtime)",
        detail: `Runs natively on iOS 18+ / macOS via runtime_swift, requiring increased-memory-limit + extended-virtual-addressing entitlements on 8 GB iPhones. No Android build exists.`,
      });
    } else if (model.mobileRuntimeSupport === "universal_gguf") {
      flags.push({
        level: "ok",
        title: "Universal Cross-Platform GGUF Runtime",
        detail: `Standard GGUF format runs natively across Android, iOS, macOS, Windows, and Linux via llama.cpp and Ollama without proprietary packed-format lock-in.`,
      });
    }

    const useLatinCodec =
      codecOverride === "latin" || (codecOverride !== "full" && model.family === "inkling2_loop");
    if (useLatinCodec) {
      flags.push({
        level: "warn",
        title: "--codec latin Output-Head Pruning (~40.8% Vocab Masked)",
        detail: `Enabling --codec latin on Inkling masks non-Latin scripts (CJK, Arabic/Jawi, Cyrillic, Devanagari, Thai, Hangul, Hebrew, Greek, emoji) from the 200,058-token output head. Keeps Latin/Indonesian text, breaks non-Latin generation.`,
      });
    } else if (model.family === "qwen4_moe") {
      flags.push({
        level: "warn",
        title: "English-Skewed PLE N-Gram Allocation & Card Metadata",
        detail: `Model card lists language: en with 6.88 GB v2-100m-two-budget PLE n-gram table prioritizing high-frequency English n-grams while tail buckets fall back to 2-bit/mean compression.`,
      });
    } else {
      flags.push({
        level: "ok",
        title: "Full Multilingual Vocabulary Preserved",
        detail: `All ${Number(model.vocabSize || 151936).toLocaleString()} tokens remain unpruned in standard output head (verified Indonesian + English).`,
      });
    }

    if (model.headlineDiskGB && model.totalDiskGB - model.headlineDiskGB > 1.5) {
      flags.push({
        level: "warn",
        title: `Headline Size vs Real Disk Gap (+${(model.totalDiskGB - model.headlineDiskGB).toFixed(2)} GB)`,
        detail: `Checkpoint name implies ${model.headlineDiskGB.toFixed(1)} GB, whereas total_disk_gb on storage is ${model.totalDiskGB.toFixed(2)} GB once ${model.pleGB.toFixed(2)} GB PLE flash tables and hot RAM layers are included.`,
      });
    }

    if (model.pendingV2) {
      flags.push({
        level: "warn",
        title: "v1 Preset Estimate (Awaiting Live v2 Upload)",
        detail: `ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf is scheduled for Deliverable #4 (quant-nusa). Live Hub stats will auto-populate once published.`,
      });
    }

    return flags;
  }

  function inferModelFromHubResponses(repoId, apiData, configData, manifestData) {
    const preset = PRESETS[repoId] ? JSON.parse(JSON.stringify(PRESETS[repoId])) : null;
    const base = preset || {
      repoId,
      shortLabel: repoId.split("/").slice(-1)[0],
      family: "custom",
      architecture: "UnknownArchitecture",
      format: "safetensors",
      headlineDiskGB: 0,
      ramWeightsGB: 0,
      coldExpertsGB: 0,
      pleGB: 0,
      embedGB: 0,
      flashColdGB: 0,
      totalDiskGB: 0,
      lruDefaultGB: 0,
      runtimeOverheadGB: 0.25,
      activeParamClass: "small_dense",
      maxContext: 32768,
      routerModes: { default: { label: "default (live hub inspection)", coldMBPerTok: 0 } },
      defaultRouterMode: "default",
      artifacts: [],
      tags: [],
      pipelineTag: "text-generation",
      hasVisionConfig: false,
      hasVisionWeights: false,
      mobileRuntimeSupport: "universal_gguf",
      vocabSize: 151936,
      kvSpec: { kind: "standard_gqa", totalLayers: 32, kvHeads: 8, headDim: 128, constantStateGB: 0 },
    };

    if (apiData) {
      base.tags = apiData.tags || base.tags;
      base.pipelineTag = apiData.pipeline_tag || base.pipelineTag;
      const sibs = apiData.siblings || [];
      const totalBytes = sibs.reduce((acc, s) => acc + (Number(s.size) || 0), 0);
      if (totalBytes > 0 && !preset) {
        base.totalDiskGB = totalBytes / 1e9;
      }
      const ggufs = sibs.filter((s) => String(s.rfilename || "").endsWith(".gguf") && Number(s.size) > 0);
      if (ggufs.length > 0) {
        base.format = "gguf";
        base.mobileRuntimeSupport = "universal_gguf";
        base.artifacts = ggufs
          .filter((g) => !/lora/i.test(g.rfilename))
          .map((g) => ({
            label: `${g.rfilename} (${(g.size / 1e9).toFixed(2)} GB)`,
            ramGB: g.size / 1e9,
            diskGB: g.size / 1e9,
          }));
        if (!base.artifacts.length) {
          base.artifacts = ggufs.map((g) => ({
            label: `${g.rfilename} (${(g.size / 1e9).toFixed(2)} GB)`,
            ramGB: g.size / 1e9,
            diskGB: g.size / 1e9,
          }));
        }
        const preferred =
          base.artifacts.find((a) => /Q4_K_M/i.test(a.label)) || base.artifacts[0];
        if (preferred) {
          base.ramWeightsGB = preferred.ramGB;
          base.totalDiskGB = preferred.diskGB;
        }
      } else if (!preset && sibs.length > 0) {
        const coldBytes = sibs
          .filter((s) => /(cold|flash|ple_ngram)/i.test(s.rfilename))
          .reduce((acc, s) => acc + (Number(s.size) || 0), 0);
        const ramBytes = sibs
          .filter((s) => /\.(safetensors|bin)$/i.test(s.rfilename) && !/(cold|flash|ple_ngram)/i.test(s.rfilename))
          .reduce((acc, s) => acc + (Number(s.size) || 0), 0);
        if (ramBytes > 0) base.ramWeightsGB = ramBytes / 1e9;
        if (coldBytes > 0) base.flashColdGB = coldBytes / 1e9;
        base.hasVisionWeights = sibs.some((s) => /vision|visual|mmproj/i.test(s.rfilename));
      }
      if (preset && sibs.length > 0) {
        base.hasVisionWeights = sibs.some((s) => /vision|visual|mmproj/i.test(s.rfilename));
      }
      base.pendingV2 = false;
    }

    if (manifestData) {
      base.format = manifestData.format || base.format;
      if (manifestData.ram_weights_gb !== undefined) base.ramWeightsGB = Number(manifestData.ram_weights_gb);
      if (manifestData.cold_experts_gb !== undefined) base.coldExpertsGB = Number(manifestData.cold_experts_gb);
      if (manifestData.ple_gb !== undefined) {
        base.pleGB = Number(manifestData.ple_gb);
      } else if (manifestData.flash_tables_gb !== undefined && !preset) {
        base.pleGB = Number(manifestData.flash_tables_gb);
      }
      if (manifestData.embed_gb !== undefined) {
        base.embedGB = Number(manifestData.embed_gb);
      }
      if (manifestData.flash_cold_gb !== undefined) {
        base.flashColdGB = Number(manifestData.flash_cold_gb);
      } else if (manifestData.flash_tables_gb !== undefined && !preset) {
        base.flashColdGB = Number(manifestData.flash_tables_gb);
      }
      if (manifestData.total_disk_gb !== undefined) {
        base.totalDiskGB = Number(manifestData.total_disk_gb);
      } else if (manifestData.total_weights_gb !== undefined && !preset) {
        base.totalDiskGB = Number(manifestData.total_weights_gb);
      }
    }

    if (configData) {
      const tc = configData.text_config || configData;
      base.architecture = (configData.architectures && configData.architectures[0]) || base.architecture;
      base.family = configData.model_type || tc.model_type || base.family;
      base.hasVisionConfig = Boolean(configData.vision_config);
      base.vocabSize = tc.vocab_size || base.vocabSize;
      base.maxContext = tc.max_position_embeddings || tc.model_max_length || base.maxContext;
      if (!preset) {
        const layers = Number(tc.num_hidden_layers || 32);
        const kvHeads = Number(tc.num_key_value_heads || tc.num_attention_heads || 8);
        const headDim = Number(tc.head_dim || Math.floor((tc.hidden_size || 4096) / (tc.num_attention_heads || 32)));
        const layerTypes = Array.isArray(tc.layer_types) ? tc.layer_types : null;
        if (layerTypes && layerTypes.includes("linear_attention")) {
          const fullCount = layerTypes.filter((t) => t === "full_attention").length;
          base.kvSpec = {
            kind: "hybrid_deltanet",
            totalLayers: layers,
            linearLayers: layers - fullCount,
            fullAttentionLayers: fullCount,
            kvHeads,
            headDim,
            constantStateGB: 0.064,
          };
        } else if (Array.isArray(tc.local_layer_ids)) {
          base.kvSpec = {
            kind: "hybrid_swa_loop",
            totalLayers: layers,
            swaLayers: tc.local_layer_ids.length,
            swaWindow: Number(tc.sliding_window_size || 1024),
            globalLayers: Math.max(1, layers - tc.local_layer_ids.length),
            kvHeads,
            headDim,
            constantStateGB: 0,
          };
        } else {
          base.kvSpec = {
            kind: "standard_gqa",
            totalLayers: layers,
            kvHeads,
            headDim,
            constantStateGB: 0,
          };
        }
        if (/qwen4_moe/i.test(base.family)) base.mobileRuntimeSupport = "none_qwen4";
        else if (/inkling2/i.test(base.family)) base.mobileRuntimeSupport = "ios_swift_only";
      }
    }

    return base;
  }

  // --- Browser UI Controller ---
  if (typeof document !== "undefined") {
    const $ = (id) => document.getElementById(id);

    const state = {
      activeRepoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB",
      currentModel: JSON.parse(JSON.stringify(PRESETS["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"])),
      fetchSource: "preset",
      routerMode: "stock",
      deviceId: "iphone_8gb",
      ctxStopIdx: 1,
      kvPrecision: "FP16",
      cacheHitPct: 0,
      coldMBOverride: 141.0,
      lruCacheGB: 0.256,
      codecOverride: "auto",
      auditData: null,
    };

    function escapeHtml(str) {
      return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    async function fetchJsonSafe(url) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 7000);
      try {
        const resp = await fetch(url, { signal: controller.signal });
        if (!resp.ok) return null;
        return await resp.json();
      } catch (_err) {
        return null;
      } finally {
        clearTimeout(timer);
      }
    }

    async function inspectRepo(repoId) {
      const cleanId = String(repoId || "").trim().replace(/^https?:\/\/huggingface\.co\//, "").replace(/\/+$/, "");
      if (!cleanId || !cleanId.includes("/")) return;
      state.activeRepoId = cleanId;
      $("repo-input").value = cleanId;
      $("fetch-source-badge").className = "badge info";
      $("fetch-source-badge").textContent = "Fetching live HF Hub...";

      const [apiData, configData, manifestData] = await Promise.all([
        fetchJsonSafe(`https://huggingface.co/api/models/${cleanId}?blobs=true`),
        fetchJsonSafe(`https://huggingface.co/${cleanId}/raw/main/config.json`),
        fetchJsonSafe(`https://huggingface.co/${cleanId}/raw/main/manifest.json`),
      ]);

      const gotLive = Boolean(apiData || configData || manifestData);
      if (gotLive) {
        state.currentModel = inferModelFromHubResponses(cleanId, apiData, configData, manifestData);
        state.fetchSource = "live";
        $("fetch-source-badge").className = "badge ok";
        $("fetch-source-badge").textContent = "Live HF Hub Fetch";
      } else if (PRESETS[cleanId]) {
        state.currentModel = JSON.parse(JSON.stringify(PRESETS[cleanId]));
        state.fetchSource = "fallback";
        $("fetch-source-badge").className = "badge warn";
        $("fetch-source-badge").textContent = state.currentModel.pendingV2
          ? "v1 Preset Estimate (Pending v2)"
          : "Resilient Fallback Preset";
      } else {
        state.currentModel = inferModelFromHubResponses(cleanId, null, null, null);
        state.fetchSource = "fallback";
        $("fetch-source-badge").className = "badge bad";
        $("fetch-source-badge").textContent = "Repo unreachable / private";
      }

      syncModelControls();
      renderAll();
    }

    function syncModelControls() {
      const m = state.currentModel;
      const modeKeys = Object.keys(m.routerModes || { default: { label: "default", coldMBPerTok: 0 } });
      state.routerMode = m.defaultRouterMode && m.routerModes[m.defaultRouterMode] ? m.defaultRouterMode : modeKeys[0];

      $("router-mode-select").innerHTML = modeKeys
        .map((k) => `<option value="${escapeHtml(k)}">${escapeHtml(m.routerModes[k].label)}</option>`)
        .join("");
      $("router-mode-select").value = state.routerMode;

      const arts = m.artifacts && m.artifacts.length ? m.artifacts : [{ label: m.shortLabel, ramGB: m.ramWeightsGB }];
      $("artifact-select").innerHTML = arts
        .map((a, idx) => `<option value="${idx}">${escapeHtml(a.label)}</option>`)
        .join("");

      const activeModeObj = m.routerModes[state.routerMode] || { coldMBPerTok: 0 };
      state.coldMBOverride = Number(activeModeObj.coldMBPerTok || 0);
      $("cold-mb-input").value = state.coldMBOverride;
      state.lruCacheGB = Number(m.lruDefaultGB || 0);
      $("lru-cache-input").value = state.lruCacheGB;
    }

    function renderPresetPills() {
      $("preset-pills").innerHTML = Object.keys(PRESETS)
        .map((id) => {
          const p = PRESETS[id];
          const active = id === state.activeRepoId ? "active" : "";
          return `<button type="button" class="pill ${active}" data-repo="${escapeHtml(id)}">${escapeHtml(p.shortLabel)}</button>`;
        })
        .join("");
      Array.from($("preset-pills").children).forEach((btn) => {
        btn.addEventListener("click", () => inspectRepo(btn.dataset.repo));
      });
    }

    function renderInspectorKPIs() {
      const m = state.currentModel;
      const total = Math.max(0.01, m.totalDiskGB || m.ramWeightsGB + m.flashColdGB);
      const embedGB = Number(m.embedGB || 0);
      const ramPct = Math.min(100, (m.ramWeightsGB / total) * 100);
      const coldPct = Math.min(100 - ramPct, (m.coldExpertsGB / total) * 100);
      const plePct = Math.max(0, 100 - ramPct - coldPct);

      $("kpi-ram-weights").textContent = `${m.ramWeightsGB.toFixed(2)} GB`;
      $("kpi-ram-sub").textContent = m.flashColdGB > 0 ? "Hot layers + head/embed" : "100% resident in RAM/VRAM";
      $("kpi-flash-cold").textContent = `${m.flashColdGB.toFixed(2)} GB`;
      if (m.coldExpertsGB > 0 && embedGB > 0) {
        $("kpi-flash-sub").textContent = `cold_experts ${m.coldExpertsGB.toFixed(2)} + PLE ${m.pleGB.toFixed(2)} + embed ${embedGB.toFixed(2)} GB`;
      } else if (embedGB > 0 && m.pleGB > 0) {
        $("kpi-flash-sub").textContent = `PLE ${m.pleGB.toFixed(2)} + embed ${embedGB.toFixed(2)} GB`;
      } else {
        $("kpi-flash-sub").textContent = `cold_experts ${m.coldExpertsGB.toFixed(2)} + PLE ${m.pleGB.toFixed(2)} GB`;
      }
      $("kpi-total-disk").textContent = `${total.toFixed(2)} GB`;
      $("kpi-disk-sub").textContent = m.headlineDiskGB && total - m.headlineDiskGB > 1.5
        ? `+${(total - m.headlineDiskGB).toFixed(2)} GB vs "${m.headlineDiskGB}GB" title`
        : `Format: ${m.format}`;

      const effMB = state.coldMBOverride * (1 - state.cacheHitPct / 100);
      $("kpi-mb-per-tok").textContent = `${effMB.toFixed(1)} MB/tok`;
      $("kpi-mb-sub").textContent = state.cacheHitPct > 0
        ? `${state.coldMBOverride.toFixed(1)} MB raw @ ${state.cacheHitPct}% cache hit`
        : `Router mode: ${state.routerMode}`;

      $("footprint-summary-label").textContent = embedGB > 0
        ? `${m.ramWeightsGB.toFixed(2)} GB RAM + ${m.coldExpertsGB.toFixed(2)} GB Cold Experts + ${m.pleGB.toFixed(2)} GB PLE + ${embedGB.toFixed(2)} GB Embed = ${total.toFixed(2)} GB Disk`
        : `${m.ramWeightsGB.toFixed(2)} GB RAM + ${m.coldExpertsGB.toFixed(2)} GB Cold Experts + ${m.pleGB.toFixed(2)} GB PLE = ${total.toFixed(2)} GB Disk`;
      $("storage-stack-bar").innerHTML = `
        <div class="stack-seg seg-ram" style="width:${ramPct.toFixed(1)}%" title="Resident RAM ${m.ramWeightsGB.toFixed(2)} GB"></div>
        <div class="stack-seg seg-cold" style="width:${coldPct.toFixed(1)}%" title="Cold Experts ${m.coldExpertsGB.toFixed(2)} GB"></div>
        <div class="stack-seg seg-ple" style="width:${plePct.toFixed(1)}%" title="PLE + Flash Embed Tables ${(m.pleGB + embedGB).toFixed(2)} GB"></div>
      `;

      $("repo-meta-bar").textContent =
        `Repo: ${m.repoId} | Arch: ${m.architecture} | Family: ${m.family} | Max Ctx: ${Number(m.maxContext).toLocaleString()} | Source: ${state.fetchSource.toUpperCase()}`;
    }

    function renderSimulatorAndMatrix() {
      const m = state.currentModel;
      const device = DEVICES.find((d) => d.id === state.deviceId) || DEVICES[0];
      const stop = CONTEXT_STOPS[state.ctxStopIdx] || CONTEXT_STOPS[1];
      const sim = simulateFlashPhysics(
        m,
        device,
        state.coldMBOverride,
        state.cacheHitPct,
        stop.tokens,
        state.kvPrecision,
        state.lruCacheGB
      );

      $("cache-hit-val").textContent = state.cacheHitPct === 0 ? "0% (Strict Cold)" : `${state.cacheHitPct}% Warm`;
      $("ctx-label").textContent = `${stop.label} (${stop.tokens.toLocaleString()} tokens)`;

      const ioStr = sim.ioCeilingTokS === Infinity ? "Unlimited (RAM)" : `${sim.ioCeilingTokS.toFixed(1)} tok/s`;
      $("sim-io-ceiling").textContent = ioStr;
      $("sim-io-bw-sub").textContent = `${device.flashRandomMBs} MB/s random pread`;
      $("sim-wall-toks").textContent = `${sim.wallTokS.toFixed(1)} tok/s`;
      $("sim-wall-sub").textContent = `Compute ${sim.computeTokS} tok/s + ${sim.ioMsPerTok.toFixed(1)} ms I/O`;
      $("sim-gb-per-1k").textContent = `${sim.gbPer1kTokens.toFixed(1)} GB`;
      $("sim-gb-14k-sub").textContent = `${sim.gbPer14kThinking.toFixed(0)} GB per 14.3K trace`;

      const bottleBadge = $("physics-bottleneck-badge");
      if (sim.effectiveMBPerTok >= 20) {
        bottleBadge.className = "badge bad";
        bottleBadge.textContent = "Flash I/O Bound";
      } else if (sim.effectiveMBPerTok >= 0.5) {
        bottleBadge.className = "badge warn";
        bottleBadge.textContent = "Moderate Flash Read";
      } else {
        bottleBadge.className = "badge ok";
        bottleBadge.textContent = "Compute / RAM BW Bound";
      }

      $("thermal-warnings").innerHTML = sim.thermalAlerts
        .map((a) => `<div class="alert-item ${a.level}"><strong>${escapeHtml(a.title)}</strong><span>${escapeHtml(a.detail)}</span></div>`)
        .join("");

      const pill = $("memory-verdict-pill");
      pill.textContent = sim.status;
      pill.className = `status-pill ${
        sim.status === "RUNS IN RAM" ? "status-ram" : sim.status === "FLASH-IO BOTTLENECKED" ? "status-flash" : "status-oom"
      }`;

      $("mem-peak-gb").textContent = `${sim.mem.peakRamGB.toFixed(2)} GB`;
      $("mem-budget-sub").textContent = `vs ${sim.usableCeilingGB.toFixed(2)} GB usable ceiling`;
      $("mem-kv-gb").textContent = `${sim.mem.kvAndStateGB.toFixed(2)} GB`;
      $("mem-kv-formula").textContent = sim.mem.formulaDesc;
      $("mem-margin-gb").textContent = `${sim.marginGB >= 0 ? "+" : ""}${sim.marginGB.toFixed(2)} GB`;
      $("mem-margin-gb").className = `kpi-value ${sim.marginGB >= 0 ? "text-ok" : "text-bad"}`;
      $("mem-os-sub").textContent = `${device.osReservedGB.toFixed(2)} GB OS reserved (${device.totalMemGB.toFixed(0)} GB total)`;

      const scaleMax = Math.max(sim.usableCeilingGB, sim.mem.peakRamGB, 0.1);
      const wRam = (m.ramWeightsGB / scaleMax) * 100;
      const wLru = ((sim.mem.lruGB + sim.mem.runtimeOverheadGB) / scaleMax) * 100;
      const wKv = (sim.mem.kvAndStateGB / scaleMax) * 100;
      const wOver = sim.marginGB < 0 ? (Math.abs(sim.marginGB) / scaleMax) * 100 : 0;

      $("mem-bar-label").textContent = `${sim.mem.peakRamGB.toFixed(2)} / ${sim.usableCeilingGB.toFixed(2)} GB usable`;
      $("memory-stack-bar").innerHTML = `
        <div class="stack-seg seg-ram" style="width:${Math.min(100, wRam).toFixed(1)}%"></div>
        <div class="stack-seg seg-ple" style="width:${Math.min(100, wLru).toFixed(1)}%"></div>
        <div class="stack-seg seg-kv" style="width:${Math.min(100, wKv).toFixed(1)}%"></div>
        ${wOver > 0 ? `<div class="stack-seg seg-over" style="width:${Math.min(100, wOver).toFixed(1)}%"></div>` : ""}
      `;

      $("memory-notes").innerHTML = `<div class="alert-item ${sim.marginGB >= 0 ? "ok" : "bad"}"><strong>${escapeHtml(device.name)}</strong><span>${escapeHtml(device.notes)}</span></div>`;

      // Cross-device matrix
      $("device-matrix-body").innerHTML = DEVICES.map((d) => {
        const s = simulateFlashPhysics(m, d, state.coldMBOverride, state.cacheHitPct, stop.tokens, state.kvPrecision, state.lruCacheGB);
        const cls = s.status === "RUNS IN RAM" ? "status-ram" : s.status === "FLASH-IO BOTTLENECKED" ? "status-flash" : "status-oom";
        const sel = d.id === state.deviceId ? "selected-row" : "";
        return `<tr class="${sel}" data-dev="${escapeHtml(d.id)}" style="cursor:pointer;">
          <td><strong>${escapeHtml(d.name)}</strong></td>
          <td>${d.totalMemGB.toFixed(0)} / ${d.osReservedGB.toFixed(1)} / <strong>${s.usableCeilingGB.toFixed(2)} GB</strong></td>
          <td>${d.flashRandomMBs} MB/s</td>
          <td>${s.mem.peakRamGB.toFixed(2)} GB</td>
          <td>${s.ioCeilingTokS === Infinity ? "RAM BW" : `${s.ioCeilingTokS.toFixed(1)} tok/s`}</td>
          <td><strong>${s.wallTokS.toFixed(1)} tok/s</strong></td>
          <td>${s.gbPer1kTokens.toFixed(1)} GB</td>
          <td><span class="status-pill ${cls}" style="font-size:10.5px;padding:3px 8px;">${s.status}</span></td>
        </tr>`;
      }).join("");

      Array.from($("device-matrix-body").children).forEach((row) => {
        row.addEventListener("click", () => {
          state.deviceId = row.dataset.dev;
          $("device-select").value = state.deviceId;
          renderSimulatorAndMatrix();
        });
      });
    }

    function renderCapabilityDiff() {
      const m = state.currentModel;
      $("diff-repo-label").textContent = m.shortLabel;
      const flags = computeCapabilityDiff(m, state.codecOverride);
      $("capability-diff-list").innerHTML = flags
        .map((f) => `<div class="alert-item ${f.level}"><strong>${escapeHtml(f.title)}</strong><span>${escapeHtml(f.detail)}</span></div>`)
        .join("");
    }

    function renderWilsonCI() {
      const aLabel = $("ci-a-label").value.trim() || "Series A";
      const bLabel = $("ci-b-label").value.trim() || "Series B";
      const cLabel = $("ci-c-label").value.trim() || "Series C";
      const aAcc = Number($("ci-a-acc").value);
      const aN = Number($("ci-a-n").value);
      const bAcc = Number($("ci-b-acc").value);
      const bN = Number($("ci-b-n").value);
      const cAcc = Number($("ci-c-acc").value);
      const cN = Number($("ci-c-n").value);

      const ciA = wilsonCI(aAcc, aN);
      const ciB = wilsonCI(bAcc, bN);
      const useC = cN > 0;
      const ciC = useC ? wilsonCI(cAcc, cN) : null;
      const zt = twoPropZTest(aAcc, aN, bAcc, bN);

      $("ci-a-summary").textContent = `${ciA.k}/${ciA.n} -> [${ciA.lowerPct.toFixed(2)}%, ${ciA.upperPct.toFixed(2)}%] (±${ciA.halfWidthPct.toFixed(2)}%)`;
      $("ci-b-summary").textContent = `${ciB.k}/${ciB.n} -> [${ciB.lowerPct.toFixed(2)}%, ${ciB.upperPct.toFixed(2)}%] (±${ciB.halfWidthPct.toFixed(2)}%)`;
      $("ci-c-summary").textContent = ciC
        ? `${ciC.k}/${ciC.n} -> [${ciC.lowerPct.toFixed(2)}%, ${ciC.upperPct.toFixed(2)}%] (±${ciC.halfWidthPct.toFixed(2)}%)`
        : "Disabled (N=0)";

      const overlapLow = Math.max(ciA.lowerPct, ciB.lowerPct);
      const overlapHigh = Math.min(ciA.upperPct, ciB.upperPct);
      const overlaps = overlapLow <= overlapHigh;
      const diffPP = aAcc - bAcc;

      const verdict = $("ci-verdict-badge");
      verdict.className = `badge ${overlaps ? "warn" : "ok"}`;
      verdict.textContent = overlaps ? "OVERLAPPING 95% CIs" : "SEPARATED 95% CIs";

      $("ci-stats-summary").textContent =
        `A − B = ${diffPP >= 0 ? "+" : ""}${diffPP.toFixed(2)} pp | Two-proportion z = ${zt.zStat.toFixed(2)}, p = ${zt.pValue < 0.0001 ? "<0.0001" : zt.pValue.toFixed(4)} | ${
          overlaps
            ? `95% CIs overlap across [${overlapLow.toFixed(2)}%, ${overlapHigh.toFixed(2)}%] — difference is within sampling uncertainty`
            : "95% Wilson CIs do NOT overlap — statistically separated at alpha=0.05"
        }`;

      // Render crisp inline SVG Forest Plot
      const series = [
        { label: aLabel, acc: aAcc, ci: ciA, color: "#10b981" },
        { label: bLabel, acc: bAcc, ci: ciB, color: "#38bdf8" },
      ];
      if (ciC) series.push({ label: cLabel, acc: cAcc, ci: ciC, color: "#f59e0b" });

      const minBound = Math.max(0, Math.floor(Math.min(...series.map((s) => s.ci.lowerPct)) / 5) * 5 - 5);
      const maxBound = 100;
      const W = 900;
      const H = 68 + series.length * 52;
      const leftPad = 215;
      const rightPad = 195;
      const plotW = W - leftPad - rightPad;
      const xOf = (pct) => leftPad + ((pct - minBound) / Math.max(1, maxBound - minBound)) * plotW;

      const ticks = [];
      for (let v = minBound; v <= maxBound; v += 10) ticks.push(v);

      let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="95% Wilson Score Confidence Interval Forest Plot">`;
      svg += `<rect x="0" y="0" width="${W}" height="${H}" fill="#0a101d" rx="8"/>`;

      if (overlaps) {
        const ox1 = xOf(overlapLow);
        const ox2 = xOf(overlapHigh);
        svg += `<rect x="${ox1.toFixed(1)}" y="24" width="${Math.max(2, ox2 - ox1).toFixed(1)}" height="${H - 48}" fill="rgba(251, 191, 36, 0.13)"/>`;
      }

      ticks.forEach((t) => {
        const x = xOf(t);
        svg += `<line x1="${x.toFixed(1)}" y1="24" x2="${x.toFixed(1)}" y2="${H - 24}" stroke="rgba(148,163,184,0.16)" stroke-dasharray="3,3"/>`;
        svg += `<text x="${x.toFixed(1)}" y="${H - 8}" fill="#93a6c5" font-size="11" font-family="monospace" text-anchor="middle">${t}%</text>`;
      });

      series.forEach((s, idx) => {
        const y = 52 + idx * 50;
        const x1 = xOf(s.ci.lowerPct);
        const x2 = xOf(s.ci.upperPct);
        const xm = xOf(s.acc);
        svg += `<text x="14" y="${y + 4}" fill="#e6eef9" font-size="12.5" font-weight="600" font-family="sans-serif">${escapeHtml(s.label)} (N=${s.ci.n})</text>`;
        svg += `<line x1="${x1.toFixed(1)}" y1="${y}" x2="${x2.toFixed(1)}" y2="${y}" stroke="${s.color}" stroke-width="3.5" stroke-linecap="round"/>`;
        svg += `<line x1="${x1.toFixed(1)}" y1="${y - 7}" x2="${x1.toFixed(1)}" y2="${y + 7}" stroke="${s.color}" stroke-width="2"/>`;
        svg += `<line x1="${x2.toFixed(1)}" y1="${y - 7}" x2="${x2.toFixed(1)}" y2="${y + 7}" stroke="${s.color}" stroke-width="2"/>`;
        svg += `<circle cx="${xm.toFixed(1)}" cy="${y}" r="6" fill="${s.color}" stroke="#070b13" stroke-width="2"/>`;
        svg += `<text x="${W - rightPad + 14}" y="${y + 4}" fill="#cbd5e1" font-size="11.5" font-family="monospace">${s.acc.toFixed(2)}% [${s.ci.lowerPct.toFixed(1)}%, ${s.ci.upperPct.toFixed(1)}%]</text>`;
      });

      svg += `</svg>`;
      $("ci-svg-container").innerHTML = svg;
    }

    function renderAuditTab() {
      const data = state.auditData;
      if (!data) return;

      const isV2 = data.audit_status === "v2_live_empirical";
      $("audit-status-badge").className = `badge ${isV2 ? "ok" : "info"}`;
      $("audit-status-badge").textContent = isV2 ? "v2 Live GPU & Pareto Empirical Audit" : "v1 Architectural & Published Baseline";
      $("audit-note").textContent = data.note || "";

      $("audit-table-body").innerHTML = (data.models || [])
        .map((m) => {
          const coldRates = Object.entries(m.cold_read_mb_per_tok || {})
            .map(([k, v]) => `${k}: ${Number(v).toFixed(v < 1 ? 3 : 1)} MB`)
            .join("<br>");
          const rcharRates = m.measured_decode_rchar_mb_per_tok
            ? `<br><span class="muted">L4 rchar: ${Object.entries(m.measured_decode_rchar_mb_per_tok)
                .map(([k, v]) => `${k} ${Number(v).toFixed(1)}`)
                .join(" / ")}</span>`
            : "";
          const claims = (m.benchmark_claims || []).length
            ? m.benchmark_claims
                .map((c) => {
                  const ci = c.wilson_95_ci || [0, 0];
                  return `<div><strong>${escapeHtml(c.suite)}</strong>: ${(c.accuracy * 100).toFixed(2)}% [${(ci[0] * 100).toFixed(1)}%, ${(ci[1] * 100).toFixed(1)}%]</div>`;
                })
                .join("")
            : `<span class="muted">Pending eval</span>`;

          const emp = m.empirical_gpu_run || {};
          let empCell = `<span class="badge warn">${escapeHtml(emp.status || "pending")}</span>`;
          if (emp.status === "verified_live_v2") {
            if (emp.stock && emp.fast) {
              empCell = `<div><strong>stock</strong>: ${(emp.stock.overall_n120_acc * 100).toFixed(2)}% N=120 (${(emp.stock.id100_acc * 100).toFixed(1)}% ID100) · ${emp.stock.warm_tok_s.toFixed(2)}/${emp.stock.cold_tok_s.toFixed(2)} tok/s · cold ${emp.stock.cold_total_read_bytes_mb_per_tok.toFixed(1)} MB/t</div>` +
                `<div><strong>fast</strong>: ${(emp.fast.overall_n120_acc * 100).toFixed(2)}% N=120 (${(emp.fast.id100_acc * 100).toFixed(1)}% ID100) · ${emp.fast.warm_tok_s.toFixed(2)}/${emp.fast.cold_tok_s.toFixed(2)} tok/s · cold ${emp.fast.cold_total_read_bytes_mb_per_tok.toFixed(1)} MB/t</div>`;
            } else if (emp.lamq_tier_b && emp.lamq_tier_a) {
              empCell = `<div><strong>Tier B 3.2bpw</strong> (${emp.lamq_tier_b.size_gb.toFixed(2)} GB): ${(emp.lamq_tier_b.overall_acc * 100).toFixed(2)}% · ${emp.lamq_tier_b.median_decode_tok_s.toFixed(1)} tok/s · KLD ${emp.lamq_tier_b.kld_vs_bf16.toFixed(3)}</div>` +
                `<div><strong>Tier A 2.6bpw</strong> (${emp.lamq_tier_a.size_gb.toFixed(2)} GB): ${(emp.lamq_tier_a.overall_acc * 100).toFixed(2)}% · ${emp.lamq_tier_a.median_decode_tok_s.toFixed(1)} tok/s vs naive Q2_K ${(emp.naive_q2_k.overall_acc * 100).toFixed(2)}%</div>`;
            } else if (emp.overall_n120_acc !== undefined) {
              empCell = `<div><strong>L4 N=120</strong>: ${(emp.overall_n120_acc * 100).toFixed(2)}% (${(emp.id100_acc * 100).toFixed(1)}% ID100) · ${emp.warm_tok_s.toFixed(2)} tok/s · VRAM ${emp.peak_cuda_vram_gb.toFixed(2)} GB</div>` +
                (emp.nusatool_n420_acc ? `<div><strong>N=420 Q4_K_M</strong>: ${(emp.nusatool_n420_acc * 100).toFixed(2)}% · ${emp.llama_cpp_median_tok_s.toFixed(1)} tok/s</div>` : "");
            }
          } else if (emp.cold_read_bytes_per_tok !== null && emp.cold_read_bytes_per_tok !== undefined && emp.cold_tok_s) {
            empCell = `<div>${(emp.cold_read_bytes_per_tok / 1e6).toFixed(1)} MB/tok · ${emp.cold_tok_s} tok/s</div>`;
          } else if (emp.unseen_suite_acc !== null && emp.unseen_suite_acc !== undefined) {
            empCell = `<div>Acc ${(emp.unseen_suite_acc * 100).toFixed(2)}% (${escapeHtml(emp.status)})</div>`;
          }

          const embedVal = Number(m.embed_gb || 0);
          const flashBreakdown = embedVal > 0
            ? `${Number(m.cold_experts_gb).toFixed(2)} + ${Number(m.ple_gb).toFixed(2)} + ${embedVal.toFixed(2)}`
            : `${Number(m.cold_experts_gb).toFixed(2)} + ${Number(m.ple_gb).toFixed(2)}`;

          return `<tr>
            <td><strong>${escapeHtml(m.short_name)}</strong><br><span class="muted">${escapeHtml(m.repo_id)}</span></td>
            <td>${escapeHtml(m.format)}</td>
            <td>${Number(m.ram_weights_gb).toFixed(2)} GB</td>
            <td>${Number(m.flash_cold_gb).toFixed(2)} GB<br><span class="muted">(${flashBreakdown})</span></td>
            <td><strong>${Number(m.total_disk_gb).toFixed(2)} GB</strong></td>
            <td>${coldRates}${rcharRates}</td>
            <td>${claims}</td>
            <td>${empCell}</td>
          </tr>`;
        })
        .join("");

      const slots = data.v2_telemetry_slots || {};
      $("v2-slots-grid").innerHTML = Object.keys(slots)
        .map((k) => {
          const s = slots[k];
          const targetId = s.dataset_id || s.model_id || k;
          const items = s.metrics_verified || s.metrics_expected || [];
          const metricsList = items.map((x) => `<li><code>${escapeHtml(x)}</code></li>`).join("");
          const linkHtml = s.url
            ? `<a href="${escapeHtml(s.url)}" target="_blank" rel="noopener">${escapeHtml(targetId)}</a>`
            : escapeHtml(targetId);
          return `<div class="kpi-box">
            <div class="kpi-label">${escapeHtml(s.owner_agent || k)} · ${escapeHtml(s.status)} (${escapeHtml(s.hardware || "")})</div>
            <div style="font-weight:700;margin:4px 0 6px;">${linkHtml}</div>
            <ul style="margin:0;padding-left:18px;font-size:12px;color:#93a6c5;">${metricsList}</ul>
          </div>`;
        })
        .join("");
    }

    function renderAll() {
      renderPresetPills();
      renderInspectorKPIs();
      renderSimulatorAndMatrix();
      renderCapabilityDiff();
      renderWilsonCI();
      renderAuditTab();
    }

    async function init() {
      // Tab switching
      document.querySelectorAll(".tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
          document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${btn.dataset.tab}`));
        });
      });

      // Populate device selector
      $("device-select").innerHTML = DEVICES.map(
        (d) => `<option value="${escapeHtml(d.id)}">${escapeHtml(d.name)}</option>`
      ).join("");
      $("device-select").value = state.deviceId;

      // Populate CI preset pills
      $("ci-presets").innerHTML = CI_PRESETS.map(
        (p, i) => `<button type="button" class="pill ${i === 0 ? "active" : ""}" data-ci="${i}">${escapeHtml(p.label)}</button>`
      ).join("");
      Array.from($("ci-presets").children).forEach((btn) => {
        btn.addEventListener("click", () => {
          const p = CI_PRESETS[Number(btn.dataset.ci)];
          Array.from($("ci-presets").children).forEach((b) => b.classList.toggle("active", b === btn));
          $("ci-a-label").value = p.a.label;
          $("ci-a-acc").value = p.a.acc;
          $("ci-a-n").value = p.a.n;
          $("ci-b-label").value = p.b.label;
          $("ci-b-acc").value = p.b.acc;
          $("ci-b-n").value = p.b.n;
          $("ci-c-label").value = p.c.label;
          $("ci-c-acc").value = p.c.acc;
          $("ci-c-n").value = p.c.n;
          renderWilsonCI();
        });
      });

      const firstCi = CI_PRESETS[0];
      $("ci-a-label").value = firstCi.a.label;
      $("ci-a-acc").value = firstCi.a.acc;
      $("ci-a-n").value = firstCi.a.n;
      $("ci-b-label").value = firstCi.b.label;
      $("ci-b-acc").value = firstCi.b.acc;
      $("ci-b-n").value = firstCi.b.n;
      $("ci-c-label").value = firstCi.c.label;
      $("ci-c-acc").value = firstCi.c.acc;
      $("ci-c-n").value = firstCi.c.n;

      // Bind interactive controls
      $("btn-inspect").addEventListener("click", () => inspectRepo($("repo-input").value));
      $("repo-input").addEventListener("keydown", (e) => {
        if (e.key === "Enter") inspectRepo($("repo-input").value);
      });

      $("router-mode-select").addEventListener("change", (e) => {
        state.routerMode = e.target.value;
        const modeObj = state.currentModel.routerModes[state.routerMode] || { coldMBPerTok: 0 };
        state.coldMBOverride = Number(modeObj.coldMBPerTok || 0);
        $("cold-mb-input").value = state.coldMBOverride;
        renderInspectorKPIs();
        renderSimulatorAndMatrix();
      });

      $("artifact-select").addEventListener("change", (e) => {
        const arts = state.currentModel.artifacts || [];
        const chosen = arts[Number(e.target.value)];
        if (chosen) {
          state.currentModel.ramWeightsGB = chosen.ramGB;
          if (chosen.diskGB) state.currentModel.totalDiskGB = chosen.diskGB;
          renderInspectorKPIs();
          renderSimulatorAndMatrix();
        }
      });

      $("device-select").addEventListener("change", (e) => {
        state.deviceId = e.target.value;
        renderSimulatorAndMatrix();
      });

      $("cold-mb-input").addEventListener("input", (e) => {
        state.coldMBOverride = Math.max(0, Number(e.target.value) || 0);
        renderInspectorKPIs();
        renderSimulatorAndMatrix();
      });

      $("cache-hit-slider").addEventListener("input", (e) => {
        state.cacheHitPct = Number(e.target.value) || 0;
        renderInspectorKPIs();
        renderSimulatorAndMatrix();
      });

      $("ctx-slider").addEventListener("input", (e) => {
        state.ctxStopIdx = Number(e.target.value) || 0;
        renderSimulatorAndMatrix();
      });

      $("kv-precision-select").addEventListener("change", (e) => {
        state.kvPrecision = e.target.value;
        renderSimulatorAndMatrix();
      });

      $("lru-cache-input").addEventListener("input", (e) => {
        state.lruCacheGB = Math.max(0, Number(e.target.value) || 0);
        renderSimulatorAndMatrix();
      });

      $("codec-mode-select").addEventListener("change", (e) => {
        state.codecOverride = e.target.value;
        renderCapabilityDiff();
      });

      ["ci-a-label", "ci-a-acc", "ci-a-n", "ci-b-label", "ci-b-acc", "ci-b-n", "ci-c-label", "ci-c-acc", "ci-c-n"].forEach((id) => {
        $(id).addEventListener("input", renderWilsonCI);
      });

      // Load empirical_audit.json and run initial live inspection
      const auditJson = await fetchJsonSafe("./data/empirical_audit.json");
      if (auditJson) state.auditData = auditJson;
      syncModelControls();
      renderAll();
      inspectRepo(state.activeRepoId);
    }

    document.addEventListener("DOMContentLoaded", init);
  }

  // CommonJS export for automated Node.js verification in verify_space.py
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      CONTEXT_STOPS,
      DEVICES,
      PRESETS,
      CI_PRESETS,
      wilsonCI,
      twoPropZTest,
      estimateContextMemory,
      simulateFlashPhysics,
      computeCapabilityDiff,
      inferModelFromHubResponses,
    };
  }
})(typeof window !== "undefined" ? window : globalThis);
