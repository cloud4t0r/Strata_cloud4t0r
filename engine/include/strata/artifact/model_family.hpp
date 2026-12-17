// include/strata/artifact/model_family.hpp - which model family a GGUF holds, from its general.architecture.
//
// Strata was written for one model (Qwen3.8-Flash-Next, `qwen4exp`).  Qwen3.6-35B-A3B (`qwen35moe`) is a close
// cousin (same tokenizer, the same Gated-DeltaNet + gated-attention 3:1 layer pattern, the same head dims), so the
// reader, the geometry and the layout tables know both.  MiniMax-M2 (`minimax-m2`) is a third family: full
// attention on every layer (no GDN, no sparse attention), 256 experts top-8, NO shared expert, per-layer QK
// norms, and a router with a per-expert selection bias.  Step-3.7-Flash (`step35`) is a fourth: hybrid attention
// (one full layer in four, sliding window 512 on the others), a head count that changes with the layer type
// (64 full / 96 SWA), 288 experts top-8 WITH a shared expert, a head-wise attention gate and SwiGLU clamping on
// its last two layers.  PPLX Decider Flash (`qwen35`) is a fifth, and is not a chat model at all: a 4.8 B dense
// Qwen3.5 backbone whose 8 full-attention layers are NON-CAUSAL, read at a `<|fim_suffix|>` marker by a 255-way
// head, with no lm_head and no generation (docs: the integration study).  Tencent Hy4-Flash (`hy_v4_flash`),
// Thinking Machines Inkling 2 Mini (`inkling2_loop`) and inclusionAI Ling-3.2-Air (`bailing_moe_v3`) are the
// upstream families with their own engines.  The ENGINE runs only the families `model_family_runs` names; a
// recognised family it does not run yet is refused with `model_family_not_supported`, not mis-run.
//
// No dependencies: the GGUF reader (the architecture guard) and the core geometry both include this.
#pragma once

#include <string>

namespace strata {

enum class ModelFamily {
    Unknown = 0,
    Qwen4Exp,    ///< Qwen3.8-Flash-Next and its fine-tunes / pruned variants (Swift 1.5, the Coder)
    Qwen35Moe,   ///< Qwen3.6-35B-A3B (Unsloth's MTP GGUFs): plain pre-norm residual, dense attention, nextn MTP block
    Hy4Flash,     ///< Tencent Hy4-Flash 220B-A12B (LatentMoE + Hybrid MLA/IndexPool + 4-Module Engram + 5L DFly2)
    Inkling2Loop, ///< Thinking Machines Inkling 2 Mini 26.4B-A3.4B/5.4B (24->48 Looped MoE + SITU + AttnRes + ShortConv + DSpark)
    Ling32Air,    ///< inclusionAI Ling-3.2-Air 100B-A6B (35 KDA + 7 absorbed MLA, 40 x 512-expert ALF-LB MoE with FWHT-128 slabs, .strata v1.1)
    MiniMaxM2,   ///< MiniMax-M2 (230B A10B): full attention on every layer, 256 experts top-8, no shared expert
    Step35,      ///< Step-3.5/3.7-Flash (196B A11B): hybrid SWA/full attention, 288 experts top-8 + shared expert, MTP heads
    Decider,     ///< PPLX Decider Flash (4.8B dense): non-causal full attention, 255-way readout head, no generation
};

inline ModelFamily model_family_from_arch(const std::string& arch) {
    if (arch == "qwen4exp") return ModelFamily::Qwen4Exp;
    if (arch == "qwen35moe") return ModelFamily::Qwen35Moe;
    if (arch == "hy_v4_flash") return ModelFamily::Hy4Flash;
    if (arch == "inkling2" || arch == "inkling2_loop" || arch == "inkling2_loop_text") return ModelFamily::Inkling2Loop;
    // Ling-3.2-Air's Section 0 names no top-level "arch": config.model_type is bailing_moe_v3_vl and strata_family bailing_moe_v3
    if (arch == "bailing_moe_v3" || arch == "bailing_moe_v3_vl" || arch == "bailing_moe_v3_vision" || arch == "ling_3_2_air") return ModelFamily::Ling32Air;
    if (arch == "minimax-m2") return ModelFamily::MiniMaxM2;
    if (arch == "step35") return ModelFamily::Step35;
    if (arch == "qwen35") return ModelFamily::Decider;
    return ModelFamily::Unknown;
}

/// The GGUF architecture string (also the metadata key prefix: "<arch>.block_count").
inline const char* model_family_arch(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "qwen4exp";
    case ModelFamily::Qwen35Moe:
        return "qwen35moe";
    case ModelFamily::Hy4Flash:
        return "hy_v4_flash";
    case ModelFamily::Inkling2Loop:
        return "inkling2_loop";
    case ModelFamily::Ling32Air:
        return "bailing_moe_v3";
    case ModelFamily::MiniMaxM2:
        return "minimax-m2";
    case ModelFamily::Step35:
        return "step35";
    case ModelFamily::Decider:
        return "qwen35";
    default:
        return "";
    }
}

/// The model's name for messages.
inline const char* model_family_title(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "Qwen3.8-Flash-Next";
    case ModelFamily::Qwen35Moe:
        return "Qwen3.6-35B-A3B";
    case ModelFamily::Hy4Flash:
        return "Tencent Hy4-Flash";
    case ModelFamily::Inkling2Loop:
        return "Thinking Machines Inkling 2 Mini";
    case ModelFamily::Ling32Air:
        return "Ling-3.2-Air";
    case ModelFamily::MiniMaxM2:
        return "MiniMax-M2";
    case ModelFamily::Step35:
        return "Step-3.7-Flash";
    case ModelFamily::Decider:
        return "PPLX Decider Flash";
    default:
        return "an unknown model";
    }
}

/// Qwen3.6, hy4-flash, MiniMax-M2, Step-3.7-Flash and the decider use separate engines from Flash-Next.
inline bool model_family_runs(ModelFamily f) { return f == ModelFamily::Qwen4Exp; }

/// The refusal for a recognised family the engine does not run (empty when it runs it).
inline std::string model_family_not_supported(ModelFamily f) {
    if (model_family_runs(f)) return {};
    if (f == ModelFamily::Unknown) return "this is not a model family Strata knows";
    if (f == ModelFamily::Decider)
        return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
               "') is a decision model, not a chat model: it has no lm_head and generates no text. This build has "
               "no decision path yet (src/decider, POST /v1/systemone); use a chat model file for now";
    if (f == ModelFamily::Hy4Flash)
        return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
               "') needs a build made with -DSTRATA_BUILD_HY4_FLASH=ON; this build does not run it yet. "
               "`strata --families` lists what this build runs";
    return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
           "') runs on the NVIDIA (CUDA) and AMD (HIP) builds of Strata; this build does not run it yet (the Intel "
           "Arc / SYCL port is in development). Use a CUDA or HIP build, or a Qwen3.8-Flash-Next model file";
}

}  // namespace strata
