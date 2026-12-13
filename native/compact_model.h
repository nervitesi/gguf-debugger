#pragma once

#include "llama.h"
#include <string>

// Explicit opt-in loader for the debugger's compact Qwen2MoE architecture.
// Uses the pinned runtime's attention, memory, scheduler and adapter machinery.
llama_model * load_compact_path_model(const char * path, llama_model_params params);

// Explicit original-layout Qwen2MoE branch, persisted with adapter.type=gate_key.
// base_identity contains the size/stat identity of the SHA256-verified source.
llama_model * load_gate_key_model(const char * path, llama_model_params params,
    const char * adapter, const char * base_identity, std::string & activation);
