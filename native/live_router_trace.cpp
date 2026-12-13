// Guarded live product inspection fork; preserve all historical collectors and binaries.
#include "llama.h"
#include "llama-model.h"
#include "llama-ext.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "json.hpp"
#include "tensor_capture.h"
#include "path_guard.h"
#include "post_router_guard.h"
#include "live_guard_points.h"
#include "compact_model.h"
#include "weight_product_reference.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#include <sys/stat.h>
#endif

using json = nlohmann::json;
namespace fs = std::filesystem;
static json source_file_record(const fs::path & path);

constexpr size_t max_replay_logit_bytes = 64 * 1024 * 1024;

struct options {
    std::string model, prompt = "Hello", output = "trace.jsonl";
    int n_predict = 8, n_ctx = 512, n_gpu_layers = 0;
    int threads = std::max(1u, std::min(4u, std::thread::hardware_concurrency()));
    size_t max_events = 256, max_tensor_bytes = 65536, max_total_bytes = 16777216, samples = 8;
    size_t moe_cache_bytes = 0;
    std::vector<std::string> filters;
    std::vector<std::string> breakpoints;
    std::vector<llama_token> replay_tokens;
    std::vector<std::string> adapters;
    std::string gate_key;
    std::string replay_text;
    bool replay_text_given = false, tokenize_only = false;
    bool overwrite = false, save_tensor_data = false, compare_prefill_logits = false;
    bool save_logits = false, interactive = false, stop_at_eog = false;
    bool no_trace = false, no_replay_compare = false, host_experts = false;
    bool require_path_guard = false, compact_path = false, audit_routing = false;
    std::string route_guard_mode = "post_router_live";
};

static uint64_t number(const std::string & s, uint64_t maximum, const std::string & flag) {
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos) {
        throw std::runtime_error(flag + " requires a nonnegative integer");
    }
    const auto value = std::stoull(s);
    if (value > maximum) throw std::runtime_error(flag + " is too large");
    return value;
}

static void usage() {
    std::cout << "gguf-trace --model FILE --prompt TEXT [--output trace.jsonl]\n"
                 "  --compact-path        Execute compact Qwen2MoE weights directly with mandatory route guard\n"
                 "  --audit-routing       Observe original Qwen2MoE routes with the same callback as a path guard\n"
                 "  --n-predict N          Greedy tokens (default 8; 0 captures prefill only)\n"
                 "  --ctx-size N           Context capacity (default 512)\n"
                 "  --gpu-layers N         Layers requested on GPU (default 0, CPU)\n"
                 "  --threads N            CPU threads (default up to 4)\n"
                 "  --filter TEXT          Node-name substring; repeat for OR matching\n"
                 "  --max-events N         Tensor-event limit (default 256)\n"
                 "  --max-tensor-bytes N   Maximum bytes read per tensor (default 65536; 0 metadata only)\n"
                 "  --max-total-bytes N    Maximum total tensor bytes read (default 16777216)\n"
                 "  --samples N            Prefix values included (default 8)\n"
                 "  --save-tensor-data     Save captured bytes to OUTPUT.data.bin\n"
                 "  --save-logits          Save complete output rows to OUTPUT.logits.bin (up to 64 MiB)\n"
                 "  --interactive          Pause after prefill and every token; stdin accepts next, token ID or stop\n"
                 "  --stop-at-eog          End an interactive generation as soon as EOG is selected\n"
                 "  --breakpoint NAME      Pause after a matching graph node; repeat for OR substrings\n"
                 "  --compare-prefill-logits  Compare the final prefill row against a fresh context without the callback\n"
                 "  --replay-token ID      Feed a fixed decode token; repeat in order to compare every row (no generation)\n"
                 "  --replay-text TEXT     Tokenize a completion without special tokens and replay it\n"
                 "  --tokenize-only        Read vocabulary only; tokenize --prompt without special-token parsing\n"
                 "  --lora FILE            Load a persistent LoRA weight adapter; repeat up to four times\n"
                 "  --gate-key FILE        Load an explicit original-ID nonlinear gate-key branch (project runtime)\n"
                 "  --no-trace             Disable tensor observation; path coverage guard remains active\n"
                 "  --require-path-guard   Refuse models without the materialized path coverage map\n"
                 "  --no-replay-compare    Use a single context for fixed-token replay\n"
                 "  --moe-cache-mib N      Keep expert weights on host and bound the device expert cache (experimental)\n"
                 "  --host-experts        Keep supported expert weights in a CPU buffer\n"
                 "  --overwrite            Replace an existing trace (never the model)\n"
                 "The model executes normally. This is a bounded, partial observer, not sparse inference.\n"
                 "Raw text prompt, no chat template. Flash Attention disabled for visibility.\n"
                 "JSONL goes to the file (--output - for stdout); generated text goes to stderr.\n";
}

static options parse(int argc, char ** argv) {
    options o;
    bool n_predict_given = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") { usage(); std::exit(0); }
        if (a == "--overwrite") { o.overwrite = true; continue; }
        if (a == "--save-tensor-data") { o.save_tensor_data = true; continue; }
        if (a == "--save-logits") { o.save_logits = true; continue; }
        if (a == "--interactive") { o.interactive = true; continue; }
        if (a == "--stop-at-eog") { o.stop_at_eog = true; continue; }
        if (a == "--compare-prefill-logits") { o.compare_prefill_logits = true; continue; }
        if (a == "--no-trace") { o.no_trace = true; continue; }
        if (a == "--require-path-guard") { o.require_path_guard = true; continue; }
        if (a == "--compact-path") { o.compact_path = true; o.require_path_guard = true; o.no_replay_compare = true; continue; }
        if (a == "--audit-routing") { o.audit_routing = true; o.no_replay_compare = true; continue; }
        if (a == "--tokenize-only") { o.tokenize_only = true; continue; }
        if (a == "--no-replay-compare") { o.no_replay_compare = true; continue; }
        if (a == "--host-experts") { o.host_experts = true; continue; }
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
        const std::string v = argv[++i];
        if (a == "--model" || a == "-m") o.model = v;
        else if (a == "--prompt" || a == "-p") o.prompt = v;
        else if (a == "--output" || a == "-o") o.output = v;
        else if (a == "--route-guard-mode") o.route_guard_mode = v;
        else if (a == "--filter") o.filters.push_back(v);
        else if (a == "--replay-text") { o.replay_text = v; o.replay_text_given = true; }
        else if (a == "--gate-key") {
            if (v.empty() || !o.gate_key.empty()) throw std::runtime_error("supply one gate-key adapter");
            o.gate_key = v;
        }
        else if (a == "--lora") {
            if (v.empty() || o.adapters.size() >= 4) throw std::runtime_error("supply up to four LoRA files");
            o.adapters.push_back(v);
        }
        else if (a == "--breakpoint") {
            if (v.empty() || v.size() > 128 || o.breakpoints.size() >= 32) throw std::runtime_error("invalid breakpoint");
            o.breakpoints.push_back(v);
        }
        else if (a == "--n-predict") {
            o.n_predict = number(v, 1048576, a);
            n_predict_given = true;
        }
        else if (a == "--replay-token") o.replay_tokens.push_back(number(v, std::numeric_limits<llama_token>::max(), a));
        else if (a == "--ctx-size") o.n_ctx = number(v, 1048576, a);
        else if (a == "--gpu-layers") o.n_gpu_layers = number(v, 100000, a);
        else if (a == "--threads") o.threads = number(v, 1024, a);
        else if (a == "--max-events") o.max_events = number(v, 1000000, a);
        else if (a == "--max-tensor-bytes") o.max_tensor_bytes = number(v, 16 * 1024 * 1024, a);
        else if (a == "--max-total-bytes") o.max_total_bytes = number(v, 1ull << 40, a);
        else if (a == "--samples") o.samples = number(v, 4096, a);
        else if (a == "--moe-cache-mib") o.moe_cache_bytes = number(v, 65536, a) * 1024 * 1024;
        else throw std::runtime_error("unknown argument: " + a);
    }
    if (o.model.empty()) throw std::runtime_error("--model is required");
    if (o.n_ctx < 8 || o.threads < 1) throw std::runtime_error("ctx-size must be >= 8 and threads >= 1");
    if (o.prompt.size() > 16 * 1024 * 1024) throw std::runtime_error("prompt exceeds 16 MiB");
    if (o.save_tensor_data && o.output == "-") throw std::runtime_error("--save-tensor-data requires an output filename");
    if (o.save_logits && o.output == "-") throw std::runtime_error("--save-logits requires an output filename");
    if (o.no_replay_compare && o.compare_prefill_logits) {
        throw std::runtime_error("--no-replay-compare conflicts with --compare-prefill-logits");
    }
    if (o.replay_text_given && (o.replay_text.empty() || o.replay_text.size() > 65536 || !o.replay_tokens.empty()))
        throw std::runtime_error("--replay-text must be nonempty, <=64 KiB and separate from --replay-token");
    if (!o.replay_tokens.empty() || o.replay_text_given) {
        if (n_predict_given && o.n_predict > 0) throw std::runtime_error("--replay-token conflicts with positive --n-predict");
        o.n_predict = 0;
        if (!o.no_trace && !o.no_replay_compare) o.compare_prefill_logits = true;
    }
    if (o.no_trace && (o.save_tensor_data || o.compare_prefill_logits)) {
        throw std::runtime_error("--no-trace conflicts with --save-tensor-data and --compare-prefill-logits");
    }
    if (o.moe_cache_bytes && !o.n_gpu_layers) throw std::runtime_error("--moe-cache-mib requires GPU offload");
    if (o.moe_cache_bytes) o.host_experts = true;
    if (o.interactive && (o.output == "-" || !o.replay_tokens.empty() || o.replay_text_given || o.compare_prefill_logits)) {
        throw std::runtime_error("--interactive requires a trace filename and no replay or baseline comparison");
    }
    if (!o.breakpoints.empty() && (!o.interactive || o.no_trace)) throw std::runtime_error("breakpoints require interactive tracing");
    if (o.stop_at_eog && !o.interactive) throw std::runtime_error("--stop-at-eog requires --interactive");
    if (o.route_guard_mode != "post_router_live") throw std::runtime_error("this collector requires post_router_live mode");
    if (!o.adapters.empty() || !o.gate_key.empty() || o.compare_prefill_logits)
        throw std::runtime_error("live guard does not support adapters or an internal comparison");
    if (!o.no_trace && !o.audit_routing && !o.require_path_guard)
        throw std::runtime_error("live guard observation requires an active original-ID guard");
    if (o.filters.empty()) o.filters={"ffn_moe_topk-"};
    for (const auto & name:o.filters) if (!live_guard_filter(name))
        throw std::runtime_error("live guard filters require original routing or exact FFN product names");
    if (o.interactive && o.breakpoints.empty()) throw std::runtime_error("live guard requires an exact FFN product breakpoint");
    for (const auto & name:o.breakpoints) if (!live_guard_product(name))
        throw std::runtime_error("live guard breakpoints require exact FFN product names");
    return o;
}

// Names are upstream labels, not a stable public layer-index API.
static json inferred_layer(const std::string & name) {
    size_t start = std::string::npos, end = name.size();
    if (name.rfind("blk.", 0) == 0) { start = 4; end = name.find('.', start); }
    else {
        const auto dash = name.rfind('-');
        if (dash != std::string::npos) start = dash + 1;
    }
    if (start == std::string::npos || start >= end) return nullptr;
    const auto part = name.substr(start, end - start);
    if (part.find_first_not_of("0123456789") != std::string::npos) return nullptr;
    try { return number(part, 100000, "layer"); } catch (...) { return nullptr; }
}

static std::string make_run_id() {
    std::random_device random;
    std::ostringstream id;
    id << std::hex << std::setfill('0');
    for (int i = 0; i < 4; ++i) id << std::setw(8) << static_cast<uint32_t>(random());
    return id.str();
}

struct tracer {
    path_guard guard;
    post_router_guard router;
    ggml_tensor * route_trigger = nullptr;
    size_t router_captures_capped = 0;
    json router_declared_scale = nullptr;
    const options & opt;
    std::ostream & out;
    std::ostream * raw_data;
    std::string data_file;
    const std::string run_id = make_run_id();
    size_t events = 0, transferred_bytes = 0, requests = 0, capped_requests = 0;
    size_t filtered_requests = 0;
    std::unordered_map<std::string, size_t> omissions;
    size_t persisted_bytes = 0;
    size_t epoch = 0;
    size_t pause_id = 0;
    int debug_step = 0;
    int original_expert_count = 0;
    bool skip_breakpoints = false;
    int position = 0, token_count = 0;
    bool enabled = false;
    std::string phase = "initialization", error;
    std::unordered_map<const ggml_tensor *, uint64_t> ids;
    json source_inventory=json::array();
    std::unordered_map<std::string,json> canonical_weights;
    bool canonical_directory_loaded=false;
    size_t canonical_header_bytes=0;
    std::vector<uint8_t> buffer;

    tracer(const options & o, std::ostream & stream, std::ostream * raw, std::string raw_name)
        : opt(o), out(stream), raw_data(raw), data_file(std::move(raw_name)) {}

    void write(const json & event) {
        // Token pieces can contain incomplete UTF-8. Raw bytes are retained separately.
        out << event.dump(-1, ' ', false, json::error_handler_t::replace) << '\n';
        out.flush();
        if (!out) throw std::runtime_error("failed to write trace output");
    }
    void publish(json event) {
        event["pause_id"] = pause_id++;
        write(event);
        std::cout << event.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
    }
    bool breakpoint(const ggml_tensor * t) const {
        return !skip_breakpoints && std::any_of(opt.breakpoints.begin(), opt.breakpoints.end(),
            [&](const std::string & name) { return std::string(t->name)==name; });
    }
    bool editable(const ggml_tensor * t) const {
        const size_t bytes = ggml_nbytes(t);
        const auto start = reinterpret_cast<uintptr_t>(t->data);
        for (const auto * source : t->src) {
            if (source && source->data) {
                const auto input = reinterpret_cast<uintptr_t>(source->data);
                if (start < input + ggml_nbytes(source) && input < start + bytes) return false;
            }
        }
        return (t->op == GGML_OP_MUL_MAT_ID || t->op == GGML_OP_MUL_MAT) && t->type == GGML_TYPE_F32 &&
            !t->view_src && ggml_is_contiguous(t) && t->buffer && t->data && raw_data &&
            bytes > 0 && bytes <= opt.max_tensor_bytes && events + 2 <= opt.max_events &&
            bytes <= (opt.max_total_bytes - transferred_bytes) / 2;
    }
    std::vector<uint8_t> select_experts(const ggml_tensor * t, const std::set<int32_t> & requested, json & details) const {
        const auto * routing = t->src[2];
        const auto * weights = t->src[0];
        if (t->op != GGML_OP_MUL_MAT_ID || !routing || !weights || routing->type != GGML_TYPE_I32 ||
            routing->ne[0] != t->ne[1] || routing->ne[1] != t->ne[2] || t->ne[3] != 1 ||
            routing->ne[2] != 1 || routing->ne[3] != 1 || !routing->data ||
            routing->ne[0] < 1 || routing->ne[0] > 64 || routing->ne[1] < 1 || routing->ne[1] > 64 ||
            original_expert_count < 1 || original_expert_count > 1024)
            throw std::runtime_error("unsupported routed expert selection layout");
        std::vector<int32_t> local_to_original;
        if (opt.compact_path) {
            auto block = inferred_layer(t->name);
            if (!block.is_number_integer() && !block.is_number_unsigned()) throw std::runtime_error("missing compact expert block");
            const auto index = block.get<size_t>();
            if (index >= guard.allowed.size()) throw std::runtime_error("compact block outside original expert map");
            local_to_original.assign(guard.allowed[index].begin(), guard.allowed[index].end());
            if (local_to_original.size() != size_t(weights->ne[2])) throw std::runtime_error("compact matrices differ from expert map");
        }
        const size_t count = ggml_nelements(routing);
        std::vector<uint8_t> payload(count*sizeof(int32_t)), mask(count);
        if (read_logical_prefix(routing,payload.data(),count,sizeof(int32_t)) != count)
            throw std::runtime_error("incomplete live routing read");
        json originals=json::array(), matrix_ids=json::array();
        std::set<int32_t> reached;
        size_t matched=0;
        for (size_t i=0;i<count;i++) {
            auto id=read_scalar<int32_t>(payload.data()+i*sizeof(int32_t));
            if (id<0 || id>=weights->ne[2]) throw std::runtime_error("live matrix ID outside expert weights");
            const auto original=opt.compact_path ? local_to_original.at(id) : id;
            if (original<0 || original>=original_expert_count) throw std::runtime_error("live original expert ID outside model");
            originals.push_back(original); matrix_ids.push_back(id);
            mask[i]=requested.count(original)!=0;
            if (mask[i]) { reached.insert(original); ++matched; }
        }
        std::vector<int32_t> missing;
        for (auto id:requested) if (!reached.count(id)) missing.push_back(id);
        details={{"selector","original_expert_ids"},{"expert_ids",requested},{"unselected_expert_ids",missing},
                 {"routing_shape",{routing->ne[0],routing->ne[1]}},{"routing_original_ids",originals},
                 {"routing_matrix_ids",matrix_ids},{"routing_matrix_id_space",opt.compact_path ? "compact_local" : "original"},
                 {"matched_slots",matched},{"matched_elements",matched*size_t(t->ne[0])}};
        return mask;
    }
    json canonical_weight(const ggml_tensor * w) {
        if (!canonical_directory_loaded) {
            if (source_inventory.empty() || source_inventory.size()>8) throw std::runtime_error("canonical weight lookup supports <=8 recorded source files");
            for (const auto & source:source_inventory) {
                const fs::path path=source.at("path").get<std::string>();
                if (source_file_record(path)!=source) throw std::runtime_error("weight source changed since model loading");
                std::unique_ptr<gguf_context,decltype(&gguf_free)> header(gguf_init_from_file(path.c_str(),{true,nullptr}),gguf_free);
                if (!header || gguf_get_n_tensors(header.get())>4096 || gguf_get_data_offset(header.get())>64*1024*1024)
                    throw std::runtime_error("canonical weight directory exceeds bounded metadata lookup");
                canonical_header_bytes+=gguf_get_data_offset(header.get());
                for (int64_t i=0;i<gguf_get_n_tensors(header.get());++i) {
                    const auto * shape=gguf_get_tensor_ne(header.get(),i);
                    canonical_weights.emplace(gguf_get_tensor_name(header.get(),i),json{
                        {"source",source},{"offset",gguf_get_data_offset(header.get())+gguf_get_tensor_offset(header.get(),i)},
                        {"type",int(gguf_get_tensor_type(header.get(),i))},{"shape",{shape[0],shape[1],shape[2],shape[3]}}});
                }
            }
            canonical_directory_loaded=true;
        }
        auto found=canonical_weights.find(w->name);
        if (found==canonical_weights.end() || found->second.at("type")!=int(w->type) ||
                found->second.at("shape")!=json({w->ne[0],w->ne[1],w->ne[2],w->ne[3]}))
            throw std::runtime_error("repacked live matrix has no identical canonical GGUF tensor");
        if (source_file_record(found->second.at("source").at("path").get<std::string>())!=found->second.at("source"))
            throw std::runtime_error("canonical weight source changed since model loading");
        return found->second;
    }
    json inspect_weights(const ggml_tensor * t, const json & request, size_t revision) {
        const auto started=std::chrono::steady_clock::now();
        const auto integer=[](const json & value) {return value.is_number_integer() && (value.is_number_unsigned() || value.get<int64_t>()>=0);};
        if (!request.is_object()) throw std::runtime_error("weight inspection requires an object");
        const std::set<std::string> fields={"expected_pause","expected_epoch","expected_tensor_id","expert_id","token_row","row_start","row_count","column_start","column_count"};
        for (auto it=request.begin();it!=request.end();++it) if (!fields.count(it.key())) throw std::runtime_error("unknown weight inspection field");
        for (const auto & field:{"expected_pause","expected_epoch","expected_tensor_id","row_start","row_count","column_start","column_count"})
            if (!request.contains(field) || !integer(request.at(field))) throw std::runtime_error("weight inspection requires bounded integer fields");
        if (request.at("expected_pause").get<uint64_t>()!=pause_id-1 || request.at("expected_epoch").get<uint64_t>()!=epoch ||
                request.at("expected_tensor_id").get<uint64_t>()!=id(t)) throw std::runtime_error("stale weight inspection pause, epoch or tensor");
        const bool routed=t->op==GGML_OP_MUL_MAT_ID;
        const auto * w=t->src[0];const auto * x=t->src[1];
        if ((!routed && t->op!=GGML_OP_MUL_MAT) || !w || !x || !t->buffer || !t->data || !w->buffer || !w->data ||
                !x->buffer || !x->data || t->type!=GGML_TYPE_F32 || x->type!=GGML_TYPE_F32 ||
                t->nb[0]!=sizeof(float) || x->nb[0]!=sizeof(float) || w->ne[0]!=x->ne[0] ||
                w->ne[0]<1 || w->ne[0]>8192 || w->ne[1]<1 || w->ne[1]>2000000 || w->ne[1]!=t->ne[0] ||
                w->ne[3]!=1 || x->ne[3]!=1 || t->ne[3]!=1 || opt.moe_cache_bytes)
            throw std::runtime_error("inspect a live allocated MUL_MAT/MUL_MAT_ID with F32 input/output; cache slots require a separate verified map");
        if (ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
            throw std::runtime_error("the matrix operand is a computed activation, not a model weight buffer");
        const uint64_t rows=request.at("row_count").get<uint64_t>(),row=request.at("row_start").get<uint64_t>();
        const uint64_t columns=request.at("column_count").get<uint64_t>(),column=request.at("column_start").get<uint64_t>();
        if (!rows || rows>4 || row>=uint64_t(w->ne[1]) || rows>uint64_t(w->ne[1])-row ||
                !columns || columns>128 || column>=uint64_t(w->ne[0]) || columns>uint64_t(w->ne[0])-column)
            throw std::runtime_error("weight view supports <=4 rows and <=128 columns inside the matrix");
        const auto tokens=routed ? t->ne[2] : t->ne[1];
        if (tokens<1 || tokens>131072 || (!routed && (t->ne[2]!=1 || w->ne[2]!=1 || x->ne[2]!=1)))
            throw std::runtime_error("unsupported weight inspection token layout");
        uint64_t token=tokens-1;
        if (request.contains("token_row")) {
            if (!integer(request.at("token_row")) || request.at("token_row").get<uint64_t>()>=uint64_t(tokens))
                throw std::runtime_error("weight inspection token row is outside the tensor");
            token=request.at("token_row").get<uint64_t>();
        }
        if (request.contains("expert_id") && (!routed || !integer(request.at("expert_id")) ||
                request.at("expert_id").get<uint64_t>()>=uint64_t(original_expert_count)))
            throw std::runtime_error("weight inspection needs an original routed expert ID");
        const auto row_bytes=ggml_row_size(w->type,w->ne[0]);
        if (w->nb[0]!=ggml_type_size(w->type) || w->nb[1]<row_bytes || (!routed && x->ne[1]!=tokens) ||
                (routed && (x->ne[2]!=tokens || (x->ne[1]!=1 && x->ne[1]!=t->ne[1]))))
            throw std::runtime_error("unsupported live weight or input strides");
        const size_t route_bytes=routed ? ggml_nelements(t->src[2])*sizeof(int32_t) : 0;
        const bool cpu=std::string(ggml_backend_buffer_name(t->buffer))=="CPU";
        const bool cpu_reference=cpu && cpu_product_reference::supported(w->type);
        const size_t derived_bytes=cpu_reference && ggml_get_type_traits_cpu(w->type)->vec_dot_type!=GGML_TYPE_F32 ?
            cpu_product_reference::encoded_bytes(w->type,w->ne[0]) : 0;
        const size_t backend_required=route_bytes+rows*row_bytes+w->ne[0]*sizeof(float)+rows*sizeof(float);
        const size_t required=backend_required+derived_bytes;
        if (required>65536 || required>opt.max_tensor_bytes || required>opt.max_total_bytes-transferred_bytes)
            throw std::runtime_error("weight inspection exceeds its 64 KiB/read or remaining capture budget");
        json result={{"weight_name",w->name},{"weight_type",ggml_type_name(w->type)},
            {"weight_buffer_backend",ggml_backend_buffer_name(w->buffer)},{"input_buffer_backend",ggml_backend_buffer_name(x->buffer)},
            {"output_buffer_backend",ggml_backend_buffer_name(t->buffer)},
            {"weight_shape",{w->ne[0],w->ne[1],w->ne[2],w->ne[3]}},{"input_name",x->name},
            {"input_shape",{x->ne[0],x->ne[1],x->ne[2],x->ne[3]}},{"token_row",token},
            {"row_start",row},{"column_start",column},{"column_count",columns},
            {"quantization_block_elements",ggml_blck_size(w->type)},{"quantization_block_bytes",ggml_type_size(w->type)},
            {"activation_revision",revision},{"request_pause",pause_id-1},{"graph_epoch",epoch},{"tensor_id",id(t)}};
        int64_t slot=0,matrix=0;
        if (routed) {
            json routes;select_experts(t,{},routes);transferred_bytes+=route_bytes;
            result["routing_original_ids"]=json::array();result["routing_matrix_ids"]=json::array();
            for (int64_t i=0;i<t->ne[1];++i) {
                const auto index=token*t->ne[1]+i;
                result["routing_original_ids"].push_back(routes["routing_original_ids"][index]);
                result["routing_matrix_ids"].push_back(routes["routing_matrix_ids"][index]);
            }
            result["routing_matrix_id_space"]=routes["routing_matrix_id_space"];
            const int wanted=request.contains("expert_id") ? request.at("expert_id").get<int>() : result["routing_original_ids"][0].get<int>();
            slot=-1;
            for (int64_t i=0;i<t->ne[1];++i) if (result["routing_original_ids"][i]==wanted) slot=i;
            result["original_expert_id"]=wanted;
            if (slot<0) {result["status"]="not_routed";result["backend_bytes_read"]=route_bytes;return result;}
            matrix=result["routing_matrix_ids"][slot].get<int64_t>();
        }
        const auto * traits=ggml_get_type_traits(w->type);
        if (w->type!=GGML_TYPE_F32 && !traits->to_float) throw std::runtime_error("weight type has no bounded CPU decoder");
        // The pinned CPU_REPACK backend intentionally has no get_tensor callback.
        // Decode its unchanged canonical GGUF rows, never its private interleaving.
        const bool repacked=std::string(ggml_backend_buffer_name(w->buffer))=="CPU_REPACK";
        const auto headers_before=canonical_header_bytes;
        const auto canonical=repacked ? canonical_weight(w) : json(nullptr);
        std::ifstream canonical_input;
        if (repacked) canonical_input.open(canonical.at("source").at("path").get<std::string>(),std::ios::binary);
        const size_t input_offset=routed ? token*x->nb[2]+(x->ne[1]==1 ? 0 : slot*x->nb[1]) : token*x->nb[1];
        const size_t output_offset=(routed ? token*t->nb[2]+slot*t->nb[1] : token*t->nb[1])+row*sizeof(float);
        if (input_offset>ggml_nbytes(x) || w->ne[0]*sizeof(float)>ggml_nbytes(x)-input_offset ||
                output_offset>ggml_nbytes(t) || rows*sizeof(float)>ggml_nbytes(t)-output_offset)
            throw std::runtime_error("weight inspection input/output extends past the tensor");
        std::vector<float> input(w->ne[0]),output(rows),decoded(w->ne[0]);std::vector<uint8_t> raw(row_bytes);
        ggml_backend_tensor_get(x,input.data(),input_offset,input.size()*sizeof(float));transferred_bytes+=input.size()*sizeof(float);
        ggml_backend_tensor_get(t,output.data(),output_offset,output.size()*sizeof(float));transferred_bytes+=output.size()*sizeof(float);
        if (std::any_of(input.begin(),input.end(),[](float v){return !std::isfinite(v);})) throw std::runtime_error("nonfinite live weight input");
        const auto persist_operand=[&](const void * bytes,size_t size) {
            if (!raw_data) return json(nullptr);
            json storage={{"data_file",data_file},{"offset_bytes",persisted_bytes},{"bytes",size}};
            raw_data->write(static_cast<const char *>(bytes),size);
            if (!*raw_data) throw std::runtime_error("could not record complete weight inspection operands");
            persisted_bytes+=size;return storage;
        };
        const uint32_t endian_probe=1;
        result["data_byte_order"]=*reinterpret_cast<const uint8_t *>(&endian_probe) ? "little" : "big";
        result["input_storage"]=persist_operand(input.data(),input.size()*sizeof(float));
        result["operands_recorded"]=raw_data!=nullptr;
        result["input_values"]=std::vector<float>(input.begin()+column,input.begin()+column+columns);
        result["matrix_expert_id"]=routed ? json(matrix) : json(nullptr);result["expert_slot"]=routed ? json(slot) : json(nullptr);
        result["rows"]=json::array();
        std::unique_ptr<cpu_product_reference> numeric;
        result["cpu_reference"]={{"status",cpu ? "unsupported_weight_type" : "not_applicable_backend"}};
        if (cpu_reference) {
            numeric=std::make_unique<cpu_product_reference>(w->type,input);
            const auto storage=derived_bytes ? persist_operand(numeric->encoded.data(),derived_bytes) : result["input_storage"];
            transferred_bytes+=derived_bytes;
            result["cpu_reference"]={{"status","computed_reference"},{"input_type",ggml_type_name(numeric->input_type)},
                {"encoded_input_storage",storage},{"encoded_input_bytes",numeric->encoded.size()},
                {"effective_input_values",std::vector<float>(numeric->effective_input.begin()+column,numeric->effective_input.begin()+column+columns)},
                {"max_input_quantization_abs",numeric->max_input_error},{"is_captured_kernel_workspace",false},
                {"comparison_includes_activation_edit",revision>0},
                {"scope","Pinned CPU type-trait dot with input encoding recomputed from live F32. Optimized kernels may differ; compare the residual. Scalar products remain references, not causal attributions."}};
        }
        for (size_t r=0;r<rows;++r) {
            const size_t offset=matrix*w->nb[2]+(row+r)*w->nb[1];
            if (offset>ggml_nbytes(w) || row_bytes>ggml_nbytes(w)-offset) throw std::runtime_error("weight row is outside the live matrix");
            if (repacked) {
                const auto file_offset=canonical.at("offset").get<uint64_t>()+(matrix*w->ne[1]+row+r)*row_bytes;
                const auto file_bytes=canonical.at("source").at("size_bytes").get<uint64_t>();
                if (file_offset>file_bytes || row_bytes>file_bytes-file_offset) throw std::runtime_error("canonical weight row is outside the recorded file");
                canonical_input.seekg(file_offset);canonical_input.read(reinterpret_cast<char *>(raw.data()),row_bytes);
                if (!canonical_input) throw std::runtime_error("could not read complete canonical weight row");
            } else ggml_backend_tensor_get(w,raw.data(),offset,row_bytes);
            transferred_bytes+=row_bytes;
            const auto weight_storage=persist_operand(raw.data(),row_bytes);
            if (w->type==GGML_TYPE_F32) std::memcpy(decoded.data(),raw.data(),row_bytes);
            else traits->to_float(raw.data(),decoded.data(),w->ne[0]);
            double dot=0;std::vector<size_t> order(input.size());
            for (size_t i=0;i<input.size();++i) {
                if (!std::isfinite(decoded[i])) throw std::runtime_error("nonfinite decoded live weight");
                dot+=double(decoded[i])*input[i];order[i]=i;
            }
            if (!std::isfinite(output[r]) || !std::isfinite(dot)) throw std::runtime_error("nonfinite live weight product");
            std::partial_sort(order.begin(),order.begin()+std::min<size_t>(8,order.size()),order.end(),[&](size_t a,size_t b){
                return std::abs(double(decoded[a])*input[a])>std::abs(double(decoded[b])*input[b]);});
            json top=json::array();
            for (size_t i=0;i<std::min<size_t>(8,order.size());++i) {auto j=order[i];top.push_back({{"column",j},{"weight",decoded[j]},{"input",input[j]},{"product",double(decoded[j])*input[j]}});}
            result["rows"].push_back({{"output_channel",row+r},{"weight_storage",weight_storage},{"weights",std::vector<float>(decoded.begin()+column,decoded.begin()+column+columns)},
                {"observed_output",output[r]},{"decoded_f32_dot",dot},{"dot_minus_observed",dot-output[r]},{"top_input_contributions",top}});
            if (numeric) {
                double effective_dot=0;
                for (size_t i=0;i<input.size();++i) effective_dot+=double(decoded[i])*numeric->effective_input[i];
                const auto value=numeric->dot(raw.data());
                auto & info=result["rows"].back();
                info["cpu_vec_dot"]=value;info["cpu_dot_minus_observed"]=double(value)-output[r];
                info["effective_input_f32_dot"]=effective_dot;
                info["input_quantization_delta"]=effective_dot-dot;
                info["cpu_accumulation_delta"]=double(value)-effective_dot;
            }
        }
        if (repacked && source_file_record(canonical.at("source").at("path").get<std::string>())!=canonical.at("source"))
            throw std::runtime_error("canonical weight file changed during inspection");
        result["status"]="observed";result["backend_bytes_read"]=backend_required-(repacked ? rows*row_bytes : 0);
        result["derived_operand_bytes"]=derived_bytes;
        result["weight_read_source"]=repacked ? "canonical_gguf_for_repacked_buffer" : "live_backend";
        result["canonical_payload_bytes_read"]=repacked ? rows*row_bytes : 0;
        result["canonical_header_bytes_read"]=canonical_header_bytes-headers_before;
        result["budget_bytes_used"]=required;
        result["native_read_ms"]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
        if (raw_data) {raw_data->flush();if (!*raw_data) throw std::runtime_error("could not flush complete weight inspection operands");}
        result["scope"]="Live input/output and decoded weights without model reload or mutation. Repacked CPU weights use matching unchanged canonical GGUF rows and a cached metadata directory. The decoded-F32 dot is a reference; quantized kernels may quantize activations or accumulate differently. Ranked products are not causal proofs.";
        return result;
    }
    void pause_node(ggml_tensor * t, bool captured) {
        std::string edit_error;
        json edit_result=nullptr;
        json weight_view=nullptr;std::string weight_error;size_t revision=0;
        while (true) {
            json paused = {{"event", "debug_ready"}, {"pause_kind", "node"}, {"run_id", run_id},
                {"step", debug_step}, {"graph_epoch", epoch}, {"tensor_id", id(t)}, {"name", t->name},
                {"op", ggml_op_name(t->op)}, {"phase", phase}, {"position", position},
                {"channel_count", t->ne[0]},
                {"activation_revision", revision},
                {"expert_slots", t->op == GGML_OP_MUL_MAT_ID ? json(t->ne[1]) : json(nullptr)},
                {"original_expert_count", t->op == GGML_OP_MUL_MAT_ID ? json(original_expert_count) : json(nullptr)},
                {"edit_result",edit_result},
                {"weight_view",weight_view},{"weight_view_error",weight_error.empty() ? json(nullptr) : json(weight_error)},
                {"can_step", false}, {"can_resume", true}, {"editable", editable(t)},
                {"edit_error", edit_error.empty() ? json(nullptr) : json(edit_error)},
                {"tensor_event_index", captured ? json(events - 1) : json(nullptr)},
                {"event_cap_reached", events >= opt.max_events}, {"captured_bytes", transferred_bytes}};
            publish(paused);
            std::string command;
            if (!std::getline(std::cin, command) || command == "stop") throw std::runtime_error("debug stopped at node");
            if (command == "continue") return;
            if (command == "token") { skip_breakpoints = true; return; }
            if (command.rfind("inspect_weights ",0)==0) {
                weight_view=nullptr;weight_error.clear();
                try {
                    if (command.size()>16384) throw std::runtime_error("weight inspection command exceeds 16 KiB");
                    weight_view=inspect_weights(t,json::parse(command.substr(16)),revision);
                    write({{"event","debug_weight_view"},{"run_id",run_id},{"graph_epoch",epoch},{"tensor_id",id(t)},
                           {"step",debug_step},{"phase",phase},{"position",position},{"name",t->name},{"weight_view",weight_view}});
                } catch (const std::exception & ex) {weight_error=ex.what();}
                continue;
            }
            weight_view=nullptr;weight_error.clear();
            edit_error.clear();
            edit_result=nullptr;
            double factor = 0;
            int slot = -1;
            std::vector<float> changed;
            std::vector<uint8_t> channels;
            json selection=nullptr;
            try {
                bool by_id=command.rfind("scale_ids ",0)==0;
                const bool by_channel=command.rfind("scale_channels ",0)==0;
                if ((!by_id && !by_channel && command.rfind("scale ",0)!=0) || !editable(t))
                    throw std::runtime_error("node is not editable or command is invalid");
                std::set<int32_t> requested;
                json ranges=nullptr;
                if (by_channel) {
                    if (command.size()>16384) throw std::runtime_error("channel command exceeds 16 KiB");
                    const auto packet=json::parse(command.substr(15));
                    const std::set<std::string> fields={"factor","channel_ranges","expert_ids","expert_slot", "expected_pause","expected_epoch","expected_tensor_id"};
                    if (!packet.is_object()) throw std::runtime_error("channel command must be an object");
                    for (auto it=packet.begin();it!=packet.end();++it) if (!fields.count(it.key()))
                        throw std::runtime_error("unknown channel command field");
                    const auto unsigned_integer=[](const json & v) {return v.is_number_integer() && (v.is_number_unsigned() || v.get<int64_t>()>=0);};
                    for (const auto & key:{"expected_pause","expected_epoch","expected_tensor_id"})
                        if (!packet.contains(key) || !unsigned_integer(packet.at(key))) throw std::runtime_error("missing channel command identity");
                    if (packet.at("expected_pause").get<uint64_t>()!=pause_id-1 || packet.at("expected_epoch").get<uint64_t>()!=epoch ||
                            packet.at("expected_tensor_id").get<uint64_t>()!=id(t)) throw std::runtime_error("stale channel pause, graph epoch or tensor identity");
                    if (!packet.contains("factor") || !packet.at("factor").is_number()) throw std::runtime_error("invalid channel scale factor");
                    factor=packet.at("factor").get<double>();
                    ranges=packet.at("channel_ranges");
                    if (!ranges.is_array() || ranges.empty() || ranges.size()>32 || t->ne[0]<1 || t->ne[0]>1048576)
                        throw std::runtime_error("use 1..32 bounded channel intervals");
                    channels.resize(t->ne[0],0);
                    uint64_t previous=0;
                    for (const auto & range:ranges) {
                        if (!range.is_array() || range.size()!=2 || !unsigned_integer(range[0]) || !unsigned_integer(range[1]))
                            throw std::runtime_error("channel intervals require integer [start,stop)");
                        const auto start=range[0].get<uint64_t>(), end=range[1].get<uint64_t>();
                        if (start<previous || start>=end || end>uint64_t(t->ne[0])) throw std::runtime_error("channel intervals overlap or exceed output width");
                        std::fill(channels.begin()+start,channels.begin()+end,1);previous=end;
                    }
                    by_id=packet.contains("expert_ids");
                    if ((by_id || packet.contains("expert_slot")) && t->op!=GGML_OP_MUL_MAT_ID)
                        throw std::runtime_error("expert selection requires MUL_MAT_ID");
                    if (by_id) {
                        if (packet.contains("expert_slot") || original_expert_count<1 || original_expert_count>1024 ||
                                !packet.at("expert_ids").is_array() || packet.at("expert_ids").empty() || packet.at("expert_ids").size()>64)
                            throw std::runtime_error("use original expert IDs without a slot");
                        for (const auto & v:packet.at("expert_ids")) {
                            if (!unsigned_integer(v) || v.get<uint64_t>()>=uint64_t(original_expert_count) || !requested.insert(v.get<int32_t>()).second)
                                throw std::runtime_error("invalid or duplicate original expert ID");
                        }
                    } else if (packet.contains("expert_slot")) {
                        const auto & v=packet.at("expert_slot");
                        if (!unsigned_integer(v) || v.get<uint64_t>()>=uint64_t(t->ne[1])) throw std::runtime_error("invalid expert slot");
                        slot=v.get<int>();
                    }
                } else {
                    std::istringstream input(command.substr(by_id ? 10 : 6));
                    std::string text, value; input >> text;
                    while (input >> value) {
                        if (t->op != GGML_OP_MUL_MAT_ID) throw std::runtime_error("expert selection requires MUL_MAT_ID");
                        if (by_id) {
                            if (original_expert_count<1 || original_expert_count>1024) throw std::runtime_error("model has no bounded original expert IDs");
                            auto expert=static_cast<int32_t>(number(value,original_expert_count-1,"original expert ID"));
                            if (requested.size()>=64 || !requested.insert(expert).second) throw std::runtime_error("use 1..64 distinct original expert IDs");
                        } else {
                            if (slot>=0) throw std::runtime_error("supply only one expert slot");
                            slot=static_cast<int>(number(value,t->ne[1]-1,"expert slot"));
                        }
                    }
                    size_t used=0;factor=std::stod(text,&used);
                    if (used!=text.size()) throw std::runtime_error("invalid scale factor");
                }
                if (by_id && requested.empty()) throw std::runtime_error("supply 1..64 original expert IDs");
                if (!std::isfinite(factor) || std::abs(factor) > 1000000) {
                    throw std::runtime_error("invalid scale factor");
                }
                auto mask=by_id ? select_experts(t,requested,selection) : std::vector<uint8_t>();
                if (by_channel) {
                    if (selection.is_null()) selection={{"selector",slot<0 ? "all" : "slot"},
                        {"matched_slots",slot<0 ? ggml_nelements(t)/t->ne[0] : ggml_nelements(t)/(t->ne[0]*t->ne[1])}};
                    const size_t count=std::count(channels.begin(),channels.end(),1);
                    selection["channel_ranges"]=ranges;selection["channel_axis"]=0;selection["channel_count"]=t->ne[0];
                    selection["matched_channels_per_vector"]=count;selection["matched_elements"]=selection["matched_slots"].get<size_t>()*count;
                }
                if (by_id && selection["matched_elements"]==0) {
                    edit_result=selection;edit_result["status"]="not_selected";
                    write({{"event","debug_edit_skipped"},{"run_id",run_id},{"graph_epoch",epoch},{"tensor_id",id(t)},
                           {"step",debug_step},{"phase",phase},{"position",position},{"name",t->name},
                           {"pause_id",pause_id-1},{"factor",factor},{"selection",edit_result}});
                    continue;
                }
                changed.resize(ggml_nelements(t));
                ggml_backend_tensor_get(t, changed.data(), 0, ggml_nbytes(t));
                for (size_t i = 0; i < changed.size(); ++i) {
                    if (!channels.empty() && !channels[i%t->ne[0]]) continue;
                    if (by_id && !mask[i/t->ne[0]]) continue;
                    if (slot >= 0 && (i / t->ne[0]) % t->ne[1] != static_cast<size_t>(slot)) continue;
                    float & value = changed[i];
                    const double result = value * factor;
                    if (!std::isfinite(result) || std::abs(result) > std::numeric_limits<float>::max()) {
                        throw std::runtime_error("modification would produce nonfinite values");
                    }
                    value = static_cast<float>(result);
                }
            } catch (const std::exception & ex) {
                edit_error = ex.what();
                continue;
            }
            // Recording failures terminate this evaluation through the outer callback.
            // A session must not continue with an edit whose snapshots failed.
            const size_t before = events;
            capture(t);
            ggml_backend_tensor_set(t, changed.data(), 0, ggml_nbytes(t));
            ++revision;
            capture(t);
            edit_result=selection;
            if (edit_result.is_null()) edit_result={{"selector",slot<0 ? "all" : "slot"}};
            edit_result["status"]="applied";
            write({{"event", "debug_edit"}, {"run_id", run_id}, {"graph_epoch", epoch}, {"tensor_id", id(t)},
                {"step", debug_step}, {"phase", phase}, {"position", position}, {"submitted_tokens", token_count},
                {"pause_id", pause_id - 1}, {"action", "scale"}, {"factor", factor}, {"name", t->name},
                {"expert_slot", slot < 0 ? json(nullptr) : json(slot)},
                {"selection",edit_result},
                {"before_tensor_event_index", before}, {"after_tensor_event_index", before + 1}});
            captured = true;
        }
    }
    uint64_t id(const ggml_tensor * t) {
        auto found = ids.find(t);
        if (found != ids.end()) return found->second;
        const uint64_t value = ids.size() + 1;
        ids.emplace(t, value);
        return value;
    }
    bool matches(const ggml_tensor * t) const {
        return live_guard_match(t->name,opt.filters);
    }
    json metadata(const ggml_tensor * t) {
        json shape = json::array(), strides = json::array();
        for (int i = 0; i < GGML_MAX_DIMS; ++i) { shape.push_back(t->ne[i]); strides.push_back(t->nb[i]); }
        return {{"tensor_id", id(t)}, {"name", t->name}, {"op", ggml_op_name(t->op)}, {"op_description", ggml_op_desc(t)},
                {"dtype", ggml_type_name(t->type)}, {"shape", shape}, {"strides_bytes", strides},
                {"flags", t->flags}};
    }
    void capture(ggml_tensor * t) {
        json e = metadata(t);
        e["event"] = "tensor";
        if (route_trigger) {
            e["capture_timing"] = "after_router_before_local_index_or_expert_product";
            e["observation_trigger"] = metadata(route_trigger);
            e["observation_trigger_route_source_id"] = id(t);
        }
        e["run_id"] = run_id;
        e["event_index"] = events;
        e["graph_epoch"] = epoch;
        e["phase"] = phase;
        e["layer"] = inferred_layer(t->name);
        e["layer_source"] = "inferred_from_upstream_name";
        e["token_position_start"] = position;
        e["token_position_end_exclusive"] = position + token_count;
        e["decode_position"] = phase == "decode" ? json(position) : json(nullptr);
        e["position_scope"] = "submitted_batch; tensor axes are not mapped to tokens";
        e["sources"] = json::array();
        for (int i = 0; i < GGML_MAX_SRC; ++i) if (t->src[i]) {
            auto src = metadata(t->src[i]); src["source_index"] = i; e["sources"].push_back(src);
        }
        e["view_source_id"] = t->view_src ? json(id(t->view_src)) : json(nullptr);
        e["view_offset_bytes"] = t->view_offs;
        auto * buf = t->view_src ? t->view_src->buffer : t->buffer;
        e["buffer_backend"] = buf ? json(ggml_backend_buffer_name(buf)) : json(nullptr);
        const size_t total_elements = ggml_nelements(t);
        e["total_elements"] = total_elements;
        e["total_tensor_bytes"] = ggml_nbytes(t);
        e["samples"] = json::array();
        e["sample_count"] = 0;
        e["captured_bytes"] = 0;
        e["data_file"] = nullptr;
        e["data_offset_bytes"] = nullptr;
        e["capture_partial"] = true;
        e["sample_stats"] = {{"scope", "none"}, {"count", 0}};
        std::string reason;
        const size_t element_bytes = scalar_width(t->type);
        if (!opt.max_tensor_bytes) reason = "metadata_only_requested";
        else if (transferred_bytes >= opt.max_total_bytes) reason = "capture_budget_exhausted";
        else if (!element_bytes) reason = "unsupported_dtype";
        else if (!buf || !t->data) reason = "tensor_not_allocated";
        else if (!total_elements) reason = "empty_tensor";
        else {
            const size_t remaining = opt.max_total_bytes - transferred_bytes;
            const size_t requested = std::min(total_elements, std::min(opt.max_tensor_bytes, remaining) / element_bytes);
            if (!requested) reason = remaining < element_bytes ? "capture_budget_exhausted" : "byte_limit_smaller_than_one_element";
            else {
                buffer.resize(requested * element_bytes);
                const size_t count = read_logical_prefix(t, buffer.data(), requested, element_bytes);
                const size_t bytes = count * element_bytes;
                transferred_bytes += bytes;
                if (raw_data) {
                    raw_data->write(reinterpret_cast<const char *>(buffer.data()), static_cast<std::streamsize>(bytes));
                    // A visible JSON event must never reference bytes still in our buffer.
                    raw_data->flush();
                    if (!*raw_data) throw std::runtime_error("failed to write tensor sidecar");
                    e["data_file"] = data_file;
                    e["data_offset_bytes"] = persisted_bytes;
                    persisted_bytes += bytes;
                }
                const char * scope = count == total_elements ? "whole_tensor" :
                    ggml_is_contiguous(t) ? "contiguous_prefix" : "logical_prefix";
                e["capture_layout"] = "ggml_logical_axis_0_fastest";
                e["captured_bytes"] = bytes;
                e["capture_partial"] = count < total_elements;
                if (count < requested) reason = "strided_read_call_limit";
                else if (count < total_elements) reason = remaining < opt.max_tensor_bytes ? "total_byte_limit" : "tensor_byte_limit";
                if (t->type == GGML_TYPE_I32 || t->type == GGML_TYPE_I64) {
                    int64_t lo = std::numeric_limits<int64_t>::max(), hi = std::numeric_limits<int64_t>::min();
                    for (size_t i = 0; i < count; ++i) {
                        const auto * raw = buffer.data() + i * element_bytes;
                        const int64_t value = t->type == GGML_TYPE_I32 ? read_scalar<int32_t>(raw) : read_scalar<int64_t>(raw);
                        if (i < opt.samples) e["samples"].push_back(value);
                        lo = std::min(lo, value);
                        hi = std::max(hi, value);
                    }
                    e["sample_stats"] = {{"scope", scope}, {"count", count}, {"min", lo}, {"max", hi}};
                } else {
                    size_t finite = 0, nan = 0, inf = 0;
                    double mean = 0, m2 = 0, squared = 0;
                    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
                    for (size_t i = 0; i < count; ++i) {
                        const auto * raw = buffer.data() + i * element_bytes;
                        const float value = t->type == GGML_TYPE_F32 ? read_scalar<float>(raw) :
                            t->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(read_scalar<ggml_fp16_t>(raw)) :
                            ggml_bf16_to_fp32(read_scalar<ggml_bf16_t>(raw));
                        if (i < opt.samples) e["samples"].push_back(std::isfinite(value) ? json(value) : json(nullptr));
                        if (std::isnan(value)) { ++nan; continue; }
                        if (!std::isfinite(value)) { ++inf; continue; }
                        ++finite;
                        const double delta = value - mean;
                        mean += delta / static_cast<double>(finite);
                        m2 += delta * (value - mean);
                        squared += static_cast<double>(value) * value;
                        lo = std::min(lo, static_cast<double>(value)); hi = std::max(hi, static_cast<double>(value));
                    }
                    e["sample_stats"] = {{"scope", scope},
                        {"count", count}, {"finite_count", finite}, {"nan_count", nan}, {"infinity_count", inf},
                        {"min", finite ? json(lo) : json(nullptr)}, {"max", finite ? json(hi) : json(nullptr)},
                        {"mean", finite ? json(mean) : json(nullptr)},
                        {"stddev", finite ? json(std::sqrt(std::max(0.0, m2 / finite))) : json(nullptr)},
                        {"rms", finite ? json(std::sqrt(squared / finite)) : json(nullptr)}};
                }
                e["sample_count"] = e["samples"].size();
            }
        }
        e["omission_reason"] = reason.empty() ? json(nullptr) : json(reason);
        e["skip_reason"] = e["captured_bytes"] == 0 ? e["omission_reason"] : json(nullptr);
        if (!reason.empty()) ++omissions[reason];
        write(e);
        ++events;
    }
    [[noreturn]] void fail_guard(const char * message, ggml_tensor * trigger) noexcept {
        // Upstream callback false only exits its current split. An owned passive
        // worker must exit here to forbid later splits from using missing slots.
        try { write({{"event","error"},{"message",message},{"failure_stage","post_router_guard"},
            {"exit_code",86},{"before_unvalidated_expert_or_local_index",true},
            {"graph_epoch",epoch},{"phase",phase},{"trigger",metadata(trigger)},
            {"path_guard_checks",guard.checks},{"expert_nodes_authorized",router.expert_nodes_authorized},
            {"local_maps_authorized",router.local_maps_authorized}}); } catch (...) {}
        std::cerr << "post-router guard: " << message << std::endl;
        std::_Exit(86);
    }
    static bool callback(ggml_tensor * t, bool ask, void * opaque) noexcept {
        auto & self = *static_cast<tracer *>(opaque);
        try {
            if (ask) {
                if (!self.error.empty()) return false;
                if (self.opt.route_guard_mode == "post_router_live" && self.guard.active) {
                    const int block = self.guard.layer(t);
                    if (block >= 0) { self.router.enqueue(t,block); return false; }
                    if (self.router.terminal(t) >= 0) return true;
                    self.router.authorize(t);
                } else if (self.guard.layer(t) >= 0) return true;
                if (!self.enabled) return false;
                ++self.requests;
                const bool stop = self.breakpoint(t);
                if (!self.matches(t) && !stop) { ++self.filtered_requests; return false; }
                if (self.events >= self.opt.max_events) { ++self.capped_requests; return stop; }
                return true;
            }
            if (self.opt.route_guard_mode == "post_router_live" && self.guard.active) {
                const int block = self.router.completed(t);
                if (block >= 0) {
                    auto * ids = self.router.at(block).ids;
                    auto event = self.guard.check(ids,block);
                    self.router.checked(block);
                    event["graph_epoch"] = self.epoch; event["phase"] = self.phase;
                    event["check_timing"] = "after_router_before_local_index_or_expert_product";
                    event["original_ids"] = self.metadata(ids); event["router_terminal"] = self.metadata(t);
                    self.write(event);
                    if (self.enabled && self.matches(ids)) {
                        if (self.events < self.opt.max_events) {
                            self.route_trigger = t; self.capture(ids); self.route_trigger = nullptr;
                        } else ++self.router_captures_capped;
                    }
                }
            }
            const int guarded_layer = self.opt.route_guard_mode == "post_router_live" ? -1 : self.guard.layer(t);
            if (guarded_layer >= 0) {
                auto event = self.guard.check(t, guarded_layer);
                event["graph_epoch"] = self.epoch;
                event["phase"] = self.phase;
                self.write(event);
            }
            const bool captured = self.enabled && self.events < self.opt.max_events &&
                (self.matches(t) || self.breakpoint(t));
            if (captured) self.capture(t);
            if (self.enabled && self.breakpoint(t)) {
                if (t->op!=GGML_OP_MUL_MAT_ID) throw std::runtime_error("live breakpoint is not the verified expert product");
                self.pause_node(t,captured);
            }
            return true;
        } catch (const std::exception & ex) {
            if (self.opt.route_guard_mode == "post_router_live" && self.guard.active) self.fail_guard(ex.what(),t);
            self.error = ex.what(); return false;
        } catch (...) {
            if (self.opt.route_guard_mode == "post_router_live" && self.guard.active) self.fail_guard("unknown exception in guarded callback",t);
            self.error = "unknown exception in tensor callback"; return false;
        }
    }
};

struct backend_lifetime {
    backend_lifetime() { llama_backend_init(); }
    ~backend_lifetime() { llama_backend_free(); }
};

static std::string piece(const llama_vocab * vocab, llama_token token) {
    std::vector<char> text(128);
    int n = llama_token_to_piece(vocab, token, text.data(), text.size(), 0, true);
    if (n < 0) { text.resize(static_cast<size_t>(-n)); n = llama_token_to_piece(vocab, token, text.data(), text.size(), 0, true); }
    if (n < 0) throw std::runtime_error("token-to-piece failed");
    return {text.data(), static_cast<size_t>(n)};
}

static llama_token greedy_token(const float * logits, int vocab_size) {
    llama_token best = LLAMA_TOKEN_NULL;
    for (llama_token id = 0; id < vocab_size; ++id) {
        if (std::isfinite(logits[id]) && (best == LLAMA_TOKEN_NULL || logits[id] > logits[best])) best = id;
    }
    return best;
}

static json compare_logits(const float * baseline, const float * observed, int vocab_size) {
    double max_abs = 0, sum_abs = 0, sum_squares = 0;
    size_t finite_pairs = 0, different_finite_pairs = 0, matching_nonfinite_pairs = 0, nonfinite_mismatches = 0;
    for (int i = 0; i < vocab_size; ++i) {
        const double before = baseline[i], after = observed[i];
        if (!std::isfinite(before) || !std::isfinite(after)) {
            if (before == after || (std::isnan(before) && std::isnan(after))) ++matching_nonfinite_pairs;
            else ++nonfinite_mismatches;
            continue;
        }
        ++finite_pairs;
        const double delta = std::abs(before - after);
        if (delta > 0) ++different_finite_pairs;
        max_abs = std::max(max_abs, delta);
        sum_abs += delta;
        sum_squares += delta * delta;
    }
    const auto baseline_best = greedy_token(baseline, vocab_size);
    const auto observed_best = greedy_token(observed, vocab_size);
    return {{"vocab_size", vocab_size},
        {"baseline_argmax_token_id", baseline_best == LLAMA_TOKEN_NULL ? json(nullptr) : json(baseline_best)},
        {"observed_argmax_token_id", observed_best == LLAMA_TOKEN_NULL ? json(nullptr) : json(observed_best)},
        {"finite_pairs", finite_pairs}, {"different_finite_pairs", different_finite_pairs},
        {"matching_nonfinite_pairs", matching_nonfinite_pairs}, {"nonfinite_mismatches", nonfinite_mismatches},
        {"max_absolute_difference", finite_pairs ? json(max_abs) : json(nullptr)},
        {"mean_absolute_difference", finite_pairs ? json(sum_abs / finite_pairs) : json(nullptr)},
        {"rmse", finite_pairs ? json(std::sqrt(sum_squares / finite_pairs)) : json(nullptr)}};
}

struct evaluation_timing {
    double prefill_seconds = 0, decode_seconds = 0;
    size_t prefill_tokens = 0, decode_tokens = 0;

    json metrics(bool tracing) const {
        return {{"tracing", tracing}, {"prefill_seconds", prefill_seconds}, {"decode_seconds", decode_seconds},
            {"prefill_tokens", prefill_tokens}, {"decode_tokens", decode_tokens}};
    }
};

static json peak_rss_bytes() {
#if defined(__APPLE__) || defined(__linux__)
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        return static_cast<uint64_t>(usage.ru_maxrss)
#if defined(__linux__)
            * 1024
#endif
            ;
    }
#endif
    return nullptr;
}

static json model_metadata(const llama_model * model, const char * key) {
    const int size = llama_model_meta_val_str(model, key, nullptr, 0);
    if (size < 0) return nullptr;
    std::vector<char> bytes(static_cast<size_t>(size) + 1);
    if (llama_model_meta_val_str(model, key, bytes.data(), bytes.size()) != size) {
        throw std::runtime_error(std::string("could not read model metadata: ") + key);
    }
    return std::string(bytes.data(), size);
}

static std::vector<fs::path> model_parts(const options & o, const llama_model * model) {
    const auto count = model_metadata(model, "split.count");
    if (count.is_null()) return {fs::absolute(o.model)};
    const int total = number(count.get<std::string>(), 65535, "split.count");
    if (total <= 1) return {fs::absolute(o.model)};
    std::vector<char> prefix(o.model.size() + 64), path(prefix.size());
    if (!llama_split_prefix(prefix.data(), prefix.size(), o.model.c_str(), 0, total)) {
        throw std::runtime_error("could not determine model shard names");
    }
    std::vector<fs::path> parts;
    for (int index = 0; index < total; ++index) {
        const int length = llama_split_path(path.data(), path.size(), prefix.data(), index, total);
        if (length <= 0 || static_cast<size_t>(length) >= path.size()) throw std::runtime_error("invalid model shard name");
        parts.push_back(fs::absolute(path.data()));
    }
    return parts;
}

static json source_file_record(const fs::path & path) {
    json source = {{"path", path.string()}, {"size_bytes", fs::file_size(path)}};
#if defined(__APPLE__) || defined(__linux__)
    struct stat file {};
    if (stat(path.c_str(), &file) != 0) throw std::runtime_error("could not stat " + path.string());
#if defined(__APPLE__)
    const auto modified = file.st_mtimespec;
    const auto changed = file.st_ctimespec;
#else
    const auto modified = file.st_mtim;
    const auto changed = file.st_ctim;
#endif
    source["stat"] = {{"device", file.st_dev}, {"inode", file.st_ino},
        {"mtime_ns", static_cast<int64_t>(modified.tv_sec) * 1000000000 + modified.tv_nsec},
        {"ctime_ns", static_cast<int64_t>(changed.tv_sec) * 1000000000 + changed.tv_nsec}};
#endif
    return source;
}

static int run(options o) {
    if (!fs::is_regular_file(o.model)) throw std::runtime_error("model is not a regular file");
    if (!o.gate_key.empty() && (o.compact_path || o.moe_cache_bytes || o.host_experts || !o.adapters.empty()))
        throw std::runtime_error("gate-key execution requires one full original base without other adapters, cache or host overrides");
    const bool save_data = o.save_tensor_data && o.max_tensor_bytes > 0 && o.max_total_bytes > 0;
    const fs::path data_path = o.output + ".data.bin";
    const fs::path logits_path = o.output + ".logits.bin";
    std::vector<fs::path> shards{fs::absolute(o.model)};
    const auto check_output = [&](const fs::path & path) {
        if (fs::is_symlink(fs::symlink_status(path)) && !fs::exists(path)) {
            throw std::runtime_error("output symlink has no target: " + path.string());
        }
        if (!fs::exists(path)) return;
        for (const auto & shard : shards) {
            if (fs::equivalent(shard, path)) throw std::runtime_error("output must never overwrite the model or any shard");
        }
        for (const auto & adapter : o.adapters) {
            if (fs::exists(adapter) && fs::equivalent(adapter, path)) throw std::runtime_error("output must never overwrite an adapter");
        }
        if (!o.gate_key.empty() && fs::equivalent(o.gate_key, path))
            throw std::runtime_error("output must never overwrite a gate-key adapter");
        if (!o.overwrite) throw std::runtime_error("output already exists; choose a new file or --overwrite: " + path.string());
    };
    std::vector<fs::path> destinations;
    if (o.output != "-") destinations.emplace_back(o.output);
    if (save_data) destinations.push_back(data_path);
    if (o.save_logits) destinations.push_back(logits_path);
    for (size_t i = 0; i < destinations.size(); ++i) {
        check_output(destinations[i]);
        if (!fs::exists(destinations[i])) continue;
        for (size_t j = 0; j < i; ++j) {
            if (fs::exists(destinations[j]) && fs::equivalent(destinations[i], destinations[j])) {
                throw std::runtime_error("trace and sidecars must be different files");
            }
        }
    }
    backend_lifetime backend;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = o.n_gpu_layers;
    const llama_model_tensor_buft_override expert_buffers[] = {
        {"\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr},
    };
    if (o.host_experts) mp.tensor_buft_overrides = expert_buffers;
    const auto load_start = std::chrono::steady_clock::now();
    if (o.compact_path && o.moe_cache_bytes) throw std::runtime_error("compact paths do not support the original-ID MoE cache");
    std::string gate_key_activation;
    const auto gate_source = source_file_record(fs::absolute(o.model));
    const auto gate_adapter_source = o.gate_key.empty() ? json(nullptr) : source_file_record(fs::absolute(o.gate_key));
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(o.compact_path ?
        load_compact_path_model(o.model.c_str(), mp) : !o.gate_key.empty() ?
        load_gate_key_model(o.model.c_str(), mp, o.gate_key.c_str(), gate_source.dump().c_str(), gate_key_activation) :
        llama_model_load_from_file(o.model.c_str(), mp), llama_model_free);
    const double load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_start).count();
    if (!model) throw std::runtime_error("llama.cpp could not load the GGUF");
    json adapter_files = json::array();
    if (!o.gate_key.empty()) {
        if (gate_source != source_file_record(fs::absolute(o.model)) ||
                gate_adapter_source != source_file_record(fs::absolute(o.gate_key)))
            throw std::runtime_error("gate-key source changed during model loading");
        adapter_files.push_back(gate_adapter_source);
    }
    std::vector<llama_adapter_lora *> adapters;
    std::vector<float> adapter_scales;
    const auto adapter_load_started = std::chrono::steady_clock::now();
    for (const auto & path : o.adapters) {
        const auto source = source_file_record(fs::absolute(path));
        if (o.compact_path) {
            // The compact graph passes local matrix IDs to build_lora_mm_id.
            // An original-layout 3-D adapter would index a different expert
            // silently: the upstream LoRA loader does not validate axis 2.
            std::unique_ptr<gguf_context,decltype(&gguf_free)> header(
                gguf_init_from_file(path.c_str(),{true,nullptr}),gguf_free);
            if (!header || gguf_get_n_tensors(header.get())>4096)
                throw std::runtime_error("invalid compact adapter directory");
            for (int64_t i=0;i<gguf_get_n_tensors(header.get());i++) {
                const std::string name=gguf_get_tensor_name(header.get(),i);
                if (name.find(".ffn_")!=std::string::npos && name.find("_exps.weight.lora_")!=std::string::npos)
                    throw std::runtime_error("expert LoRA requires an explicit compact-ID remap; original-layout adapters are unsupported on compact paths");
            }
        }
        auto * adapter = llama_adapter_lora_init(model.get(), path.c_str());
        if (!adapter) throw std::runtime_error("could not load LoRA adapter: " + path);
        // The model owns its registered adapters and frees them after all contexts.
        adapters.push_back(adapter);
        adapter_scales.push_back(1.0f);
        adapter_files.push_back(source);
    }
    const double adapter_load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - adapter_load_started).count();
    if (o.host_experts && llama_model_n_expert(model.get()) < 1) {
        throw std::runtime_error("host expert placement requires a MoE model");
    }
    shards = model_parts(o, model.get());
    json files = json::array();
    for (const auto & path : shards) files.push_back(source_file_record(path));
    for (const auto & dest : destinations) check_output(dest);
    if (llama_model_has_encoder(model.get()) || !llama_model_has_decoder(model.get())) throw std::runtime_error("this first tracer supports decoder-only text models");
    const auto * vocab = llama_model_get_vocab(model.get());
    const int required = llama_tokenize(vocab, o.prompt.data(), o.prompt.size(), nullptr, 0, true, true);
    if (required == std::numeric_limits<int32_t>::min()) throw std::runtime_error("tokenizer length overflow");
    std::vector<llama_token> tokens(static_cast<size_t>(required < 0 ? -required : required));
    const int nt = llama_tokenize(vocab, o.prompt.data(), o.prompt.size(), tokens.data(), tokens.size(), true, true);
    if (nt <= 0) throw std::runtime_error("prompt produced no tokens or tokenization failed");
    tokens.resize(nt);
    if (o.replay_text_given) {
        const int required = llama_tokenize(vocab, o.replay_text.data(), o.replay_text.size(), nullptr, 0, false, false);
        if (required == std::numeric_limits<int32_t>::min()) throw std::runtime_error("completion tokenizer overflow");
        o.replay_tokens.resize(static_cast<size_t>(required < 0 ? -required : required));
        const int count = llama_tokenize(vocab, o.replay_text.data(), o.replay_text.size(), o.replay_tokens.data(), o.replay_tokens.size(), false, false);
        if (count <= 0) throw std::runtime_error("completion produced no tokens");
        o.replay_tokens.resize(count);
    }
    const bool replay = !o.replay_tokens.empty();
    if (static_cast<size_t>(nt) + o.n_predict + o.replay_tokens.size() > static_cast<size_t>(o.n_ctx)) {
        throw std::runtime_error("prompt plus requested generation or replay exceeds --ctx-size");
    }
    const int vocab_size = llama_vocab_n_tokens(vocab);
    if (vocab_size <= 0) throw std::runtime_error("model has no vocabulary");
    for (auto token : o.replay_tokens) {
        if (token >= vocab_size) throw std::runtime_error("replay token is outside the model vocabulary: " + std::to_string(token));
    }
    const size_t comparison_rows = o.replay_tokens.size() + 1;
    if (o.compare_prefill_logits && comparison_rows > max_replay_logit_bytes / sizeof(float) / vocab_size) {
        throw std::runtime_error("baseline logits for replay exceed 64 MiB; use fewer replay tokens");
    }
    const size_t saved_rows = replay ? comparison_rows : o.interactive ? o.n_predict + 1 : std::max(1, o.n_predict);
    if (o.save_logits && saved_rows > max_replay_logit_bytes / sizeof(float) / vocab_size) {
        throw std::runtime_error("saved logits exceed 64 MiB; use a shorter decode");
    }
    std::ofstream file;
    if (o.output != "-") { file.open(o.output, std::ios::out | std::ios::trunc); if (!file) throw std::runtime_error("cannot open output"); }
    std::ofstream data;
    if (save_data) { data.open(data_path, std::ios::out | std::ios::binary | std::ios::trunc); if (!data) throw std::runtime_error("cannot open tensor sidecar"); }
    std::ofstream logits_data;
    if (o.save_logits) {
        logits_data.open(logits_path, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!logits_data) throw std::runtime_error("cannot open logits sidecar");
    }
    std::ostream & out = o.output == "-" ? std::cout : file;
    tracer trace(o, out, save_data ? &data : nullptr, save_data ? data_path.filename().string() : "");
    trace.source_inventory=files;
    for (const auto & source:adapter_files) trace.source_inventory.push_back(source);
    trace.original_expert_count=llama_model_n_expert(model.get());
    const auto path_schema = model_metadata(model.get(), "debugger.path.schema");
    if (o.audit_routing && !path_schema.is_null()) throw std::runtime_error("route auditing is a control for original models; path models already require it");
    if (!path_schema.is_null()) {
        if (path_schema != "1" || model_metadata(model.get(), "debugger.path.runtime") != (o.compact_path ? "compact" : "guarded-v1") ||
            model_metadata(model.get(), "general.architecture") != "qwen2moe")
            throw std::runtime_error("unsupported materialized path model");
        if (o.compare_prefill_logits) throw std::runtime_error("path models require independent comparisons; use --no-replay-compare");
        const int experts = std::stoi(model_metadata(model.get(), "qwen2moe.expert_count").get<std::string>());
        const int slots = std::stoi(model_metadata(model.get(), "qwen2moe.expert_used_count").get<std::string>());
        trace.guard.configure(json::parse(model_metadata(model.get(), "debugger.path.experts").get<std::string>()),
                              llama_model_n_layer(model.get()), experts, slots);
    }
    if (o.audit_routing) {
        if (o.compare_prefill_logits) throw std::runtime_error("route audits require independent comparisons; use --no-replay-compare");
        if (model_metadata(model.get(), "general.architecture") != "qwen2moe") throw std::runtime_error("route auditing currently supports Qwen2MoE only");
        const int experts = llama_model_n_expert(model.get());
        const int slots = std::stoi(model_metadata(model.get(), "qwen2moe.expert_used_count").get<std::string>());
        json ids = json::array();
        for (int i = 0; i < experts; ++i) ids.push_back(i);
        json mapping = json::array();
        for (int i = 0; i < llama_model_n_layer(model.get()); ++i) mapping.push_back(ids);
        trace.guard.configure(mapping, llama_model_n_layer(model.get()), experts, slots);
    }
    if (o.require_path_guard && !trace.guard.enabled) throw std::runtime_error("model has no required path coverage guard");
    for (const auto & name:o.breakpoints) if (std::stoi(name.substr(name.rfind('-')+1))>=llama_model_n_layer(model.get()))
        throw std::runtime_error("live breakpoint block outside model");
    for (const auto & name:o.filters) if (live_guard_product(name) && std::stoi(name.substr(name.rfind('-')+1))>=llama_model_n_layer(model.get()))
        throw std::runtime_error("live filter block outside model");
    if (o.route_guard_mode == "post_router_live") {
        if (model_metadata(model.get(), "general.architecture") != "qwen2moe")
            throw std::runtime_error("post-router mode currently requires Qwen2MoE");
        std::unique_ptr<gguf_context,decltype(&gguf_free)> header(gguf_init_from_file(o.model.c_str(),{true,nullptr}),gguf_free);
        if (!header) throw std::runtime_error("cannot read exact expert scale metadata");
        const auto key = gguf_find_key(header.get(),"qwen2moe.expert_weights_scale");
        if (key >= 0 && gguf_get_kv_type(header.get(),key) != GGUF_TYPE_FLOAT32)
            throw std::runtime_error("expert scale must be exact FLOAT32 metadata");
        if (key >= 0) trace.router_declared_scale = gguf_get_val_f32(header.get(),key);
        // Qwen2MoE's pinned loader ignores expert_weights_scale metadata. The
        // graph uses runtime hparams; metadata is retained only as evidence.
        trace.router.configure(llama_model_n_layer(model.get()),model->hparams.expert_weights_scale,o.compact_path);
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = o.n_ctx;
    cp.n_batch = cp.n_ubatch = std::min(64, o.n_ctx);
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = o.threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    // CPU mode means both weights and operations stay on CPU.
    cp.offload_kqv = cp.op_offload = o.n_gpu_layers > 0;
    cp.moe_cache_size = o.moe_cache_bytes;
    const auto make_context = [&](bool observe) {
        auto params = cp;
        params.cb_eval = observe || trace.guard.enabled ? tracer::callback : nullptr;
        params.cb_eval_user_data = observe || trace.guard.enabled ? &trace : nullptr;
        std::unique_ptr<llama_context, decltype(&llama_free)> context(llama_init_from_model(model.get(), params), llama_free);
        if (!context) throw std::runtime_error("could not initialize model context");
        if (!adapters.empty() && llama_set_adapters_lora(context.get(), adapters.data(), adapters.size(), adapter_scales.data()) != 0)
            throw std::runtime_error("could not attach LoRA weight adapters");
        return context;
    };
    const auto make_batch = [](llama_context * context) {
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(context), llama_batch_ext_free);
        if (!batch) throw std::runtime_error("could not initialize batch");
        return batch;
    };
    const auto evaluate = [&](llama_context * context, llama_batch_ext * batch, const llama_token * input,
                              int count, int position, bool is_prefill, evaluation_timing & timing) {
        if (trace.enabled || trace.guard.enabled) {
            ++trace.epoch;
            trace.ids.clear();
            trace.phase = is_prefill ? "prefill" : "decode";
            trace.position = position;
            trace.token_count = count;
        }
        llama_batch_ext_clear(batch);
        for (int i = 0; i < count; ++i) {
            const int idx = llama_batch_ext_add_token(batch, 0, input[i]);
            const llama_pos pos = position + i;
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) throw std::runtime_error("could not add batch token");
        }
        if (!llama_batch_ext_set_output_logits(batch, count - 1, true)) throw std::runtime_error("could not request logits");
        const auto started = std::chrono::steady_clock::now();
        trace.guard.begin();
        if (trace.guard.enabled && o.route_guard_mode == "post_router_live") trace.router.begin();
        const int rc = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch);
        llama_synchronize(context);
        trace.guard.active = false;
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (is_prefill) {
            timing.prefill_seconds += seconds;
            timing.prefill_tokens += count;
        } else {
            timing.decode_seconds += seconds;
            timing.decode_tokens += count;
        }
        if (!trace.error.empty()) throw std::runtime_error(trace.error);
        if (rc) throw std::runtime_error("llama_process failed with code " + std::to_string(rc));
        trace.guard.finish();
        if (trace.guard.enabled && o.route_guard_mode == "post_router_live") trace.router.finish();
    };
    const auto prefill = [&](llama_context * context, llama_batch_ext * batch, evaluation_timing & timing) {
        for (int begin = 0; begin < nt;) {
            const int count = std::min(static_cast<int>(llama_n_batch(context)), nt - begin);
            evaluate(context, batch, tokens.data() + begin, count, begin, true, timing);
            begin += count;
        }
    };
    const auto get_logits = [](llama_context * context) {
        const float * logits = llama_get_logits_ith(context, -1);
        if (!logits) throw std::runtime_error("no output logits");
        return logits;
    };
    std::vector<float> baseline_logits;
    evaluation_timing baseline_timing, timing;
    if (o.compare_prefill_logits) {
        // Release the baseline context and its KV cache before opening the observed context.
        baseline_logits.resize(comparison_rows * vocab_size);
        auto baseline = make_context(false);
        auto batch = make_batch(baseline.get());
        prefill(baseline.get(), batch.get(), baseline_timing);
        std::copy_n(get_logits(baseline.get()), vocab_size, baseline_logits.data());
        for (size_t step = 0; step < o.replay_tokens.size(); ++step) {
            evaluate(baseline.get(), batch.get(), &o.replay_tokens[step], 1, nt + step, false, baseline_timing);
            std::copy_n(get_logits(baseline.get()), vocab_size, baseline_logits.data() + (step + 1) * vocab_size);
        }
    }
    auto ctx = make_context(!o.no_trace);
    auto batch = make_batch(ctx.get());
    json devices = json::array();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) devices.push_back(ggml_backend_dev_name(ggml_backend_dev_get(i)));
    const uint16_t byte_order_probe = 1;
    const char * byte_order = *reinterpret_cast<const uint8_t *>(&byte_order_probe) ? "little" : "big";
    const char * chat_template = llama_model_chat_template(model.get(), nullptr);
    trace.write({{"event", "run"}, {"schema_version", 1}, {"run_id", trace.run_id}, {"model", fs::absolute(o.model).string()},
        {"source_file", fs::absolute(o.model).string()}, {"source_file_size_bytes", fs::file_size(o.model)},
        {"source_files", files}, {"tracing_enabled", !o.no_trace}, {"moe_cache_bytes_requested", o.moe_cache_bytes},
        {"adapter_files", adapter_files}, {"eos_token_id", llama_vocab_eos(vocab)}, {"eot_token_id", llama_vocab_eot(vocab)},
        {"gate_key_execution", !o.gate_key.empty()}, {"gate_key_activation", gate_key_activation},
        {"path_guard_enabled", trace.guard.enabled},
        {"route_guard_mode",o.route_guard_mode},
        {"breakpoint_match","exact_ffn_product_name"},{"filter_match","exact_ffn_product_or_original_route_prefix"},
        {"route_guard_timing",trace.guard.enabled ? (o.route_guard_mode == "post_router_live" ? "after_router_before_local_index_or_expert_product" : "at_topk_view") : "disabled"},
        {"route_guard_exact_scale",trace.router.scale},
        {"route_guard_declared_scale",trace.router_declared_scale},
        {"route_audit_enabled", o.audit_routing},
        {"compact_path_execution", o.compact_path}, {"source_architecture", o.compact_path ? "qwen2moe_path" : model_metadata(model.get(), "general.architecture")},
        {"interactive", o.interactive}, {"stop_at_eog", o.stop_at_eog},
        {"breakpoints", o.breakpoints},
        {"host_experts_requested", o.host_experts},
        {"model_load_mode_requested", static_cast<int>(mp.load_mode)}, {"model_lazy_mode_requested", static_cast<int>(mp.lazy_mode)},
        {"architecture", model_metadata(model.get(), "general.architecture")},
        {"tokenizer", {{"model", model_metadata(model.get(), "tokenizer.ggml.model")},
            {"pre", model_metadata(model.get(), "tokenizer.ggml.pre")}, {"vocab_size", vocab_size},
            {"add_special", true}, {"parse_special", true}}},
        {"chat_template", chat_template ? json(chat_template) : json(nullptr)},
        {"model_parameter_bytes", llama_model_size(model.get())}, {"llama_commit", GGUF_DEBUGGER_LLAMA_COMMIT},
        {"ggml_commit", ggml_commit()}, {"ggml_version", ggml_version()}, {"available_backend_devices", devices},
        {"gpu_layers_requested", o.n_gpu_layers}, {"backend_selection", o.n_gpu_layers ? "offload_requested; see tensor.buffer_backend and runtime logs" : "CPU"},
        {"ctx_size", llama_n_ctx(ctx.get())}, {"batch_size", llama_n_batch(ctx.get())}, {"threads", o.threads},
        {"prompt_token_count", nt}, {"prompt_token_ids", tokens}, {"n_predict", o.n_predict},
        {"sampling", replay ? "fixed_tokens" : "greedy_argmax"}, {"chat_template_applied", false}, {"filters", o.filters},
        {"replay_token_ids", o.replay_tokens}, {"ubatch_size", llama_n_ubatch(ctx.get())},
        {"compare_prefill_logits", o.compare_prefill_logits},
        {"max_events", o.max_events}, {"max_tensor_bytes", o.max_tensor_bytes}, {"max_samples", o.samples},
        {"max_total_bytes", o.max_total_bytes}, {"save_tensor_data", save_data},
        {"data_file", save_data ? json(data_path.filename().string()) : json(nullptr)},
        {"logits_file", o.save_logits ? json(logits_path.filename().string()) : json(nullptr)},
        {"data_file_resolution", "relative to the JSONL file directory"},
        {"tensor_data_byte_order", byte_order},
        {"capture_partial", !o.no_trace}, {"numeric_capture_dtypes", {"f32", "f16", "bf16", "i32", "i64"}},
        {"flash_attention", "disabled"}, {"full_model_execution", true},
        {"limitations", {"graph nodes, not every scalar operation", "fused operation internals are not traced", "prefix statistics may not represent a whole tensor", "some nodes contain only requested output-token rows", "callback synchronization, copies and flushes add overhead", "layer inferred from names", "no guarantee of cross-backend bitwise determinism"}}});
    trace.enabled = !o.no_trace;
    const auto started = std::chrono::steady_clock::now();
    int generated = 0;
    size_t logits_bytes = 0;
    const auto save_row = [&](int position, const char * phase, json input) {
        if (!o.save_logits) return;
        const size_t bytes = static_cast<size_t>(vocab_size) * sizeof(float);
        const float * row = get_logits(ctx.get());
        logits_data.write(reinterpret_cast<const char *>(row), bytes);
        logits_data.flush();
        if (!logits_data) throw std::runtime_error("failed to write logits sidecar");
        trace.write({{"event", "logits"}, {"phase", phase}, {"input_position", position},
            {"input_token_id", input}, {"offset_bytes", logits_bytes}, {"vocab_size", vocab_size}});
        logits_bytes += bytes;
    };
    std::string stop_reason = replay ? "replay_complete" : "token_limit";
    try {
        prefill(ctx.get(), batch.get(), timing);
        save_row(nt - 1, "prefill", tokens.back());
        if (o.compare_prefill_logits) {
            auto comparison = compare_logits(baseline_logits.data(), get_logits(ctx.get()), vocab_size);
            comparison["event"] = "prefill_logits_comparison";
            comparison["input_position"] = nt - 1;
            trace.write(comparison);
        }
        for (size_t step = 0; step < o.replay_tokens.size(); ++step) {
            const int position = nt + step;
            evaluate(ctx.get(), batch.get(), &o.replay_tokens[step], 1, position, false, timing);
            save_row(position, "decode", o.replay_tokens[step]);
            if (!o.compare_prefill_logits) continue;
            const float * baseline = baseline_logits.data() + (step + 1) * vocab_size;
            auto comparison = compare_logits(baseline, get_logits(ctx.get()), vocab_size);
            comparison["event"] = "decode_logits_comparison";
            comparison["decode_step"] = step;
            comparison["input_position"] = position;
            comparison["input_token_id"] = o.replay_tokens[step];
            trace.write(comparison);
        }
        if (o.interactive) {
            int position = nt;
            stop_reason = "step_limit";
            for (int step = 0; step <= o.n_predict; ++step) {
                const float * logits = get_logits(ctx.get());
                std::vector<llama_token> ranked;
                for (llama_token id = 0; id < vocab_size; ++id) if (std::isfinite(logits[id])) ranked.push_back(id);
                const size_t count = std::min<size_t>(5, ranked.size());
                std::partial_sort(ranked.begin(), ranked.begin() + count, ranked.end(),
                    [&](llama_token a, llama_token b) { return logits[a] == logits[b] ? a < b : logits[a] > logits[b]; });
                json top = json::array();
                for (size_t i = 0; i < count; ++i) {
                    const auto id = ranked[i];
                    top.push_back({{"token_id", id}, {"piece", piece(vocab, id)}, {"logit", logits[id]},
                        {"is_eog", llama_vocab_is_eog(vocab, id)}});
                }
                json paused = {{"event", "debug_ready"}, {"run_id", trace.run_id}, {"step", step},
                    {"pause_kind", "token"}, {"can_resume", false},
                    {"graph_epoch", trace.epoch}, {"next_position", position}, {"top_tokens", top},
                    {"tensor_events", trace.events}, {"captured_bytes", trace.transferred_bytes},
                    {"event_cap_reached", trace.events >= o.max_events},
                    {"byte_cap_reached", trace.transferred_bytes >= o.max_total_bytes},
                    {"can_step", step < o.n_predict && position < static_cast<int>(llama_n_ctx(ctx.get()))}};
                trace.publish(paused);
                if (!paused["can_step"].get<bool>()) break;
                std::string command;
                if (!std::getline(std::cin, command) || command == "stop") { stop_reason = "debug_stopped"; break; }
                const llama_token next = command == "next" ? greedy_token(logits, vocab_size) :
                    static_cast<llama_token>(number(command, vocab_size - 1, "debug token"));
                if (next == LLAMA_TOKEN_NULL) throw std::runtime_error("no finite logits");
                const bool eog = llama_vocab_is_eog(vocab, next);
                const auto text = piece(vocab, next);
                std::vector<unsigned int> bytes;
                for (unsigned char byte : text) bytes.push_back(byte);
                trace.write({{"event", "token"}, {"phase", "generation"}, {"position", position},
                    {"token_id", next}, {"piece", text}, {"piece_bytes", bytes}, {"logit", logits[next]},
                    {"is_eog", eog}, {"selection", command == "next" ? "greedy" : "forced"}});
                ++generated;
                if (eog && o.stop_at_eog) { stop_reason = "eog"; break; }
                trace.debug_step = step + 1;
                trace.skip_breakpoints = false;
                evaluate(ctx.get(), batch.get(), &next, 1, position, false, timing);
                save_row(position, "decode", next);
                ++position;
            }
        }
        for (int i = 0; !o.interactive && i < o.n_predict; ++i) {
            const float * logits = get_logits(ctx.get());
            const llama_token next = greedy_token(logits, vocab_size);
            if (next == LLAMA_TOKEN_NULL) throw std::runtime_error("no finite logits");
            const bool eog = llama_vocab_is_eog(vocab, next);
            const auto text = piece(vocab, next);
            std::vector<unsigned int> bytes;
            for (unsigned char ch : text) bytes.push_back(ch);
            trace.write({{"event", "token"}, {"phase", "generation"}, {"position", nt + i},
                {"token_id", next}, {"piece", text}, {"piece_bytes", bytes}, {"logit", logits[next]}, {"is_eog", eog}});
            ++generated;
            if (eog) { stop_reason = "eog"; break; }
            std::cerr << text << std::flush;
            if (i + 1 < o.n_predict) {
                evaluate(ctx.get(), batch.get(), &next, 1, nt + i, false, timing);
                save_row(nt + i, "decode", next);
            }
        }
    } catch (const std::exception & ex) {
        trace.write({{"event", "error"}, {"message", ex.what()}, {"tensor_events", trace.events}});
        throw;
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    for (size_t i = 0; i < shards.size(); ++i) {
        if (source_file_record(shards[i]) != files[i]) throw std::runtime_error("model file changed during inference");
    }
    for (size_t i = 0; i < o.adapters.size(); ++i) {
        if (source_file_record(fs::absolute(o.adapters[i])) != adapter_files[i]) throw std::runtime_error("adapter changed during inference");
    }
    if (!o.gate_key.empty() && gate_adapter_source != source_file_record(fs::absolute(o.gate_key)))
        throw std::runtime_error("gate-key adapter changed during inference");
    std::map<ggml_backend_buffer_type_t, size_t> sequence_memory;
    for (auto * buffer : llama_memory_get_buffers(llama_get_memory(ctx.get()))) {
        if (buffer) sequence_memory[ggml_backend_buffer_get_type(buffer)] += ggml_backend_buffer_get_size(buffer);
    }
    json buffers = json::array();
    for (const auto & [type, usage] : llama_get_memory_breakdown(ctx.get())) {
        const size_t sequence = sequence_memory[type];
        buffers.push_back({{"type", ggml_backend_buft_name(type)}, {"model_bytes", usage.model},
            {"sequence_state_bytes", sequence}, {"total_runtime_context_bytes", usage.context},
            {"other_runtime_context_bytes", usage.context >= sequence ? json(usage.context - sequence) : json(nullptr)},
            {"temporary_compute_bytes", usage.compute}});
    }
    trace.write({{"event", "measurement"}, {"model_load_seconds", load_seconds},
        {"adapter_load_seconds", adapter_load_seconds},
        {"evaluation", timing.metrics(!o.no_trace)}, {"comparison_baseline", o.compare_prefill_logits ? baseline_timing.metrics(false) : json(nullptr)},
        {"runtime_buffers", buffers}, {"process_peak_rss_bytes", peak_rss_bytes()},
        {"baseline_logit_storage_bytes", baseline_logits.capacity() * sizeof(float)},
        {"capture_buffer_capacity_bytes", trace.buffer.capacity()}, {"activation_sidecar_bytes", trace.persisted_bytes},
        {"logits_sidecar_bytes", logits_bytes}});
    trace.write({{"event", "summary"}, {"status", "completed"}, {"tensor_events", trace.events},
        {"path_guard_checks", trace.guard.checks}, {"path_guard_bytes", trace.guard.bytes},
        {"post_router_queued",trace.router.queued},{"post_router_validated",trace.router.validated},
        {"post_router_captures_skipped_by_event_cap",trace.router_captures_capped},
        {"expert_nodes_authorized",trace.router.expert_nodes_authorized},{"local_maps_authorized",trace.router.local_maps_authorized},
        {"node_observation_requests", trace.requests}, {"requests_skipped_by_event_cap", trace.capped_requests},
        {"requests_skipped_by_filter", trace.filtered_requests}, {"tensor_omissions", trace.omissions},
        {"captured_bytes", trace.transferred_bytes}, {"generated_tokens", generated}, {"stop_reason", stop_reason},
        {"replayed_tokens", o.replay_tokens.size()},
        {"persisted_bytes", trace.persisted_bytes},
        {"elapsed_seconds_with_tracing", o.no_trace ? json(nullptr) : json(seconds)},
        {"elapsed_seconds", seconds}, {"capture_partial", !o.no_trace}});
    out.flush();
    if (!out) throw std::runtime_error("trace flush failed");
    if (save_data) { data.flush(); if (!data) throw std::runtime_error("tensor sidecar flush failed"); }
    std::cerr << "\nTrace: " << trace.events << " tensor events, " << trace.transferred_bytes << " bytes captured.\n";
    return 0;
}

int main(int argc, char ** argv) {
    try {
        std::locale::global(std::locale::classic());
        const auto opt = parse(argc, argv);
        if (opt.tokenize_only) {
            backend_lifetime backend;
            auto params = llama_model_default_params(); params.vocab_only = true; params.n_gpu_layers = 0;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(opt.compact_path ?
                load_compact_path_model(opt.model.c_str(), params) : llama_model_load_from_file(opt.model.c_str(), params), llama_model_free);
            if (!model) throw std::runtime_error("could not load vocabulary");
            const auto * vocab = llama_model_get_vocab(model.get());
            const int required = llama_tokenize(vocab, opt.prompt.data(), opt.prompt.size(), nullptr, 0, false, false);
            if (required == std::numeric_limits<int32_t>::min()) throw std::runtime_error("tokenizer overflow");
            std::vector<llama_token> ids(static_cast<size_t>(required < 0 ? -required : required));
            const int count = llama_tokenize(vocab, opt.prompt.data(), opt.prompt.size(), ids.data(), ids.size(), false, false);
            if (count < 0) throw std::runtime_error("tokenization failed");
            ids.resize(count); json pieces = json::array();
            for (auto id : ids) pieces.push_back(piece(vocab, id));
            std::cout << json({{"token_ids", ids}, {"pieces", pieces}, {"add_special", false}, {"parse_special", false},
                {"eos_token_id", llama_vocab_eos(vocab)}, {"eot_token_id", llama_vocab_eot(vocab)}}).dump(-1, ' ', false, json::error_handler_t::replace) << '\n';
            return 0;
        }
        return run(opt);
    }
    catch (const std::exception & ex) { std::cerr << "gguf-trace: " << ex.what() << '\n'; return 1; }
}
