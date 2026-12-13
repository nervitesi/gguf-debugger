#include "qwen_cache_loop.h"
#include "ggml-backend.h"
#include "llama-kv-cache.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unistd.h>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

struct output_file {
    int fd;
    explicit output_file(const std::string & path) {
        fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (fd < 0) throw std::runtime_error("output already exists or cannot be created: " + path);
    }
    ~output_file() { ::close(fd); }
    int64_t write(const void * data, size_t count) {
        const auto offset = ::lseek(fd, 0, SEEK_CUR);
        if (offset < 0) throw std::runtime_error("output seek failed");
        auto cursor = static_cast<const char *>(data);
        while (count > 0) {
            const auto written = ::write(fd, cursor, count);
            if (written <= 0) throw std::runtime_error("output write failed");
            cursor += written;
            count -= written;
        }
        return offset;
    }
    void line(const json & value) {
        const auto text = value.dump(-1, ' ', false, json::error_handler_t::replace) + "\n";
        write(text.data(), text.size());
    }
};

struct observer {
    output_file & trace;
    output_file & states;
    output_file & kv;
    int forward = 0;
    int position = 0;
    std::string error;
    static bool callback(ggml_tensor * tensor, bool ask, void * opaque) noexcept {
        auto & self = *static_cast<observer *>(opaque);
        const std::string name = ggml_get_name(tensor);
        const bool selected = name.rfind("variant_", 0) == 0 || (name.rfind("cache_kcur-", 0) == 0 || name.rfind("cache_vcur-", 0) == 0) || name.rfind("stash_", 0) == 0 || name == "result_norm";
        if (ask) return selected && self.error.empty();
        try {
            if (!selected) return true;
            if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor) ||
                (tensor->ne[0] != 896 && tensor->ne[0] != 128) || tensor->ne[1] > 448 || ggml_nbytes(tensor) > 1605632)
                throw std::runtime_error("unexpected loop-state shape or type");
            std::vector<float> values(ggml_nelements(tensor));
            ggml_backend_tensor_get(tensor, values.data(), 0, ggml_nbytes(tensor));
            for (float value : values)
                if (!std::isfinite(value)) throw std::runtime_error("nonfinite loop state");
            const auto offset = self.states.write(values.data(), values.size() * sizeof(float));
            self.trace.line({{"event", "state"}, {"name", name}, {"forward", self.forward},
                {"position", self.position}, {"columns", tensor->ne[1]}, {"offset_bytes", offset},
                {"count", values.size()}});
            return true;
        } catch (const std::exception & exception) {
            self.error = exception.what();
            return false;
        }
    }
};

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & prompt) {
    int count = llama_tokenize(vocab, prompt.data(), prompt.size(), nullptr, 0, true, true);
    if (count >= 0 || count < -448) throw std::runtime_error("prompt must tokenize to 1..448 tokens");
    std::vector<llama_token> result(-count);
    if (llama_tokenize(vocab, prompt.data(), prompt.size(), result.data(), result.size(), true, true) != -count)
        throw std::runtime_error("inconsistent tokenization");
    return result;
}

static std::string piece(const llama_vocab * vocab, llama_token token) {
    std::vector<char> buffer(256);
    int count = llama_token_to_piece(vocab, token, buffer.data(), buffer.size(), 0, true);
    if (count < 0) {
        buffer.resize(-count);
        count = llama_token_to_piece(vocab, token, buffer.data(), buffer.size(), 0, true);
    }
    if (count < 0) throw std::runtime_error("token detokenization failed");
    return std::string(buffer.data(), count);
}

static void snapshot_cache(llama_context * context, observer & capture, const cache_loop_config & config) {
    auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(context));
    if (!kv || kv->get_size() != 512 || kv->get_n_stream() != 1 ||
        kv->type_k() != GGML_TYPE_F16 || kv->type_v() != GGML_TYPE_F16)
        throw std::runtime_error("unexpected KV implementation or dtype");
    const auto & cells = kv->get_cells(0);
    const int count = llama_memory_seq_pos_max(llama_get_memory(context), 0) + 1;
    if (cells.get_used() != uint32_t(count)) throw std::runtime_error("KV has phantom or missing positions");
    for (int i = 0; i < count; ++i)
        if (cells.is_empty(i) || cells.pos_get(i) != i) throw std::runtime_error("noncontiguous KV positions");
    ggml_init_params params{1024*1024, nullptr, true};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> scratch(ggml_init(params), ggml_free);
    llama_kv_cache_context full(kv);
    const auto storage = cache_loop_storage(24, config);
    size_t total_bytes = 0;
    for (const auto & item : kv->memory_breakdown()) total_bytes += item.second;
    for (size_t slot = 0; slot < storage.size(); ++slot) {
        if (storage[slot].physical < config.loop.first || storage[slot].physical > config.loop.last) continue;
        auto * k = kv->get_k_storage(slot);
        auto * v = full.get_v(scratch.get(), slot);
        while (v->view_src) v = v->view_src;
        if (ggml_nbytes(k) != 512*128*2 || ggml_nbytes(v) != 512*128*2)
            throw std::runtime_error("unexpected KV storage shape");
        std::vector<uint16_t> kb(512*128), vb(512*128), values(count*128*2);
        ggml_backend_tensor_get(k, kb.data(), 0, kb.size()*2);
        ggml_backend_tensor_get(v, vb.data(), 0, vb.size()*2);
        for (int t = 0; t < count; ++t) for (int j = 0; j < 128; ++j) {
            values[t*128+j] = kb[t*128+j];
            values[count*128+t*128+j] = vb[j*512+t];
        }
        const auto offset = capture.kv.write(values.data(), values.size()*2);
        capture.trace.line({{"event","kv_snapshot"}, {"forward",capture.forward}, {"slot",slot},
            {"physical",storage[slot].physical}, {"iteration",storage[slot].iteration},
            {"positions",count}, {"offset_bytes",offset}, {"half_values",values.size()},
            {"k_address",reinterpret_cast<uintptr_t>(k->data)}, {"v_address",reinterpret_cast<uintptr_t>(v->data)},
            {"allocated_kv_bytes",total_bytes}, {"cache_layers",storage.size()}});
    }
}

static void decode(llama_context * context, const std::vector<llama_token> & tokens, int start,
                   observer & capture, const cache_loop_config & config) {
    const int count = tokens.size();
    std::vector<llama_pos> positions(count);
    std::vector<int32_t> lengths(count, 1);
    llama_seq_id sequence = 0;
    std::vector<llama_seq_id *> sequences(count, &sequence);
    std::vector<int8_t> logits(count, 0);
    for (int i = 0; i < count; ++i) positions[i] = start + i;
    logits.back() = 1;
    llama_batch batch{};
    batch.n_tokens = count;
    batch.token = const_cast<llama_token *>(tokens.data());
    batch.pos = positions.data();
    batch.n_seq_id = lengths.data();
    batch.seq_id = sequences.data();
    batch.logits = logits.data();
    capture.position = start;
    if (llama_decode(context, batch) != 0 || !capture.error.empty())
        throw std::runtime_error("decode failed: " + capture.error);
    const auto maximum = llama_memory_seq_pos_max(llama_get_memory(context), 0);
    if (maximum != start + count - 1) throw std::runtime_error("loop advanced the KV token position");
    snapshot_cache(context, capture, config);
    capture.trace.line({{"event", "decode"}, {"forward", capture.forward++}, {"position", start},
        {"tokens", tokens}, {"kv_position_max", maximum}});
}

static void run(const std::string & request_path, const std::string & output) {
    std::ifstream input(request_path);
    json request;
    input >> request;
    const auto config_json = request.at("loop");
    loop_variant_config config{config_json.at("first"), config_json.at("last"),
        config_json.at("iterations"), config_json.at("mixing"), config_json.at("sham")};
    config.mode = config_json.value("mode", std::string("block"));
    config.momentum = config_json.value("momentum", 0.0f);
    config.anchor = config_json.value("anchor", 0.0f);
    cache_loop_config cache_config{config, request.at("cache_policy")};
    const auto schedule = cache_loop_storage(24, cache_config);
    const int evaluations = cache_loop_evaluations(24, cache_config);
    const bool stock = request.at("stock");
    const int gpu = request.at("gpu_layers");
    const int budget = request.at("max_new_tokens");
    const auto prompt = request.at("prompt").get<std::string>();
    const auto replay = request.value("replay_token_ids", std::vector<llama_token>{});
    if ((gpu != 0 && gpu != 99) || budget < 1 || budget > 64 || replay.size() > 63 ||
        prompt.empty() || prompt.size() > 32768 || (stock && config.iterations != 1))
        throw std::invalid_argument("invalid bounded request");
    output_file trace(output), logits(output + ".logits.bin"), states(output + ".states.bin"), kv(output + ".kv.bin");
    observer capture{trace, states, kv};
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = gpu;
    const auto path = request.at("model_file").get<std::string>();
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        stock ? llama_model_load_from_file(path.c_str(), params) : load_qwen_cache_loop(path.c_str(), params, cache_config),
        llama_model_free);
    if (!model) throw std::runtime_error("model loading failed");
    const auto vocab = llama_model_get_vocab(model.get());
    const int vocabulary = llama_vocab_n_tokens(vocab);
    if (vocabulary != 151936 || llama_model_n_embd_out(model.get()) != 896)
        throw std::runtime_error("unexpected Qwen vocabulary or hidden width");
    for (auto token : replay)
        if (token < 0 || token >= vocabulary) throw std::invalid_argument("replay token outside vocabulary");
    const auto tokens = tokenize(vocab, prompt);
    auto context_params = llama_context_default_params();
    context_params.n_ctx = 512;
    context_params.n_batch = context_params.n_ubatch = 512;
    context_params.n_threads = context_params.n_threads_batch = 4;
    context_params.n_seq_max = 1;
    context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    context_params.offload_kqv = context_params.op_offload = gpu > 0;
    context_params.cb_eval = observer::callback;
    context_params.cb_eval_user_data = &capture;
    std::unique_ptr<llama_context, decltype(&llama_free)> context(
        llama_init_from_model(model.get(), context_params), llama_free);
    if (!context) throw std::runtime_error("context initialization failed");
    json slots = json::array();
    for (auto slot : schedule) slots.push_back({slot.physical, slot.iteration});
    trace.line({{"event", "run"}, {"model_file", path}, {"stock", stock}, {"loop", config_json},
        {"schedule", slots}, {"logical_layers", llama_model_n_layer(model.get())},
        {"prompt_token_ids", tokens}, {"replay_token_ids", replay}, {"gpu_layers", gpu},
        {"max_new_tokens", budget}, {"vocab", vocabulary}, {"cache_policy", cache_config.policy}, {"layer_evaluations", evaluations}, {"prefill", "one full prompt batch"}});
    const auto begin = Clock::now();
    for (size_t offset = 0; offset < tokens.size(); offset += 448) {
        const size_t end = std::min(tokens.size(), offset + 448);
        decode(context.get(), {tokens.begin() + offset, tokens.begin() + end}, offset, capture, cache_config);
    }
    std::string completion;
    int frames = replay.empty() ? budget : int(replay.size()) + 1;
    int emitted = 0;
    std::string stop = replay.empty() ? "token_limit" : "replay_complete";
    for (int index = 0; index < frames; ++index) {
        const float * row = llama_get_logits_ith(context.get(), -1);
        if (!row) throw std::runtime_error("missing logits");
        int best = 0;
        for (int token = 0; token < vocabulary; ++token) {
            if (!std::isfinite(row[token])) throw std::runtime_error("nonfinite logits");
            if (row[token] > row[best]) best = token;
        }
        const auto offset = logits.write(row, vocabulary * sizeof(float));
        const bool eog = llama_vocab_is_eog(vocab, best);
        const auto bytes = piece(vocab, best);
        trace.line({{"event", "prediction"}, {"index", index}, {"argmax", best}, {"is_eog", eog},
            {"piece_bytes", std::vector<uint8_t>(bytes.begin(), bytes.end())}, {"offset_bytes", offset},
            {"input_position", tokens.size() - 1 + index}});
        ++emitted;
        if (replay.empty()) {
            if (eog) { stop = "eog"; break; }
            completion += bytes;
        }
        if (index + 1 < frames)
            decode(context.get(), {replay.empty() ? best : replay[index]}, tokens.size() + index, capture, cache_config);
    }
    trace.line({{"event", "summary"}, {"status", "completed"}, {"stop_reason", stop},
        {"completion", completion}, {"prediction_rows", emitted}, {"decode_calls", capture.forward},
        {"forward_input_tokens", tokens.size() + emitted - 1},
        {"elapsed_observed_seconds", std::chrono::duration<double>(Clock::now() - begin).count()}});
    context.reset();
    model.reset();
    llama_backend_free();
}

int main(int argc, char ** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("Usage: gguf-qwen-cache-loop REQUEST.json NEW_OUTPUT.jsonl");
        run(argv[1], argv[2]);
        return 0;
    } catch (const std::exception & exception) {
        std::cerr << "midloop: " << exception.what() << '\n';
        return 1;
    }
}
