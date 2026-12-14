// Isolated line-oriented E2 worker. No edits to the model, tokenizer or KV history.
// Every request starts with an empty KV. Only the last decode can be replayed
// locally for a controlled intervention, after removing its original KV slot.
#include "llama-model.h"
#include "ggml-backend.h"
#include "json.hpp"
#include <algorithm>
#include <array>
#include <map>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
using vec = std::vector<float>;
using tokens = std::vector<llama_token>;
constexpr int W = 896, N = 24, V = 151936;

static void check(bool ok, const std::string & why) {
    if (!ok) throw std::runtime_error(why);
}

static void valid(const vec & v, size_t count) {
    check(v.size() == count && std::all_of(v.begin(), v.end(), [](float x) {
        return std::isfinite(x);
    }), "bad vector");
}

static std::string node(int idx) {
    check(idx >= 0 && idx < 2*N, "bad node index");
    return std::string(idx < N ? "kqv_out-" : "l_out-") + std::to_string(idx % N);
}

static tokens tokenize(const llama_vocab * v, const std::string & text, bool special) {
    check(!text.empty() && text.size() < 16384, "invalid text length");
    const int n = -llama_tokenize(v, text.data(), text.size(), nullptr, 0, special, special);
    check(n > 0 && n <= 448, "token count outside context");
    tokens ids(n);
    check(llama_tokenize(v, text.data(), text.size(), ids.data(), n, special, special) == n, "tokenize");
    return ids;
}

static std::string piece(const llama_vocab * v, int id) {
    std::array<char, 2048> buf;
    int n = llama_token_to_piece(v, id, buf.data(), buf.size(), 0, true);
    check(n >= 0 && n <= int(buf.size()), "bad piece");
    return {buf.data(), size_t(n)};
}

struct observer {
    int gate = -1, collect = -1, patch = -1;
    std::map<int,std::pair<std::vector<bool>,vec>> head_map;
    int head_writes=0;
    bool single = false, wrote = false, got_x = false, got_y = false;
    double intercept = 0;
    vec a, b, detector, x, replacement;
    std::string error;
    std::array<vec, 2*N> captured;
    std::vector<double> scores;

    void configure(const char * path) {
        std::ifstream input(path);
        json cfg;
        input >> cfg;
        gate = cfg.at("layer");
        check(gate >= 0 && gate < N, "gate outside model");
        a = cfg.at("a").get<vec>();
        b = cfg.at("b").get<vec>();
        detector = cfg.at("detector").get<vec>();
        intercept = cfg.at("intercept");
        check(std::isfinite(intercept), "bad intercept");
        valid(a, 2*W);
        valid(b, 2*W);
        valid(detector, W);
    }

    void reset_step(bool one, int collect_idx) {
        single = one;
        head_writes=0;
        collect = collect_idx;
        wrote = got_x = got_y = false;
        for (auto & row : captured) row.clear();
    }

    // Only the last row is sampled. Gate and swaps are restricted to single token decode.
    int identify(const std::string & name) const {
        for(const auto & item:head_map) if(name==node(item.first)) return item.first;
        if (single && gate >= 0) {
            if (name == node(gate)) return gate;
            if (name == "ffn_inp-" + std::to_string(gate)) return 2*N;
        }
        if (patch >= 0 && name == node(patch)) return patch;
        if (collect == -1) return -1;
        if (collect >= 0) return name == node(collect) ? collect : -1;
        bool k = name.rfind("kqv_out-", 0) == 0;
        if (!k && name.rfind("l_out-", 0) != 0) return -1;
        for (int i = (k ? 0 : N); i < (k ? N : 2*N); ++i) if (name == node(i)) return i;
        return -1;
    }

    void apply(ggml_tensor * t, int idx) {
        check(t->type == GGML_TYPE_F32 && t->ne[0] == W && t->ne[1] >= 1 && t->ne[1] <= 448 &&
              t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t), "unexpected " + std::string(t->name));
        check(!single || t->ne[1] == 1, "wrong patch span");
        vec data(W);
        const size_t off = size_t(t->ne[1]-1)*W*sizeof(float);
        ggml_backend_tensor_get(t, data.data(), off, W*sizeof(float));
        valid(data, W);
        if (single && gate != -1) {
            if (idx == gate) {
                check(!got_x, "duplicate gate state");
                got_x = true;
                x = data;
            } else if (idx == 2*N) {
                check(got_x && !got_y, "gate order");
                got_y = true;
                const double s = std::inner_product(x.begin(), x.end(), detector.begin(), intercept);
                check(std::isfinite(s), "gate score");
                scores.push_back(s);
                if (s >= 0.5) {
                    const double u = std::inner_product(x.begin(), x.end(), a.begin(), 0.);
                    const double v = std::inner_product(x.begin(), x.end(), a.begin()+W, 0.);
                    for (int j = 0; j < W; ++j) data[j] += u*b[2*j] + v*b[2*j+1];
                    valid(data, W);
                    ggml_backend_tensor_set(t, data.data(), off, W*sizeof(float));
                }
                return;
            }
        }
        auto found=head_map.find(idx);
        if(found!=head_map.end()){
            check(single && gate<0,"head patch span");
            const auto & mask=found->second.first;
            const auto & value=found->second.second;
            for(int j=0;j<W;++j) if(mask[j]) data[j]=value[j];
            valid(data,W);ggml_backend_tensor_set(t,data.data(),off,W*sizeof(float));head_writes++;
        }
        if (idx == patch) {
            check(single && !wrote && gate < 0, "patch must target one unmodified decode");
            valid(replacement, W);
            ggml_backend_tensor_set(t, replacement.data(), off, W*sizeof(float));
            wrote = true;
        }
        if (collect != -1) {
            check(captured.at(idx).empty(), "duplicate capture");
            captured.at(idx) = data;
        }
    }

    static bool cb(ggml_tensor * t, bool ask, void * ptr) noexcept {
        auto & s = *static_cast<observer *>(ptr);
        try {
            if (!s.error.empty()) return false;
            const int idx = s.identify(ggml_get_name(t));
            if (ask) return idx >= 0;
            if (idx >= 0) s.apply(t, idx);
            return true;
        } catch (const std::exception & e) {
            s.error = e.what();
            return false;
        }
    }
};

struct worker {
    const llama_vocab * vocab;
    llama_context * ctx;
    observer & obs;
    bool inspect;
    int le = 0, lt = 0;
    vec output;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch;

    worker(const llama_vocab * v, llama_context * c, observer & o, bool watch)
        : vocab(v), ctx(c), obs(o), inspect(watch), batch(llama_batch_ext_init(c), llama_batch_ext_free) {
        check(bool(batch), "no batch");
    }

    // Capture -1 = disabled, -2 = entire atlas, 0..47 = one site.
    json step(const tokens & ids, int pos, int capture = -1, bool logits = false) {
        const int n = int(ids.size());
        check(n > 0 && n + pos <= 512, "invalid batch");
        obs.reset_step(pos > 0 && n == 1, capture);
        llama_batch_ext_clear(batch.get());
        for (int i=0; i<n; ++i) {
            const int j = llama_batch_ext_add_token(batch.get(), 0, ids[i]);
            const llama_pos p = pos+i;
            check(j >= 0 && llama_batch_ext_set_pos(batch.get(), j, &p), "batch token");
        }
        check(llama_batch_ext_set_output_logits(batch.get(), n-1, true), "batch output");
        int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        llama_synchronize(ctx);
        check(obs.error.empty() && rc == 0, "decode failed " + obs.error);
        check(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == pos+n-1, "KV position drift");
        check(obs.patch < 0 || obs.wrote, "patch was not applied");
        check(obs.head_writes==int(obs.head_map.size()),"incomplete head intervention");
        check(obs.gate < 0 || !obs.single || (obs.got_x && obs.got_y), "gate missing");
        if (capture != -1) {
            for (int i = 0; i < 2*N; ++i) if (capture == -2 || capture == i) {
                valid(obs.captured[i], W);
                output.insert(output.end(), obs.captured[i].begin(), obs.captured[i].end());
            }
        }
        const float * row = llama_get_logits_ith(ctx, -1);
        check(row, "missing logits");
        int best = 0;
        for (int i=0; i<V; ++i) {
            check(std::isfinite(row[i]), "bad logits");
            if (row[i] > row[best]) best = i;
        }
        if (logits) output.insert(output.end(), row, row+V);
        return {{"top",best}, {"le",row[le]}, {"lt",row[lt]}, {"max",row[best]}};
    }

    // Rerun a single position on precisely the original prefix, including all earlier K/V.
    json replay(int pos, int last, int idx, const vec & val) {
        llama_memory_t mem = llama_get_memory(ctx);
        check(llama_memory_seq_rm(mem, 0, pos, -1) && llama_memory_seq_pos_max(mem, 0)==pos-1, "KV rewind");
        obs.patch = idx;
        obs.replacement = val;
        json r = step({last}, pos);
        obs.patch = -1;
        return r;
    }

    json run(const json & q) {
        output.clear();
        obs.scores.clear();
        if (q.contains("tokenize")) {
            return {{"ids",tokenize(vocab,q.at("tokenize"),q.value("special",false))}};
        }
        const tokens prompt = tokenize(vocab, q.at("prompt"), true);
        const bool far = q.value("far", false);
        const auto inclusive = tokenize(vocab, far ? " >=" : " <=", false);
        const auto strict = tokenize(vocab, far ? " >" : " <", false);
        check(inclusive.size()==1 && strict.size()==1, "operator split");
        le = inclusive[0]; lt = strict[0];
        if(q.contains("readout_ids")){
            auto ids=q.at("readout_ids").get<tokens>();
            check(ids.size()==2 && ids[0]>=0 && ids[1]>=0 && ids[0]<V && ids[1]<V,"readout IDs");
            le=ids[0];lt=ids[1];
        }
        const bool fixed = q.contains("replay"), save = q.value("logits",false);
        const tokens forced = fixed && q.at("replay")!="" ? tokenize(vocab,q.at("replay"),false) : tokens{};
        const int collect = q.value("capture",-1);
        check(collect == -1 || (inspect && fixed && !save && collect >= -2 && collect < 2*N), "capture");
        const int max_steps = fixed ? int(forced.size())+1 : q.value("limit",64);
        check(max_steps >= 1 && max_steps <= 64 && (!save || fixed), "invalid budget");
        llama_memory_clear(llama_get_memory(ctx), true);
        json frames = json::array();
        std::string text;
        int pos = 0;
        bool eog = false;
        tokens input = prompt;
        for (int i=0; i<max_steps; ++i) {
            const int where = collect==-2 && i!=0 && i+1!=max_steps ? -1 : collect;
            auto frame = step(input, pos, where, save);
            const int best = frame.at("top");
            frames.push_back(frame);
            pos += int(input.size());
            if (!fixed) {
                if (llama_vocab_is_eog(vocab,best)) { eog=true; break; }
                text += piece(vocab,best);
            }
            if (i+1 < max_steps) input = {fixed ? forced[i] : best};
        }
        json out = {{"frames",frames},{"input_ids",prompt},{"replay",forced},{"ids",{le,lt}},
                    {"eog",eog},{"text",text},{"gate",obs.scores}};
        if(q.contains("head_groups")){
            check(collect==-2 && fixed && forced.empty() && obs.gate<0,"head source");
            const auto original=obs.captured;
            const auto donor=q.at("head_donor").get<std::vector<vec>>();
            check(donor.size()==24,"head donor layers");
            for(const auto & v:donor)valid(v,W);
            auto groups=q.at("head_groups").get<std::vector<std::vector<int>>>();
            check(groups.size()<=16,"too many head groups");
            json results=json::array();std::mt19937 engine(q.at("seed").get<uint32_t>());
            std::normal_distribution<double> normal(0,1);
            for(const auto & group:groups){
                check(!group.empty() && group.size()<=8,"head group size");
                json result;double squared=0;
                for(const std::string action:{"swap","noise","zero"}){
                    obs.head_map.clear();
                    for(int code:group){
                        check(code>=0 && code<336,"head index");
                        int layer=code/14,head=code%14;
                        if(!obs.head_map.count(layer))obs.head_map[layer]={std::vector<bool>(W,false),original[layer]};
                        auto & mask=obs.head_map[layer].first;auto & value=obs.head_map[layer].second;
                        double distance=0,norm=0;vec noise(64);
                        for(int j=0;j<64;j++){double d=double(donor[layer][head*64+j])-original[layer][head*64+j];distance+=d*d;noise[j]=float(normal(engine));norm+=double(noise[j])*noise[j];}
                        if(action=="swap")squared+=distance;
                        for(int j=0;j<64;j++){int k=head*64+j;mask[k]=true;
                            value[k]=action=="swap"?donor[layer][k]:action=="zero"?0:float(original[layer][k]+noise[j]*std::sqrt(distance/norm));
                        }
                    }
                    result[action]=replay(pos-1,input.back(),-1,{});
                }
                obs.head_map.clear();result["sham"]=replay(pos-1,input.back(),-1,{});
                result["heads"]=group;result["swap_norm"]=std::sqrt(squared);results.push_back(result);
            }
            out["head_actions"]=results;
        }
        if (q.contains("donor")) {
            check(collect==-2 && obs.gate<0, "source for intervention");
            const auto observed = obs.captured;
            const auto donor = q.at("donor").get<std::vector<vec>>();
            check(donor.size()==2*N, "donor count");
            std::mt19937 engine(q.at("seed").get<uint32_t>());
            std::normal_distribution<double> normal(0,1);
            json changes = json::array();
            for (int i=0; i<2*N; ++i) {
                valid(donor[i], W);
                vec random(W);
                double d = 0, n = 0;
                for (int j=0; j<W; ++j) {
                    const double v = double(donor[i][j])-observed[i][j];
                    random[j] = float(normal(engine));
                    d += v*v;
                    n += double(random[j])*random[j];
                }
                check(n>0, "random direction");
                for (int j=0; j<W; ++j) random[j] = observed[i][j] + random[j]*std::sqrt(d/n);
                const auto swap = replay(pos-1, input.back(), i, donor[i]);
                const auto ctrl = replay(pos-1, input.back(), i, random);
                changes.push_back({{"swap",swap},{"noise",ctrl},{"norm",std::sqrt(d)}});
            }
            out["swap"] = changes;
            out["sham"] = replay(pos-1,input.back(),-1,{});
        }
        return out;
    }
};

static void serve(int argc, char ** argv) {
    check(argc == 4 || argc == 5, "usage: gguf-e2 MODEL cpu|metal plain|inspect|gate [ADAPTER_OR_GATE]");
    const std::string backend = argv[2], mode = argv[3];
    const bool gpu = backend == "metal", trace = mode == "inspect";
    check(gpu || backend == "cpu", "unsupported backend");
    check(trace || mode == "plain" || (mode == "gate" && argc == 5), "mode");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = gpu ? 99 : 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1],mp),llama_model_free);
    check(model && llama_model_n_layer(model.get()) == N && llama_model_n_embd(model.get()) == W, "wrong model");
    const auto * vocab = llama_model_get_vocab(model.get());
    check(llama_vocab_n_tokens(vocab)==V && llama_vocab_is_eog(vocab,151645), "wrong vocabulary");
    const std::string device = ggml_backend_dev_name(model->dev_output());
    for (int i=0; i<N; ++i) check(device==ggml_backend_dev_name(model->dev_layer(i)), "split offload");
    check(gpu ? device.find("MTL") == 0 : device=="CPU", "unexpected device " + device);
    observer obs;
    if (mode == "gate") obs.configure(argv[4]);
    llama_adapter_lora * adapter = nullptr;
    if (argc==5 && mode!="gate") {
        adapter = llama_adapter_lora_init(model.get(),argv[4]);
        check(adapter!=nullptr, "adapter load");
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.offload_kqv = cp.op_offload = gpu;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (mode!="plain") {
        cp.cb_eval = observer::cb;
        cp.cb_eval_user_data = &obs;
    }
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
    check(bool(ctx), "context load");
    float scale = 1;
    if (adapter) check(llama_set_adapters_lora(ctx.get(),&adapter,1,&scale)==0, "adapter attach");
    worker live(vocab,ctx.get(),obs,trace);
    std::cout << json({{"device",device},{"mode",mode},{"adapter",adapter!=nullptr}}).dump() << std::endl;
    std::string line;
    while (std::getline(std::cin,line)) {
        check(line.size() < 3*1024*1024, "request too large");
        auto result = live.run(json::parse(line));
        result["floats"] = live.output.size();
        std::cout << result.dump(-1,' ',false,json::error_handler_t::replace) << '\n';
        if (!live.output.empty()) std::cout.write(reinterpret_cast<const char *>(live.output.data()),
                                                   live.output.size()*sizeof(float));
        std::cout.flush();
        check(bool(std::cout), "stdout");
    }
}

int main(int argc, char ** argv) {
    llama_backend_init();
    int status = 0;
    try {
        serve(argc,argv);
    } catch (const std::exception & e) {
        std::cerr << "E2 error: " << e.what() << '\n';
        status = 1;
    }
    llama_backend_free();
    return status;
}
