// Experimental hidden-state feedback driver. No edits to the pinned collectors.
// Direct normalized hidden -> next input embedding, fixed count, no latent
// vocabulary decisions. This is NOT a trained Coconut/Huginn implementation.
#include "llama.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <numeric>
#include <cstring>
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
using json=nlohmann::json;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;

struct exclusive_file {
    int fd=-1;
    explicit exclusive_file(const fs::path &path) {
        fd=::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL,0600);
        if(fd<0) throw std::runtime_error("Cannot create new output: "+path.string());
    }
    ~exclusive_file(){if(fd>=0)::close(fd);}
    void put(const void *data,size_t size) {
        const char *p=static_cast<const char*>(data);
        while(size){ssize_t n=::write(fd,p,size);if(n<=0)throw std::runtime_error("Output write failed");p+=n;size-=n;}
    }
    int64_t vector(const float *data,size_t count){auto offset=::lseek(fd,0,SEEK_CUR);if(offset<0)throw std::runtime_error("Cannot seek output");put(data,count*sizeof(float));return offset;}
    void line(const json &value){auto s=value.dump(-1,' ',false,json::error_handler_t::replace)+"\n";put(s.data(),s.size());::fsync(fd);}
};

static double seconds(Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();}
static json stats(const std::vector<float> &v) {
    double sum=0,square=0,maximum=0;
    for(float x:v){if(!std::isfinite(x)||std::abs(x)>1e6)throw std::runtime_error("Invalid hidden state");sum+=x;square+=double(x)*x;maximum=std::max(maximum,std::abs(double(x)));}
    return {{"mean",sum/v.size()},{"rms",std::sqrt(square/v.size())},{"max_abs",maximum}};
}
struct observation {
    bool enabled=false; std::vector<float> values; std::string error;
    static bool callback(ggml_tensor *t,bool ask,void *opaque) noexcept {
        auto &o=*static_cast<observation*>(opaque);
        const bool match=o.enabled && std::strcmp(t->name,"result_norm")==0;
        if(ask)return match;
        if(!match)return true;
        try {
            if(t->type!=GGML_TYPE_F32 || t->ne[0]<1 || t->ne[0]>4096 || t->ne[1]<1)throw std::runtime_error("Invalid result_norm tensor");
            o.values.resize(t->ne[0]);
            ggml_backend_tensor_get(t,o.values.data(),(t->ne[1]-1)*t->nb[1],o.values.size()*sizeof(float));
            stats(o.values);return true;
        }catch(const std::exception &e){o.error=e.what();return false;}
        catch(...){o.error="Observer exception";return false;}
    }
};
static std::vector<float> hidden(const observation &o,int width) {
    if(!o.error.empty() || o.values.size()!=size_t(width))throw std::runtime_error("Missing passive normalized state: "+o.error);
    return o.values;
}
struct embedding_reader {
    std::ifstream file; size_t offset=0; int width=0,vocab=0;
    embedding_reader(const fs::path &path,int w,int v):file(path,std::ios::binary),width(w),vocab(v){
        gguf_init_params p{};p.no_alloc=true;auto *g=gguf_init_from_file(path.c_str(),p);
        if(!g)throw std::runtime_error("Cannot inspect embedding directory");
        auto id=gguf_find_tensor(g,"token_embd.weight");
        if(id<0){gguf_free(g);throw std::runtime_error("No token embeddings");}
        const auto *ne=gguf_get_tensor_ne(g,id);
        bool valid=gguf_get_tensor_type(g,id)==GGML_TYPE_F16 && ne[0]==w && ne[1]==v && ne[2]==1 && ne[3]==1;
        offset=gguf_get_data_offset(g)+gguf_get_tensor_offset(g,id);gguf_free(g);
        if(!valid)throw std::runtime_error("Soft experiment requires exact F16 token embeddings");
    }
    std::vector<float> mixture(const float *logits,json &diagnostic,bool hard){
        std::vector<int> ids(vocab);std::iota(ids.begin(),ids.end(),0);
        for(int j=0;j<vocab;j++)if(!std::isfinite(logits[j]))throw std::runtime_error("Nonfinite soft logits");
        std::partial_sort(ids.begin(),ids.begin()+30,ids.end(),[&](int a,int b){return logits[a]==logits[b]?a<b:logits[a]>logits[b];});ids.resize(30);
        std::vector<double> weights(30);double total=0.;
        for(int j=0;j<30;j++){weights[j]=std::exp((double(logits[ids[j]])-logits[ids[0]])/0.6);total+=weights[j];}
        double cumulative=0.;int count=0;
        for(;count<30;){cumulative+=weights[count]/total;count++;if(cumulative>=0.95)break;}
        count=hard?1:std::min(count,10);ids.resize(count);weights.resize(count);total=std::accumulate(weights.begin(),weights.end(),0.);
        std::vector<double> mixed(width,0.);std::vector<ggml_fp16_t> row(width);double entropy=0.;
        for(int j=0;j<count;j++){
            weights[j]/=total;entropy-=weights[j]*std::log(weights[j]);
            file.seekg(offset+size_t(ids[j])*width*sizeof(ggml_fp16_t));file.read(reinterpret_cast<char*>(row.data()),width*sizeof(ggml_fp16_t));
            if(!file)throw std::runtime_error("Embedding row read failed");
            for(int k=0;k<width;k++)mixed[k]+=weights[j]*ggml_fp16_to_fp32(row[k]);
        }
        diagnostic={{"support_token_ids",ids},{"weights",weights},{"temperature",0.6},{"filter_top_k",30},{"filter_top_p",0.95},{"max_mixture_support",10},{"mixture_entropy",entropy}};
        return std::vector<float>(mixed.begin(),mixed.end());
    }
};
static void decode(llama_context *ctx,llama_token *tokens,float *embd,int n,int start) {
    std::vector<llama_pos> positions(n);std::vector<int32_t> counts(n,1);std::vector<llama_seq_id*> sequences(n);
    std::vector<int8_t> outputs(n,0);llama_seq_id seq=0;
    for(int i=0;i<n;i++){positions[i]=start+i;sequences[i]=&seq;}outputs.back()=1;
    llama_batch batch{};batch.n_tokens=n;batch.token=tokens;batch.embd=embd;
    batch.pos=positions.data();batch.n_seq_id=counts.data();batch.seq_id=sequences.data();batch.logits=outputs.data();
    if(llama_decode(ctx,batch)!=0)throw std::runtime_error("llama_decode failed");
}
static std::vector<llama_token> tokenized(const llama_vocab *vocab,const std::string &text) {
    int required=llama_tokenize(vocab,text.data(),text.size(),nullptr,0,true,true);
    if(required>=0||required< -4096)throw std::runtime_error("Invalid tokenized prompt size");
    std::vector<llama_token> tokens(-required);
    int n=llama_tokenize(vocab,text.data(),text.size(),tokens.data(),tokens.size(),true,true);
    if(n<=0)throw std::runtime_error("Prompt tokenization failed");tokens.resize(n);return tokens;
}
static std::string piece(const llama_vocab *vocab,llama_token token) {
    std::vector<char> buffer(256);int n=llama_token_to_piece(vocab,token,buffer.data(),buffer.size(),0,true);
    if(n<0){buffer.resize(-n);n=llama_token_to_piece(vocab,token,buffer.data(),buffer.size(),0,true);}
    if(n<0)throw std::runtime_error("Token detokenization failed");return std::string(buffer.data(),n);
}
static void validate(const json &request) {
    if(!request.contains("cases")||!request["cases"].is_array()||request["cases"].empty()||request["cases"].size()>72)throw std::runtime_error("Use1..72cases");
    int gpu=request.at("gpu_layers").get<int>(),budget=request.at("max_new_tokens").get<int>();
    if((gpu!=0&&gpu!=99)||budget<1||budget>64)throw std::runtime_error("UseCPU0/Metal99and1..64visible tokens");
    for(const auto &c:request["cases"]){
        std::string mode=c.at("mode").get<std::string>();int steps=c.at("latent_steps").get<int>();
        std::string prompt=c.at("prompt").get<std::string>();
        std::string boundary=c.at("latent_boundary").get<std::string>();
        if(boundary!="after_prompt"&&boundary!="before_assistant_code")throw std::runtime_error("Unknown latent boundary");
        if(prompt.empty()||prompt.size()>32768||steps<0||steps>4)throw std::runtime_error("Invalid bounded case");
        if(mode!="standard"&&mode!="capture"&&mode!="hidden"&&mode!="zero"&&mode!="soft"&&mode!="hard")throw std::runtime_error("Unknown latent mode");
        if((mode=="standard"||mode=="capture")&&steps!=0)throw std::runtime_error("Baseline must use zero latent steps");
        if((mode=="hidden"||mode=="zero"||mode=="soft"||mode=="hard")&&steps==0)throw std::runtime_error("Latent mode needs positive steps");
    }
}

static int run(const fs::path &request_file,const fs::path &output) {
    if(fs::file_size(request_file)>1024*1024)throw std::runtime_error("Request exceeds1MiB");
    std::ifstream input(request_file);json request;input>>request;validate(request);
    auto model_file=fs::absolute(request.at("model_file").get<std::string>());
    if(!fs::is_regular_file(model_file))throw std::runtime_error("Missing model");
    for(const auto &p:{output,fs::path(output.string()+".logits.bin"),fs::path(output.string()+".states.bin"),fs::path(output.string()+".latent-logits.bin")})
        if(fs::exists(p)||fs::is_symlink(p))throw std::runtime_error("Refuse output overwrite");
    exclusive_file log(output),logits(output.string()+".logits.bin"),states(output.string()+".states.bin"),latent_logits(output.string()+".latent-logits.bin");
    llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=request["gpu_layers"].get<int>();
    auto load=Clock::now();std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(model_file.c_str(),mp),llama_model_free);
    if(!model)throw std::runtime_error("Cannot load GGUF");double load_seconds=seconds(load);
    const auto *vocab=llama_model_get_vocab(model.get());int width=llama_model_n_embd_out(model.get()),vocab_size=llama_vocab_n_tokens(vocab);
    if(width!=llama_model_n_embd_inp(model.get())||width<1||width>4096||vocab_size<2||vocab_size>262144)throw std::runtime_error("Unsupported shared input/output width");
    embedding_reader embeddings(model_file,width,vocab_size);
    log.line({{"event","run"},{"method","discrete_greedy_matched_control_v124"},{"model",model_file.string()},
        {"gpu_layers",mp.n_gpu_layers},{"width",width},{"vocab_size",vocab_size},{"cases",request["cases"].size()},
        {"model_load_seconds",load_seconds},{"weights_changed",false},{"special_latent_tokens_added",false},
        {"trained_Coconut_or_recurrent_depth_architecture",false},{"LM_head_computed_during_latent_steps",true}});
    for(const auto &c:request["cases"]){
        std::string mode=c["mode"].get<std::string>();int steps=c["latent_steps"].get<int>(),budget=request["max_new_tokens"].get<int>();
        auto tokens=tokenized(vocab,c["prompt"].get<std::string>());
        if(tokens.size()+steps+budget>512)throw std::runtime_error("Prompt plus latent/answer budget exceeds512");
        size_t split=tokens.size();
        if(c["latent_boundary"]=="before_assistant_code"){
            const std::string marker="<|im_start|>assistant\n";std::string full=c["prompt"].get<std::string>();auto point=full.rfind(marker);
            if(point==std::string::npos)throw std::runtime_error("Missing assistant prompt boundary");
            auto prefix=tokenized(vocab,full.substr(0,point+marker.size()));
            if(prefix.size()>=tokens.size()||!std::equal(prefix.begin(),prefix.end(),tokens.begin()))throw std::runtime_error("Assistant boundary crosses a token merge");
            split=prefix.size();
        }
        auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=cp.n_ubatch=64;cp.n_seq_max=1;
        cp.n_threads=cp.n_threads_batch=4;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.offload_kqv=cp.op_offload=mp.n_gpu_layers>0;cp.pooling_type=LLAMA_POOLING_TYPE_NONE;cp.embeddings=false;
        observation observer;observer.enabled=mode!="standard";
        cp.cb_eval=observation::callback;cp.cb_eval_user_data=&observer;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
        if(!ctx)throw std::runtime_error("Cannot initialize fresh context");
        auto begin=Clock::now();
        size_t prefill_count=steps?split:tokens.size();
        for(size_t offset=0;offset<prefill_count;offset+=64){int n=std::min<size_t>(64,prefill_count-offset);decode(ctx.get(),tokens.data()+offset,nullptr,n,offset);}
        double prefill=seconds(begin);std::vector<float> previous;
        if(observer.enabled)previous=hidden(observer,width);
        json latent=json::array();begin=Clock::now();
        for(int i=0;i<steps;i++){
            json distribution;
            std::vector<float> value;
            if(mode=="soft"||mode=="hard"){
                const float *row=llama_get_logits_ith(ctx.get(),-1);if(!row)throw std::runtime_error("Missing soft logits");
                value=embeddings.mixture(row,distribution,mode=="hard");distribution["logits_offset_bytes"]=latent_logits.vector(row,vocab_size);
            }else value=mode=="zero"?std::vector<float>(width,0.f):previous;
            auto input_offset=states.vector(value.data(),width);decode(ctx.get(),nullptr,value.data(),1,split+i);
            auto next=hidden(observer,width);auto output_offset=states.vector(next.data(),width);
            latent.push_back({{"step",i},{"input_position",split+i},{"input_state_offset_bytes",input_offset},
                {"output_state_offset_bytes",output_offset},{"input_stats",stats(value)},{"output_stats",stats(next)},
                {"sampled_token_ids",mode=="hard"?json::array({distribution["support_token_ids"][0]}):json::array()},{"mode",mode},{"soft_distribution",distribution}});previous=std::move(next);
        }
        double latent_seconds=seconds(begin);double suffix_seconds=0.;
        if(steps&&split<tokens.size()){
            begin=Clock::now();
            for(size_t offset=split;offset<tokens.size();offset+=64){int n=std::min<size_t>(64,tokens.size()-offset);decode(ctx.get(),tokens.data()+offset,nullptr,n,offset+steps);}
            suffix_seconds=seconds(begin);
        }
        json visible=json::array();std::string text;std::string stop="token_limit";begin=Clock::now();
        for(int i=0;i<budget;i++){
            const float *row=llama_get_logits_ith(ctx.get(),-1);if(!row)throw std::runtime_error("Missing logits");
            int best=0;for(int j=0;j<vocab_size;j++){if(!std::isfinite(row[j]))throw std::runtime_error("Nonfinite logits");if(row[j]>row[best])best=j;}
            auto offset=logits.vector(row,vocab_size);bool eog=llama_vocab_is_eog(vocab,best);auto bytes=piece(vocab,best);
            json item={{"token_id",best},{"is_eog",eog},{"piece_bytes",std::vector<uint8_t>(bytes.begin(),bytes.end())},
                {"logits_offset_bytes",offset},{"prediction_input_position",tokens.size()+steps-1+i}};
            if(observer.enabled){auto h=hidden(observer,width);item["hidden_offset_bytes"]=states.vector(h.data(),width);}
            visible.push_back(item);if(eog){stop="eog";break;}text+=bytes;
            if(i+1<budget){llama_token token=best;decode(ctx.get(),&token,nullptr,1,tokens.size()+steps+i);}
        }
        log.line({{"event","case"},{"id",c["id"]},{"mode",mode},{"latent_steps",steps},{"prompt_token_ids",tokens},
            {"latent",latent},{"visible",visible},{"completion",text},{"stop_reason",stop},
            {"latent_boundary",c["latent_boundary"]},{"latent_split_token_index",split},{"supplied_suffix_token_count",steps?tokens.size()-split:0},
            {"prefill_seconds",prefill+suffix_seconds},{"suffix_prefill_seconds",suffix_seconds},{"latent_seconds",latent_seconds},{"visible_decode_seconds",seconds(begin)},
            {"latent_token_sampling_calls",mode=="hard"?steps:0},{"latent_KV_positions",steps},{"status","completed"}});
        std::cerr<<"CASE "<<c["id"]<<" mode="<<mode<<" latent="<<steps<<" visible="<<visible.size()<<"\n";
    }
    log.line({{"event","summary"},{"status","completed"},{"cases",request["cases"].size()}});
    model.reset();llama_backend_free();return 0;
}
int main(int argc,char **argv){try{if(argc!=3)throw std::runtime_error("Usage: gguf-latent-feedback REQUEST.json NEW_OUTPUT.jsonl");return run(argv[1],argv[2]);}
    catch(const std::exception &e){std::cerr<<"latent-feedback error: "<<e.what()<<"\n";return 1;}}
