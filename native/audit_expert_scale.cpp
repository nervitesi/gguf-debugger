#include "ggml.h"
#include "gguf.h"
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

using json=nlohmann::json;
struct input {
    std::unique_ptr<gguf_context,decltype(&gguf_free)> meta{nullptr,gguf_free};
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx{nullptr,ggml_free};
    ggml_tensor * tensor=nullptr;
    std::ifstream file;
    size_t start=0,size=0;
    input(const char * path,const char * name):file(path,std::ios::binary) {
        size=std::filesystem::file_size(path);
        if(size>16ULL*1024*1024*1024)throw std::runtime_error("model exceeds byte bound");
        ggml_context * raw=nullptr;meta.reset(gguf_init_from_file(path,{true,&raw}));ctx.reset(raw);
        if(!meta || !ctx)throw std::runtime_error("invalid GGUF");
        tensor=ggml_get_tensor(ctx.get(),name);auto id=gguf_find_tensor(meta.get(),name);
        if(!tensor || id<0 || !ggml_is_contiguous(tensor))throw std::runtime_error("missing weight tensor");
        start=gguf_get_data_offset(meta.get())+gguf_get_tensor_offset(meta.get(),id);
        if(start>size || ggml_nbytes(tensor)>size-start)throw std::runtime_error("weight outside file");
    }
    void row(size_t offset,void * out,size_t count) {
        if(offset>size || count>size-offset)throw std::runtime_error("row outside model");
        file.seekg(offset);if(!file.read(static_cast<char *>(out),count))throw std::runtime_error("truncated weight row");
    }
};

int main(int argc,char ** argv) {
    try {
        if(argc<6 || argc>69)throw std::runtime_error("usage: gguf-audit-expert-scale BASE CANDIDATE TENSOR FACTOR ID...");
        input base(argv[1],argv[3]),candidate(argv[2],argv[3]);auto * t=base.tensor;
        size_t consumed=0;double factor=std::stod(argv[4],&consumed);
        if(consumed!=std::strlen(argv[4]) || !std::isfinite(factor) || factor<=0 || factor>2)throw std::runtime_error("invalid factor");
        if(!ggml_are_same_shape(t,candidate.tensor) || t->type!=candidate.tensor->type || t->ne[3]!=1 ||
           t->ne[0]<1 || t->ne[0]>4096 || t->ne[1]<1 || t->ne[1]>32768 || t->ne[2]<1 || t->ne[2]>1024 ||
           (t->type!=GGML_TYPE_F32 && t->type!=GGML_TYPE_F16 && t->type!=GGML_TYPE_Q3_K))throw std::runtime_error("unsupported weight layout");
        std::set<int> ids;
        for(int i=5;i<argc;i++) {
            std::string value=argv[i];if(value.empty() || value.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("invalid expert ID");
            int id=std::stoi(value);if(id>=t->ne[2] || !ids.insert(id).second)throw std::runtime_error("invalid or duplicate expert ID");
        }
        const auto width=t->ne[0],rows=t->ne[1];size_t row_bytes=ggml_row_size(t->type,width),matrix_bytes=row_bytes*rows;
        std::vector<char> raw(row_bytes);std::vector<float> a(width),b(width);
        const auto decode=[&](input & model,size_t offset,std::vector<float> & values){
            model.row(offset,raw.data(),raw.size());
            if(t->type==GGML_TYPE_F32)std::memcpy(values.data(),raw.data(),width*4);
            else ggml_get_type_traits(t->type)->to_float(raw.data(),values.data(),width);
        };
        double maximum=0,squared=0,max_weight=0;size_t elements=0;json experts=json::array();
        for(auto id:ids) {
            double local=0;
            for(int64_t row=0;row<rows;row++) {
                decode(base,base.start+id*matrix_bytes+row*row_bytes,a);
                decode(candidate,candidate.start+id*matrix_bytes+row*row_bytes,b);
                for(int64_t d=0;d<width;d++) {
                    if(!std::isfinite(a[d]) || !std::isfinite(b[d]))throw std::runtime_error("nonfinite expert weights");
                    double error=double(b[d])-factor*a[d];maximum=std::max(maximum,std::abs(error));
                    local=std::max(local,std::abs(error));squared+=error*error;max_weight=std::max(max_weight,std::abs(double(a[d])));++elements;
                }
            }
            experts.push_back({{"expert_id",id},{"max_abs_scale_error",local}});
        }
        std::cout<<json({{"schema",1},{"llama_cpp_commit",GGUF_DEBUGGER_LLAMA_COMMIT},{"expert_ids",ids},{"factor",factor},
          {"decoded_elements",elements},{"type",ggml_type_name(t->type)},{"max_abs_scale_error",maximum},
          {"rms_scale_error",std::sqrt(squared/elements)},{"max_abs_original_weight",max_weight},{"experts",experts}}).dump()<<'\n';
        return 0;
    }catch(const std::exception & error){std::cerr<<error.what()<<'\n';return 1;}
}
