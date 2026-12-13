// Test a linear gate edit on bounded recorded operands; never write a model.
#include "weight_product_reference.h"
#include "q3_locked_codes.h"
#include "json.hpp"
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

using json = nlohmann::json;
constexpr size_t input_limit = 32*1024*1024;

static uint64_t integer(const json & value) {
    if (!value.is_number_integer() || (!value.is_number_unsigned() && value.get<int64_t>() < 0))
        throw std::runtime_error("expected a nonnegative integer");
    return value.get<uint64_t>();
}

static std::vector<uint8_t> read(const json & item, size_t expected, size_t & total) {
    const auto file = item.at("file").get<std::string>();
    const auto offset = integer(item.at("offset_bytes")), bytes = integer(item.at("bytes"));
    const auto size = std::filesystem::file_size(file);
    if (bytes != expected || offset > size || bytes > size-offset || bytes > input_limit-total)
        throw std::runtime_error("operand exceeds its file range or 32 MiB total budget");
    total += bytes;
    std::vector<uint8_t> out(bytes);
    std::ifstream input(file,std::ios::binary);input.seekg(offset);
    if (!input.read(reinterpret_cast<char *>(out.data()),bytes)) throw std::runtime_error("incomplete operand");
    return out;
}

static std::vector<float> floats(const json & item, size_t count, size_t & total) {
    const auto bytes = read(item,count*sizeof(float),total);
    std::vector<float> values(count);std::memcpy(values.data(),bytes.data(),bytes.size());
    if (std::any_of(values.begin(),values.end(),[](float v){return !std::isfinite(v);}))
        throw std::runtime_error("nonfinite recorded operand");
    return values;
}

static json difference(const std::vector<float> & base, const std::vector<float> & after,
                       const std::vector<float> & desired, bool delta_only = false) {
    double error2=0,desired2=0,actual2=0,inner=0,maximum=0;
    for (size_t i=0;i<base.size();++i) {
        const double actual=delta_only ? after[i] : double(after[i])-base[i];
        const double error=actual-desired[i];
        error2+=error*error;desired2+=double(desired[i])*desired[i];actual2+=actual*actual;
        inner+=actual*desired[i];maximum=std::max(maximum,std::abs(error));
    }
    return {{"desired_delta_l2",std::sqrt(desired2)},{"actual_delta_l2",std::sqrt(actual2)},
        {"delta_l2_error",std::sqrt(error2)},{"max_abs_delta_error",maximum},
        {"relative_delta_l2_error",desired2 ? json(std::sqrt(error2/desired2)) : json(nullptr)},
        {"projection_gain",desired2 ? json(inner/desired2) : json(nullptr)}};
}

struct state {
    std::string name,backend;
    std::vector<float> input,observed,base,roundtrip,merged,desired,ideal_delta;
    std::unique_ptr<cpu_product_reference> cpu;
    double key=0,effective_key=0;
};

int main() {
    try {
        const uint32_t endian=1;
        if (!*reinterpret_cast<const uint8_t *>(&endian)) throw std::runtime_error("little-endian host required");
        std::vector<char> message(65537);std::cin.read(message.data(),message.size());
        if (std::cin.gcount()>65536) throw std::runtime_error("request exceeds 64 KiB");
        const auto request=json::parse(message.data(),message.data()+std::cin.gcount());
        if (request.at("activation")!="linear") throw std::runtime_error("nonlinear keys cannot be merged as a fixed B A matrix");
        const auto width=integer(request.at("width")),hidden=integer(request.at("hidden"));
        ggml_type type=GGML_TYPE_COUNT;
        for (auto candidate:{GGML_TYPE_F32,GGML_TYPE_F16,GGML_TYPE_Q3_K})
            if (request.at("weight_type")==ggml_type_name(candidate)) type=candidate;
        const double gain=request.at("gain").get<double>();
        const std::string encoding=request.value("encoding_mode",std::string("reencode"));
        if ((encoding!="reencode" && encoding!="q3_locked_scales") ||
                (encoding=="q3_locked_scales" && (type!=GGML_TYPE_Q3_K || ggml_blck_size(type)!=256 || ggml_type_size(type)!=110)))
            throw std::runtime_error("use reencode or q3_locked_scales with canonical Q3_K weights");
        if (request.at("gain").is_boolean() || !std::isfinite(gain) || std::abs(gain)>2 ||
                width<1 || width>4096 || hidden<1 || hidden>8192 || type==GGML_TYPE_COUNT || width%ggml_blck_size(type))
            throw std::runtime_error("unsupported bounded linear gate dimensions, type or gain");
        const size_t row_bytes=ggml_row_size(type,width),matrix_bytes=row_bytes*hidden;
        if (matrix_bytes>16*1024*1024 || !request.at("states").is_array() || request.at("states").empty() || request.at("states").size()>32)
            throw std::runtime_error("use <=16 MiB matrix and <=32 recorded states");
        if (2*matrix_bytes+request.at("states").size()*hidden*5*sizeof(float)>16*1024*1024)
            throw std::runtime_error("probe artifacts exceed 16 MiB");
        size_t total=0;
        const auto original=read(request.at("weight"),matrix_bytes,total);
        const auto key=floats(request.at("key"),width,total),delta=floats(request.at("delta"),hidden,total);
        for (const auto & vector:{key,delta})
            if (std::any_of(vector.begin(),vector.end(),[](float v){return std::abs(v)>16;}))
                throw std::runtime_error("gate key/delta exceed +/-16");
        ggml_cpu_init();
        std::vector<state> states;
        for (const auto & item:request.at("states")) {
            state s;s.name=item.at("id").get<std::string>();s.backend=item.at("backend").get<std::string>();
            if (s.name.size()>256 || (s.backend!="cpu" && s.backend!="metal")) throw std::runtime_error("invalid recorded state identity/backend");
            s.input=floats(item.at("input"),width,total);s.observed=floats(item.at("reference"),hidden,total);
            if (s.backend=="cpu") s.cpu=std::make_unique<cpu_product_reference>(type,s.input);
            for (size_t i=0;i<width;++i) {
                s.key+=double(key[i])*s.input[i];
                s.effective_key+=double(key[i])*(s.cpu ? s.cpu->effective_input[i] : s.input[i]);
            }
            s.base.resize(hidden);s.roundtrip.resize(hidden);s.merged.resize(hidden);s.desired.resize(hidden);s.ideal_delta.resize(hidden);
            states.push_back(std::move(s));
        }
        std::string prefix=request.at("output_prefix").get<std::string>();
        const std::array<std::string,3> paths={prefix+".roundtrip.bin",prefix+".merged.bin",prefix+".products.bin"};
        for (const auto & path:paths) if (std::filesystem::exists(path)) throw std::runtime_error("probe output already exists");
        std::array<std::ofstream,3> outputs;
        for (size_t i=0;i<paths.size();++i) {
            outputs[i].open(paths[i],std::ios::binary);
            if (!outputs[i]) throw std::runtime_error("could not create probe artifact");
        }
        const auto * codec=ggml_get_type_traits(type);const auto * cpu_codec=ggml_get_type_traits_cpu(type);
        if (!cpu_codec->from_float) throw std::runtime_error("weight encoder unavailable");
        std::vector<float> old(width),proposed(width),roundtrip(width),merged(width);
        std::vector<uint8_t> encoded0(row_bytes),encoded1(row_bytes);
        size_t changed_roundtrip=0,changed_merged=0,changed_codes=0,protected_scale_bytes=0;
        double max_weight_error=0,weight_error2=0;
        const auto decode=[&](const uint8_t * bytes,std::vector<float> & values){
            if (type==GGML_TYPE_F32) std::memcpy(values.data(),bytes,row_bytes);
            else codec->to_float(bytes,values.data(),width);
            if (std::any_of(values.begin(),values.end(),[](float v){return !std::isfinite(v);}))
                throw std::runtime_error("nonfinite decoded weight");
        };
        for (size_t row=0;row<hidden;++row) {
            const auto * raw=original.data()+row*row_bytes;decode(raw,old);
            for (size_t i=0;i<width;++i) {
                proposed[i]=float(double(old[i])+gain*double(delta[row])*key[i]);
                if (!std::isfinite(proposed[i])) throw std::runtime_error("nonfinite merged weight");
            }
            cpu_codec->from_float(old.data(),encoded0.data(),width);
            if (gain==0 || std::memcmp(old.data(),proposed.data(),width*sizeof(float))==0)
                std::memcpy(encoded1.data(),raw,row_bytes);
            else if (encoding=="q3_locked_scales") q3_locked::nearest(raw,proposed.data(),encoded1.data(),width);
            else cpu_codec->from_float(proposed.data(),encoded1.data(),width);
            if (encoding=="q3_locked_scales") {
                for (size_t block=0;block<width/256;++block) {
                    if (std::memcmp(raw+block*110+96,encoded1.data()+block*110+96,14))
                        throw std::runtime_error("Q3_K candidate changed original scale bytes");
                    protected_scale_bytes+=14;
                }
            }
            decode(encoded0.data(),roundtrip);decode(encoded1.data(),merged);
            for (size_t b=0;b<row_bytes;++b) {
                changed_roundtrip+=raw[b]!=encoded0[b];changed_merged+=raw[b]!=encoded1[b];
            }
            for (size_t i=0;i<width;++i) {
                const double error=double(merged[i])-proposed[i];
                max_weight_error=std::max(max_weight_error,std::abs(error));weight_error2+=error*error;
                changed_codes+=merged[i]!=old[i];
            }
            outputs[0].write(reinterpret_cast<const char *>(encoded0.data()),row_bytes);
            outputs[1].write(reinterpret_cast<const char *>(encoded1.data()),row_bytes);
            for (auto & s:states) {
                double a=0,b=0,c=0,d=0;
                for (size_t i=0;i<width;++i) {
                    const auto x=s.cpu ? s.cpu->effective_input[i] : s.input[i];
                    if (!s.cpu) {a+=double(old[i])*x;b+=double(roundtrip[i])*x;c+=double(merged[i])*x;}
                    d+=(double(proposed[i])-old[i])*x;
                }
                s.base[row]=s.cpu ? s.cpu->dot(raw) : float(a);
                s.roundtrip[row]=s.cpu ? s.cpu->dot(encoded0.data()) : float(b);
                s.merged[row]=s.cpu ? s.cpu->dot(encoded1.data()) : float(c);
                s.desired[row]=float(gain*delta[row]*s.key);s.ideal_delta[row]=float(d);
                if (!std::isfinite(s.base[row]) || !std::isfinite(s.roundtrip[row]) || !std::isfinite(s.merged[row]) ||
                        !std::isfinite(s.desired[row]) || !std::isfinite(s.ideal_delta[row]))
                    throw std::runtime_error("nonfinite probe product");
            }
        }
        json rows=json::array();size_t offset=0;
        for (const auto & s:states) {
            double maximum=0;
            for (size_t i=0;i<hidden;++i) maximum=std::max(maximum,std::abs(double(s.base[i])-s.observed[i]));
            json storage=json::object();
            for (const auto & item:std::array<std::pair<const char *,const std::vector<float> *>,5>{{
                    {"base",&s.base},{"roundtrip",&s.roundtrip},{"merged",&s.merged},{"desired_delta",&s.desired},{"ideal_weight_delta",&s.ideal_delta}}}) {
                storage[item.first]={{"offset_bytes",offset},{"bytes",hidden*sizeof(float)}};
                outputs[2].write(reinterpret_cast<const char *>(item.second->data()),hidden*sizeof(float));offset+=hidden*sizeof(float);
            }
            const std::vector<float> zeros(hidden,0);
            rows.push_back({{"id",s.name},{"backend",s.backend},{"source_reference_max_abs",maximum},
                {"key_coefficient_f32",s.key},{"key_coefficient_effective_input",s.effective_key},
                {"roundtrip_drift",difference(s.base,s.roundtrip,zeros)},
                {"merged_effect",difference(s.base,s.merged,s.desired)},
                {"unquantized_weight_effect",difference(s.base,s.ideal_delta,s.desired,true)},{"products",storage}});
        }
        for (auto & stream:outputs) {stream.flush();if (!stream) throw std::runtime_error("could not flush complete probe artifact");}
        std::cout<<json({{"schema",1},{"weight_type",ggml_type_name(type)},{"width",width},{"hidden",hidden},
            {"encoding_mode",encoding},{"protected_scale_bytes",protected_scale_bytes},
            {"scale_bytes_unchanged",encoding=="q3_locked_scales" ? json(true) : json(nullptr)},
            {"input_bytes",total},{"matrix_bytes",matrix_bytes},{"gain",gain},{"states",rows},
            {"roundtrip_changed_bytes",changed_roundtrip},{"merged_changed_bytes",changed_merged},
            {"merged_changed_weight_values",changed_codes},{"max_abs_weight_encoding_error",max_weight_error},
            {"rms_weight_encoding_error",std::sqrt(weight_error2/(width*hidden))},
            {"artifacts",{{"roundtrip",paths[0]},{"merged",paths[1]},{"products",paths[2]}}},
            {"scope","Recorded matrix-product references only. CPU uses type-trait input quantization; Metal recordings use decoded-F32 dot, not a new GPU execution. Linear B A proposal, unchanged parameter count, no full model export or response test."}}).dump()<<'\n';
        return 0;
    } catch (const std::exception & error) {std::cerr<<error.what()<<'\n';return 1;}
}
