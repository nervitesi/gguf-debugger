// Bounded code-only cycles whose two protected Q8_K integer group dots are zero.
#include "q3_locked_codes.h"
#include "weight_product_reference.h"
#include "json.hpp"
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>

using json=nlohmann::json;
constexpr size_t input_limit=32*1024*1024,artifact_limit=16*1024*1024;

static size_t integer(const json & v) {
    if(!v.is_number_integer() || (v.is_number_integer() && !v.is_number_unsigned() && v.get<int64_t>()<0))
        throw std::runtime_error("expected nonnegative integer");
    return v.get<size_t>();
}
static std::vector<uint8_t> read(const json & item,size_t expected,size_t & total) {
    const std::string path=item.at("file");const auto offset=integer(item.at("offset_bytes")),bytes=integer(item.at("bytes"));
    const auto size=std::filesystem::file_size(path);
    if(bytes!=expected || offset>size || bytes>size-offset || bytes>input_limit-total)throw std::runtime_error("operand range/input cap exceeded");
    total+=bytes;std::vector<uint8_t> out(bytes);std::ifstream f(path,std::ios::binary);f.seekg(offset);
    if(!f.read(reinterpret_cast<char *>(out.data()),bytes))throw std::runtime_error("truncated operand");return out;
}
static std::vector<float> floats(const json & item,size_t width,size_t & total) {
    const auto raw=read(item,width*4,total);std::vector<float> out(width);std::memcpy(out.data(),raw.data(),raw.size());
    for(float value:out)if(!std::isfinite(value))throw std::runtime_error("nonfinite input");return out;
}
static std::vector<int> q8_codes(const cpu_product_reference & ref,size_t width) {
    if(ref.input_type!=GGML_TYPE_Q8_K || ref.encoded.size()!=width/256*292)throw std::runtime_error("expected canonical Q8_K");
    std::vector<int> out(width);
    for(size_t i=0;i<width;i++){int8_t value;std::memcpy(&value,ref.encoded.data()+i/256*292+4+i%256,1);out[i]=value;}
    return out;
}
static std::string hex(const std::vector<uint8_t> & raw) {
    static const char * digits="0123456789abcdef";std::string out;out.reserve(raw.size()*2);
    for(auto value:raw){out+=digits[value>>4];out+=digits[value&15];}return out;
}
struct cycle {std::array<size_t,4> columns;size_t group;double cpu,metal,capacity;};

int main() {
    try {
        const uint32_t endian=1;if(!*reinterpret_cast<const uint8_t *>(&endian))throw std::runtime_error("little-endian required");
        std::vector<char> message(262145);std::cin.read(message.data(),message.size());
        if(std::cin.gcount()>262144)throw std::runtime_error("request exceeds256 KiB");
        auto request=json::parse(message.data(),message.data()+std::cin.gcount());
        const auto width=integer(request.at("width")),hidden=integer(request.at("hidden"));
        const auto max_steps=integer(request.at("max_cycles_per_row")),per_group=integer(request.at("templates_per_group"));
        if(!width || width>4096 || width%256 || !hidden || hidden>8192 || !max_steps || max_steps>256 || !per_group || per_group>16)
            throw std::runtime_error("invalid bounded Q3 cycle geometry/limits");
        const auto rb=width/256*110,mb=rb*hidden;
        if(mb>8*1024*1024)throw std::runtime_error("selected matrix exceeds8 MiB");
        const double penalty=request.at("weight_l2_penalty").get<double>(),minimum=request.at("minimum_objective_decrease").get<double>();
        if(!std::isfinite(penalty) || penalty<0 || penalty>1 || !std::isfinite(minimum) || minimum<0 || minimum>1e-6)
            throw std::runtime_error("invalid objective parameters");
        const std::string prefix=request.at("output_prefix");
        const std::string merged_file=prefix+".merged.bin",products_file=prefix+".products.bin";
        if(std::filesystem::exists(merged_file) || std::filesystem::exists(products_file))throw std::runtime_error("outputs already exist");
        size_t total=0;auto original=read(request.at("source"),mb,total),target=read(request.at("target"),mb,total),modified=original;
        for(size_t i=0;i<mb;i+=110)if(std::memcmp(original.data()+i+96,target.data()+i+96,14))throw std::runtime_error("target changed original Q3 scales");
        const auto & inputs=request.at("inputs");
        if(!inputs.is_array() || inputs.size()!=4)throw std::runtime_error("requires two protected CPU,one edit CPU,one edit Metal input");
        std::vector<std::vector<float>> norm;
        for(const auto & item:inputs)norm.push_back(floats(item,width,total));
        ggml_cpu_init();std::vector<std::unique_ptr<cpu_product_reference>> refs;
        for(size_t s=0;s<3;s++)refs.push_back(std::make_unique<cpu_product_reference>(GGML_TYPE_Q3_K,norm[s]));
        const auto q0=q8_codes(*refs[0],width),q1=q8_codes(*refs[1],width);
        std::vector<cycle> templates;size_t all_cycles=0,nonzero_cycles=0;
        for(size_t group=0;group<width/16;group++) {
            const size_t start=group*16;using pair=std::pair<size_t,size_t>;
            std::map<std::pair<int,int>,std::vector<pair>> buckets;
            for(size_t i=0;i<16;i++)for(size_t j=i+1;j<16;j++)buckets[{q0[start+i]+q0[start+j],q1[start+i]+q1[start+j]}].push_back({i,j});
            std::vector<cycle> candidates;
            for(const auto & item:buckets)for(size_t a=0;a<item.second.size();a++)for(size_t b=a+1;b<item.second.size();b++) {
                const auto p=item.second[a],q=item.second[b];
                if(p.first==q.first || p.first==q.second || p.second==q.first || p.second==q.second)continue;
                ++all_cycles;std::array<size_t,4> c={start+p.first,start+p.second,start+q.first,start+q.second};
                const auto & effective=refs[2]->effective_input;
                const double cpu=double(effective[c[0]])+effective[c[1]]-effective[c[2]]-effective[c[3]];
                const double metal=double(norm[3][c[0]])+norm[3][c[1]]-norm[3][c[2]]-norm[3][c[3]];
                const double capacity=cpu*cpu+metal*metal;
                if(capacity>0){++nonzero_cycles;candidates.push_back({c,group,cpu,metal,capacity});}
            }
            std::sort(candidates.begin(),candidates.end(),[](const cycle & a,const cycle & b){return a.capacity!=b.capacity ? a.capacity>b.capacity : a.columns<b.columns;});
            if(candidates.size()>per_group)candidates.resize(per_group);templates.insert(templates.end(),candidates.begin(),candidates.end());
        }
        std::vector<float> products(hidden*10),decoded(width);std::vector<size_t> steps(hidden);json samples=json::array();
        size_t legal_initial=0,accepted=0,changed_codes=0,integer_violations=0,bit_differences=0;double initial2=0,final2=0,weight2=0,max_protected=0,max_prediction_error=0;
        auto f32_product=[&](const uint8_t * row,const std::vector<float> & x) {
            ggml_get_type_traits(GGML_TYPE_Q3_K)->to_float(row,decoded.data(),width);double sum=0;
            for(size_t i=0;i<width;i++)sum+=double(decoded[i])*x[i];return float(sum);
        };
        for(size_t row=0;row<hidden;row++) {
            const auto * before=original.data()+row*rb,* goal=target.data()+row*rb;auto * after=modified.data()+row*rb;
            std::vector<int> source_codes(width),codes(width);std::vector<double> scales(width/16);
            for(size_t col=0;col<width;col++)source_codes[col]=codes[col]=q3_locked::code(before+col/256*110,col%256);
            for(size_t g=0;g<width/16;g++)scales[g]=q3_locked::scale(before+g/16*110,(g%16)*16);
            for(size_t s=0;s<3;s++)products[s*hidden+row]=refs[s]->dot(before);
            products[3*hidden+row]=f32_product(before,norm[3]);
            const float target_cpu=refs[2]->dot(goal),target_metal=f32_product(goal,norm[3]);
            const double y0=double(target_cpu)-products[2*hidden+row],y1=double(target_metal)-products[3*hidden+row];
            products[8*hidden+row]=target_cpu;products[9*hidden+row]=target_metal;
            double r0=y0,r1=y1;initial2+=r0*r0+r1*r1;
            for(size_t iteration=0;iteration<max_steps;iteration++) {
                double best=minimum;const cycle * chosen=nullptr;int chosen_sign=0;
                for(const auto & c:templates) {
                    const double factor=scales[c.group];if(!factor)continue;
                    for(int sign:{1,-1}) {
                        bool legal=true;int cross=0;
                        for(size_t j=0;j<4;j++){const int delta=sign*(j<2?1:-1),value=codes[c.columns[j]]+delta;
                            if(value< -4 || value>3){legal=false;break;}cross+=delta*(codes[c.columns[j]]-source_codes[c.columns[j]]);}
                        if(!legal)continue;if(iteration==0)++legal_initial;
                        const double v0=sign*factor*c.cpu,v1=sign*factor*c.metal;
                        const double gain=r0*v0+r1*v1-.5*(v0*v0+v1*v1)-.5*penalty*factor*factor*(4+2*cross);
                        if(gain>best){best=gain;chosen=&c;chosen_sign=sign;}
                    }
                }
                if(!chosen)break;
                std::array<int,4> previous;
                for(size_t j=0;j<4;j++)previous[j]=codes[chosen->columns[j]];
                for(size_t j=0;j<4;j++){const auto col=chosen->columns[j];codes[col]+=chosen_sign*(j<2?1:-1);q3_locked::set_code(after+col/256*110,col%256,codes[col]);}
                if(samples.size()<32) {
                    std::array<int,4> next;for(size_t j=0;j<4;j++)next[j]=codes[chosen->columns[j]];
                    samples.push_back({{"row",row},{"columns",chosen->columns},{"before_codes",previous},{"after_codes",next},
                        {"scale",scales[chosen->group]},{"quant_block_offset_in_matrix",row*rb+chosen->columns[0]/256*110},
                        {"predicted_cpu_edit_delta",chosen_sign*scales[chosen->group]*chosen->cpu},
                        {"predicted_metal_edit_delta",chosen_sign*scales[chosen->group]*chosen->metal}});
                }
                r0-=chosen_sign*scales[chosen->group]*chosen->cpu;r1-=chosen_sign*scales[chosen->group]*chosen->metal;
                ++steps[row];++accepted;
            }
            for(size_t s=0;s<3;s++)products[(4+s)*hidden+row]=refs[s]->dot(after);
            products[7*hidden+row]=f32_product(after,norm[3]);
            for(size_t s=0;s<2;s++) {
                const float a=products[s*hidden+row],b=products[(4+s)*hidden+row];bit_differences+=std::memcmp(&a,&b,4)!=0;
                max_protected=std::max(max_protected,std::abs(double(a)-b));
            }
            for(size_t col=0;col<width;col++){changed_codes+=codes[col]!=source_codes[col];const double value=scales[col/16]*(codes[col]-source_codes[col]);weight2+=value*value;}
            for(size_t start=0;start<width;start+=16) {
                int sum0=0,sum1=0;for(size_t j=0;j<16;j++){const int delta=codes[start+j]-source_codes[start+j];sum0+=delta*q0[start+j];sum1+=delta*q1[start+j];}
                integer_violations+=sum0!=0 || sum1!=0;
            }
            const double e0=double(products[8*hidden+row])-products[6*hidden+row],e1=double(products[9*hidden+row])-products[7*hidden+row];final2+=e0*e0+e1*e1;
            max_prediction_error=std::max({max_prediction_error,std::abs(e0-r0),std::abs(e1-r1)});
            if((row+1)%64==0 || row+1==hidden)std::cerr<<"cycles rows "<<row+1<<"/"<<hidden<<" accepted "<<accepted<<'\n';
        }
        for(size_t i=0;i<mb;i+=110)if(std::memcmp(original.data()+i+96,modified.data()+i+96,14))throw std::runtime_error("cycle changed scale bytes");
        for(float value:products)if(!std::isfinite(value))throw std::runtime_error("nonfinite computed product");
        if(modified.size()+products.size()*4>artifact_limit)throw std::runtime_error("output artifact budget exceeded");
        std::ofstream merged(merged_file,std::ios::binary);merged.write(reinterpret_cast<const char *>(modified.data()),modified.size());merged.close();
        std::ofstream product_file(products_file,std::ios::binary);product_file.write(reinterpret_cast<const char *>(products.data()),products.size()*4);product_file.close();
        if(!merged || !product_file)throw std::runtime_error("artifact write failed");
        std::cout<<json({{"schema",1},{"algorithm","balanced_four_code_cycles_q3_v1"},{"width",width},{"hidden",hidden},
            {"templates_per_group",per_group},{"max_cycles_per_row",max_steps},{"weight_l2_penalty",penalty},{"minimum_objective_decrease",minimum},
            {"all_balanced_cycles",all_cycles},{"nonzero_edit_cycles",nonzero_cycles},{"selected_templates",templates.size()},
            {"legal_initial_orientations",legal_initial},{"accepted_cycles",accepted},{"cycles_per_row",steps},{"changed_codes",changed_codes},
            {"sample_cycles",samples},
            {"protected_bit_differences",bit_differences},{"protected_max_abs",max_protected},{"integer_constraint_violations",integer_violations},
            {"scale_bytes_unchanged",true},{"protected_scale_bytes",mb/110*14},{"numeric_gates_passed",bit_differences==0 && integer_violations==0},
            {"initial_target_error_l2",std::sqrt(initial2)},{"final_target_error_l2",std::sqrt(final2)},{"weight_delta_l2",std::sqrt(weight2)},
            {"max_prediction_error",max_prediction_error},{"cpu_input_encoded_hex",{hex(refs[0]->encoded),hex(refs[1]->encoded),hex(refs[2]->encoded)}},
            {"artifacts",{{"merged",merged_file},{"products",products_file}}},{"products_layout","F32 state-major;source4,modified4,parent2edit;hidden values each"},
            {"input_bytes",total},{"model_written",false},{"model_processes",0},
            {"scope","Static CPU type-trait products and decoded-F32 Metal references;no Metal or full-model execution,no global optimum or quality claim"}}).dump(2)<<'\n';
        return 0;
    }catch(const std::exception & error){std::cerr<<error.what()<<'\n';return 1;}
}
