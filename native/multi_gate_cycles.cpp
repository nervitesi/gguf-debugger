// Separate v3 planner: two exact CPU products and multiple explicit references.
#include "q3_locked_codes.h"
#include "weight_product_reference.h"
#include "json.hpp"
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>

using json=nlohmann::json;
constexpr size_t input_limit=32*1024*1024,artifact_limit=16*1024*1024;
constexpr const char * algorithm="multi_context_four_code_cycles_q3_v3";
static size_t integer(const json & v) {
    if(!v.is_number_integer() || (!v.is_number_unsigned() && v.get<int64_t>()<0))throw std::runtime_error("expected nonnegative integer");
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
    for(float v:out)if(!std::isfinite(v))throw std::runtime_error("nonfinite input");return out;
}
static std::vector<int> q8_codes(const cpu_product_reference & ref,size_t width) {
    if(ref.input_type!=GGML_TYPE_Q8_K || ref.encoded.size()!=width/256*292)throw std::runtime_error("expected canonical Q8_K");
    std::vector<int> out(width);for(size_t i=0;i<width;i++){int8_t v;std::memcpy(&v,ref.encoded.data()+i/256*292+4+i%256,1);out[i]=v;}return out;
}
static std::string hex(const std::vector<uint8_t> & raw) {
    static const char * digits="0123456789abcdef";std::string out;for(auto v:raw){out+=digits[v>>4];out+=digits[v&15];}return out;
}
using key=std::pair<std::array<size_t,4>,std::array<int,4>>;
struct cycle {key identity;size_t group;std::vector<double> effect;double capacity;};
static std::string family(const std::array<int,4> & c) {
    int sum=0;for(int v:c){if(std::abs(v)==2)return "weighted";sum+=v;}return sum?"other_unit":"balanced_unit";
}

int main() {
    try {
        const uint32_t endian=1;if(!*reinterpret_cast<const uint8_t *>(&endian))throw std::runtime_error("little-endian required");
        std::vector<char> message(262145);std::cin.read(message.data(),message.size());
        if(std::cin.gcount()>262144)throw std::runtime_error("request exceeds256 KiB");
        const auto request=json::parse(message.data(),message.data()+std::cin.gcount());
        if(request.at("algorithm")!=algorithm)throw std::runtime_error("explicit v3 algorithm required");
        const auto width=integer(request.at("width")),hidden=integer(request.at("hidden"));
        const auto max_steps=integer(request.at("max_cycles_per_row")),per_group=integer(request.at("templates_per_group"));
        if(!width || width>4096 || width%256 || !hidden || hidden>8192 || !max_steps || max_steps>256 || !per_group || per_group>256)
            throw std::runtime_error("invalid multi-context geometry/limits");
        const auto rb=width/256*110,mb=rb*hidden;if(mb>8*1024*1024)throw std::runtime_error("selected matrix exceeds8 MiB");
        const double penalty=request.at("weight_l2_penalty").get<double>(),minimum=request.at("minimum_objective_decrease").get<double>();
        if(!std::isfinite(penalty) || penalty<0 || penalty>1 || !std::isfinite(minimum) || minimum<0 || minimum>1e-6)throw std::runtime_error("invalid objective parameters");
        const auto & protected_inputs=request.at("protected_inputs"),& objectives=request.at("objective_inputs");
        if(!protected_inputs.is_array() || protected_inputs.size()!=2 || !objectives.is_array() || objectives.empty() || objectives.size()>8)
            throw std::runtime_error("requires two CPU protected inputs and one to eight objective inputs");
        const size_t m=objectives.size(),n=2+m,states=2*n+m;
        const std::string prefix=request.at("output_prefix"),merged_file=prefix+".merged.bin",products_file=prefix+".products.bin",templates_file=prefix+".templates.bin";
        for(const auto & file:{merged_file,products_file,templates_file})if(std::filesystem::exists(file))throw std::runtime_error("outputs already exist");
        size_t total=0;const auto original=read(request.at("source"),mb,total),target=read(request.at("target"),mb,total);auto modified=original;
        for(size_t i=0;i<mb;i+=110)if(std::memcmp(original.data()+i+96,target.data()+i+96,14))throw std::runtime_error("target changed original Q3 scales");
        ggml_cpu_init();std::vector<std::vector<float>> norm,effective;std::vector<std::unique_ptr<cpu_product_reference>> refs;
        std::vector<bool> cpu,target_reference;std::vector<double> weights;json encoded=json::array();
        for(const auto & item:protected_inputs) {
            norm.push_back(floats(item,width,total));refs.push_back(std::make_unique<cpu_product_reference>(GGML_TYPE_Q3_K,norm.back()));
            effective.push_back(refs.back()->effective_input);cpu.push_back(true);encoded.push_back(hex(refs.back()->encoded));
        }
        bool has_target=false;
        for(const auto & item:objectives) {
            const std::string backend=item.at("backend"),reference=item.at("reference");const double weight=item.at("weight").get<double>();
            if((backend!="cpu" && backend!="metal") || (reference!="source" && reference!="target") || !std::isfinite(weight) || weight<=0 || weight>16)
                throw std::runtime_error("invalid objective backend/reference/weight");
            norm.push_back(floats(item,width,total));cpu.push_back(backend=="cpu");target_reference.push_back(reference=="target");weights.push_back(weight);has_target=has_target || target_reference.back();
            if(cpu.back()){refs.push_back(std::make_unique<cpu_product_reference>(GGML_TYPE_Q3_K,norm.back()));effective.push_back(refs.back()->effective_input);encoded.push_back(hex(refs.back()->encoded));}
            else {refs.push_back(nullptr);effective.push_back(norm.back());encoded.push_back(nullptr);}
        }
        if(!has_target)throw std::runtime_error("at least one target objective is required");
        const auto q0=q8_codes(*refs[0],width),q1=q8_codes(*refs[1],width);
        std::vector<cycle> templates;size_t all_nonzero=0,truncated=0,max_group=0;std::vector<size_t> group_counts;
        std::map<std::string,size_t> all_families={{"balanced_unit",0},{"other_unit",0},{"weighted",0}},selected_families=all_families;
        for(size_t group=0;group<width/16;group++) {
            const auto start=group*16;bool zero=true;for(size_t s=0;s<m;s++)for(size_t j=0;j<16;j++)zero=zero && effective[2+s][start+j]==0;
            if(zero){group_counts.push_back(0);continue;}
            using pair=std::array<int,4>;std::map<std::pair<int,int>,std::vector<pair>> buckets;
            for(int i=0;i<16;i++)for(int j=i+1;j<16;j++)for(int a:{-2,-1,1,2})for(int b:{-2,-1,1,2})
                buckets[{a*q0[start+i]+b*q0[start+j],a*q1[start+i]+b*q1[start+j]}].push_back({i,j,a,b});
            std::set<key> unique;std::vector<cycle> candidates;
            for(const auto & bucket:buckets)for(size_t a=0;a<bucket.second.size();a++)for(size_t b=a+1;b<bucket.second.size();b++) {
                const auto & p=bucket.second[a];const auto & q=bucket.second[b];if(p[0]==q[0] || p[0]==q[1] || p[1]==q[0] || p[1]==q[1])continue;
                std::array<std::pair<size_t,int>,4> ordered={{{start+p[0],p[2]},{start+p[1],p[3]},{start+q[0],-q[2]},{start+q[1],-q[3]}}};std::sort(ordered.begin(),ordered.end());
                int divisor=0;for(const auto & v:ordered)divisor=std::gcd(divisor,std::abs(v.second));const int sign=ordered[0].second>0?1:-1;
                key k;for(size_t j=0;j<4;j++){k.first[j]=ordered[j].first;k.second[j]=sign*ordered[j].second/divisor;}
                std::vector<double> effect(m);double capacity=0;
                for(size_t s=0;s<m;s++){for(size_t j=0;j<4;j++)effect[s]+=double(k.second[j])*effective[2+s][k.first[j]];capacity+=weights[s]*effect[s]*effect[s];}
                if(!capacity || !unique.insert(k).second)continue;
                if(candidates.size()>=8192 || all_nonzero+candidates.size()>=131072)throw std::runtime_error("template enumeration cap exceeded;no silent truncation");
                candidates.push_back({k,group,effect,capacity});
            }
            group_counts.push_back(candidates.size());max_group=std::max(max_group,candidates.size());all_nonzero+=candidates.size();for(const auto & c:candidates)++all_families[family(c.identity.second)];
            std::sort(candidates.begin(),candidates.end(),[](const cycle & a,const cycle & b){return a.capacity!=b.capacity?a.capacity>b.capacity:a.identity<b.identity;});
            if(candidates.size()>per_group){truncated+=candidates.size()-per_group;candidates.resize(per_group);}
            for(const auto & c:candidates)++selected_families[family(c.identity.second)];templates.insert(templates.end(),candidates.begin(),candidates.end());
        }
        std::vector<float> products(hidden*states),decoded(width);std::vector<size_t> steps(hidden);std::vector<double> objective_before,objective_after,accepted_gains,original2(m),final2(m),max_errors(m);
        json samples=json::array();size_t legal_initial=0,accepted=0,changed=0,bit_differences=0,integer_violations=0,objective_increases=0;double weight2=0,max_prediction_error=0;
        auto product=[&](const uint8_t * row,size_t s){if(cpu[s])return refs[s]->dot(row);ggml_get_type_traits(GGML_TYPE_Q3_K)->to_float(row,decoded.data(),width);double sum=0;for(size_t i=0;i<width;i++)sum+=double(decoded[i])*norm[s][i];return float(sum);};
        for(size_t row=0;row<hidden;row++) {
            const auto * before=original.data()+row*rb,* goal=target.data()+row*rb;auto * after=modified.data()+row*rb;
            std::vector<int> source_codes(width),codes(width);std::vector<double> scales(width/16),residual(m);
            for(size_t col=0;col<width;col++)source_codes[col]=codes[col]=q3_locked::code(before+col/256*110,col%256);
            for(size_t g=0;g<width/16;g++)scales[g]=q3_locked::scale(before+g/16*110,(g%16)*16);
            for(size_t s=0;s<n;s++)products[s*hidden+row]=product(before,s);
            double initial_objective=0;
            for(size_t s=0;s<m;s++){products[(2*n+s)*hidden+row]=product(target_reference[s]?goal:before,2+s);residual[s]=double(products[(2*n+s)*hidden+row])-products[(2+s)*hidden+row];original2[s]+=residual[s]*residual[s];initial_objective+=.5*weights[s]*residual[s]*residual[s];}
            objective_before.push_back(initial_objective);double row_gains=0;
            for(size_t iteration=0;iteration<max_steps;iteration++) {
                double best=minimum;const cycle * chosen=nullptr;int chosen_sign=0;
                for(const auto & c:templates) {
                    const double factor=scales[c.group];if(!factor)continue;
                    for(int sign:{1,-1}) {
                        bool legal=true;int cross=0,norm2=0;
                        for(size_t j=0;j<4;j++){const int delta=sign*c.identity.second[j],value=codes[c.identity.first[j]]+delta;if(value< -4 || value>3){legal=false;break;}cross+=delta*(codes[c.identity.first[j]]-source_codes[c.identity.first[j]]);norm2+=delta*delta;}
                        if(!legal)continue;if(iteration==0)++legal_initial;
                        double gain=-.5*penalty*factor*factor*(norm2+2*cross);
                        for(size_t s=0;s<m;s++){const double change=sign*factor*c.effect[s];gain+=weights[s]*(residual[s]*change-.5*change*change);}
                        if(gain>best){best=gain;chosen=&c;chosen_sign=sign;}
                    }
                }
                if(!chosen)break;std::array<int,4> previous,next,deltas;std::vector<double> changes(m);
                for(size_t j=0;j<4;j++){const auto col=chosen->identity.first[j];previous[j]=codes[col];deltas[j]=chosen_sign*chosen->identity.second[j];codes[col]+=deltas[j];next[j]=codes[col];q3_locked::set_code(after+col/256*110,col%256,codes[col]);}
                for(size_t s=0;s<m;s++){changes[s]=chosen_sign*scales[chosen->group]*chosen->effect[s];residual[s]-=changes[s];}
                if(samples.size()<32)samples.push_back({{"row",row},{"columns",chosen->identity.first},{"coefficients",deltas},{"before_codes",previous},{"after_codes",next},{"scale",scales[chosen->group]},{"objective_decrease",best},{"quant_block_offset_in_matrix",row*rb+chosen->identity.first[0]/256*110},{"predicted_objective_product_deltas",changes}});
                row_gains+=best;++steps[row];++accepted;
            }
            for(size_t s=0;s<n;s++)products[(n+s)*hidden+row]=product(after,s);
            for(size_t s=0;s<2;s++)bit_differences+=std::memcmp(&products[s*hidden+row],&products[(n+s)*hidden+row],4)!=0;
            double row_weight2=0;std::vector<double> predicted(m);
            for(size_t s=0;s<m;s++)predicted[s]=double(products[(2*n+s)*hidden+row])-products[(2+s)*hidden+row];
            for(size_t col=0;col<width;col++){changed+=codes[col]!=source_codes[col];const double d=scales[col/16]*(codes[col]-source_codes[col]);row_weight2+=d*d;for(size_t s=0;s<m;s++)predicted[s]-=d*effective[2+s][col];}
            weight2+=row_weight2;double final_objective=.5*penalty*row_weight2;
            for(size_t s=0;s<m;s++){final_objective+=.5*weights[s]*predicted[s]*predicted[s];const double e=double(products[(2*n+s)*hidden+row])-products[(n+2+s)*hidden+row];final2[s]+=e*e;max_errors[s]=std::max(max_errors[s],std::abs(e));max_prediction_error=std::max(max_prediction_error,std::abs(e-predicted[s]));}
            objective_after.push_back(final_objective);accepted_gains.push_back(row_gains);objective_increases+=final_objective>initial_objective+1e-10;
            for(size_t start=0;start<width;start+=16){int u=0,v=0;for(size_t j=start;j<start+16;j++){const int d=codes[j]-source_codes[j];u+=d*q0[j];v+=d*q1[j];}integer_violations+=u!=0 || v!=0;}
            if((row+1)%64==0 || row+1==hidden)std::cerr<<"multi-context rows "<<row+1<<"/"<<hidden<<" accepted "<<accepted<<'\n';
        }
        for(size_t i=0;i<mb;i+=110)if(std::memcmp(original.data()+i+96,modified.data()+i+96,14))throw std::runtime_error("cycle changed original scale bytes");
        for(float v:products)if(!std::isfinite(v))throw std::runtime_error("nonfinite product");
        if(modified.size()+products.size()*4+templates.size()*20>artifact_limit)throw std::runtime_error("output artifact budget exceeded");
        std::ofstream merged(merged_file,std::ios::binary);merged.write(reinterpret_cast<const char *>(modified.data()),modified.size());merged.close();
        std::ofstream product_file(products_file,std::ios::binary);product_file.write(reinterpret_cast<const char *>(products.data()),products.size()*4);product_file.close();
        std::ofstream keys(templates_file,std::ios::binary);for(const auto & c:templates){for(auto col:c.identity.first){const uint32_t value=col;keys.write(reinterpret_cast<const char *>(&value),4);}for(int v:c.identity.second){const int8_t value=v;keys.write(reinterpret_cast<const char *>(&value),1);}}keys.close();
        if(!merged || !product_file || !keys)throw std::runtime_error("artifact write failed");
        json errors=json::array();for(size_t s=0;s<m;s++)errors.push_back({{"backend",cpu[2+s]?"cpu":"metal"},{"reference",target_reference[s]?"target":"source"},{"weight",weights[s]},{"original_reference_error_l2",std::sqrt(original2[s])},{"final_reference_error_l2",std::sqrt(final2[s])},{"final_reference_error_max_abs",max_errors[s]}});
        std::cout<<json({{"schema",1},{"algorithm",algorithm},{"width",width},{"hidden",hidden},{"input_count",n},{"objective_count",m},{"products_state_count",states},{"templates_per_group",per_group},{"max_cycles_per_row",max_steps},{"weight_l2_penalty",penalty},{"minimum_objective_decrease",minimum},
            {"all_nonzero_objective_cycles",all_nonzero},{"selected_templates",templates.size()},{"template_truncation",truncated},{"max_group_templates",max_group},{"per_group_template_counts",group_counts},{"all_subfamily_counts",all_families},{"selected_subfamily_counts",selected_families},
            {"legal_initial_orientations",legal_initial},{"accepted_cycles",accepted},{"cycles_per_row",steps},{"changed_codes",changed},{"sample_cycles",samples},{"protected_bit_differences",bit_differences},{"integer_constraint_violations",integer_violations},{"objective_increase_rows",objective_increases},
            {"scale_bytes_unchanged",true},{"protected_scale_bytes",mb/110*14},{"numeric_gates_passed",bit_differences==0 && integer_violations==0 && objective_increases==0 && truncated==0},
            {"objective_errors",errors},{"weight_delta_l2",std::sqrt(weight2)},{"row_objective_original",objective_before},{"row_objective_final",objective_after},{"row_accepted_objective_gains",accepted_gains},{"max_prediction_error",max_prediction_error},{"cpu_input_encoded_hex",encoded},
            {"artifacts",{{"merged",merged_file},{"products",products_file},{"templates",templates_file}}},{"products_layout","F32 state-major:sourceN,modifiedN,referenceM;N=2+M;hidden values each"},{"templates_layout","20-byte little-endian records:4u32columns,4i8primitivecoefficients;selected greedy order"},
            {"input_bytes",total},{"model_written",false},{"model_processes",0},{"scope","Static native CPU products and decoded-F32 Metal references on declared prefills only. No Metal model execution,global optimum,complete-answer,extraction or efficiency claim."}}).dump(2)<<'\n';return 0;
    }catch(const std::exception & error){std::cerr<<error.what()<<'\n';return 1;}
}
