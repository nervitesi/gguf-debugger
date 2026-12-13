// Independent v2 helper: weighted integer directions and an explicit initial state.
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
constexpr const char * algorithm="bounded_four_code_cycles_q3_v2";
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
    std::vector<int> out(width);
    for(size_t i=0;i<width;i++){int8_t value;std::memcpy(&value,ref.encoded.data()+i/256*292+4+i%256,1);out[i]=value;}return out;
}
static std::string hex(const std::vector<uint8_t> & raw) {
    static const char * digits="0123456789abcdef";std::string out;out.reserve(raw.size()*2);
    for(auto v:raw){out+=digits[v>>4];out+=digits[v&15];}return out;
}
using key=std::pair<std::array<size_t,4>,std::array<int,4>>;
struct cycle {key identity;size_t group;double cpu,metal,capacity;};
static std::string family(const std::array<int,4> & c) {
    int sum=0;for(int v:c){if(std::abs(v)==2)return "weighted";sum+=v;}return sum?"other_unit":"balanced_unit";
}

int main() {
    try {
        const uint32_t endian=1;if(!*reinterpret_cast<const uint8_t *>(&endian))throw std::runtime_error("little-endian required");
        std::vector<char> message(262145);std::cin.read(message.data(),message.size());
        if(std::cin.gcount()>262144)throw std::runtime_error("request exceeds256 KiB");
        const auto request=json::parse(message.data(),message.data()+std::cin.gcount());
        if(request.at("algorithm")!=algorithm)throw std::runtime_error("explicit v2 algorithm required");
        const auto width=integer(request.at("width")),hidden=integer(request.at("hidden"));
        const auto max_steps=integer(request.at("max_cycles_per_row")),per_group=integer(request.at("templates_per_group"));
        if(!width || width>4096 || width%256 || !hidden || hidden>8192 || !max_steps || max_steps>256 || !per_group || per_group>256)
            throw std::runtime_error("invalid bounded weighted-cycle geometry/limits");
        const auto rb=width/256*110,mb=rb*hidden;if(mb>8*1024*1024)throw std::runtime_error("selected matrix exceeds8 MiB");
        const double penalty=request.at("weight_l2_penalty").get<double>(),minimum=request.at("minimum_objective_decrease").get<double>();
        if(!std::isfinite(penalty) || penalty<0 || penalty>1 || !std::isfinite(minimum) || minimum<0 || minimum>1e-6)throw std::runtime_error("invalid objective parameters");
        const std::string prefix=request.at("output_prefix"),merged_file=prefix+".merged.bin",products_file=prefix+".products.bin",templates_file=prefix+".templates.bin";
        for(const auto & file:{merged_file,products_file,templates_file})if(std::filesystem::exists(file))throw std::runtime_error("outputs already exist");
        size_t total=0;const auto original=read(request.at("source"),mb,total),initial=read(request.at("initial"),mb,total),target=read(request.at("target"),mb,total);
        auto modified=initial;
        for(size_t i=0;i<mb;i+=110)if(std::memcmp(original.data()+i+96,initial.data()+i+96,14) || std::memcmp(original.data()+i+96,target.data()+i+96,14))
            throw std::runtime_error("initial/target changed original Q3 scales");
        const auto & inputs=request.at("inputs");if(!inputs.is_array() || inputs.size()!=4)throw std::runtime_error("requires two protected CPU,one edit CPU,one edit Metal input");
        std::vector<std::vector<float>> norm;for(const auto & item:inputs)norm.push_back(floats(item,width,total));
        ggml_cpu_init();std::vector<std::unique_ptr<cpu_product_reference>> refs;for(size_t s=0;s<3;s++)refs.push_back(std::make_unique<cpu_product_reference>(GGML_TYPE_Q3_K,norm[s]));
        const auto q0=q8_codes(*refs[0],width),q1=q8_codes(*refs[1],width);const auto & effective=refs[2]->effective_input;
        std::vector<cycle> templates;size_t all_nonzero=0,truncated=0,max_group=0;std::vector<size_t> group_counts;
        std::map<std::string,size_t> all_families={{"balanced_unit",0},{"other_unit",0},{"weighted",0}},selected_families=all_families;
        for(size_t group=0;group<width/16;group++) {
            const auto start=group*16;bool edits_zero=true;
            for(size_t i=0;i<16;i++)edits_zero=edits_zero && effective[start+i]==0 && norm[3][start+i]==0;
            if(edits_zero){group_counts.push_back(0);continue;}
            using pair=std::array<int,4>;std::map<std::pair<int,int>,std::vector<pair>> buckets;
            for(int i=0;i<16;i++)for(int j=i+1;j<16;j++)for(int a:{-2,-1,1,2})for(int b:{-2,-1,1,2})
                buckets[{a*q0[start+i]+b*q0[start+j],a*q1[start+i]+b*q1[start+j]}].push_back({i,j,a,b});
            std::set<key> unique;std::vector<cycle> candidates;
            for(const auto & bucket:buckets)for(size_t a=0;a<bucket.second.size();a++)for(size_t b=a+1;b<bucket.second.size();b++) {
                const auto & p=bucket.second[a];const auto & q=bucket.second[b];
                if(p[0]==q[0] || p[0]==q[1] || p[1]==q[0] || p[1]==q[1])continue;
                std::array<std::pair<size_t,int>,4> ordered={{{start+p[0],p[2]},{start+p[1],p[3]},{start+q[0],-q[2]},{start+q[1],-q[3]}}};std::sort(ordered.begin(),ordered.end());
                int divisor=0;for(const auto & v:ordered)divisor=std::gcd(divisor,std::abs(v.second));const int sign=ordered[0].second>0?1:-1;
                key k;double cpu=0,metal=0;
                for(size_t j=0;j<4;j++){k.first[j]=ordered[j].first;k.second[j]=sign*ordered[j].second/divisor;cpu+=double(k.second[j])*effective[k.first[j]];metal+=double(k.second[j])*norm[3][k.first[j]];}
                const double capacity=cpu*cpu+metal*metal;if(!capacity || !unique.insert(k).second)continue;
                if(unique.size()>8192 || all_nonzero+unique.size()>131072)throw std::runtime_error("weighted template enumeration cap exceeded;no silent truncation");
                candidates.push_back({k,group,cpu,metal,capacity});
            }
            group_counts.push_back(candidates.size());max_group=std::max(max_group,candidates.size());all_nonzero+=candidates.size();
            for(const auto & c:candidates)++all_families[family(c.identity.second)];
            std::sort(candidates.begin(),candidates.end(),[](const cycle & a,const cycle & b){return a.capacity!=b.capacity?a.capacity>b.capacity:a.identity<b.identity;});
            if(candidates.size()>per_group){truncated+=candidates.size()-per_group;candidates.resize(per_group);}
            for(const auto & c:candidates)++selected_families[family(c.identity.second)];templates.insert(templates.end(),candidates.begin(),candidates.end());
        }
        std::vector<float> products(hidden*14),decoded(width);std::vector<size_t> steps(hidden);std::vector<double> objective_before,objective_after,accepted_gains;
        json samples=json::array();size_t legal_initial=0,accepted=0,changed=0,changed_init=0,initial_changed=0,bit_differences=0,initial_bits=0,integer_violations=0,objective_increases=0;
        double original2=0,initial2=0,final2=0,weight2=0,initial_weight2=0,max_prediction_error=0,max_initial_prediction_error=0;
        auto f32_product=[&](const uint8_t * row,const std::vector<float> & x){ggml_get_type_traits(GGML_TYPE_Q3_K)->to_float(row,decoded.data(),width);double sum=0;for(size_t i=0;i<width;i++)sum+=double(decoded[i])*x[i];return float(sum);};
        for(size_t row=0;row<hidden;row++) {
            const auto * before=original.data()+row*rb,* seed=initial.data()+row*rb,* goal=target.data()+row*rb;auto * after=modified.data()+row*rb;
            std::vector<int> source_codes(width),seed_codes(width),codes(width);std::vector<double> scales(width/16);
            for(size_t col=0;col<width;col++){source_codes[col]=q3_locked::code(before+col/256*110,col%256);seed_codes[col]=codes[col]=q3_locked::code(seed+col/256*110,col%256);}
            for(size_t g=0;g<width/16;g++)scales[g]=q3_locked::scale(before+g/16*110,(g%16)*16);
            for(size_t g=0;g<width;g+=16){int u=0,v=0;for(size_t j=g;j<g+16;j++){const int d=codes[j]-source_codes[j];u+=d*q0[j];v+=d*q1[j];}if(u || v)throw std::runtime_error("initial violates protected integer constraints");}
            for(size_t s=0;s<3;s++){products[s*hidden+row]=refs[s]->dot(before);products[(4+s)*hidden+row]=refs[s]->dot(seed);}
            products[3*hidden+row]=f32_product(before,norm[3]);products[7*hidden+row]=f32_product(seed,norm[3]);
            for(size_t s=0;s<2;s++)initial_bits+=std::memcmp(&products[s*hidden+row],&products[(4+s)*hidden+row],4)!=0;
            if(initial_bits)throw std::runtime_error("initial changed protected native CPU bits");
            products[12*hidden+row]=refs[2]->dot(goal);products[13*hidden+row]=f32_product(goal,norm[3]);
            double r0=double(products[12*hidden+row])-products[2*hidden+row],r1=double(products[13*hidden+row])-products[3*hidden+row],row_weight2=0;
            original2+=r0*r0+r1*r1;
            for(size_t col=0;col<width;col++){const double d=scales[col/16]*(codes[col]-source_codes[col]);r0-=d*effective[col];r1-=d*norm[3][col];row_weight2+=d*d;initial_changed+=codes[col]!=source_codes[col];}
            initial_weight2+=row_weight2;const double initial_objective=.5*(r0*r0+r1*r1)+.5*penalty*row_weight2;objective_before.push_back(initial_objective);
            for(size_t s=0;s<2;s++){const double e=double(products[(12+s)*hidden+row])-products[(6+s)*hidden+row];initial2+=e*e;max_initial_prediction_error=std::max(max_initial_prediction_error,std::abs(e-(s?r1:r0)));}
            double row_gains=0;
            for(size_t iteration=0;iteration<max_steps;iteration++) {
                double best=minimum;const cycle * chosen=nullptr;int chosen_sign=0;
                for(const auto & c:templates) {
                    const double factor=scales[c.group];if(!factor)continue;
                    for(int sign:{1,-1}) {
                        bool legal=true;int cross=0,norm2=0;
                        for(size_t j=0;j<4;j++){const int delta=sign*c.identity.second[j],value=codes[c.identity.first[j]]+delta;if(value< -4 || value>3){legal=false;break;}cross+=delta*(codes[c.identity.first[j]]-source_codes[c.identity.first[j]]);norm2+=delta*delta;}
                        if(!legal)continue;if(iteration==0)++legal_initial;
                        const double v0=sign*factor*c.cpu,v1=sign*factor*c.metal,gain=r0*v0+r1*v1-.5*(v0*v0+v1*v1)-.5*penalty*factor*factor*(norm2+2*cross);
                        if(gain>best){best=gain;chosen=&c;chosen_sign=sign;}
                    }
                }
                if(!chosen)break;
                std::array<int,4> previous,next,deltas;
                for(size_t j=0;j<4;j++){const auto col=chosen->identity.first[j];previous[j]=codes[col];deltas[j]=chosen_sign*chosen->identity.second[j];codes[col]+=deltas[j];next[j]=codes[col];q3_locked::set_code(after+col/256*110,col%256,codes[col]);}
                if(samples.size()<32)samples.push_back({{"row",row},{"columns",chosen->identity.first},{"coefficients",deltas},{"before_codes",previous},{"after_codes",next},
                    {"scale",scales[chosen->group]},{"objective_decrease",best},{"quant_block_offset_in_matrix",row*rb+chosen->identity.first[0]/256*110},
                    {"predicted_cpu_edit_delta",chosen_sign*scales[chosen->group]*chosen->cpu},{"predicted_metal_edit_delta",chosen_sign*scales[chosen->group]*chosen->metal}});
                r0-=chosen_sign*scales[chosen->group]*chosen->cpu;r1-=chosen_sign*scales[chosen->group]*chosen->metal;row_gains+=best;++steps[row];++accepted;
            }
            for(size_t s=0;s<3;s++)products[(8+s)*hidden+row]=refs[s]->dot(after);products[11*hidden+row]=f32_product(after,norm[3]);
            for(size_t s=0;s<2;s++)bit_differences+=std::memcmp(&products[s*hidden+row],&products[(8+s)*hidden+row],4)!=0;
            double e0=double(products[12*hidden+row])-products[2*hidden+row],e1=double(products[13*hidden+row])-products[3*hidden+row];row_weight2=0;
            for(size_t col=0;col<width;col++){changed+=codes[col]!=source_codes[col];changed_init+=codes[col]!=seed_codes[col];const double d=scales[col/16]*(codes[col]-source_codes[col]);row_weight2+=d*d;e0-=d*effective[col];e1-=d*norm[3][col];}
            weight2+=row_weight2;const double final_objective=.5*(e0*e0+e1*e1)+.5*penalty*row_weight2;objective_after.push_back(final_objective);accepted_gains.push_back(row_gains);objective_increases+=final_objective>initial_objective+1e-10;
            for(size_t start=0;start<width;start+=16){int u=0,v=0;for(size_t j=start;j<start+16;j++){const int d=codes[j]-source_codes[j];u+=d*q0[j];v+=d*q1[j];}integer_violations+=u!=0 || v!=0;}
            for(size_t s=0;s<2;s++){const double e=double(products[(12+s)*hidden+row])-products[(10+s)*hidden+row];final2+=e*e;max_prediction_error=std::max(max_prediction_error,std::abs(e-(s?e1:e0)));}
            if((row+1)%64==0 || row+1==hidden)std::cerr<<"bounded rows "<<row+1<<"/"<<hidden<<" accepted "<<accepted<<'\n';
        }
        for(size_t i=0;i<mb;i+=110)if(std::memcmp(original.data()+i+96,modified.data()+i+96,14))throw std::runtime_error("weighted cycle changed scale bytes");
        for(float v:products)if(!std::isfinite(v))throw std::runtime_error("nonfinite product");
        if(modified.size()+products.size()*4+templates.size()*20>artifact_limit)throw std::runtime_error("output artifact budget exceeded");
        std::ofstream merged(merged_file,std::ios::binary);merged.write(reinterpret_cast<const char *>(modified.data()),modified.size());merged.close();
        std::ofstream product_file(products_file,std::ios::binary);product_file.write(reinterpret_cast<const char *>(products.data()),products.size()*4);product_file.close();
        std::ofstream keys(templates_file,std::ios::binary);for(const auto & c:templates){for(auto col:c.identity.first){const uint32_t value=col;keys.write(reinterpret_cast<const char *>(&value),4);}for(int v:c.identity.second){const int8_t value=v;keys.write(reinterpret_cast<const char *>(&value),1);}}keys.close();
        if(!merged || !product_file || !keys)throw std::runtime_error("artifact write failed");
        std::cout<<json({{"schema",1},{"algorithm",algorithm},{"width",width},{"hidden",hidden},{"templates_per_group",per_group},{"max_cycles_per_row",max_steps},{"weight_l2_penalty",penalty},{"minimum_objective_decrease",minimum},
            {"all_nonzero_edit_cycles",all_nonzero},{"selected_templates",templates.size()},{"template_truncation",truncated},{"max_group_templates",max_group},{"per_group_template_counts",group_counts},{"all_subfamily_counts",all_families},{"selected_subfamily_counts",selected_families},
            {"legal_initial_orientations",legal_initial},{"accepted_cycles",accepted},{"cycles_per_row",steps},{"changed_codes",changed},{"initial_changed_codes",initial_changed},{"changed_from_initial_codes",changed_init},{"sample_cycles",samples},
            {"initial_protected_bit_differences",initial_bits},{"protected_bit_differences",bit_differences},{"integer_constraint_violations",integer_violations},{"initial_integer_constraints_valid",true},{"objective_increase_rows",objective_increases},
            {"scale_bytes_unchanged",true},{"protected_scale_bytes",mb/110*14},{"numeric_gates_passed",initial_bits==0 && bit_differences==0 && integer_violations==0 && objective_increases==0 && truncated==0},
            {"original_target_error_l2",std::sqrt(original2)},{"initial_target_error_l2",std::sqrt(initial2)},{"final_target_error_l2",std::sqrt(final2)},{"initial_weight_delta_l2",std::sqrt(initial_weight2)},{"weight_delta_l2",std::sqrt(weight2)},
            {"row_objective_initial",objective_before},{"row_objective_final",objective_after},{"row_accepted_objective_gains",accepted_gains},{"max_prediction_error",max_prediction_error},{"max_initial_prediction_error",max_initial_prediction_error},
            {"cpu_input_encoded_hex",{hex(refs[0]->encoded),hex(refs[1]->encoded),hex(refs[2]->encoded)}},{"artifacts",{{"merged",merged_file},{"products",products_file},{"templates",templates_file}}},
            {"products_layout","F32 state-major;source4,initial4,modified4,parent2edit;hidden values each"},{"templates_layout","20-byte little-endian records;columns4u32,primitivecoefficients4i8;selected greedy template order"},
            {"input_bytes",total},{"model_written",false},{"model_processes",0},{"scope","Static native CPU products and decoded-F32 Metal references;exact protection is limited to two supplied CPU inputs. No full model,Metal execution,global optimum or quality claim."}}).dump(2)<<'\n';return 0;
    }catch(const std::exception & error){std::cerr<<error.what()<<'\n';return 1;}
}
