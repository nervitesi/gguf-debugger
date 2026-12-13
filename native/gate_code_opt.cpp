// Bounded ADMM heuristic on recorded gate products, with exact original Q3_K scales.
#include "weight_product_reference.h"
#include "q3_locked_codes.h"
#include "json.hpp"
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <string>

using json=nlohmann::json;
constexpr size_t input_limit=32*1024*1024,ram_limit=256*1024*1024;

static size_t integer(const json & v) {
    if (!v.is_number_integer() || (!v.is_number_unsigned() && v.get<int64_t>()<0)) throw std::runtime_error("expected nonnegative integer");
    return v.get<size_t>();
}
static double scalar(const json & v,double low,double high) {
    if (!v.is_number() || v.is_boolean()) throw std::runtime_error("expected finite numeric parameter");
    const double x=v.get<double>();if (!std::isfinite(x) || x<low || x>high) throw std::runtime_error("numeric parameter outside bounds");return x;
}
static std::vector<uint8_t> read(const json & item,size_t expected,size_t & total) {
    const auto file=item.at("file").get<std::string>();const auto offset=integer(item.at("offset_bytes")),bytes=integer(item.at("bytes"));
    const auto size=std::filesystem::file_size(file);
    if (bytes!=expected || offset>size || bytes>size-offset || bytes>input_limit-total) throw std::runtime_error("operand range or32 MiB input budget exceeded");
    total+=bytes;std::vector<uint8_t> out(bytes);std::ifstream f(file,std::ios::binary);f.seekg(offset);
    if (!f.read(reinterpret_cast<char *>(out.data()),bytes)) throw std::runtime_error("incomplete operand");return out;
}
static std::vector<float> floats(const json & item,size_t n,size_t & total) {
    auto raw=read(item,n*4,total);std::vector<float> out(n);std::memcpy(out.data(),raw.data(),raw.size());
    for (float v:out) if (!std::isfinite(v)) throw std::runtime_error("nonfinite F32 operand");return out;
}
// A[m,k] and B[n,k] (bt=true), or B[k,n] (bt=false), all row-major.
static void product(size_t m,size_t n,size_t k,const double * a,const double * b,bool bt,double * c,double alpha=1,double beta=0) {
#ifdef __APPLE__
    cblas_dgemm(CblasRowMajor,CblasNoTrans,bt?CblasTrans:CblasNoTrans,int(m),int(n),int(k),alpha,a,int(k),b,int(bt?k:n),beta,c,int(n));
#else
    for (size_t i=0;i<m;++i) for (size_t j=0;j<n;++j) {
        double s=0;for (size_t d=0;d<k;++d)s+=a[i*k+d]*(bt?b[j*k+d]:b[d*n+j]);
        c[i*n+j]=alpha*s+beta*c[i*n+j];
    }
#endif
}
struct state {std::string id,backend,role;double coefficient=0;std::unique_ptr<cpu_product_reference> cpu;};

static json metrics(const std::vector<double> & predicted,const std::vector<double> & target,
        const std::vector<double> & weights,const std::vector<state> & states,size_t hidden,double lambda,
        double initial_protected,const json & gates) {
    const size_t count=states.size();double squared=0,protected2=0,maximum=0,weight2=0;json edits=json::array();bool edit_ok=true;
    for (size_t s=0;s<count;++s) {
        double error2=0,desired2=0;
        for (size_t h=0;h<hidden;++h) {
            const double e=predicted[h*count+s]-target[h*count+s];
            if (!std::isfinite(e))throw std::runtime_error("nonfinite product/error");
            error2+=e*e;desired2+=target[h*count+s]*target[h*count+s];
            if (states[s].role!="edit_prefill")maximum=std::max(maximum,std::abs(e));
        }
        squared+=error2;
        if (states[s].role=="edit_prefill") {
            const double relative=std::sqrt(error2/std::max(desired2,1e-24));
            edit_ok=edit_ok && relative<=gates.at("edit_relative_max").get<double>();
            edits.push_back({{"id",states[s].id},{"backend",states[s].backend},{"desired_l2",std::sqrt(desired2)},
                {"error_l2",std::sqrt(error2)},{"relative_l2",relative}});
        } else protected2+=error2;
    }
    for (double v:weights) {if(!std::isfinite(v))throw std::runtime_error("nonfinite weight delta");weight2+=v*v;}
    const double norm=std::sqrt(protected2),reference=initial_protected<0 ? norm : initial_protected;
    const bool passed=edit_ok && maximum<=gates.at("protected_max_abs").get<double>()
        && norm<=reference*gates.at("protected_l2_ratio_max").get<double>();
    return {{"objective",.5*squared+.5*lambda*weight2},{"product_error_l2",std::sqrt(squared)},
        {"weight_delta_l2",std::sqrt(weight2)},{"protected_l2",norm},{"protected_max_abs",maximum},
        {"protected_l2_ratio",reference ? json(norm/reference) : json(norm==0 ? 0.0 : 1e300)},
        {"edits",edits},{"passed",passed}};
}
static json history_metrics(json value) {
    double worst=0;for(const auto & e:value.at("edits"))worst=std::max(worst,e.at("relative_l2").get<double>());
    value.erase("edits");value["edit_relative_l2_max"]=worst;return value;
}

int main() {
    try {
        const uint32_t endian=1;if(!*reinterpret_cast<const uint8_t *>(&endian))throw std::runtime_error("little-endian host required");
        std::vector<char> message(262145);std::cin.read(message.data(),message.size());
        if(std::cin.gcount()>262144)throw std::runtime_error("request exceeds256 KiB");
        const auto r=json::parse(message.data(),message.data()+std::cin.gcount());
        const size_t width=integer(r.at("width")),hidden=integer(r.at("hidden")),iterations=integer(r.at("iterations"));
        if(r.at("weight_type")!="q3_K" || r.at("activation")!="linear" || !width || width>4096 || width%256
                || !hidden || hidden>8192 || iterations<1 || iterations>128 || !r.at("states").is_array()
                || r.at("states").empty() || r.at("states").size()>256)throw std::runtime_error("invalid bounded Q3_K optimizer dimensions/states/iterations");
        const size_t count=r.at("states").size(),cells=width*hidden,rb=width/256*110,mb=rb*hidden;
        const size_t estimated=cells*8*6+width*count*8*4+hidden*count*8*8+count*count*8*3+mb*4;
        if(estimated>ram_limit || mb*2+hidden*count*4*4>16*1024*1024)throw std::runtime_error("optimizer exceeds256 MiB RAM or16 MiB artifacts");
        const double gain=scalar(r.at("gain"),-2,2),rho=scalar(r.at("rho"),1e-6,100),lambda=scalar(r.at("weight_l2_penalty"),1e-8,1);
        const auto gates=r.at("gates");scalar(gates.at("edit_relative_max"),1e-6,1);
        scalar(gates.at("protected_max_abs"),0,1);scalar(gates.at("protected_l2_ratio_max"),0,1);
        const std::string prefix=r.at("output_prefix").get<std::string>();
        const std::string merged_file=prefix+".merged.bin",product_file=prefix+".products.bin";
        for(const auto & p:{merged_file,product_file})if(std::filesystem::exists(p))throw std::runtime_error("optimizer output already exists");
        size_t total=0;const auto source=read(r.at("weight"),mb,total),initial=read(r.at("initial"),mb,total);
        for(size_t i=0;i<mb;i+=110)if(std::memcmp(source.data()+i+96,initial.data()+i+96,14))throw std::runtime_error("initial codes changed original Q3_K scales");
        const auto a=floats(r.at("key"),width,total),b=floats(r.at("delta"),hidden,total);
        for(const auto & v:{a,b})for(float x:v)if(std::abs(x)>16)throw std::runtime_error("key/delta outside +/-16");
        ggml_cpu_init();std::vector<state> states;std::set<std::string> ids;
        std::vector<double> x(count*width),y(hidden*count),original(cells),scales(cells),z(cells),u(cells,0),d(cells);
        bool has_edit=false,has_preserve=false;
        for(size_t s=0;s<count;++s) {
            const auto & item=r.at("states")[s];state st;st.id=item.at("id").get<std::string>();st.backend=item.at("backend").get<std::string>();st.role=item.at("role").get<std::string>();
            if(st.id.empty() || st.id.size()>256 || !ids.insert(st.id).second || (st.backend!="cpu" && st.backend!="metal")
                    || (st.role!="edit_prefill" && st.role!="preserve" && st.role!="preserve_decode"))throw std::runtime_error("invalid/duplicate state identity/backend/role");
            auto input=floats(item.at("input"),width,total);
            if(st.backend=="cpu")st.cpu=std::make_unique<cpu_product_reference>(GGML_TYPE_Q3_K,input);
            for(size_t j=0;j<width;++j){x[s*width+j]=st.cpu?st.cpu->effective_input[j]:input[j];st.coefficient+=double(a[j])*input[j];}
            for(size_t h=0;h<hidden;++h)y[h*count+s]=st.role=="edit_prefill" ? gain*b[h]*st.coefficient : 0;
            has_edit|=st.role=="edit_prefill";has_preserve|=st.role!="edit_prefill";states.push_back(std::move(st));
        }
        if(!has_edit || !has_preserve)throw std::runtime_error("edit and protected states are required");
        std::vector<float> proposal(width);std::vector<uint8_t> nearest(rb);
        for(size_t h=0;h<hidden;++h) {
            for(size_t j=0;j<width;++j) {
                const auto * old=source.data()+h*rb+j/256*110;const auto * first=initial.data()+h*rb+j/256*110;
                const size_t c=h*width+j;scales[c]=q3_locked::scale(old,j%256);original[c]=scales[c]*q3_locked::code(old,j%256);
                z[c]=scales[c]*q3_locked::code(first,j%256)-original[c];proposal[j]=float(original[c]+gain*double(b[h])*a[j]);
            }
            q3_locked::nearest(source.data()+h*rb,proposal.data(),nearest.data(),width);
            if(std::memcmp(nearest.data(),initial.data()+h*rb,rb))throw std::runtime_error("initial codes are not the frozen nearest gain proposal");
        }
        const double mu=lambda+rho,alpha=rho/mu;std::vector<double> gram(count*count),lower(count*count,0),k=x,check(count*width);
        product(count,count,width,x.data(),x.data(),true,gram.data());
        for(size_t i=0;i<count;++i)gram[i*count+i]+=mu;
        for(size_t i=0;i<count;++i)for(size_t j=0;j<=i;++j) {
            double v=gram[i*count+j];for(size_t q=0;q<j;++q)v-=lower[i*count+q]*lower[j*count+q];
            if(i==j){if(!(v>0) || !std::isfinite(v))throw std::runtime_error("Cholesky failed");lower[i*count+j]=std::sqrt(v);}
            else lower[i*count+j]=v/lower[j*count+j];
        }
        for(size_t i=0;i<count;++i) {
            for(size_t j=0;j<i;++j)for(size_t c=0;c<width;++c)k[i*width+c]-=lower[i*count+j]*k[j*width+c];
            for(size_t c=0;c<width;++c)k[i*width+c]/=lower[i*count+i];
        }
        for(size_t ii=count;ii-->0;) {
            for(size_t j=ii+1;j<count;++j)for(size_t c=0;c<width;++c)k[ii*width+c]-=lower[j*count+ii]*k[j*width+c];
            for(size_t c=0;c<width;++c)k[ii*width+c]/=lower[ii*count+ii];
        }
        product(count,width,count,gram.data(),k.data(),false,check.data());double solve_error=0;
        for(size_t i=0;i<x.size();++i){if(!std::isfinite(k[i]))throw std::runtime_error("nonfinite solve");solve_error=std::max(solve_error,std::abs(check[i]-x[i]));}
        if(solve_error>1e-6)throw std::runtime_error("linear solve residual exceeds1e-6");
        std::vector<double> prediction(hidden*count),residual(hidden*count);std::vector<uint8_t> current=initial,best=initial;
        product(hidden,count,width,z.data(),x.data(),true,prediction.data());
        const auto initial_metrics=metrics(prediction,y,z,states,hidden,lambda,-1,gates);
        const double initial_protected=initial_metrics.at("protected_l2").get<double>();
        json history=json::array();history.push_back({{"iteration",0},{"metrics",history_metrics(initial_metrics)}});
        double best_objective=initial_metrics.at("objective").get<double>();size_t retained=0,executed=0;int selected=initial_metrics.at("passed").get<bool>() ? 0 : -1;
        for(size_t iteration=1;iteration<=iterations && selected<0;++iteration) {
            for(size_t i=0;i<cells;++i)d[i]=alpha*(z[i]-u[i]);
            residual=y;product(hidden,count,width,d.data(),x.data(),true,residual.data(),-1,1);
            product(hidden,width,count,residual.data(),k.data(),false,d.data(),1,1);
            for(size_t h=0;h<hidden;++h)for(size_t j=0;j<width;++j) {
                const size_t c=h*width+j;auto * out=current.data()+h*rb+j/256*110;const auto * old=source.data()+h*rb+j/256*110;
                const double target=original[c]+d[c]+u[c];if(!std::isfinite(target))throw std::runtime_error("nonfinite projection input");
                int code=q3_locked::code(old,j%256);double error=std::abs(scales[c]*code-target);
                if(scales[c])for(int trial=-4;trial<=3;++trial){double e=std::abs(scales[c]*trial-target);if(e<error){code=trial;error=e;}}
                q3_locked::set_code(out,j%256,code);z[c]=scales[c]*code-original[c];u[c]+=d[c]-z[c];
                if(!std::isfinite(u[c]))throw std::runtime_error("nonfinite dual update");
            }
            product(hidden,count,width,z.data(),x.data(),true,prediction.data());auto result=metrics(prediction,y,z,states,hidden,lambda,initial_protected,gates);
            history.push_back({{"iteration",iteration},{"metrics",history_metrics(result)}});executed=iteration;
            if(result.at("objective").get<double>()<best_objective){best_objective=result.at("objective").get<double>();best=current;retained=iteration;}
            if(result.at("passed").get<bool>()){selected=int(iteration);best=current;retained=iteration;}
            if(iteration%8==0 || selected>=0)std::cerr<<json({{"iteration",iteration},{"objective",result["objective"]},{"protected_max_abs",result["protected_max_abs"]}}).dump()<<'\n';
        }
        // Independently recalibrate the retained discrete matrix through the CPU
        // vec-dot type trait; Metal remains a decoded-F32 numerical reference.
        std::vector<double> base(hidden*count),initial_values(hidden*count),after(hidden*count),initial_z(cells);
        product(hidden,count,width,original.data(),x.data(),true,base.data());
        for(size_t h=0;h<hidden;++h)for(size_t j=0;j<width;++j){size_t c=h*width+j;
            initial_z[c]=scales[c]*q3_locked::code(initial.data()+h*rb+j/256*110,j%256)-original[c];
            z[c]=scales[c]*q3_locked::code(best.data()+h*rb+j/256*110,j%256)-original[c];}
        initial_values=base;after=base;
        product(hidden,count,width,initial_z.data(),x.data(),true,initial_values.data(),1,1);
        product(hidden,count,width,z.data(),x.data(),true,after.data(),1,1);
        for(size_t h=0;h<hidden;++h)for(size_t s=0;s<count;++s) {
            const size_t i=h*count+s;
            base[i]=states[s].cpu ? states[s].cpu->dot(source.data()+h*rb) : float(base[i]);
            initial_values[i]=states[s].cpu ? states[s].cpu->dot(initial.data()+h*rb) : float(initial_values[i]);
            after[i]=states[s].cpu ? states[s].cpu->dot(best.data()+h*rb) : float(after[i]);
        }
        for(size_t i=0;i<base.size();++i){prediction[i]=initial_values[i]-base[i];residual[i]=after[i]-base[i];}
        const auto initial_native=metrics(prediction,y,initial_z,states,hidden,lambda,-1,gates);
        const auto final_native=metrics(residual,y,z,states,hidden,lambda,initial_native.at("protected_l2").get<double>(),gates);
        const bool passed=selected>=0 && final_native.at("passed").get<bool>();
        size_t changed=0;for(size_t i=0;i<mb;++i)changed+=source[i]!=best[i];
        for(size_t i=0;i<mb;i+=110)if(std::memcmp(source.data()+i+96,best.data()+i+96,14))throw std::runtime_error("optimized shared scale byte changed");
        std::ofstream matrix(merged_file,std::ios::binary),products(product_file,std::ios::binary);
        if(!matrix || !products)throw std::runtime_error("cannot create optimizer artifacts");
        matrix.write(reinterpret_cast<const char *>(best.data()),best.size());json state_rows=json::array();size_t offset=0;
        for(size_t s=0;s<count;++s) {
            json storage=json::object();
            for(const auto & mode:{std::string("source"),std::string("initial"),std::string("optimized"),std::string("desired_delta")}) {
                storage[mode]={{"offset_bytes",offset},{"bytes",hidden*4}};
                for(size_t h=0;h<hidden;++h){const size_t i=h*count+s;float v=float(mode=="source"?base[i]:mode=="initial"?initial_values[i]:mode=="optimized"?after[i]:y[i]);
                    if(!std::isfinite(v))throw std::runtime_error("nonfinite output product");products.write(reinterpret_cast<const char *>(&v),4);}
                offset+=hidden*4;
            }
            state_rows.push_back({{"id",states[s].id},{"backend",states[s].backend},{"role",states[s].role},{"raw_key_coefficient",states[s].coefficient},{"products",storage}});
        }
        matrix.flush();products.flush();if(!matrix || !products)throw std::runtime_error("incomplete optimizer artifact flush");
        std::cout<<json({{"schema",1},{"algorithm","admm_product_preserving_q3_v1"},{"weight_type","q3_K"},{"width",width},{"hidden",hidden},
            {"gain",gain},{"rho",rho},{"weight_l2_penalty",lambda},{"max_iterations",iterations},{"executed_iterations",executed},
            {"selected_iteration",selected>=0?json(selected):json(nullptr)},{"retained_iteration",retained},{"numerical_passed",passed},
            {"history",history},{"initial_metrics",initial_native},{"retained_metrics",final_native},{"linear_solve_max_abs_residual",solve_error},
            {"input_bytes",total},{"estimated_ram_bytes",estimated},{"changed_bytes",changed},{"protected_scale_bytes",mb/110*14},
            {"scale_bytes_unchanged",true},{"states",state_rows},{"artifacts",{{"merged",merged_file},{"products",product_file}}},
            {"model_written",false},{"model_processes",0},{"scope","Bounded nonconvex code-fitting heuristic on recorded products only. CPU type-trait products; Metal decoded-F32 reference. No guarantee of convergence, full-response correctness or efficiency."}}).dump()<<'\n';
        return 0;
    }catch(const std::exception & e){std::cerr<<e.what()<<'\n';return 1;}
}
