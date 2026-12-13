// Vocabulary-only chat prompt preflight. No context and no llama_decode call.
#include "llama.h"
#include "json.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
using json=nlohmann::json;
int main(int argc,char **argv){try{
    if(argc!=2||std::filesystem::file_size(argv[1])>1024*1024)throw std::runtime_error("Use one request<=1MiB");
    std::ifstream input(argv[1]);json request;input>>request;
    if(!request["prompts"].is_array()||request["prompts"].empty()||request["prompts"].size()>128)throw std::runtime_error("Use1..128prompts");
    llama_backend_init();auto mp=llama_model_default_params();mp.vocab_only=true;mp.n_gpu_layers=0;
    auto path=request.at("model_file").get<std::string>();
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(path.c_str(),mp),llama_model_free);
    if(!model)throw std::runtime_error("Vocabulary load failed");auto *vocab=llama_model_get_vocab(model.get());json values=json::object();
    for(const auto &p:request["prompts"]){auto text=p.at("prompt").get<std::string>();auto id=p.at("id").get<std::string>();
        if(text.empty()||text.size()>65536||values.contains(id))throw std::runtime_error("Invalid bounded unique prompt");
        int n=llama_tokenize(vocab,text.data(),text.size(),nullptr,0,true,true);if(n>=0||n< -4096)throw std::runtime_error("Token count out of bounds");
        std::vector<llama_token> tokens(-n);n=llama_tokenize(vocab,text.data(),text.size(),tokens.data(),tokens.size(),true,true);
        if(n<=0)throw std::runtime_error("Tokenization failed");tokens.resize(n);values[id]=tokens;
    }
    std::cout<<json({{"method","vocabulary_only_parsed_chat"},{"add_special",true},{"parse_special",true},{"model_forward_passes",0},{"tokens",values}}).dump()<<"\n";
    model.reset();llama_backend_free();return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<"\n";return 1;}}
