// Reuse the frozen Qwen step and device checks, with an interactive greedy loop.
#define main archived_e2_main
#include "e2.cpp"
#undef main

static void stream(worker & w,const json & q) {
    auto input=tokenize(w.vocab,q.at("prompt"),true);
    llama_memory_clear(llama_get_memory(w.ctx),true);
    int pos=0;
    for(int i=0;i<64;i++){
        auto frame=w.step(input,pos);
        pos+=int(input.size());
        const int best=frame.at("top");
        bool end=llama_vocab_is_eog(w.vocab,best);
        frame["end"]=end;
        frame["piece"]=end ? "" : piece(w.vocab,best);
        std::cout<<frame.dump(-1,' ',false,json::error_handler_t::replace)<<std::endl;
        if(end) break;
        std::string line;
        check(bool(std::getline(std::cin,line)) && line.size()<512,"decision");
        const auto cmd=json::parse(line);
        if(cmd.value("stop",false)) break;
        int chosen=best;
        if(cmd.contains("replace")){
            const auto ids=tokenize(w.vocab,cmd.at("replace"),false);
            chosen=ids.front();
            check(!llama_vocab_is_eog(w.vocab,chosen),"invalid replacement");
            const auto * row=llama_get_logits_ith(w.ctx,-1);
            json change={{"chosen",chosen},{"piece",piece(w.vocab,chosen)},{"score",row[chosen]}};
            std::cout<<change.dump()<<std::endl;
        }
        input={chosen};
    }
}
static void serve_stream(int argc, char ** argv) {
    check(argc == 4, "usage: gguf-e2 MODEL cpu|metal plain|inspect|gate [ADAPTER_OR_GATE]");
    const std::string backend = argv[2], mode = argv[3];
    const bool gpu = backend == "metal", trace = mode == "inspect";
    check(gpu || backend == "cpu", "unsupported backend");
    check(mode=="plain", "mode");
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
        stream(live,json::parse(line));
    }
}

int main(int argc, char ** argv) {
    llama_backend_init();
    int status = 0;
    try {
        serve_stream(argc,argv);
    } catch (const std::exception & e) {
        std::cerr << "E2 error: " << e.what() << '\n';
        status = 1;
    }
    llama_backend_free();
    return status;
}
