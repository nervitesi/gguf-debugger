#pragma once

#include "ggml.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

// Canonical block_q3_K at the pinned GGML revision: hmask[32], qs[64],
// scales[12], fp16 d. Change codes only; the 14 shared scale bytes stay exact.
namespace q3_locked {
inline int code(const uint8_t * block, size_t column) {
    const size_t lane=column%32,half=column/128,group=(column%128)/32;
    const int low=(block[32+half*32+lane]>>(2*group))&3;
    return low-((block[lane]&(1u<<(half*4+group))) ? 0 : 4);
}

inline float scale(const uint8_t * block, size_t column) {
    const size_t group=column/16;
    const int low=(block[96+group%8]>>(group>=8 ? 4 : 0))&15;
    const int high=(block[104+group%4]>>(2*(group/4)))&3;
    ggml_fp16_t d;std::memcpy(&d,block+108,sizeof(d));
    const float value=ggml_fp16_to_fp32(d)*((low|(high<<4))-32);
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite original Q3_K scale");
    return value;
}

inline void set_code(uint8_t * block, size_t column, int value) {
    if (column>=256 || value < -4 || value>3) throw std::runtime_error("invalid Q3_K code coordinate");
    const size_t lane=column%32,half=column/128,group=(column%128)/32;
    const unsigned shift=2*group,mask=1u<<(half*4+group);
    auto & low=block[32+half*32+lane];
    low=uint8_t((low&~(3u<<shift))|((unsigned(value+4)&3u)<<shift));
    block[lane]=uint8_t(value>=0 ? block[lane]|mask : block[lane]&~mask);
}

inline void nearest(const uint8_t * original, const float * proposed, uint8_t * output, size_t width) {
    if (!width || width%256) throw std::runtime_error("Q3_K locked scales require complete 256-weight blocks");
    std::memcpy(output,original,width/256*110);
    for (size_t start=0;start<width;start+=256) {
        const auto * block=original+start/256*110;auto * after=output+start/256*110;
        for (size_t column=0;column<256;++column) {
            const float factor=scale(block,column),target=proposed[start+column];
            if (!std::isfinite(target)) throw std::runtime_error("nonfinite locked-scale proposal");
            int best=code(block,column);
            double error=std::abs(double(factor*best)-target);
            for (int trial=-4;trial<=3;++trial) {
                const double candidate=std::abs(double(factor*trial)-target);
                if (candidate<error) {best=trial;error=candidate;}
            }
            set_code(after,column,best);
        }
        if (std::memcmp(block+96,after+96,14)) throw std::runtime_error("Q3_K locked scales changed");
    }
}
}
