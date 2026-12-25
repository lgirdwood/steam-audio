//
// Copyright 2017-2023 Valve Corporation.
// Copyright 2026 Intel Corporation.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "platform.h"

#if defined(__XCC__) && defined(IPL_XTENSA_HIFI5_VFPU)
#include <xtensa/tie/xt_hifi5.h>
#define IPL_HIFI_USE_SX4 1
#elif defined(__XCC__) && defined(IPL_XTENSA_HIFI4_VFPU)
#include <xtensa/tie/xt_hifi4.h>
#define IPL_HIFI_USE_SX2 1
#endif

namespace ipl {

// --------------------------------------------------------------------------------------------------------------------
// float4 (Xtensa HiFi 4 / HiFi 5 VFPU & Hardware FPU)
// --------------------------------------------------------------------------------------------------------------------

#if defined(IPL_HIFI_USE_SX4)

typedef xtfloatx4 float4_t;

#elif defined(IPL_HIFI_USE_SX2)

struct alignas(16) float4_t
{
    xtfloatx2 lo;
    xtfloatx2 hi;
};

#else

struct alignas(16) float4_t
{
    float v[4];
};

#endif

namespace float4
{
    namespace detail
    {
        inline uint32_t f2u(float x)
        {
            uint32_t u;
            std::memcpy(&u, &x, sizeof(u));
            return u;
        }

        inline float u2f(uint32_t u)
        {
            float x;
            std::memcpy(&x, &u, sizeof(x));
            return x;
        }
    }

    // Returns a + b.
    inline float4_t add(float4_t a,
                        float4_t b)
    {
    #if defined(IPL_HIFI_USE_SX4)
        return XT_ADD_SX4(a, b);
    #elif defined(IPL_HIFI_USE_SX2)
        return {XT_ADD_SX2(a.lo, b.lo), XT_ADD_SX2(a.hi, b.hi)};
    #else
        return {{a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3]}};
    #endif
    }

    // Returns a - b.
    inline float4_t sub(float4_t a,
                        float4_t b)
    {
    #if defined(IPL_HIFI_USE_SX4)
        return XT_SUB_SX4(a, b);
    #elif defined(IPL_HIFI_USE_SX2)
        return {XT_SUB_SX2(a.lo, b.lo), XT_SUB_SX2(a.hi, b.hi)};
    #else
        return {{a.v[0] - b.v[0], a.v[1] - b.v[1], a.v[2] - b.v[2], a.v[3] - b.v[3]}};
    #endif
    }

    // Returns a * b.
    inline float4_t mul(float4_t a,
                        float4_t b)
    {
    #if defined(IPL_HIFI_USE_SX4)
        return XT_MUL_SX4(a, b);
    #elif defined(IPL_HIFI_USE_SX2)
        return {XT_MUL_SX2(a.lo, b.lo), XT_MUL_SX2(a.hi, b.hi)};
    #else
        return {{a.v[0] * b.v[0], a.v[1] * b.v[1], a.v[2] * b.v[2], a.v[3] * b.v[3]}};
    #endif
    }

    // Returns acc + a * b (fused multiply-add).
    inline float4_t fma(float4_t acc,
                        float4_t a,
                        float4_t b)
    {
    #if defined(IPL_HIFI_USE_SX4)
        XT_MADD_SX4(acc, a, b);
        return acc;
    #elif defined(IPL_HIFI_USE_SX2)
        XT_MADD_SX2(acc.lo, a.lo, b.lo);
        XT_MADD_SX2(acc.hi, a.hi, b.hi);
        return acc;
    #else
        return {{acc.v[0] + a.v[0] * b.v[0],
                 acc.v[1] + a.v[1] * b.v[1],
                 acc.v[2] + a.v[2] * b.v[2],
                 acc.v[3] + a.v[3] * b.v[3]}};
    #endif
    }

    // Returns acc - a * b (fused multiply-subtract).
    inline float4_t fms(float4_t acc,
                        float4_t a,
                        float4_t b)
    {
    #if defined(IPL_HIFI_USE_SX4)
        XT_MSUB_SX4(acc, a, b);
        return acc;
    #elif defined(IPL_HIFI_USE_SX2)
        XT_MSUB_SX2(acc.lo, a.lo, b.lo);
        XT_MSUB_SX2(acc.hi, a.hi, b.hi);
        return acc;
    #else
        return {{acc.v[0] - a.v[0] * b.v[0],
                 acc.v[1] - a.v[1] * b.v[1],
                 acc.v[2] - a.v[2] * b.v[2],
                 acc.v[3] - a.v[3] * b.v[3]}};
    #endif
    }

    // Returns 1 / x.
    inline float4_t rcp(float4_t x)
    {
    #if defined(IPL_HIFI_USE_SX4)
        return XT_RECIP_SX4(x);
    #elif defined(IPL_HIFI_USE_SX2)
        return {XT_RECIP_SX2(x.lo), XT_RECIP_SX2(x.hi)};
    #else
        return {{1.0f / x.v[0], 1.0f / x.v[1], 1.0f / x.v[2], 1.0f / x.v[3]}};
    #endif
    }

    // Returns a / b.
    inline float4_t div(float4_t a,
                        float4_t b)
    {
    #if defined(IPL_HIFI_USE_SX4) || defined(IPL_HIFI_USE_SX2)
        return mul(a, rcp(b));
    #else
        return {{a.v[0] / b.v[0], a.v[1] / b.v[1], a.v[2] / b.v[2], a.v[3] / b.v[3]}};
    #endif
    }

    // Returns min(a, b).
    inline float4_t min(float4_t a,
                        float4_t b)
    {
    #if defined(IPL_HIFI_USE_SX4)
        return XT_MIN_SX4(a, b);
    #elif defined(IPL_HIFI_USE_SX2)
        return {XT_MIN_SX2(a.lo, b.lo), XT_MIN_SX2(a.hi, b.hi)};
    #else
        return {{(a.v[0] < b.v[0]) ? a.v[0] : b.v[0],
                 (a.v[1] < b.v[1]) ? a.v[1] : b.v[1],
                 (a.v[2] < b.v[2]) ? a.v[2] : b.v[2],
                 (a.v[3] < b.v[3]) ? a.v[3] : b.v[3]}};
    #endif
    }

    // Returns max(a, b).
    inline float4_t max(float4_t a,
                        float4_t b)
    {
    #if defined(IPL_HIFI_USE_SX4)
        return XT_MAX_SX4(a, b);
    #elif defined(IPL_HIFI_USE_SX2)
        return {XT_MAX_SX2(a.lo, b.lo), XT_MAX_SX2(a.hi, b.hi)};
    #else
        return {{(a.v[0] > b.v[0]) ? a.v[0] : b.v[0],
                 (a.v[1] > b.v[1]) ? a.v[1] : b.v[1],
                 (a.v[2] > b.v[2]) ? a.v[2] : b.v[2],
                 (a.v[3] > b.v[3]) ? a.v[3] : b.v[3]}};
    #endif
    }

    // Returns 1 / sqrt(x).
    inline float4_t rsqrt(float4_t x)
    {
    #if defined(IPL_HIFI_USE_SX4)
        return XT_RSQRT_SX4(x);
    #elif defined(IPL_HIFI_USE_SX2)
        return {XT_RSQRT_SX2(x.lo), XT_RSQRT_SX2(x.hi)};
    #else
        return {{1.0f / std::sqrt(x.v[0]),
                 1.0f / std::sqrt(x.v[1]),
                 1.0f / std::sqrt(x.v[2]),
                 1.0f / std::sqrt(x.v[3])}};
    #endif
    }

    // Returns sqrt(x).
    inline float4_t sqrt(float4_t x)
    {
    #if defined(IPL_HIFI_USE_SX4)
        return XT_SQRT_SX4(x);
    #elif defined(IPL_HIFI_USE_SX2)
        return {XT_SQRT_SX2(x.lo), XT_SQRT_SX2(x.hi)};
    #else
        return {{std::sqrt(x.v[0]),
                 std::sqrt(x.v[1]),
                 std::sqrt(x.v[2]),
                 std::sqrt(x.v[3])}};
    #endif
    }

    // Aligned load.
    inline float4_t load(const float* p)
    {
    #if defined(IPL_HIFI_USE_SX4)
        return XT_LSX4I(reinterpret_cast<const xtfloatx4*>(p), 0);
    #elif defined(IPL_HIFI_USE_SX2)
        const xtfloatx2* vp = reinterpret_cast<const xtfloatx2*>(p);
        return {XT_LSX2I(vp, 0), XT_LSX2I(vp, 8)};
    #else
        return {{p[0], p[1], p[2], p[3]}};
    #endif
    }

    // Unaligned load.
    inline float4_t loadu(const float* p)
    {
    #if defined(IPL_HIFI_USE_SX4) || defined(IPL_HIFI_USE_SX2)
        alignas(16) float tmp[4] = {p[0], p[1], p[2], p[3]};
        return load(tmp);
    #else
        return {{p[0], p[1], p[2], p[3]}};
    #endif
    }

    // Load a single value to all lanes.
    inline float4_t load1(const float* p)
    {
        float val = *p;
    #if defined(IPL_HIFI_USE_SX4)
        return XT_MOV_SX4(val);
    #elif defined(IPL_HIFI_USE_SX2)
        xtfloatx2 v2 = XT_MOV_SX2(val);
        return {v2, v2};
    #else
        return {{val, val, val, val}};
    #endif
    }

    // Aligned store.
    inline void store(float* p,
                      float4_t x)
    {
    #if defined(IPL_HIFI_USE_SX4)
        XT_SSX4I(x, reinterpret_cast<xtfloatx4*>(p), 0);
    #elif defined(IPL_HIFI_USE_SX2)
        xtfloatx2* vp = reinterpret_cast<xtfloatx2*>(p);
        XT_SSX2I(x.lo, vp, 0);
        XT_SSX2I(x.hi, vp, 8);
    #else
        p[0] = x.v[0];
        p[1] = x.v[1];
        p[2] = x.v[2];
        p[3] = x.v[3];
    #endif
    }

    // Unaligned store.
    inline void storeu(float* p,
                       float4_t x)
    {
    #if defined(IPL_HIFI_USE_SX4) || defined(IPL_HIFI_USE_SX2)
        alignas(16) float tmp[4];
        store(tmp, x);
        p[0] = tmp[0];
        p[1] = tmp[1];
        p[2] = tmp[2];
        p[3] = tmp[3];
    #else
        p[0] = x.v[0];
        p[1] = x.v[1];
        p[2] = x.v[2];
        p[3] = x.v[3];
    #endif
    }

    // Set values of each lane.
    inline float4_t set(float w,
                        float x,
                        float y,
                        float z)
    {
    #if defined(IPL_HIFI_USE_SX4) || defined(IPL_HIFI_USE_SX2)
        alignas(16) float tmp[4] = {w, x, y, z};
        return load(tmp);
    #else
        return {{w, x, y, z}};
    #endif
    }

    // Set values of all lanes to the same value.
    inline float4_t set1(float wxyz)
    {
    #if defined(IPL_HIFI_USE_SX4)
        return XT_MOV_SX4(wxyz);
    #elif defined(IPL_HIFI_USE_SX2)
        xtfloatx2 v2 = XT_MOV_SX2(wxyz);
        return {v2, v2};
    #else
        return {{wxyz, wxyz, wxyz, wxyz}};
    #endif
    }

    // Set all lanes to zero.
    inline float4_t zero()
    {
        return set1(0.0f);
    }

    // Bitwise AND.
    inline float4_t andbits(float4_t a,
                            float4_t b)
    {
        alignas(16) float fa[4], fb[4], fr[4];
        store(fa, a);
        store(fb, b);
        for (int i = 0; i < 4; ++i)
            fr[i] = detail::u2f(detail::f2u(fa[i]) & detail::f2u(fb[i]));
        return load(fr);
    }

    // Bitwise OR.
    inline float4_t orbits(float4_t a,
                           float4_t b)
    {
        alignas(16) float fa[4], fb[4], fr[4];
        store(fa, a);
        store(fb, b);
        for (int i = 0; i < 4; ++i)
            fr[i] = detail::u2f(detail::f2u(fa[i]) | detail::f2u(fb[i]));
        return load(fr);
    }

    // Bitwise AND-NOT.
    inline float4_t andnotbits(float4_t a,
                               float4_t b)
    {
        alignas(16) float fa[4], fb[4], fr[4];
        store(fa, a);
        store(fb, b);
        for (int i = 0; i < 4; ++i)
            fr[i] = detail::u2f(detail::f2u(fa[i]) & ~detail::f2u(fb[i]));
        return load(fr);
    }

    // Bitwise XOR.
    inline float4_t xorbits(float4_t a,
                            float4_t b)
    {
        alignas(16) float fa[4], fb[4], fr[4];
        store(fa, a);
        store(fb, b);
        for (int i = 0; i < 4; ++i)
            fr[i] = detail::u2f(detail::f2u(fa[i]) ^ detail::f2u(fb[i]));
        return load(fr);
    }

    // Returns a mask indicating whether a > b.
    inline float4_t cmpgt(float4_t a,
                          float4_t b)
    {
        alignas(16) float fa[4], fb[4], fr[4];
        store(fa, a);
        store(fb, b);
        for (int i = 0; i < 4; ++i)
            fr[i] = detail::u2f(fa[i] > fb[i] ? 0xffffffffu : 0u);
        return load(fr);
    }

    // Returns a mask indicating whether a < b.
    inline float4_t cmplt(float4_t a,
                          float4_t b)
    {
        alignas(16) float fa[4], fb[4], fr[4];
        store(fa, a);
        store(fb, b);
        for (int i = 0; i < 4; ++i)
            fr[i] = detail::u2f(fa[i] < fb[i] ? 0xffffffffu : 0u);
        return load(fr);
    }

    // Returns a mask indicating whether a >= b.
    inline float4_t cmpge(float4_t a,
                          float4_t b)
    {
        alignas(16) float fa[4], fb[4], fr[4];
        store(fa, a);
        store(fb, b);
        for (int i = 0; i < 4; ++i)
            fr[i] = detail::u2f(fa[i] >= fb[i] ? 0xffffffffu : 0u);
        return load(fr);
    }

    // Returns a mask indicating whether a <= b.
    inline float4_t cmple(float4_t a,
                          float4_t b)
    {
        alignas(16) float fa[4], fb[4], fr[4];
        store(fa, a);
        store(fb, b);
        for (int i = 0; i < 4; ++i)
            fr[i] = detail::u2f(fa[i] <= fb[i] ? 0xffffffffu : 0u);
        return load(fr);
    }

    // Returns a mask indicating whether a == b.
    inline float4_t cmpeq(float4_t a,
                          float4_t b)
    {
        alignas(16) float fa[4], fb[4], fr[4];
        store(fa, a);
        store(fb, b);
        for (int i = 0; i < 4; ++i)
            fr[i] = detail::u2f(fa[i] == fb[i] ? 0xffffffffu : 0u);
        return load(fr);
    }

    // Returns a mask indicating whether a != b.
    inline float4_t cmpneq(float4_t a,
                           float4_t b)
    {
        alignas(16) float fa[4], fb[4], fr[4];
        store(fa, a);
        store(fb, b);
        for (int i = 0; i < 4; ++i)
            fr[i] = detail::u2f(fa[i] != fb[i] ? 0xffffffffu : 0u);
        return load(fr);
    }

    // Round to nearest integer.
    inline float4_t round(float4_t a)
    {
        alignas(16) float fa[4], fr[4];
        store(fa, a);
        for (int i = 0; i < 4; ++i)
            fr[i] = std::round(fa[i]);
        return load(fr);
    }

    // Replicate lane N to all lanes.
    template <int N>
    inline float4_t replicate(float4_t in)
    {
    #if defined(IPL_HIFI_USE_SX4) || defined(IPL_HIFI_USE_SX2)
        alignas(16) float tmp[4];
        store(tmp, in);
        return set1(tmp[N]);
    #else
        return set1(in.v[N]);
    #endif
    }

    // Get the value in lane 0.
    inline float get1(float4_t in)
    {
    #if defined(IPL_HIFI_USE_SX4) || defined(IPL_HIFI_USE_SX2)
        alignas(16) float tmp[4];
        store(tmp, in);
        return tmp[0];
    #else
        return in.v[0];
    #endif
    }
}

}
