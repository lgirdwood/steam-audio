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

#if defined(IPL_ENABLE_HIFI_FFT)

#include "fft.h"

#include <cmath>
#include <cstring>

#include "array.h"
#include "array_math.h"
#include "error.h"
#include "math_functions.h"

namespace ipl {

// --------------------------------------------------------------------------------------------------------------------
// FFT (Xtensa HiFi / Hardware FPU Radix-2/4 Real & Complex FFT)
//
// Implements Valve's ipl::FFT interface without external FFT libraries:
// - Complex FFT: iterative radix-2/4 Cooley-Tukey with precomputed twiddles &
//   bit-reversal LUT, optimized for Xtensa hardware FPU madd.s / msub.s.
// - Real FFT of size N: computed via N/2-point complex FFT + single-pass
//   real-to-complex unpack/pack butterfly (halves FLOPs & twiddle memory).
// --------------------------------------------------------------------------------------------------------------------

struct FFT::State
{
    FFTDomain domain;
    int cfftSize;               // N for complex, N/2 for real
    float invSize;              // 1.0f / N
    Array<int> bitrev;          // Bit-reversal table of length cfftSize
    Array<float> twRe;          // Stage twiddle cosines (cfftSize)
    Array<float> twIm;          // Stage twiddle sines (-sin for forward)
    Array<float> stageTw;       // Sequential pre-packed radix-4 twiddles (w1r,w1i,w2r,w2i,w3r,w3i)
    Array<float> rtwRe;         // Real-FFT unpack cosines (N / 2)
    Array<float> rtwIm;         // Real-FFT unpack sines (-sin)
    Array<complex_t> buf;       // Scratch buffer of length cfftSize
};

template <bool Inverse>
static inline void cfftExec(int n,
                            const int* __restrict bitrev,
                            const float* __restrict twRe,
                            const float* __restrict twIm,
                            const float* __restrict stageTw,
                            const float* __restrict src,
                            float* __restrict data)
{
    if (n == 1)
    {
        if (src != data)
        {
            data[0] = src[0];
            data[1] = src[1];
        }
        return;
    }

    if (n == 2)
    {
        float ar = src[0], ai = src[1];
        float br = src[2], bi = src[3];
        data[0] = ar + br;
        data[1] = ai + bi;
        data[2] = ar - br;
        data[3] = ai - bi;
        return;
    }

    // Fused bit-reversal + Stage 1 (len=2) + Stage 2 (len=4) 4-point DFT
    if (src != data)
    {
        for (int i = 0; i < n; i += 4)
        {
            const int r0 = bitrev[i + 0] << 1;
            const int r1 = bitrev[i + 1] << 1;
            const int r2 = bitrev[i + 2] << 1;
            const int r3 = bitrev[i + 3] << 1;

            const float a0r = src[r0],     a0i = src[r0 + 1];
            const float a1r = src[r1],     a1i = src[r1 + 1];
            const float a2r = src[r2],     a2i = src[r2 + 1];
            const float a3r = src[r3],     a3i = src[r3 + 1];

            // Stage 1
            const float x0r = a0r + a1r, x0i = a0i + a1i;
            const float x1r = a0r - a1r, x1i = a0i - a1i;
            const float x2r = a2r + a3r, x2i = a2i + a3i;
            const float x3r = a2r - a3r, x3i = a2i - a3i;

            // Stage 2 (w = {1, -i} for forward, {1, +i} for inverse)
            const int o = i << 1;
            data[o + 0] = x0r + x2r;
            data[o + 1] = x0i + x2i;
            data[o + 4] = x0r - x2r;
            data[o + 5] = x0i - x2i;
            if (!Inverse)
            {
                data[o + 2] = x1r + x3i;
                data[o + 3] = x1i - x3r;
                data[o + 6] = x1r - x3i;
                data[o + 7] = x1i + x3r;
            }
            else
            {
                data[o + 2] = x1r - x3i;
                data[o + 3] = x1i + x3r;
                data[o + 6] = x1r + x3i;
                data[o + 7] = x1i - x3r;
            }
        }
    }
    else
    {
        for (int i = 0; i < n; ++i)
        {
            const int j = bitrev[i];
            if (i < j)
            {
                const int ii = i << 1;
                const int jj = j << 1;
                float tr = data[ii], ti = data[ii + 1];
                data[ii]     = data[jj];
                data[ii + 1] = data[jj + 1];
                data[jj]     = tr;
                data[jj + 1] = ti;
            }
        }

        for (int i = 0; i < n; i += 4)
        {
            const int o = i << 1;
            const float a0r = data[o + 0], a0i = data[o + 1];
            const float a1r = data[o + 2], a1i = data[o + 3];
            const float a2r = data[o + 4], a2i = data[o + 5];
            const float a3r = data[o + 6], a3i = data[o + 7];

            const float x0r = a0r + a1r, x0i = a0i + a1i;
            const float x1r = a0r - a1r, x1i = a0i - a1i;
            const float x2r = a2r + a3r, x2i = a2i + a3i;
            const float x3r = a2r - a3r, x3i = a2i - a3i;

            data[o + 0] = x0r + x2r;
            data[o + 1] = x0i + x2i;
            data[o + 4] = x0r - x2r;
            data[o + 5] = x0i - x2i;
            if (!Inverse)
            {
                data[o + 2] = x1r + x3i;
                data[o + 3] = x1i - x3r;
                data[o + 6] = x1r - x3i;
                data[o + 7] = x1i + x3r;
            }
            else
            {
                data[o + 2] = x1r - x3i;
                data[o + 3] = x1i + x3r;
                data[o + 6] = x1r + x3i;
                data[o + 7] = x1i - x3r;
            }
        }
    }

    // Radix-4 DIT stages: len = 16, 64, 256, ... (unit-stride pre-packed twiddles)
    int len = 16;
    const float* __restrict stwBase = stageTw;
    for (; len <= n; len <<= 2)
    {
        const int q = len >> 2;
        const int q2 = q << 1;
        const int q3 = q + q2;

        for (int i = 0; i < n; i += len)
        {
            // j = 0 (W1 = W2 = W3 = 1)
            {
                const int i0 = i << 1;
                const int i1 = (i + q) << 1;
                const int i2 = (i + q2) << 1;
                const int i3 = (i + q3) << 1;

                const float x0r = data[i0], x0i = data[i0 + 1];
                const float x1r = data[i1], x1i = data[i1 + 1];
                const float x2r = data[i2], x2i = data[i2 + 1];
                const float x3r = data[i3], x3i = data[i3 + 1];

                const float a0r = x0r + x1r, a0i = x0i + x1i;
                const float a1r = x0r - x1r, a1i = x0i - x1i;
                const float a2r = x2r + x3r, a2i = x2i + x3i;
                const float a3r = x2r - x3r, a3i = x2i - x3i;

                data[i0]     = a0r + a2r;
                data[i0 + 1] = a0i + a2i;
                data[i2]     = a0r - a2r;
                data[i2 + 1] = a0i - a2i;
                if (!Inverse)
                {
                    data[i1]     = a1r + a3i;
                    data[i1 + 1] = a1i - a3r;
                    data[i3]     = a1r - a3i;
                    data[i3 + 1] = a1i + a3r;
                }
                else
                {
                    data[i1]     = a1r - a3i;
                    data[i1 + 1] = a1i + a3r;
                    data[i3]     = a1r + a3i;
                    data[i3 + 1] = a1i - a3r;
                }
            }

            // j = 1 .. q-1 (unit-stride sequential twiddle pointer)
            const float* __restrict tw = stwBase;
            for (int j = 1; j < q; ++j, tw += 6)
            {
                const int i0 = (i + j) << 1;
                const int i1 = (i + j + q) << 1;
                const int i2 = (i + j + q2) << 1;
                const int i3 = (i + j + q3) << 1;

                const float x0r = data[i0], x0i = data[i0 + 1];
                const float x1r = data[i1], x1i = data[i1 + 1];
                const float x2r = data[i2], x2i = data[i2 + 1];
                const float x3r = data[i3], x3i = data[i3 + 1];

                const float w1r = tw[0], w1i = Inverse ? -tw[1] : tw[1];
                const float w2r = tw[2], w2i = Inverse ? -tw[3] : tw[3];
                const float w3r = tw[4], w3i = Inverse ? -tw[5] : tw[5];

                // t1 = W^2 * x1, t2 = W^1 * x2, t3 = W^3 * x3
                const float t1r = w2r * x1r - w2i * x1i;
                const float t1i = w2r * x1i + w2i * x1r;
                const float t2r = w1r * x2r - w1i * x2i;
                const float t2i = w1r * x2i + w1i * x2r;
                const float t3r = w3r * x3r - w3i * x3i;
                const float t3i = w3r * x3i + w3i * x3r;

                const float a0r = x0r + t1r, a0i = x0i + t1i;
                const float a1r = x0r - t1r, a1i = x0i - t1i;
                const float a2r = t2r + t3r, a2i = t2i + t3i;
                const float a3r = t2r - t3r, a3i = t2i - t3i;

                data[i0]     = a0r + a2r;
                data[i0 + 1] = a0i + a2i;
                data[i2]     = a0r - a2r;
                data[i2 + 1] = a0i - a2i;
                if (!Inverse)
                {
                    data[i1]     = a1r + a3i;
                    data[i1 + 1] = a1i - a3r;
                    data[i3]     = a1r - a3i;
                    data[i3 + 1] = a1i + a3r;
                }
                else
                {
                    data[i1]     = a1r - a3i;
                    data[i1 + 1] = a1i + a3r;
                    data[i3]     = a1r + a3i;
                    data[i3 + 1] = a1i - a3r;
                }
            }
        }
        stwBase += 6 * (q - 1);
    }

    // Final radix-2 pass if log2(n) is odd (e.g. n = 8, 32, 128, 512)
    if (len == (n << 1))
    {
        const int half = n >> 1;
        // j = 0 (w = 1)
        {
            const int i1 = half << 1;
            const float ar = data[0], ai = data[1];
            const float br = data[i1], bi = data[i1 + 1];
            data[0]      = ar + br;
            data[1]      = ai + bi;
            data[i1]     = ar - br;
            data[i1 + 1] = ai - bi;
        }
        for (int j = 1; j < half; ++j)
        {
            const int i0 = j << 1;
            const int i1 = (j + half) << 1;
            const float wr = twRe[j];
            const float wi = Inverse ? -twIm[j] : twIm[j];
            const float ar = data[i0], ai = data[i0 + 1];
            const float br = data[i1], bi = data[i1 + 1];
            const float tr = wr * br - wi * bi;
            const float ti = wr * bi + wi * br;
            data[i0]     = ar + tr;
            data[i0 + 1] = ai + ti;
            data[i1]     = ar - tr;
            data[i1 + 1] = ai - ti;
        }
    }
}

FFT::FFT(int size,
         FFTDomain domain)
{
    numRealSamples = Math::nextpow2(size);
    if (numRealSamples < 2)
        numRealSamples = 2;
    numComplexSamples = (domain == FFTDomain::Real) ? (numRealSamples / 2 + 1) : numRealSamples;

    mState = make_unique<State>();
    mState->domain = domain;
    mState->cfftSize = (domain == FFTDomain::Real) ? (numRealSamples / 2) : numRealSamples;
    mState->invSize = 1.0f / static_cast<float>(numRealSamples);

    const int cn = mState->cfftSize;
    mState->bitrev.resize(cn);
    int log2n = 0;
    for (int t = cn; t > 1; t >>= 1)
        ++log2n;

    for (int i = 0; i < cn; ++i)
    {
        int rev = 0;
        int v = i;
        for (int b = 0; b < log2n; ++b)
        {
            rev = (rev << 1) | (v & 1);
            v >>= 1;
        }
        mState->bitrev[i] = rev;
    }

    const int twLen = (cn > 1) ? cn : 1;
    mState->twRe.resize(twLen);
    mState->twIm.resize(twLen);
    const float twoPiOverCn = 2.0f * Math::kPi / static_cast<float>(cn);
    for (int k = 0; k < twLen; ++k)
    {
        float ang = twoPiOverCn * static_cast<float>(k);
        mState->twRe[k] = cosf(ang);
        mState->twIm[k] = -sinf(ang);
    }

    // Pre-pack sequential radix-4 stage twiddles (w1r, w1i, w2r, w2i, w3r, w3i)
    int stageTwCount = 0;
    for (int len = 16; len <= cn; len <<= 2)
        stageTwCount += 6 * ((len >> 2) - 1);
    if (stageTwCount > 0)
    {
        mState->stageTw.resize(stageTwCount);
        float* dst = mState->stageTw.data();
        for (int len = 16; len <= cn; len <<= 2)
        {
            const int q = len >> 2;
            const int step = cn / len;
            for (int j = 1; j < q; ++j)
            {
                const int t1 = j * step;
                const int t2 = t1 << 1;
                const int t3 = t1 + t2;
                dst[0] = mState->twRe[t1];
                dst[1] = mState->twIm[t1];
                dst[2] = mState->twRe[t2];
                dst[3] = mState->twIm[t2];
                dst[4] = mState->twRe[t3];
                dst[5] = mState->twIm[t3];
                dst += 6;
            }
        }
    }

    if (domain == FFTDomain::Real)
    {
        const int halfN = numRealSamples / 2;
        mState->rtwRe.resize(halfN);
        mState->rtwIm.resize(halfN);
        const float twoPiOverN = 2.0f * Math::kPi / static_cast<float>(numRealSamples);
        for (int k = 0; k < halfN; ++k)
        {
            float ang = twoPiOverN * static_cast<float>(k);
            mState->rtwRe[k] = cosf(ang);
            mState->rtwIm[k] = -sinf(ang);
        }
    }

    mState->buf.resize(cn);
}

FFT::~FFT()
{
}

void FFT::applyForward(const float* signal,
                       complex_t* spectrum) const
{
    const int halfN = mState->cfftSize; // N / 2
    complex_t* z = mState->buf.data();

    // Fused pack + bit-reversal + N/2-point forward complex FFT (no extra memcpy!)
    cfftExec<false>(halfN, mState->bitrev.data(), mState->twRe.data(), mState->twIm.data(),
                    mState->stageTw.data(), signal, reinterpret_cast<float*>(z));

    // Unpack DC and Nyquist
    const float z0r = z[0].real();
    const float z0i = z[0].imag();
    spectrum[0] = complex_t(z0r + z0i, 0.0f);
    spectrum[halfN] = complex_t(z0r - z0i, 0.0f);

    // Unpack bins 1 .. N/2 - 1 using conjugate symmetry
    const float* rtwRe = mState->rtwRe.data();
    const float* rtwIm = mState->rtwIm.data();
    const int quarterN = halfN / 2;

    for (int k = 1; k <= quarterN; ++k)
    {
        const int nk = halfN - k;
        const float zkr = z[k].real(), zki = z[k].imag();
        const float znr = z[nk].real(), zni = z[nk].imag();

        // Even part: 0.5 * (Z[k] + conj(Z[N/2 - k]))
        const float er = 0.5f * (zkr + znr);
        const float ei = 0.5f * (zki - zni);

        // Odd part * (-i): 0.5 * (Z[k] - conj(Z[N/2 - k])) / i = 0.5 * ((zki + zni) - i*(zkr - znr))
        const float orr = 0.5f * (zki + zni);
        const float ori = -0.5f * (zkr - znr);

        // Multiply odd part by W_N^k = rtwRe[k] + i * rtwIm[k]
        const float wr = rtwRe[k];
        const float wi = rtwIm[k];
        const float tr = wr * orr - wi * ori;
        const float ti = wr * ori + wi * orr;

        spectrum[k] = complex_t(er + tr, ei + ti);
        if (nk != k)
        {
            spectrum[nk] = complex_t(er - tr, -ei + ti);
        }
    }
}

void FFT::applyForward(const complex_t* signal,
                       complex_t* spectrum) const
{
    cfftExec<false>(mState->cfftSize, mState->bitrev.data(), mState->twRe.data(), mState->twIm.data(),
                    mState->stageTw.data(), reinterpret_cast<const float*>(signal), reinterpret_cast<float*>(spectrum));
}

void FFT::applyInverse(const complex_t* spectrum,
                       float* signal) const
{
    const int halfN = mState->cfftSize; // N / 2
    complex_t* z = mState->buf.data();

    // Fold 2/N inverse scaling directly into the 0.5f pack factor -> invSize = 1/N
    const float halfScale = mState->invSize;

    // Pack DC and Nyquist (pre-scaled)
    const float x0r = spectrum[0].real();
    const float xNr = spectrum[halfN].real();
    z[0] = complex_t(halfScale * (x0r + xNr), halfScale * (x0r - xNr));

    // Pack bins 1 .. N/2 - 1 (inverse of real-FFT unpack, pre-scaled by invSize)
    const float* __restrict rtwRe = mState->rtwRe.data();
    const float* __restrict rtwIm = mState->rtwIm.data();
    const int quarterN = halfN / 2;

    for (int k = 1; k <= quarterN; ++k)
    {
        const int nk = halfN - k;
        const float xkr = spectrum[k].real(), xki = spectrum[k].imag();
        const float xnr = spectrum[nk].real(), xni = spectrum[nk].imag();

        const float er = halfScale * (xkr + xnr);
        const float ei = halfScale * (xki - xni);
        const float dr = halfScale * (xkr - xnr);
        const float di = halfScale * (xki + xni);

        const float wr = rtwRe[k];
        const float wi = -rtwIm[k];
        const float tr = wr * dr - wi * di;
        const float ti = wr * di + wi * dr;

        z[k] = complex_t(er - ti, ei + tr);
        if (nk != k)
        {
            z[nk] = complex_t(er + ti, -ei + tr);
        }
    }

    // Out-of-place N/2-point inverse complex FFT directly into signal (zero extra memcpy/scale!)
    cfftExec<true>(halfN, mState->bitrev.data(), mState->twRe.data(), mState->twIm.data(),
                   mState->stageTw.data(), reinterpret_cast<const float*>(z), signal);
}

void FFT::applyInverse(const complex_t* spectrum,
                       complex_t* signal) const
{
    cfftExec<true>(mState->cfftSize, mState->bitrev.data(), mState->twRe.data(), mState->twIm.data(),
                   mState->stageTw.data(), reinterpret_cast<const float*>(spectrum), reinterpret_cast<float*>(signal));
    ArrayMath::scale(2 * numRealSamples, reinterpret_cast<float*>(signal), mState->invSize,
                     reinterpret_cast<float*>(signal));
}

}

#endif
