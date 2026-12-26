// Copyright 2017-2023 Valve Corporation.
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

#include "ambisonics_binaural_effect.h"

#include "array_math.h"
#include "ambisonics_panning_effect.h"
#include "profiler.h"
#include "sh.h"
#include "window_function.h"

namespace ipl {

// --------------------------------------------------------------------------------------------------------------------
// AmbisonicsBinauralEffect
// --------------------------------------------------------------------------------------------------------------------

AmbisonicsBinauralEffect::AmbisonicsBinauralEffect(const AudioSettings& audioSettings,
                                                   const AmbisonicsBinauralEffectSettings& effectSettings)
    : mFrameSize(audioSettings.frameSize)
    , mMaxOrder(effectSettings.maxOrder)
    , mHRIRSize(effectSettings.hrtf->numSamples())
    , mNumChannels(SphericalHarmonics::numCoeffsForOrder(effectSettings.maxOrder))
    , mNumTailSamplesRemaining(0)
    , mWindow(audioSettings.frameSize + audioSettings.frameSize / 4)
    , mDry(SphericalHarmonics::numCoeffsForOrder(effectSettings.maxOrder),
           audioSettings.frameSize + audioSettings.frameSize / 4)
{
    PROFILE_FUNCTION();

    WindowFunction::tukey(audioSettings.frameSize, audioSettings.frameSize / 4, mWindow.data());
    init(*effectSettings.hrtf);
    reset();
}

void AmbisonicsBinauralEffect::reset()
{
    mDry.zero();
    mOverlap.zero();
    mNumTailSamplesRemaining = 0;
}

AudioEffectState AmbisonicsBinauralEffect::apply(const AmbisonicsBinauralEffectParams& params,
                                                 const AudioBuffer& in,
                                                 AudioBuffer& out)
{
    assert(in.numSamples() == out.numSamples());
    assert(in.numChannels() == SphericalHarmonics::numCoeffsForOrder(params.order));
    assert(out.numChannels() == 2);

    PROFILE_FUNCTION();

    if (mHRIRSize != params.hrtf->numSamples())
    {
        init(*params.hrtf);
    }

    const int windowSize = static_cast<int>(mWindow.size(0));
    const int numComplex = mFFT->numComplexSamples;
    const int overlapSize = static_cast<int>(mOverlap.size(1));

    // Zero stereo frequency-domain accumulators (2 ears)
    mFFTWet.zero();

    auto cosine = cosf((137.9f * Math::kDegreesToRadians) / (params.order + 1.51f));

    // Forward FFT each Ambisonics channel and accumulate scalar * X_i * H_{i,ear}
    // in the frequency domain so only 2 inverse FFTs are needed instead of 2*N.
    for (auto l = 0, i = 0; l <= params.order; ++l)
    {
        auto scalar = SphericalHarmonics::legendre(l, cosine);

        for (auto m = -l; m <= l; ++m, ++i)
        {
            const complex_t* hrtfData[] = { nullptr, nullptr };
            params.hrtf->ambisonicsHRTF(i, hrtfData);

            memcpy(mDry[i], &mDry[i][mFrameSize], (mFrameSize / 4) * sizeof(float));
            memcpy(&mDry[i][mFrameSize / 4], in[i], mFrameSize * sizeof(float));

            ArrayMath::multiply(windowSize, mDry[i], mWindow.data(), mWindowedDry.data());
            mFFT->applyForward(mWindowedDry.data(), mFFTWindowedDry.data());

            if (scalar != 1.0f)
            {
                ArrayMath::scale(2 * numComplex,
                                 reinterpret_cast<const float*>(mFFTWindowedDry.data()),
                                 scalar,
                                 reinterpret_cast<float*>(mFFTWindowedDry.data()));
            }

            ArrayMath::multiplyAccumulate(numComplex, mFFTWindowedDry.data(), hrtfData[0], mFFTWet[0]);
            ArrayMath::multiplyAccumulate(numComplex, mFFTWindowedDry.data(), hrtfData[1], mFFTWet[1]);
        }
    }

    // 2 inverse FFTs + overlap-add (left & right ears)
    for (auto j = 0; j < 2; ++j)
    {
        mFFT->applyInverse(mFFTWet[j], mWet[j]);
        ArrayMath::add(overlapSize, mWet[j], mOverlap[j], mWet[j]);
        memcpy(mOverlap[j], &mWet[j][mFrameSize], overlapSize * sizeof(float));
        memcpy(out[j], mWet[j], mFrameSize * sizeof(float));
    }

    mNumTailSamplesRemaining = overlapSize;
    return (mNumTailSamplesRemaining > 0) ? AudioEffectState::TailRemaining : AudioEffectState::TailComplete;
}

AudioEffectState AmbisonicsBinauralEffect::tail(AudioBuffer& out)
{
    assert(out.numChannels() == 2);

    out.makeSilent();

    const int overlapSize = static_cast<int>(mOverlap.size(1));
    auto startIndex = overlapSize - mNumTailSamplesRemaining;
    auto endIndex = std::min(startIndex + mFrameSize, overlapSize);
    auto numSamplesToCopy = endIndex - startIndex;

    if (numSamplesToCopy > 0)
    {
        for (auto j = 0; j < 2; ++j)
        {
            memcpy(out[j], &mOverlap[j][startIndex], numSamplesToCopy * sizeof(float));
        }
    }

    mNumTailSamplesRemaining -= numSamplesToCopy;
    return (mNumTailSamplesRemaining > 0) ? AudioEffectState::TailRemaining : AudioEffectState::TailComplete;
}

int AmbisonicsBinauralEffect::numTailSamplesRemaining() const
{
    return mNumTailSamplesRemaining;
}

void AmbisonicsBinauralEffect::init(const HRTFDatabase& hrtf)
{
    mHRIRSize = hrtf.numSamples();
    hrtf.ensureAmbisonicsHRTFs();

    mFFT = make_unique<FFT>(static_cast<int>(mWindow.size(0)) + mHRIRSize - 1);
    mWindowedDry.resize(mFFT->numRealSamples);
    mWindowedDry.zero();
    mFFTWindowedDry.resize(mFFT->numComplexSamples);
    mFFTWet.resize(2, mFFT->numComplexSamples);
    mWet.resize(2, mFFT->numRealSamples);
    mOverlap.resize(2, mFFT->numRealSamples - mFrameSize);
    mOverlap.zero();
}

}
