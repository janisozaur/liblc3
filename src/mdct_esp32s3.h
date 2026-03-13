/******************************************************************************
 *
 *  Copyright 2022 Google LLC
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at:
 *
 *  http://www.apache.org/licenses/LICENSE-2.0
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *
 ******************************************************************************/

#if defined(__XTENSA_EXT_EE__)

#include <xtensa/tie/xt_ee.h>
#include <stdint.h>

/**
 * Load unaligned 128-bit from float pointer
 */
static inline ee_v128_t esp32s3_vld_128_f32_ua(const float *p)
{
    ee_v128_t v0, v1;
    v0 = *((const ee_v128_t *)((uintptr_t)p & ~0xf));
    v1 = *((const ee_v128_t *)(((uintptr_t)p & ~0xf) + 16));
    return ee_vext_128(v1, v0, (uintptr_t)p & 0xf);
}

/**
 * FFT 5 Points
 * The number of interleaved transform `n` assumed to be even
 */
#ifndef fft_5

LC3_HOT static inline void esp32s3_fft_5(
    const struct lc3_complex *x, struct lc3_complex *y, int n)
{
    static const float cos1 =  0.3090169944;  /* cos(-2Pi 1/5) */
    static const float cos2 = -0.8090169944;  /* cos(-2Pi 2/5) */

    static const float sin1 = -0.9510565163;  /* sin(-2Pi 1/5) */
    static const float sin2 = -0.5877852523;  /* sin(-2Pi 2/5) */

    ee_v128_t vcos1 = ee_vset_f32(cos1, cos1, cos1, cos1);
    ee_v128_t vcos2 = ee_vset_f32(cos2, cos2, cos2, cos2);
    ee_v128_t vsin1 = ee_vset_f32(-sin1, sin1, -sin1, sin1);
    ee_v128_t vsin2 = ee_vset_f32(-sin2, sin2, -sin2, sin2);
    ee_v128_t vsin1_alt = ee_vset_f32(sin1, -sin1, sin1, -sin1);
    ee_v128_t vsin2_alt = ee_vset_f32(sin2, -sin2, sin2, -sin2);

    for (int i = 0; i < n; i += 2, x += 2, y += 10) {

        ee_v128_t x0 = esp32s3_vld_128_f32_ua((const float *)(x + 0*n));
        ee_v128_t x1 = esp32s3_vld_128_f32_ua((const float *)(x + 1*n));
        ee_v128_t x2 = esp32s3_vld_128_f32_ua((const float *)(x + 2*n));
        ee_v128_t x3 = esp32s3_vld_128_f32_ua((const float *)(x + 3*n));
        ee_v128_t x4 = esp32s3_vld_128_f32_ua((const float *)(x + 4*n));

        ee_v128_t s14 = ee_vadd_f32(x1, x4);
        ee_v128_t d14 = ee_vsub_f32(x1, x4);

        ee_v128_t s23 = ee_vadd_f32(x2, x3);
        ee_v128_t d23 = ee_vsub_f32(x2, x3);

        ee_v128_t y0 = ee_vadd_f32(x0, ee_vadd_f32(s14, s23));

        ee_v128_t d14r = ee_vshuf_f32(d14, 1);
        ee_v128_t d23r = ee_vshuf_f32(d23, 1);

        ee_v128_t common14_1 = ee_vmul_f32(s14, vcos1);
        ee_v128_t common23_1 = ee_vmul_f32(s23, vcos2);
        ee_v128_t common14_2 = ee_vmul_f32(s14, vcos2);
        ee_v128_t common23_2 = ee_vmul_f32(s23, vcos1);

        ee_v128_t base1 = ee_vadd_f32(x0, ee_vadd_f32(common14_1, common23_1));
        ee_v128_t y1 = ee_vadd_f32(base1, ee_vadd_f32(ee_vmul_f32(d14r, vsin1), ee_vmul_f32(d23r, vsin2)));
        ee_v128_t y4 = ee_vadd_f32(base1, ee_vadd_f32(ee_vmul_f32(d14r, vsin1_alt), ee_vmul_f32(d23r, vsin2_alt)));

        ee_v128_t base2 = ee_vadd_f32(x0, ee_vadd_f32(common14_2, common23_2));
        ee_v128_t y2 = ee_vadd_f32(base2, ee_vadd_f32(ee_vmul_f32(d14r, vsin2_alt), ee_vmul_f32(d23r, vsin1)));
        ee_v128_t y3 = ee_vadd_f32(base2, ee_vadd_f32(ee_vmul_f32(d14r, vsin2), ee_vmul_f32(d23r, vsin1_alt)));

        y[0] = (struct lc3_complex){ ee_vget_f32(y0, 0), ee_vget_f32(y0, 1) };
        y[1] = (struct lc3_complex){ ee_vget_f32(y1, 0), ee_vget_f32(y1, 1) };
        y[2] = (struct lc3_complex){ ee_vget_f32(y2, 0), ee_vget_f32(y2, 1) };
        y[3] = (struct lc3_complex){ ee_vget_f32(y3, 0), ee_vget_f32(y3, 1) };
        y[4] = (struct lc3_complex){ ee_vget_f32(y4, 0), ee_vget_f32(y4, 1) };

        y[5] = (struct lc3_complex){ ee_vget_f32(y0, 2), ee_vget_f32(y0, 3) };
        y[6] = (struct lc3_complex){ ee_vget_f32(y1, 2), ee_vget_f32(y1, 3) };
        y[7] = (struct lc3_complex){ ee_vget_f32(y2, 2), ee_vget_f32(y2, 3) };
        y[8] = (struct lc3_complex){ ee_vget_f32(y3, 2), ee_vget_f32(y3, 3) };
        y[9] = (struct lc3_complex){ ee_vget_f32(y4, 2), ee_vget_f32(y4, 3) };
    }
}

#define fft_5 esp32s3_fft_5

#endif /* fft_5 */

/**
 * FFT Butterfly 3 Points
 */
#ifndef fft_bf3

LC3_HOT static inline void esp32s3_fft_bf3(
    const struct lc3_fft_bf3_twiddles *twiddles,
    const struct lc3_complex *x, struct lc3_complex *y, int n)
{
    int n3 = twiddles->n3;
    const struct lc3_complex (*w0)[2] = twiddles->t;
    const struct lc3_complex (*w1)[2] = w0 + n3, (*w2)[2] = w1 + n3;

    ee_v128_t sign_re = ee_vset_f32(1.0f, -1.0f, 1.0f, -1.0f);
    ee_v128_t sign_im = ee_vset_f32(-1.0f, 1.0f, -1.0f, 1.0f);

    for (int i = 0; i < n; i++) {
        const struct lc3_complex *x0 = x + i*3*n3;
        const struct lc3_complex *x1 = x0 + n3;
        const struct lc3_complex *x2 = x1 + n3;
        struct lc3_complex *y0 = y + i*3*n3;
        struct lc3_complex *y1 = y0 + n3;
        struct lc3_complex *y2 = y1 + n3;

        for (int j = 0; j < n3; j += 2) {
            bool last = (j + 1 >= n3);

            ee_v128_t vx0 = esp32s3_vld_128_f32_ua((const float *)(x0 + j));
            ee_v128_t vx1 = esp32s3_vld_128_f32_ua((const float *)(x1 + j));
            ee_v128_t vx2 = esp32s3_vld_128_f32_ua((const float *)(x2 + j));

            ee_v128_t vx1r = ee_vshuf_f32(vx1, 1);
            ee_v128_t vx2r = ee_vshuf_f32(vx2, 1);

            float w0j0_0_re = w0[j][0].re; float w0j0_0_im = w0[j][0].im;
            float w0j0_1_re = w0[j][1].re; float w0j0_1_im = w0[j][1].im;
            float w0j1_0_re = last ? 0 : w0[j+1][0].re; float w0j1_0_im = last ? 0 : w0[j+1][0].im;
            float w0j1_1_re = last ? 0 : w0[j+1][1].re; float w0j1_1_im = last ? 0 : w0[j+1][1].im;

            ee_v128_t res0 = vx0;
            res0 = ee_vadd_f32(res0, ee_vmul_f32(ee_vmul_f32(vx1, ee_vset_f32(w0j1_0_re, w0j1_0_re, w0j0_0_re, w0j0_0_re)), sign_re));
            res0 = ee_vadd_f32(res0, ee_vmul_f32(ee_vmul_f32(vx1r, ee_vset_f32(w0j1_0_im, w0j1_0_im, w0j0_0_im, w0j0_0_im)), sign_im));
            res0 = ee_vadd_f32(res0, ee_vmul_f32(ee_vmul_f32(vx2, ee_vset_f32(w0j1_1_re, w0j1_1_re, w0j0_1_re, w0j0_1_re)), sign_re));
            res0 = ee_vadd_f32(res0, ee_vmul_f32(ee_vmul_f32(vx2r, ee_vset_f32(w0j1_1_im, w0j1_1_im, w0j0_1_im, w0j0_1_im)), sign_im));
            y0[j] = (struct lc3_complex){ ee_vget_f32(res0, 0), ee_vget_f32(res0, 1) };
            if (!last) y0[j+1] = (struct lc3_complex){ ee_vget_f32(res0, 2), ee_vget_f32(res0, 3) };

            float w1j0_0_re = w1[j][0].re; float w1j0_0_im = w1[j][0].im;
            float w1j0_1_re = w1[j][1].re; float w1j0_1_im = w1[j][1].im;
            float w1j1_0_re = last ? 0 : w1[j+1][0].re; float w1j1_0_im = last ? 0 : w1[j+1][0].im;
            float w1j1_1_re = last ? 0 : w1[j+1][1].re; float w1j1_1_im = last ? 0 : w1[j+1][1].im;

            ee_v128_t res1 = vx0;
            res1 = ee_vadd_f32(res1, ee_vmul_f32(ee_vmul_f32(vx1, ee_vset_f32(w1j1_0_re, w1j1_0_re, w1j0_0_re, w1j0_0_re)), sign_re));
            res1 = ee_vadd_f32(res1, ee_vmul_f32(ee_vmul_f32(vx1r, ee_vset_f32(w1j1_0_im, w1j1_0_im, w1j0_0_im, w1j0_0_im)), sign_im));
            res1 = ee_vadd_f32(res1, ee_vmul_f32(ee_vmul_f32(vx2, ee_vset_f32(w1j1_1_re, w1j1_1_re, w1j0_1_re, w1j0_1_re)), sign_re));
            res1 = ee_vadd_f32(res1, ee_vmul_f32(ee_vmul_f32(vx2r, ee_vset_f32(w1j1_1_im, w1j1_1_im, w1j0_1_im, w1j0_1_im)), sign_im));
            y1[j] = (struct lc3_complex){ ee_vget_f32(res1, 0), ee_vget_f32(res1, 1) };
            if (!last) y1[j+1] = (struct lc3_complex){ ee_vget_f32(res1, 2), ee_vget_f32(res1, 3) };

            float w2j0_0_re = w2[j][0].re; float w2j0_0_im = w2[j][0].im;
            float w2j0_1_re = w2[j][1].re; float w2j0_1_im = w2[j][1].im;
            float w2j1_0_re = last ? 0 : w2[j+1][0].re; float w2j1_0_im = last ? 0 : w2[j+1][0].im;
            float w2j1_1_re = last ? 0 : w2[j+1][1].re; float w2j1_1_im = last ? 0 : w2[j+1][1].im;

            ee_v128_t res2 = vx0;
            res2 = ee_vadd_f32(res2, ee_vmul_f32(ee_vmul_f32(vx1, ee_vset_f32(w2j1_0_re, w2j1_0_re, w2j0_0_re, w2j0_0_re)), sign_re));
            res2 = ee_vadd_f32(res2, ee_vmul_f32(ee_vmul_f32(vx1r, ee_vset_f32(w2j1_0_im, w2j1_0_im, w2j0_0_im, w2j0_0_im)), sign_im));
            res2 = ee_vadd_f32(res2, ee_vmul_f32(ee_vmul_f32(vx2, ee_vset_f32(w2j1_1_re, w2j1_1_re, w2j0_1_re, w2j0_1_re)), sign_re));
            res2 = ee_vadd_f32(res2, ee_vmul_f32(ee_vmul_f32(vx2r, ee_vset_f32(w2j1_1_im, w2j1_1_im, w2j0_1_im, w2j0_1_im)), sign_im));
            y2[j] = (struct lc3_complex){ ee_vget_f32(res2, 0), ee_vget_f32(res2, 1) };
            if (!last) y2[j+1] = (struct lc3_complex){ ee_vget_f32(res2, 2), ee_vget_f32(res2, 3) };
        }
    }
}

#define fft_bf3 esp32s3_fft_bf3

#endif /* fft_bf3 */

/**
 * FFT Butterfly 2 Points
 */
#ifndef fft_bf2

LC3_HOT static inline void esp32s3_fft_bf2(
    const struct lc3_fft_bf2_twiddles *twiddles,
    const struct lc3_complex *x, struct lc3_complex *y, int n)
{
    int n2 = twiddles->n2;
    const struct lc3_complex *w = twiddles->t;

    ee_v128_t sign_re = ee_vset_f32(1.0f, -1.0f, 1.0f, -1.0f);
    ee_v128_t sign_im = ee_vset_f32(-1.0f, 1.0f, -1.0f, 1.0f);

    for (int i = 0; i < n; i++) {
        const struct lc3_complex *x0 = x + i*2*n2;
        const struct lc3_complex *x1 = x0 + n2;
        struct lc3_complex *y0 = y + i*2*n2;
        struct lc3_complex *y1 = y0 + n2;

        for (int j = 0; j < n2; j += 2) {
            bool last = (j + 1 >= n2);

            ee_v128_t vx0 = esp32s3_vld_128_f32_ua((const float *)(x0 + j));
            ee_v128_t vx1 = esp32s3_vld_128_f32_ua((const float *)(x1 + j));
            ee_v128_t vx1r = ee_vshuf_f32(vx1, 1);

            float wj0_re = w[j].re; float wj0_im = w[j].im;
            float wj1_re = last ? 0 : w[j+1].re; float wj1_im = last ? 0 : w[j+1].im;

            ee_v128_t term1 = ee_vmul_f32(ee_vmul_f32(vx1, ee_vset_f32(wj1_re, wj1_re, wj0_re, wj0_re)), sign_re);
            ee_v128_t term2 = ee_vmul_f32(ee_vmul_f32(vx1r, ee_vset_f32(wj1_im, wj1_im, wj0_im, wj0_im)), sign_im);
            ee_v128_t common = ee_vadd_f32(term1, term2);

            y0[j] = (struct lc3_complex){ ee_vget_f32(vx0, 0) + ee_vget_f32(common, 0), ee_vget_f32(vx0, 1) + ee_vget_f32(common, 1) };
            y1[j] = (struct lc3_complex){ ee_vget_f32(vx0, 0) - ee_vget_f32(common, 0), ee_vget_f32(vx0, 1) - ee_vget_f32(common, 1) };
            if (!last) {
                y0[j+1] = (struct lc3_complex){ ee_vget_f32(vx0, 2) + ee_vget_f32(common, 2), ee_vget_f32(vx0, 3) + ee_vget_f32(common, 3) };
                y1[j+1] = (struct lc3_complex){ ee_vget_f32(vx0, 2) - ee_vget_f32(common, 2), ee_vget_f32(vx0, 3) - ee_vget_f32(common, 3) };
            }
        }
    }
}

#define fft_bf2 esp32s3_fft_bf2

#endif /* fft_bf2 */

#endif /* __XTENSA_EXT_EE__ */
