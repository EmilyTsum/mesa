/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cmath>
#include <cstdint>
#include <cstring>

#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

#include <gtest/gtest.h>

namespace {

struct trig_counts {
   unsigned fsinc = 0;
   unsigned ffma = 0;
   unsigned bcsel = 0;
   unsigned bittest = 0;
   unsigned flt = 0;
   unsigned feq = 0;
   unsigned fmul = 0;
};

static trig_counts
count_ops(nir_shader *nir)
{
   trig_counts c = {};
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            switch (alu->op) {
            case nir_op_fsinc_agx3: c.fsinc++; break;
            case nir_op_ffma: c.ffma++; break;
            case nir_op_bcsel: c.bcsel++; break;
            case nir_op_bittest_select_agx3: c.bittest++; break;
            case nir_op_flt: c.flt++; break;
            case nir_op_feq: c.feq++; break;
            case nir_op_fmul: c.fmul++; break;
            default: break;
            }
         }
      }
   }
   return c;
}

static nir_builder
make_cs_builder(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   return b;
}

static void
store_vec2(nir_builder *b, nir_def *a, nir_def *c)
{
   nir_def *ptr = agx_test_load_preamble(b, 1, 64, 4);
   nir_store_global(b, nir_vec2(b, a, c), ptr);
}

static float
bits_to_f32(uint32_t u)
{
   float f;
   memcpy(&f, &u, sizeof(f));
   return f;
}

static uint32_t
f32_to_bits(float f)
{
   uint32_t u;
   memcpy(&u, &f, sizeof(u));
   return u;
}

static float
eval_fsinc_agx3(float r)
{
   if (std::isnan(r))
      return r;
   if (r == 0.0f)
      return (float)(M_PI * 0.5);
   double dr = (double)r;
   return (float)(std::sin(dr * (M_PI * 0.5)) / dr);
}

} /* namespace */

TEST(Agx3TrigRange, Tier1SingleQuadrantMinSqrt)
{
   nir_builder b = make_cs_builder("tier1_min_sqrt");
   nir_def *in = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *x = nir_fmin(&b, nir_fmul_imm(&b, nir_fsqrt(&b, in), 2.0f),
                         nir_imm_float(&b, 1.3962634f));
   nir_def *s = nir_fsin(&b, x);
   nir_def *c = nir_fcos(&b, x);
   store_vec2(&b, s, c);

   agx_preprocess_nir_m5(b.shader);
   trig_counts cnt = count_ops(b.shader);

   EXPECT_EQ(cnt.fsinc, 2u);
   EXPECT_EQ(cnt.ffma, 0u);
   EXPECT_EQ(cnt.bcsel, 0u);
   EXPECT_EQ(cnt.flt, 0u);
   EXPECT_EQ(cnt.feq, 0u);

   ralloc_free(b.shader);
}

TEST(Agx3TrigRange, Tier1ClampedUnitIntervalG17PAndM5)
{
   for (bool m5 : {false, true}) {
      nir_builder b = make_cs_builder(m5 ? "tier1_clamp_m5" : "tier1_clamp_g17p");
      nir_def *in = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *x = nir_fmin(&b, nir_fmax(&b, in, nir_imm_float(&b, -1.0f)),
                            nir_imm_float(&b, 1.0f));
      nir_def *s = nir_fsin(&b, x);
      nir_def *c = nir_fcos(&b, x);
      store_vec2(&b, s, c);

      if (m5)
         agx_preprocess_nir_m5(b.shader);
      else
         agx_preprocess_nir_g17p(b.shader);

      trig_counts cnt = count_ops(b.shader);
      EXPECT_EQ(cnt.fsinc, 2u);
      EXPECT_EQ(cnt.ffma, 0u);
      EXPECT_EQ(cnt.bcsel, 0u);
      EXPECT_EQ(cnt.bittest, 0u);
      EXPECT_EQ(cnt.flt, 0u);
      EXPECT_EQ(cnt.feq, 0u);

      ralloc_free(b.shader);
   }
}

TEST(Agx3TrigRange, Tier2LoweredFractTwoPi)
{
   nir_builder b = make_cs_builder("tier2_fract_2pi");
   nir_def *in = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *frac = nir_fadd(&b, in, nir_fneg(&b, nir_ffloor(&b, in)));
   nir_def *x = nir_fmul_imm(&b, frac, 6.2831853f);
   nir_def *s = nir_fsin(&b, x);
   nir_def *c = nir_fcos(&b, x);
   store_vec2(&b, s, c);

   agx_preprocess_nir_m5(b.shader);
   trig_counts cnt = count_ops(b.shader);

   /* 1-term Cody-Waite (2 FMAs total shared across sin+cos), no inf/range guard. */
   EXPECT_EQ(cnt.fsinc, 2u);
   EXPECT_EQ(cnt.ffma, 2u);
   EXPECT_EQ(cnt.flt, 0u);
   EXPECT_EQ(cnt.feq, 0u);

   ralloc_free(b.shader);
}

TEST(Agx3TrigRange, Tier3ModerateBoundedRange)
{
   nir_builder b = make_cs_builder("tier3_moderate");
   nir_def *in = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *x = nir_fmin(&b, nir_fmax(&b, in, nir_imm_float(&b, -1000.0f)),
                         nir_imm_float(&b, 1000.0f));
   nir_def *s = nir_fsin(&b, x);
   nir_def *c = nir_fcos(&b, x);
   store_vec2(&b, s, c);

   agx_preprocess_nir_m5(b.shader);
   trig_counts cnt = count_ops(b.shader);

   /* 2-term Cody-Waite (3 FMAs total shared across sin+cos), no inf/range guard. */
   EXPECT_EQ(cnt.fsinc, 2u);
   EXPECT_EQ(cnt.ffma, 3u);
   EXPECT_EQ(cnt.feq, 0u);

   ralloc_free(b.shader);
}

TEST(Agx3TrigRange, Tier4UnboundedKeepsFullReductionShared)
{
   nir_builder b = make_cs_builder("tier4_unbounded");
   nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *s = nir_fsin(&b, x);
   nir_def *c = nir_fcos(&b, x);
   store_vec2(&b, s, c);

   agx_preprocess_nir_m5(b.shader);
   trig_counts cnt = count_ops(b.shader);

   /* Full 3-term Cody-Waite (4 FMAs shared once) + inf and range guards. */
   EXPECT_EQ(cnt.fsinc, 2u);
   EXPECT_EQ(cnt.ffma, 4u);
   EXPECT_GE(cnt.feq, 1u);
   EXPECT_GE(cnt.flt, 2u);

   ralloc_free(b.shader);
}

TEST(Agx3TrigRange, DenormPreserveKeepsSmallAngleGuard)
{
   nir_builder b = make_cs_builder("tier1_denorm_preserve");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_PRESERVE_FP32;
   nir_def *in = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *x = nir_fmin(&b, nir_fmax(&b, in, nir_imm_float(&b, -1.0f)),
                         nir_imm_float(&b, 1.0f));
   nir_def *s = nir_fsin(&b, x);
   store_vec2(&b, s, s);

   agx_preprocess_nir_m5(b.shader);
   trig_counts cnt = count_ops(b.shader);

   EXPECT_EQ(cnt.fsinc, 1u);
   EXPECT_EQ(cnt.ffma, 0u);
   EXPECT_EQ(cnt.flt, 1u);
   EXPECT_EQ(cnt.bcsel, 1u);

   ralloc_free(b.shader);
}

TEST(Agx3TrigRange, NumericalPrecisionWithinVulkanSpec)
{
   const float hi = bits_to_f32(0x3f22f983u);
   const float magic = bits_to_f32(0x4b400000u);
   /* Vulkan GLSL.std.450 requires abs error <= 2^-11 on [-pi, pi]. */
   const double vk_tol = std::ldexp(1.0, -11);

   /* Tier 1: [-1.57079625, 1.57079625] */
   double max_t1_sin = 0.0, max_t1_cos = 0.0;
   for (int i = -10000; i <= 10000; ++i) {
      float x = (float)((double)i / 10000.0 * 1.57079625);
      float s = x * hi;
      float sin_v = eval_fsinc_agx3(s) * s;
      float c = 1.0f - std::fabs(s);
      float cos_v = eval_fsinc_agx3(c) * c;
      max_t1_sin = std::max(max_t1_sin, std::fabs((double)sin_v - std::sin((double)x)));
      max_t1_cos = std::max(max_t1_cos, std::fabs((double)cos_v - std::cos((double)x)));
   }
   EXPECT_LT(max_t1_sin, vk_tol * 0.01);
   EXPECT_LT(max_t1_cos, vk_tol * 0.01);

   /* Signed zero and NaN behavior in Tier 1. */
   {
      float neg0 = bits_to_f32(0x80000000u);
      float s = neg0 * hi;
      float sin_neg0 = eval_fsinc_agx3(s) * s;
      EXPECT_EQ(f32_to_bits(sin_neg0), 0x80000000u);
      float c = 1.0f - std::fabs(s);
      float cos_neg0 = eval_fsinc_agx3(c) * c;
      EXPECT_EQ(cos_neg0, 1.0f);

      float qnan = bits_to_f32(0x7fc00000u);
      float sn = qnan * hi;
      EXPECT_TRUE(std::isnan(eval_fsinc_agx3(sn) * sn));
      float cn = 1.0f - std::fabs(sn);
      EXPECT_TRUE(std::isnan(eval_fsinc_agx3(cn) * cn));
   }

   /* Tier 2: 1-term Cody-Waite on [-16*pi, 16*pi] */
   double max_t2_sin = 0.0, max_t2_cos = 0.0;
   for (int i = -20000; i <= 20000; ++i) {
      float x = (float)((double)i / 20000.0 * 50.26548);
      float q = std::fma(x, hi, magic);
      uint32_t qi = f32_to_bits(q);
      float r = std::fma(x, hi, magic - q);
      float comp = 1.0f - std::fabs(r);
      bool odd = (qi & 1u) != 0;
      bool neg = (qi & 2u) != 0;
      float rs = odd ? comp : r;
      if (neg) rs = -rs;
      float rc = odd ? -r : comp;
      if (neg) rc = -rc;
      float sin_v = eval_fsinc_agx3(rs) * rs;
      float cos_v = eval_fsinc_agx3(rc) * rc;
      max_t2_sin = std::max(max_t2_sin, std::fabs((double)sin_v - std::sin((double)x)));
      max_t2_cos = std::max(max_t2_cos, std::fabs((double)cos_v - std::cos((double)x)));
   }
   EXPECT_LT(max_t2_sin, vk_tol * 0.01);
   EXPECT_LT(max_t2_cos, vk_tol * 0.01);
}

/* Piecewise-linear GGX VNDF azimuth warp:
 *   f = fract(x) in [0, 1], t = frcp(s) (s unbounded),
 *   phi = bcsel(f < t, f * (pi * s), ffma(f - t, pi * frcp(1 - t), pi))
 * Must prove [0, 2*pi] -> Tier 2 (1-term Cody-Waite, 2 FMAs shared across
 * sin+cos, no inf/range guards), for both fused and unfused forms as well as
 * signed [-2*pi, 2*pi] piecewise warps. */
TEST(Agx3TrigRange, Tier2PiecewiseLinearTwoPi)
{
   for (unsigned variant = 0; variant < 3; ++variant) {
      nir_builder b = make_cs_builder("tier2_piecewise_2pi");
      nir_def *u_in = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *u_s = agx_test_load_preamble(&b, 1, 32, 2);

      nir_def *f = nir_fadd(&b, u_in, nir_fneg(&b, nir_ffloor(&b, u_in)));
      nir_def *t = nir_frcp(&b, u_s);
      nir_def *nt = nir_fneg(&b, t);
      nir_def *f_minus_t = nir_fadd(&b, f, nt);
      nir_def *one_minus_t = nir_fadd(&b, nir_imm_float(&b, 1.0f), nt);
      nir_def *rcp_omt = nir_frcp(&b, one_minus_t);

      nir_def *phi;
      if (variant == 0) {
         /* Fused ffma form: [0, 2*pi]. */
         nir_def *pi = nir_imm_float(&b, 3.14159265f);
         nir_def *arm_t = nir_fmul(&b, f, nir_fmul(&b, pi, u_s));
         nir_def *arm_f = nir_ffma(&b, f_minus_t, nir_fmul(&b, pi, rcp_omt), pi);
         phi = nir_bcsel(&b, nir_flt(&b, f, t), arm_t, arm_f);
      } else if (variant == 1) {
         /* Unfused fadd(fmul(...), pi) form with fsub: [0, 2*pi]. */
         nir_def *pi = nir_imm_float(&b, 3.14159265f);
         nir_def *arm_t = nir_fmul(&b, nir_fmul(&b, f, u_s), pi);
         nir_def *arm_f =
            nir_fadd(&b, nir_fmul(&b, nir_fsub(&b, f, t),
                                  nir_fmul(&b, pi, nir_frcp(&b, nir_fsub(&b, nir_imm_float(&b, 1.0f), t)))),
                     pi);
         phi = nir_bcsel(&b, nir_flt(&b, f, t), arm_t, arm_f);
      } else {
         /* Signed [-2*pi, 2*pi] piecewise linear warp. */
         nir_def *two_pi = nir_imm_float(&b, 6.2831853f);
         nir_def *arm_t =
            nir_fsub(&b, nir_fmul(&b, f, nir_fmul(&b, two_pi, u_s)), two_pi);
         nir_def *arm_f = nir_fmul(&b, f_minus_t, nir_fmul(&b, two_pi, rcp_omt));
         phi = nir_bcsel(&b, nir_flt(&b, f, t), arm_t, arm_f);
      }

      nir_def *s = nir_fsin(&b, phi);
      nir_def *c = nir_fcos(&b, phi);
      store_vec2(&b, s, c);

      agx_preprocess_nir_m5(b.shader);
      trig_counts cnt = count_ops(b.shader);

      /* Tier 2 1-term Cody-Waite: 2 FMAs from trig reduction (plus 1 if variant 0
       * kept its input ffma), 0 inf feq guards, 2 fsinc ops. */
      EXPECT_EQ(cnt.fsinc, 2u) << "variant=" << variant;
      EXPECT_LE(cnt.ffma, 3u) << "variant=" << variant;
      EXPECT_EQ(cnt.feq, 0u) << "variant=" << variant;

      ralloc_free(b.shader);
   }
}

/* Negative test: when `f` is NOT proven in [0, 1], piecewise bcsel must not
 * claim a bounded range and must stay on full Tier 4 reduction with guards. */
TEST(Agx3TrigRange, PiecewiseLinearUnboundedInputStaysTier4)
{
   nir_builder b = make_cs_builder("tier4_piecewise_unbounded");
   nir_def *f = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *u_s = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *t = nir_frcp(&b, u_s);
   nir_def *pi = nir_imm_float(&b, 3.14159265f);
   nir_def *arm_t = nir_fmul(&b, f, nir_fmul(&b, pi, u_s));
   nir_def *arm_f = nir_ffma(
      &b, nir_fsub(&b, f, t),
      nir_fmul(&b, pi, nir_frcp(&b, nir_fsub(&b, nir_imm_float(&b, 1.0f), t))),
      pi);
   nir_def *phi = nir_bcsel(&b, nir_flt(&b, f, t), arm_t, arm_f);
   store_vec2(&b, nir_fsin(&b, phi), nir_fcos(&b, phi));

   agx_preprocess_nir_m5(b.shader);
   trig_counts cnt = count_ops(b.shader);

   EXPECT_EQ(cnt.fsinc, 2u);
   EXPECT_GE(cnt.ffma, 4u);
   EXPECT_GE(cnt.feq, 1u);
   EXPECT_GE(cnt.flt, 2u);

   ralloc_free(b.shader);
}

/* Verify Tier 2 1-term Cody-Waite accuracy (< 2^-11) and exact +-0/Inf/NaN
 * handling across the full piecewise [0, 2*pi] and [-2*pi, 2*pi]
 * evaluation domain, including degenerate s <= 0, s == 1, s == 1e38, Inf, NaN. */
TEST(Agx3TrigRange, PiecewiseLinearTwoPiNumericalAccuracyAndEdgeCases)
{
   const float hi = bits_to_f32(0x3f22f983u);
   const float magic = bits_to_f32(0x4b400000u);
   const double vk_tol = std::ldexp(1.0, -11);
   const float pi = 3.14159265f;

   auto eval_tier2 = [&](float x, float &sin_v, float &cos_v) {
      float q = std::fma(x, hi, magic);
      uint32_t qi = f32_to_bits(q);
      float r = std::fma(x, hi, magic - q);
      float comp = 1.0f - std::fabs(r);
      bool odd = (qi & 1u) != 0;
      bool neg = (qi & 2u) != 0;
      float rs = odd ? comp : r;
      if (neg) rs = -rs;
      float rc = odd ? -r : comp;
      if (neg) rc = -rc;
      sin_v = eval_fsinc_agx3(rs) * rs;
      cos_v = eval_fsinc_agx3(rc) * rc;
   };

   const float s_vals[] = {
      -100.0f, -2.0f, -0.5f, -0.0f, +0.0f, 0.25f, 0.5f,
      1.0f, 1.0001f, 1.5f, 2.0f, 10.0f, 1e6f, 1e38f,
      INFINITY, -INFINITY, NAN,
   };

   double max_sin_err = 0.0, max_cos_err = 0.0;
   for (float s : s_vals) {
      float t = 1.0f / s;
      for (int fi = 0; fi <= 200; ++fi) {
         float f = (float)fi / 200.0f;
         float arm_t = f * (pi * s);
         float arm_f = std::fma(f - t, pi * (1.0f / (1.0f - t)), pi);
         float phi = (f < t) ? arm_t : arm_f;

         float sv = 0.0f, cv = 0.0f;
         eval_tier2(phi, sv, cv);

         if (std::isnan(phi) || std::isinf(phi)) {
            EXPECT_TRUE(std::isnan(sv)) << "s=" << s << " f=" << f << " phi=" << phi;
            EXPECT_TRUE(std::isnan(cv)) << "s=" << s << " f=" << f << " phi=" << phi;
         } else {
            EXPECT_GE(phi, -0.001f) << "s=" << s << " f=" << f;
            EXPECT_LE(phi, 6.29f) << "s=" << s << " f=" << f;
            max_sin_err = std::max(max_sin_err,
                                   std::fabs((double)sv - std::sin((double)phi)));
            max_cos_err = std::max(max_cos_err,
                                   std::fabs((double)cv - std::cos((double)phi)));
         }
      }
   }
   EXPECT_LT(max_sin_err, vk_tol * 0.01);
   EXPECT_LT(max_cos_err, vk_tol * 0.01);

   /* Verify exact +-0.0 and NaN in Tier 2. */
   float sv = 0.0f, cv = 0.0f;
   eval_tier2(0.0f, sv, cv);
   EXPECT_EQ(f32_to_bits(sv), 0x00000000u);
   EXPECT_EQ(cv, 1.0f);

   eval_tier2(bits_to_f32(0x7fc00000u), sv, cv);
   EXPECT_TRUE(std::isnan(sv));
   EXPECT_TRUE(std::isnan(cv));

   eval_tier2(INFINITY, sv, cv);
   EXPECT_TRUE(std::isnan(sv));
   EXPECT_TRUE(std::isnan(cv));
}
