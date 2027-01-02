/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx3_compose/agx3_decode.h"
#include "agx3_fltnorm_core.h"
#include "agx3_transcode.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "aurora/isa/disasm.h"
#include "compiler/nir/nir_builder.h"
}

namespace {

static unsigned
count_mnemonic(const struct agx_shader_part *part, bool agx3d,
               enum agx3_mnemonic mn, uint64_t *last_fields)
{
   const agx3_table *tbl = agx3d ? &agx3d_table : &agx3c_table;
   const uint8_t *code = static_cast<const uint8_t *>(part->binary);
   const size_t size = part->info.binary_size;
   unsigned count = 0;

   for (size_t off = 0; off < size;) {
      const int len = agx3d
         ? agx3d_instr_length(code + off, size - off, nullptr)
         : agx3c_instr_length(code + off, size - off, nullptr);
      if (len <= 0 || off + (size_t)len > size)
         break;
      uint64_t f[AGX3_MAX_FIELDS] = {};
      if (agx3_decode(tbl, code + off, len, mn, f) >= 0) {
         count++;
         if (last_fields)
            memcpy(last_fields, f, sizeof(f));
      }
      off += (size_t)len;
   }
   return count;
}

static bool
compile_cs(nir_shader *nir, enum agx_chip chip, struct agx_shader_part *part)
{
   *part = {};
   agx_preprocess_nir(nir);
   struct agx_shader_key sk = {};
   agx_device_key_set_target(&sk.dev, chip);
   sk.reserved_preamble = 16;
   sk.no_preamble = true;
   return agx_compile_shader_nir(nir, &sk, part) && part->info.binary_size > 0;
}

static nir_builder
make_cs_builder(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   return b;
}

static nir_def *
load_u32_param(nir_builder *b, unsigned offset_bytes)
{
   nir_def *gid = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *base = nir_u2u64(b, nir_ishl_imm(b, gid, 4));
   nir_def *addr = nir_iadd_imm(b, base, 0x10000000ull + offset_bytes);
   return nir_load_global(b, 1, 32, addr, .align_mul = 4);
}

static void
store_global_def(nir_builder *b, nir_def *val, unsigned offset_bytes)
{
   nir_def *gid = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *base = nir_u2u64(b, nir_ishl_imm(b, gid, 4));
   nir_def *addr = nir_iadd_imm(b, base, 0x20000000ull + offset_bytes);
   nir_store_global(b, val, addr,
                    .write_mask = BITFIELD_MASK(val->num_components),
                    .align_mul = 4);
}

} /* namespace */

TEST(AGX3DFloat8, UnpackHfp8EncodeDecodeAndRejects)
{
   const enum agx_isa_encoding encs[] = {
      AGX_ISA_ENCODING_AGX3C,
      AGX_ISA_ENCODING_AGX3D,
   };

   for (enum agx_isa_encoding enc : encs) {
      const agx3_table *tbl =
         enc == AGX_ISA_ENCODING_AGX3D ? &agx3d_table : &agx3c_table;

      for (enum agx3_hfp8_format fmt : {AGX3_HFP8_E4M3FN, AGX3_HFP8_E5M2}) {
         for (bool bf16 : {false, true}) {
            for (bool two_lanes : {false, true}) {
               struct agx3_unpack_hfp8_desc d = {
                  .dest = bf16 ? (uint16_t)12 : (uint16_t)8,
                  .dest_bf16 = bf16,
                  .dest_hint = true,
                  .src = 5,
                  .src_cache = !two_lanes,
                  .src_discard = two_lanes,
                  .two_lanes = two_lanes,
                  .format = fmt,
                  .wait_mask = 0x5a,
               };
               uint8_t bytes[AGX3_FLTNORM_MAX_LENGTH];
               uint8_t len = 0;
               ASSERT_TRUE(agx3_unpack_hfp8_encode(enc, &d, bytes, &len));
               ASSERT_EQ(len, 10u);

               uint64_t f[AGX3_MAX_FIELDS] = {};
               ASSERT_GE(agx3_decode(tbl, bytes, len, AGX3_MN_unpackhfp8, f), 0);
               EXPECT_EQ(f[2], d.dest);
               EXPECT_EQ(f[10], bf16 ? 4u : 2u);
               EXPECT_EQ(f[11], 1u);
               EXPECT_EQ(f[18], 5u);
               EXPECT_EQ(f[27], d.src_cache ? 1u : 0u);
               EXPECT_EQ(f[29], d.src_discard ? 1u : 0u);
               EXPECT_EQ(f[40], (uint64_t)fmt);
               EXPECT_EQ(f[41], two_lanes ? 1u : 0u);
               for (unsigned s = 0; s < 8; ++s)
                  EXPECT_EQ(f[32 + s], (d.wait_mask >> s) & 1u);
            }
         }
      }
   }

   /* Negative encoder controls. */
   struct agx3_unpack_hfp8_desc valid = {
      .dest = 4, .dest_bf16 = false, .dest_hint = true, .src = 2,
      .two_lanes = true, .format = AGX3_HFP8_E4M3FN,
   };
   uint8_t bytes[AGX3_FLTNORM_MAX_LENGTH];
   uint8_t len = 0;

   EXPECT_FALSE(agx3_unpack_hfp8_encode(AGX_ISA_ENCODING_AGX3B, &valid, bytes, &len));
   EXPECT_FALSE(agx3_unpack_hfp8_encode(AGX_ISA_ENCODING_AGX3D, NULL, bytes, &len));

   struct agx3_unpack_hfp8_desc bad = valid;
   bad.format = (enum agx3_hfp8_format)0;
   EXPECT_FALSE(agx3_unpack_hfp8_encode(AGX_ISA_ENCODING_AGX3D, &bad, bytes, &len));

   bad = valid;
   bad.format = (enum agx3_hfp8_format)3;
   EXPECT_FALSE(agx3_unpack_hfp8_encode(AGX_ISA_ENCODING_AGX3D, &bad, bytes, &len));

   bad = valid;
   bad.dest = 3; /* odd f32 destination */
   EXPECT_FALSE(agx3_unpack_hfp8_encode(AGX_ISA_ENCODING_AGX3D, &bad, bytes, &len));

   bad = valid;
   bad.dest = 254; /* 2-lane f32 needs 4 halves (254..257 overflows) */
   EXPECT_FALSE(agx3_unpack_hfp8_encode(AGX_ISA_ENCODING_AGX3D, &bad, bytes, &len));

   bad = valid;
   bad.src_cache = true;
   bad.src_discard = true;
   EXPECT_FALSE(agx3_unpack_hfp8_encode(AGX_ISA_ENCODING_AGX3D, &bad, bytes, &len));

   bad = valid;
   bad.wait_mask = 0x100;
   EXPECT_FALSE(agx3_unpack_hfp8_encode(AGX_ISA_ENCODING_AGX3D, &bad, bytes, &len));
}

TEST(AGX3DFloat8, PackHfp8EncodeDecodeAndRejects)
{
   const enum agx_isa_encoding encs[] = {
      AGX_ISA_ENCODING_AGX3C,
      AGX_ISA_ENCODING_AGX3D,
   };
   const enum agx3_hfp8_pack_src_type types[] = {
      AGX3_HFP8_SRC_F16,
      AGX3_HFP8_SRC_F32,
      AGX3_HFP8_SRC_BF16,
   };

   for (enum agx_isa_encoding enc : encs) {
      const agx3_table *tbl =
         enc == AGX_ISA_ENCODING_AGX3D ? &agx3d_table : &agx3c_table;

      for (enum agx3_hfp8_format fmt : {AGX3_HFP8_E4M3FN, AGX3_HFP8_E5M2}) {
         for (enum agx3_hfp8_pack_src_type st : types) {
            for (bool two_lanes : {false, true}) {
               for (bool satfn : {false, true}) {
                  struct agx3_pack_hfp8_desc d = {
                     .dest = 7,
                     .dest_hint = true,
                     .src_type = st,
                     .src = {st == AGX3_HFP8_SRC_F32 ? (uint16_t)4 : (uint16_t)5,
                             st == AGX3_HFP8_SRC_F32 ? (uint16_t)6 : (uint16_t)9},
                     .src_cache = {true, false},
                     .src_discard = {false, true},
                     .two_lanes = two_lanes,
                     .format = fmt,
                     .satfn = satfn,
                     .wait_mask = 0xa5,
                  };
                  uint8_t bytes[AGX3_FLTNORM_MAX_LENGTH];
                  uint8_t len = 0;
                  ASSERT_TRUE(agx3_pack_hfp8_encode(enc, &d, bytes, &len));
                  ASSERT_EQ(len, 12u);

                  uint64_t f[AGX3_MAX_FIELDS] = {};
                  ASSERT_GE(agx3_decode(tbl, bytes, len, AGX3_MN_packhfp8, f), 0);
                  EXPECT_EQ(f[2], 7u);
                  EXPECT_EQ(f[10], 1u);
                  EXPECT_EQ(f[16], d.src[0]);
                  EXPECT_EQ(f[24], (uint64_t)st);
                  EXPECT_EQ(f[58], satfn ? 1u : 0u);
                  EXPECT_EQ(f[59], (uint64_t)fmt);
                  if (two_lanes) {
                     EXPECT_EQ(f[40], 2u);
                     EXPECT_EQ(f[41], (uint64_t)st);
                     EXPECT_EQ(f[33], d.src[1]);
                  } else {
                     EXPECT_EQ(f[40], 0u);
                     EXPECT_EQ(f[41], 0u);
                  }
               }
            }
         }
      }
   }

   /* Negative controls. */
   struct agx3_pack_hfp8_desc valid = {
      .dest = 2, .dest_hint = true, .src_type = AGX3_HFP8_SRC_F32,
      .src = {4, 6}, .two_lanes = true, .format = AGX3_HFP8_E4M3FN,
   };
   uint8_t bytes[AGX3_FLTNORM_MAX_LENGTH];
   uint8_t len = 0;

   EXPECT_FALSE(agx3_pack_hfp8_encode(AGX_ISA_ENCODING_AGX3B, &valid, bytes, &len));

   struct agx3_pack_hfp8_desc bad = valid;
   bad.src[0] = 5; /* odd f32 source */
   EXPECT_FALSE(agx3_pack_hfp8_encode(AGX_ISA_ENCODING_AGX3D, &bad, bytes, &len));

   bad = valid;
   bad.src[1] = 7; /* odd f32 second source */
   EXPECT_FALSE(agx3_pack_hfp8_encode(AGX_ISA_ENCODING_AGX3D, &bad, bytes, &len));

   bad = valid;
   bad.src_type = (enum agx3_hfp8_pack_src_type)3;
   EXPECT_FALSE(agx3_pack_hfp8_encode(AGX_ISA_ENCODING_AGX3D, &bad, bytes, &len));

   bad = valid;
   bad.src_cache[1] = true;
   bad.src_discard[1] = true;
   EXPECT_FALSE(agx3_pack_hfp8_encode(AGX_ISA_ENCODING_AGX3D, &bad, bytes, &len));
}

TEST(AGX3DFloat8, PackedUnpackE4M3AndE5M2ToF32AndBF16)
{
   glsl_type_singleton_init_or_ref();

   /* 1. 4 packed E4M3FN bytes -> 4 f32 compiles to 2x 2-lane unpackhfp8 on G18G
    *    and 0 unpackhfp8 on M5 (G17G / G17S). */
   for (enum agx_chip chip : {AGX_CHIP_G18G, AGX_CHIP_G17G, AGX_CHIP_G17S}) {
      nir_builder b = make_cs_builder("packed_e4m3_f32");
      nir_def *w = load_u32_param(&b, 0);
      nir_def *bytes4 = nir_unpack_32_4x8(&b, w);
      nir_def *f4 = nir_e4m3fn2f(&b, bytes4);
      store_global_def(&b, f4, 0);

      struct agx_shader_part part;
      ASSERT_TRUE(compile_cs(b.shader, chip, &part)) << agx3_last_pack_refusal();
      const bool agx3d = chip == AGX_CHIP_G18G;
      uint64_t f[AGX3_MAX_FIELDS] = {};
      unsigned n = count_mnemonic(&part, agx3d, AGX3_MN_unpackhfp8, f);
      if (agx3d) {
         EXPECT_EQ(n, 2u);
         EXPECT_EQ(f[10], 2u); /* FP32 */
         EXPECT_EQ(f[40], (uint64_t)AGX3_HFP8_E4M3FN);
         EXPECT_EQ(f[41], 1u); /* 2-lane */
      } else {
         EXPECT_EQ(n, 0u);
      }
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. Masked low byte + shifted high byte of a 16-bit half -> 1x 2-lane BF16 unpackhfp8. */
   {
      nir_builder b = make_cs_builder("packed_half_e5m2_bf16");
      nir_def *w = load_u32_param(&b, 0);
      nir_def *h = nir_unpack_32_2x16_split_x(&b, w);
      nir_def *b0 = nir_u2u8(&b, nir_iand_imm(&b, h, 0xff));
      nir_def *b1 = nir_u2u8(&b, nir_ushr_imm(&b, h, 8));
      nir_def *bf0 = nir_f2bf(&b, nir_e5m22f(&b, b0));
      nir_def *bf1 = nir_f2bf(&b, nir_e5m22f(&b, b1));
      store_global_def(&b, nir_pack_32_2x16_split(&b, bf0, bf1), 0);

      struct agx_shader_part part;
      ASSERT_TRUE(compile_cs(b.shader, AGX_CHIP_G18G, &part)) << agx3_last_pack_refusal();
      uint64_t f[AGX3_MAX_FIELDS] = {};
      EXPECT_EQ(count_mnemonic(&part, true, AGX3_MN_unpackhfp8, f), 1u);
      EXPECT_EQ(f[10], 4u); /* BF16 */
      EXPECT_EQ(f[40], (uint64_t)AGX3_HFP8_E5M2);
      EXPECT_EQ(f[41], 1u); /* 2-lane */
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 3. Negative control: non-FTZ f2f16(e5m22f(x)) keeps software shl 8 on G18G. */
   {
      nir_builder b = make_cs_builder("e5m2_to_f16_no_ftz");
      nir_def *w = load_u32_param(&b, 0);
      nir_def *bytes4 = nir_unpack_32_4x8(&b, w);
      nir_def *h4 = nir_f2f16(&b, nir_e5m22f(&b, bytes4));
      nir_def *lo = nir_pack_32_2x16_split(&b, nir_channel(&b, h4, 0), nir_channel(&b, h4, 1));
      nir_def *hi = nir_pack_32_2x16_split(&b, nir_channel(&b, h4, 2), nir_channel(&b, h4, 3));
      store_global_def(&b, nir_vec2(&b, lo, hi), 0);

      struct agx_shader_part part;
      ASSERT_TRUE(compile_cs(b.shader, AGX_CHIP_G18G, &part)) << agx3_last_pack_refusal();
      EXPECT_EQ(count_mnemonic(&part, true, AGX3_MN_unpackhfp8, nullptr), 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

TEST(AGX3DFloat8, PackedPackHfp8FusesPairsAndRespectsTarget)
{
   glsl_type_singleton_init_or_ref();

   /* 4 f32 -> 4 E4M3FN packed into uint32 fuses into 2x 2-lane packhfp8 on G18G. */
   for (enum agx_chip chip : {AGX_CHIP_G18G, AGX_CHIP_G17G, AGX_CHIP_G17S}) {
      nir_builder b = make_cs_builder("pack_e4m3_vec4");
      nir_def *a = load_u32_param(&b, 0);
      nir_def *c = load_u32_param(&b, 4);
      nir_def *d = load_u32_param(&b, 8);
      nir_def *e = load_u32_param(&b, 12);
      nir_def *v = nir_vec4(&b, a, c, d, e);
      nir_def *q = nir_f2e4m3fn(&b, v);
      store_global_def(&b, nir_pack_32_4x8(&b, q), 0);

      struct agx_shader_part part;
      ASSERT_TRUE(compile_cs(b.shader, chip, &part)) << agx3_last_pack_refusal();
      const bool agx3d = chip == AGX_CHIP_G18G;
      uint64_t f[AGX3_MAX_FIELDS] = {};
      unsigned n = count_mnemonic(&part, agx3d, AGX3_MN_packhfp8, f);
      if (agx3d) {
         EXPECT_EQ(n, 2u);
         EXPECT_EQ(f[24], (uint64_t)AGX3_HFP8_SRC_F32);
         EXPECT_EQ(f[40], 2u); /* 2-lane */
         EXPECT_EQ(f[58], 0u); /* non-sat */
         EXPECT_EQ(f[59], (uint64_t)AGX3_HFP8_E4M3FN);
      } else {
         EXPECT_EQ(n, 0u);
      }
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* f2e4m3fn_satfn from f16 uses native F16 source type and satfn bit. */
   {
      nir_builder b = make_cs_builder("pack_f16_satfn");
      nir_def *w = load_u32_param(&b, 0);
      nir_def *h0 = nir_unpack_32_2x16_split_x(&b, w);
      nir_def *h1 = nir_unpack_32_2x16_split_y(&b, w);
      nir_def *p0 = nir_f2e4m3fn_satfn(&b, nir_f2f32(&b, h0));
      nir_def *p1 = nir_f2e4m3fn_satfn(&b, nir_f2f32(&b, h1));
      nir_def *out =
         nir_ior(&b, nir_u2u16(&b, p0), nir_ishl_imm(&b, nir_u2u16(&b, p1), 8));
      store_global_def(&b, nir_u2u32(&b, out), 0);

      struct agx_shader_part part;
      ASSERT_TRUE(compile_cs(b.shader, AGX_CHIP_G18G, &part)) << agx3_last_pack_refusal();
      uint64_t f[AGX3_MAX_FIELDS] = {};
      EXPECT_EQ(count_mnemonic(&part, true, AGX3_MN_packhfp8, f), 1u);
      EXPECT_EQ(f[24], (uint64_t)AGX3_HFP8_SRC_F16);
      EXPECT_EQ(f[40], 2u); /* 2-lane */
      EXPECT_EQ(f[58], 1u); /* satfn */
      EXPECT_EQ(f[59], (uint64_t)AGX3_HFP8_E4M3FN);
      free(part.binary);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

TEST(AGX3DFloat8, Cmat16UpgradesE4M3ToBF16AndRespectsFtz16ForE5M2)
{
   glsl_type_singleton_init_or_ref();

   /* 16x16 cmat_muladd_agx with E4M3->f16 operand upgrades to BF16 (4x unpackhfp8). */
   {
      nir_builder b = make_cs_builder("cmat16_e4m3_bf16");
      nir_def *w0 = load_u32_param(&b, 0);
      nir_def *w1 = load_u32_param(&b, 4);
      nir_def *a_lo = nir_f2f16(&b, nir_e4m3fn2f(&b, nir_unpack_32_4x8(&b, w0)));
      nir_def *a_hi = nir_f2f16(&b, nir_e4m3fn2f(&b, nir_unpack_32_4x8(&b, w1)));
      nir_def *a8[8];
      for (unsigned i = 0; i < 4; ++i) {
         a8[i] = nir_channel(&b, a_lo, i);
         a8[4 + i] = nir_channel(&b, a_hi, i);
      }
      nir_def *a = nir_vec(&b, a8, 8);
      nir_def *bm = nir_replicate(&b, nir_imm_float16(&b, 1.0f), 8);
      nir_def *c = nir_replicate(&b, nir_imm_float(&b, 0.0f), 8);
      nir_def *res = nir_cmat_muladd_agx(&b, a, bm, c,
                                         .src_type = nir_type_float16,
                                         .src_type2 = nir_type_float16);
      store_global_def(&b, nir_channels(&b, res, 0xf), 0);

      ASSERT_TRUE(agx_nir_lower_float8_agx3d(b.shader));
      nir_opt_cse(b.shader);
      nir_opt_dce(b.shader);

      bool saw_bf16_cmat = false;
      unsigned bf16_unpacks = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_cmat_muladd_agx) {
                  EXPECT_EQ(nir_intrinsic_src_type(intr), nir_type_uint16);
                  EXPECT_EQ(nir_intrinsic_src_type2(intr), nir_type_float16);
                  saw_bf16_cmat = true;
               } else if (intr->intrinsic == nir_intrinsic_unpack_hfp8_agx) {
                  EXPECT_EQ(intr->def.bit_size, 16u);
                  bf16_unpacks++;
               }
            }
         }
      }
      EXPECT_TRUE(saw_bf16_cmat);
      EXPECT_EQ(bf16_unpacks, 4u);

      struct agx_shader_part part;
      ASSERT_TRUE(compile_cs(b.shader, AGX_CHIP_G18G, &part)) << agx3_last_pack_refusal();
      EXPECT_EQ(count_mnemonic(&part, true, AGX3_MN_unpackhfp8, nullptr), 4u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* Negative control: FTZ16 E5M2 operand must NOT upgrade to BF16. */
   {
      nir_builder b = make_cs_builder("cmat16_e5m2_ftz16");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
      nir_def *w0 = load_u32_param(&b, 0);
      nir_def *w1 = load_u32_param(&b, 4);
      nir_def *a_lo = nir_f2f16(&b, nir_e5m22f(&b, nir_unpack_32_4x8(&b, w0)));
      nir_def *a_hi = nir_f2f16(&b, nir_e5m22f(&b, nir_unpack_32_4x8(&b, w1)));
      nir_def *a8[8];
      for (unsigned i = 0; i < 4; ++i) {
         a8[i] = nir_channel(&b, a_lo, i);
         a8[4 + i] = nir_channel(&b, a_hi, i);
      }
      nir_def *a = nir_vec(&b, a8, 8);
      nir_def *bm = nir_replicate(&b, nir_imm_float16(&b, 1.0f), 8);
      nir_def *c = nir_replicate(&b, nir_imm_float(&b, 0.0f), 8);
      nir_def *res = nir_cmat_muladd_agx(&b, a, bm, c,
                                         .src_type = nir_type_float16,
                                         .src_type2 = nir_type_float16);
      store_global_def(&b, nir_channels(&b, res, 0xf), 0);

      agx_nir_lower_float8_agx3d(b.shader);
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_cmat_muladd_agx) {
                  EXPECT_EQ(nir_intrinsic_src_type(intr), nir_type_float16);
               }
            }
         }
      }
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

TEST(AGX3DFloat8, SaturatingNegInfPreservedThroughOptAlgebraic)
{
   glsl_type_singleton_init_or_ref();

   struct neg_inf_case {
      bool is_f16;
      bool is_e5m2;
      bool preserve_fp;
      uint32_t expected_neg_bits;
   };
   const struct neg_inf_case cases[] = {
      {false, false, false, 0xc3e00000u}, /* f32 -> e4m3fn_sat(-inf) -> -448.0f (0xfe) */
      {false, false, true,  0xc3e00000u},
      {false, true,  false, 0xc7600000u}, /* f32 -> e5m2_sat(-inf) -> -57344.0f (0xfb) */
      {false, true,  true,  0xc7600000u},
      {true,  false, false, 0xdf00u},     /* f16 -> e4m3fn_sat(-inf) -> -448.0h (0xfe) */
      {true,  false, true,  0xdf00u},
      {true,  true,  false, 0xfbffu},     /* f16 -> e5m2_sat(-inf) -> -57344.0h (0xfb) */
      {true,  true,  true,  0xfbffu},
   };

   for (const auto &tc : cases) {
      SCOPED_TRACE(testing::Message()
                   << "f16=" << tc.is_f16 << " e5m2=" << tc.is_e5m2
                   << " preserve_fp=" << tc.preserve_fp);

      nir_builder b = make_cs_builder("pack_sat_neg_inf_bcsel");
      b.fp_math_ctrl = tc.preserve_fp ? nir_fp_no_fast_math : nir_fp_fast_math;

      /* Runtime attention-mask pattern: mask ? 0.0 : -inf. */
      nir_def *mask = nir_ine_imm(&b, load_u32_param(&b, 0), 0);
      nir_def *val;
      if (tc.is_f16) {
         nir_def *zero = nir_imm_intN_t(&b, 0x0000u, 16);
         nir_def *ninf = nir_imm_intN_t(&b, 0xfc00u, 16);
         val = nir_f2f32(&b, nir_bcsel(&b, mask, zero, ninf));
      } else {
         nir_def *zero = nir_imm_int(&b, 0x00000000u);
         nir_def *ninf = nir_imm_int(&b, 0xff800000u);
         val = nir_bcsel(&b, mask, zero, ninf);
      }

      nir_def *q =
         tc.is_e5m2 ? nir_f2e5m2_sat(&b, val) : nir_f2e4m3fn_sat(&b, val);
      store_global_def(&b, nir_u2u32(&b, q), 0);

      /* Verify end-to-end G18G post-RA compilation with a runtime value in
       * the non-masked lane (mask ? runtime_x : -inf) so packhfp8 is emitted
       * rather than folded to a constant bcsel before lowering. */
      {
         nir_builder eb = make_cs_builder("pack_sat_neg_inf_e2e");
         eb.fp_math_ctrl =
            tc.preserve_fp ? nir_fp_no_fast_math : nir_fp_fast_math;
         nir_def *em = nir_ine_imm(&eb, load_u32_param(&eb, 0), 0);
         nir_def *rx = load_u32_param(&eb, 4);
         nir_def *ev;
         if (tc.is_f16) {
            nir_def *rx16 = nir_u2u16(&eb, rx);
            nir_def *ninf = nir_imm_intN_t(&eb, 0xfc00u, 16);
            ev = nir_f2f32(&eb, nir_bcsel(&eb, em, rx16, ninf));
         } else {
            nir_def *ninf = nir_imm_int(&eb, 0xff800000u);
            ev = nir_bcsel(&eb, em, rx, ninf);
         }
         nir_def *eq =
            tc.is_e5m2 ? nir_f2e5m2_sat(&eb, ev) : nir_f2e4m3fn_sat(&eb, ev);
         store_global_def(&eb, nir_u2u32(&eb, eq), 0);

         struct agx_shader_part part;
         ASSERT_TRUE(compile_cs(eb.shader, AGX_CHIP_G18G, &part))
            << agx3_last_pack_refusal();
         uint64_t f[AGX3_MAX_FIELDS] = {};
         EXPECT_EQ(count_mnemonic(&part, true, AGX3_MN_packhfp8, f), 1u);
         EXPECT_EQ(f[58], 1u); /* saturate */
         EXPECT_EQ(f[59],
                   (uint64_t)(tc.is_e5m2 ? AGX3_HFP8_E5M2 : AGX3_HFP8_E4M3FN));
         EXPECT_EQ(
            f[24],
            (uint64_t)(tc.is_f16 ? AGX3_HFP8_SRC_F16 : AGX3_HFP8_SRC_F32));
         EXPECT_EQ(part.info.ra_spill_ops, 0u);
         EXPECT_EQ(part.info.scratch_size, 0u);
         free(part.binary);
         ralloc_free(eb.shader);
      }

      /* Lower FP8 and run nir_opt_algebraic before resolving mask. */
      ASSERT_TRUE(agx_nir_lower_float8_agx3d(b.shader));
      bool progress;
      do {
         progress = false;
         progress |= nir_opt_algebraic(b.shader);
         progress |= nir_opt_constant_folding(b.shader);
         progress |= nir_opt_dce(b.shader);
      } while (progress);

      /* Evaluate both mask=false (-inf -> clamped finite max normal) and
       * mask=true (0.0 -> 0.0) on post-opt_algebraic clones. */
      for (bool take_zero : {false, true}) {
         nir_shader *eval = nir_shader_clone(NULL, b.shader);
         nir_function_impl *impl = nir_shader_get_entrypoint(eval);
         nir_builder eb = nir_builder_at(nir_before_impl(impl));
         nir_def *c_mask = nir_imm_bool(&eb, take_zero);
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_ine) {
                  nir_def_replace(&alu->def, c_mask);
               }
            }
         }
         do {
            progress = false;
            progress |= nir_opt_constant_folding(eval);
            progress |= nir_opt_algebraic(eval);
            progress |= nir_opt_dce(eval);
         } while (progress);

         bool saw_pack = false;
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_pack_hfp8_agx)
                  continue;
               saw_pack = true;
               nir_scalar s = nir_scalar_resolved(intr->src[0].ssa, 0);
               ASSERT_TRUE(nir_scalar_is_const(s));
               uint32_t got = (uint32_t)nir_scalar_as_uint(s);
               uint32_t want = take_zero ? 0u : tc.expected_neg_bits;
               EXPECT_EQ(got, want);
            }
         }
         EXPECT_TRUE(saw_pack);
         ralloc_free(eval);
      }

      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}
