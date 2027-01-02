/*
 * Copyright 2027 Thomas Glanzmann
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include <set>
#include "agx_test.h"
extern "C" {
#include "agx3_compose/agx3_decode.h"
#include "agx3_local_tps_core.h"
#include "agx3_transcode.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "aurora/isa/disasm.h"
#include "compiler/nir/nir_builder.h"
}

namespace {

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
   b.shader->info.shared_size = 4096;
   return b;
}

struct local_imm_stats {
   unsigned ldtg_count;
   unsigned sttg_count;
   unsigned ldtg_form2_10b;
   unsigned sttg_form2_10b;
   unsigned ldimm_count;
   std::set<uint64_t> ldtg_f71;
   std::set<uint64_t> sttg_f71;
   bool decode_clean;
};

static local_imm_stats
inspect_binary(const struct agx_shader_part *part, bool agx3d)
{
   local_imm_stats st = {};
   st.decode_clean = true;
   const agx3_table *tbl = agx3d ? &agx3d_table : &agx3c_table;
   const uint8_t *code = static_cast<const uint8_t *>(part->binary);
   const size_t size = part->info.binary_size;

   for (size_t off = 0; off < size;) {
      const int len = agx3d
         ? agx3d_instr_length(code + off, size - off, nullptr)
         : agx3c_instr_length(code + off, size - off, nullptr);
      if (len <= 0 || off + (size_t)len > size) {
         st.decode_clean = false;
         break;
      }
      uint64_t f[AGX3_MAX_FIELDS] = {};
      if (agx3_decode(tbl, code + off, (unsigned)len, AGX3_MN_ldtg, f) >= 0) {
         st.ldtg_count++;
         st.ldtg_f71.insert(f[71]);
         if (agx3d && len == 10 && f[71] > 255 && f[71] <= 2047)
            st.ldtg_form2_10b++;
      } else if (agx3_decode(tbl, code + off, (unsigned)len, AGX3_MN_sttg,
                             f) >= 0) {
         st.sttg_count++;
         st.sttg_f71.insert(f[71]);
         if (agx3d && len == 10 && f[71] > 255 && f[71] <= 2047)
            st.sttg_form2_10b++;
      } else if (agx3_decode(tbl, code + off, (unsigned)len, AGX3_MN_ldimm,
                             f) >= 0) {
         st.ldimm_count++;
      }
      off += (size_t)len;
   }
   return st;
}

TEST(AGX3DLocalImm12, TranscodeAndDecodeForm2)
{
   const enum agx3_mem_width widths[] = {AGX3_MEM_W8, AGX3_MEM_W16,
                                         AGX3_MEM_W32};
   const uint8_t masks[] = {0x1, 0x3, 0xf};
   const uint16_t offsets[] = {0, 255, 256, 1040, 1104, 2047};
   const uint16_t waits[] = {0x0, 0x5};

   for (bool is_store : {false, true}) {
      for (enum agx3_mem_width width : widths) {
         for (uint8_t mask : masks) {
            for (bool reg_idx : {false, true}) {
               for (uint16_t wait : waits) {
                  for (uint16_t byte_off : offsets) {
                     struct agx3_local_desc d = {};
                     d.data = 4;
                     d.width = width;
                     d.mask = mask;
                     d.shift = (uint8_t)width;
                     d.byte_offset = byte_off;
                     d.base_kind = AGX3_LOCAL_BASE_IMMEDIATE;
                     d.base = 0;
                     d.index_is_register = reg_idx;
                     d.index = reg_idx ? 10 : 0;
                     d.slot = is_store ? 0 : 1;
                     d.wait_mask = wait;

                     uint8_t bytes[AGX3_LOCAL_TPS_MAX_LENGTH];
                     uint8_t len = 0;
                     const bool ok =
                        is_store
                           ? agx3_local_encode_store(AGX_ISA_ENCODING_AGX3C, &d,
                                                     bytes, &len)
                           : agx3_local_encode_load(AGX_ISA_ENCODING_AGX3C, &d,
                                                    bytes, &len);
                     ASSERT_TRUE(ok)
                        << "store=" << is_store << " w=" << width
                        << " mask=" << (unsigned)mask << " reg=" << reg_idx
                        << " wait=" << wait << " off=" << byte_off;

                     struct util_dynarray stream = UTIL_DYNARRAY_INIT;
                     memcpy(util_dynarray_grow_bytes(&stream, 1, len), bytes,
                            len);
                     const char *why = nullptr;
                     unsigned fail_off = 0;
                     ASSERT_TRUE(
                        agx3_transcode_agx3d(&stream, 0, &why, &fail_off))
                        << (why ? why : "unknown") << " at " << fail_off
                        << " store=" << is_store << " w=" << width
                        << " off=" << byte_off;

                     const uint8_t *dcode =
                        static_cast<const uint8_t *>(stream.data);
                     const int ilen =
                        agx3d_instr_length(dcode, stream.size, nullptr);
                     ASSERT_EQ((size_t)ilen, stream.size);

                     uint64_t f[AGX3_MAX_FIELDS] = {};
                     const enum agx3_mnemonic mn =
                        is_store ? AGX3_MN_sttg : AGX3_MN_ldtg;
                     ASSERT_GE(agx3_decode(&agx3d_table, dcode, (unsigned)ilen,
                                           mn, f),
                               0);
                     EXPECT_EQ(f[71], (uint64_t)byte_off);
                     if (byte_off > 255) {
                        /* AGX3D form 2 carries signed 12-bit f71 (0..2047)
                         * with full wait mask in 10 bytes. */
                        EXPECT_EQ(ilen, 10)
                           << "store=" << is_store << " w=" << width
                           << " mask=" << (unsigned)mask << " reg=" << reg_idx
                           << " wait=" << wait << " off=" << byte_off;
                     } else if (byte_off == 0 && wait == 0 &&
                                width != AGX3_MEM_W16) {
                        /* AGX3D form 0 (8 B) encodes shift in {0,2,3,4}
                         * (W8/W32); W16 (shift=1) uses 10 B form 2. */
                        EXPECT_EQ(ilen, 8);
                     }
                     util_dynarray_fini(&stream);
                  }
               }
            }
         }
      }
   }
}

static nir_shader *
build_constant_shared_shader(bool include_above_2047)
{
   nir_builder b = make_cs_builder("g18g_local_imm12");
   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *val_f32 = nir_u2f32(&b, tid);
   nir_def *val_f16 = nir_f2f16(&b, val_f32);
   nir_def *v4 = nir_vec4(&b, val_f16, val_f16, val_f16, val_f16);

   /* Contrasting small offset <= 255 (element index 16 -> 64 B). */
   nir_store_shared(&b, val_f32, nir_imm_int(&b, 64), .write_mask = 1,
                    .align_mul = 4);

   /* Target G18G 12-bit signed byte offsets in (255, 2047]. */
   const uint32_t store_offs[] = {1104, 1120, 1136, 1152, 2040};
   for (uint32_t off : store_offs) {
      nir_store_shared(&b, v4, nir_imm_int(&b, (int)off), .write_mask = 0xf,
                       .align_mul = 8);
   }
   if (include_above_2047) {
      /* Contrasting > 2047 B offsets must stay out of form 4 (16 B). */
      nir_store_shared(&b, v4, nir_imm_int(&b, 2048), .write_mask = 0xf,
                       .align_mul = 8);
      nir_store_shared(&b, v4, nir_imm_int(&b, 2560), .write_mask = 0xf,
                       .align_mul = 8);
   }

   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);

   nir_def *l0 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 64), .align_mul = 4);
   nir_def *l1 =
      nir_load_shared(&b, 1, 32, nir_imm_int(&b, 1040), .align_mul = 4);
   nir_def *l2 =
      nir_load_shared(&b, 1, 32, nir_imm_int(&b, 1072), .align_mul = 4);
   nir_def *l3 =
      nir_load_shared(&b, 1, 32, nir_imm_int(&b, 1104), .align_mul = 4);
   nir_def *sum = nir_fadd(&b, nir_fadd(&b, l0, l1), nir_fadd(&b, l2, l3));

   nir_def *out = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *addr = nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, tid, 4)));
   nir_store_global(&b, sum, addr, .write_mask = 1, .align_mul = 4);
   return b.shader;
}

TEST(AGX3DLocalImm12, OptimizerFoldsConstantSharedOffsetsOnG18GOnly)
{
   struct agx_shader_part g18g = {};
   struct agx_shader_part g17g = {};
   nir_shader *s_g18g = build_constant_shared_shader(false);
   nir_shader *s_g17g = build_constant_shared_shader(false);

   ASSERT_TRUE(compile_cs(s_g18g, AGX_CHIP_G18G, &g18g));
   ASSERT_TRUE(compile_cs(s_g17g, AGX_CHIP_G17G, &g17g));

   const local_imm_stats st18 = inspect_binary(&g18g, true);
   const local_imm_stats st17 = inspect_binary(&g17g, false);
   EXPECT_TRUE(st18.decode_clean);
   EXPECT_TRUE(st17.decode_clean);

   /* G18G folds all 256..2047 B constant shared accesses into 10-byte form 2
    * ldtg/sttg with zero ldimm instructions. */
   EXPECT_EQ(st18.ldimm_count, 0u);
   EXPECT_EQ(st18.ldtg_form2_10b, 3u);
   EXPECT_EQ(st18.sttg_form2_10b, 5u);
   EXPECT_TRUE(st18.ldtg_f71.count(1040));
   EXPECT_TRUE(st18.ldtg_f71.count(1072));
   EXPECT_TRUE(st18.ldtg_f71.count(1104));
   EXPECT_TRUE(st18.sttg_f71.count(1104));
   EXPECT_TRUE(st18.sttg_f71.count(1120));
   EXPECT_TRUE(st18.sttg_f71.count(2040));
   /* Small <=255 B access stays at f71=0 (8-byte form 0). */
   EXPECT_TRUE(st18.ldtg_f71.count(0));
   EXPECT_TRUE(st18.sttg_f71.count(0));

   /* M5 (G17G) stays capped at f71 <= 255 to avoid 14-byte AGX3C form 2. */
   for (uint64_t off : st17.ldtg_f71)
      EXPECT_LE(off, 255u);
   for (uint64_t off : st17.sttg_f71)
      EXPECT_LE(off, 255u);
   EXPECT_GT(st17.ldimm_count, 0u);

   free(g18g.binary);
   free(g17g.binary);
   ralloc_free(s_g18g);
   ralloc_free(s_g17g);
}

TEST(AGX3DLocalImm12, Above2047StaysOutOfForm4)
{
   struct agx_shader_part g18g = {};
   nir_shader *s_g18g = build_constant_shared_shader(true);
   ASSERT_TRUE(compile_cs(s_g18g, AGX_CHIP_G18G, &g18g));

   const local_imm_stats st18 = inspect_binary(&g18g, true);
   EXPECT_TRUE(st18.decode_clean);
   for (uint64_t off : st18.sttg_f71)
      EXPECT_LE(off, 2047u);
   EXPECT_EQ(st18.sttg_f71.count(2048), 0u);
   EXPECT_EQ(st18.sttg_f71.count(2560), 0u);
   EXPECT_GT(st18.ldimm_count, 0u);

   free(g18g.binary);
   ralloc_free(s_g18g);
}

} /* namespace */
