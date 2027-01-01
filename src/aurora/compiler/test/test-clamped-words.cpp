/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <vector>

#include <gtest/gtest.h>

#include "compiler/nir/nir_builder.h"
#include "nir_constant_expressions.h"

extern "C" {
#include "util/format/u_format.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

constexpr uint64_t BASE = 0x7ffff0000ull;
constexpr uint32_t CLAMP = 0x7fffffc0;

enum shape { SHAPE_INNER, SHAPE_OUTER, SHAPE_CONST_LIMIT, SHAPE_UNALIGNED };

struct word {
   uint32_t c, k;
};

struct inputs {
   uint32_t x, shift, size;
};

/* The descriptor and shift come from constant memory, and so are uniform. */
constexpr uint64_t DESC = 0x100, SHIFT = 0x200;

nir_builder
build(const std::vector<word> &words, enum shape shape, bool constant = false,
      bool uniform_shift = true, bool store_between = false)
{
   const gl_access_qualifier access =
      store_between
         ? (gl_access_qualifier)0
         : (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "clamped words");

   nir_def *desc = nir_load_global_constant(&b, 4, 32, nir_imm_int64(&b, DESC),
                                            .align_mul = 16);
   nir_def *base = nir_pack_64_2x32(&b, nir_channels(&b, desc, 0x3));
   nir_def *size = nir_channel(&b, desc, 2);
   nir_def *shift = uniform_shift
                       ? nir_load_global_constant(
                            &b, 1, 32, nir_imm_int64(&b, SHIFT), .align_mul = 4)
                       : nir_load_subgroup_id(&b);
   shift = nir_iand_imm(&b, shift, 12);
   nir_def *x = nir_load_local_invocation_index(&b);
   nir_def *limit =
      shape == SHAPE_CONST_LIMIT
         ? nir_imm_int(&b, CLAMP)
         : nir_iadd(&b, nir_imm_int(&b, CLAMP), nir_ineg(&b, shift));

   for (unsigned i = 0; i < words.size(); ++i) {
      nir_def *o = nir_umin(&b, nir_iadd_imm(&b, x, words[i].c), limit);

      if (shape == SHAPE_INNER || shape == SHAPE_CONST_LIMIT)
         o = nir_iand_imm(&b, o, ~3u);
      if (shape == SHAPE_INNER || shape == SHAPE_UNALIGNED)
         o = nir_iadd_imm(&b, o, words[i].k);
      if (shape != SHAPE_CONST_LIMIT)
         o = nir_iadd(&b, o, shift);
      if (shape == SHAPE_OUTER)
         o = nir_iand_imm(&b, o, ~3u);
      if (shape == SHAPE_OUTER || shape == SHAPE_CONST_LIMIT)
         o = nir_iadd_imm(&b, o, words[i].k);

      nir_def *v =
         constant
            ? nir_load_global_constant_bounded(&b, 1, 32, base, o, size,
                                               .access = access, .align_mul = 4)
            : nir_load_global_bounded(&b, 1, 32, base, o, size,
                                      .access = access, .align_mul = 4);
      nir_store_shared(&b, v, nir_imm_int(&b, i * 4), .align_mul = 4);

      if (store_between) {
         nir_store_global(&b, v, nir_iadd_imm(&b, base, i * 4), .align_mul = 4);
      }
   }

   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   return b;
}

uint32_t
memory_at(uint64_t address)
{
   return (uint32_t)(address * 0x9e3779b1u) ^ 0x5bd1e995;
}

struct interpreter {
   nir_function_impl *impl;
   struct inputs in;
   std::vector<std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>> values;
   std::vector<uint32_t> out;
   nir_block *previous = NULL;
   unsigned loads = 0;

   interpreter(nir_shader *s, struct inputs in)
       : impl(nir_shader_get_entrypoint(s)), in(in), values(impl->ssa_alloc),
         out(64)
   {
      run(&impl->body);
   }

   uint64_t u(const nir_src &src)
   {
      const nir_const_value v = values[src.ssa->index][0];
      return src.ssa->bit_size == 64   ? v.u64
             : src.ssa->bit_size == 32 ? v.u32
                                       : v.b;
   }

   void run(struct exec_list *list)
   {
      foreach_list_typed(nir_cf_node, node, node, list) {
         if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            run(u(nif->condition) ? &nif->then_list : &nif->else_list);
         } else {
            ASSERT_EQ(node->type, nir_cf_node_block);
            run_block(nir_cf_node_as_block(node));
         }
      }
   }

   void run_block(nir_block *block)
   {
      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            for (unsigned c = 0; c < lc->def.num_components; ++c)
               values[lc->def.index][c] = lc->value[c];
            break;
         }
         case nir_instr_type_phi: {
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            nir_foreach_phi_src(src, phi) {
               if (src->pred == previous)
                  values[phi->def.index] = values[src->src.ssa->index];
            }
            break;
         }
         case nir_instr_type_alu:
            run_alu(nir_instr_as_alu(instr));
            break;
         case nir_instr_type_intrinsic:
            run_intrinsic(nir_instr_as_intrinsic(instr));
            break;
         default:
            FAIL() << "unexpected instruction";
         }
      }

      previous = block;
   }

   void run_alu(nir_alu_instr *alu)
   {
      const nir_op_info *info = &nir_op_infos[alu->op];
      nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
      nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
      unsigned bit_size =
         nir_alu_type_get_type_size(info->output_type) ? 0 : alu->def.bit_size;

      for (unsigned i = 0; i < info->num_inputs; ++i) {
         nir_def *def = alu->src[i].src.ssa;
         for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, i); ++c)
            src[i][c] = values[def->index][alu->src[i].swizzle[c]];
         srcs[i] = src[i];
         if (!bit_size && !nir_alu_type_get_type_size(info->input_types[i]))
            bit_size = def->bit_size;
      }

      uint16_t poison = 0;
      nir_eval_const_opcode(alu->op, values[alu->def.index].data(), &poison,
                            alu->def.num_components, bit_size ? bit_size : 32,
                            srcs, 0);
   }

   void run_intrinsic(nir_intrinsic_instr *intr)
   {
      if (intr->intrinsic == nir_intrinsic_store_shared) {
         out[u(intr->src[1]) / 4] = u(intr->src[0]);
         return;
      }

      auto &def = values[intr->def.index];

      switch (intr->intrinsic) {
      case nir_intrinsic_load_local_invocation_index:
         def[0].u32 = in.x;
         break;
      case nir_intrinsic_load_subgroup_id:
         def[0].u32 = in.shift;
         break;
      case nir_intrinsic_load_preamble:
         def[0].u32 = nir_intrinsic_base(intr) == 0 ? in.x : in.shift;
         break;
      case nir_intrinsic_load_global_bounded:
      case nir_intrinsic_load_global_constant_bounded: {
         const uint64_t offset = u(intr->src[1]), bound = u(intr->src[2]);
         def[0].u32 =
            offset + 4 <= bound ? memory_at(u(intr->src[0]) + offset) : 0;
         ++loads;
         break;
      }
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_agx:
      case nir_intrinsic_load_constant_agx: {
         uint64_t address;
         if (intr->intrinsic == nir_intrinsic_load_agx ||
             intr->intrinsic == nir_intrinsic_load_constant_agx) {
            const uint64_t base = u(intr->src[0]);
            const uint32_t idx = (uint32_t)u(intr->src[1]);
            const uint64_t ext = nir_intrinsic_sign_extend(intr)
                                    ? (uint64_t)(int64_t)(int32_t)idx
                                    : (uint64_t)idx;
            const unsigned mem_base = nir_intrinsic_base(intr);
            const enum pipe_format format = nir_intrinsic_format(intr);
            const unsigned fs =
               util_logbase2(util_format_get_blocksize(format));
            const unsigned scale = (mem_base & AGX_NIR_MEMORY_INDEX_BYTES)
                                      ? 0
                                      : fs + (mem_base & 7);
            address = base + (ext << scale) +
                      (uint64_t)(int64_t)(int16_t)(
                         mem_base >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
         } else {
            address = u(intr->src[0]);
         }

         if (address == DESC) {
            def[0].u32 = (uint32_t)BASE;
            def[1].u32 = (uint32_t)(BASE >> 32);
            def[2].u32 = in.size;
            def[3].u32 = 0;
            break;
         } else if (address == SHIFT) {
            def[0].u32 = in.shift;
            break;
         }

         /* An unchecked load must stay inside the buffer. */
         EXPECT_GE(address, BASE);
         EXPECT_LE(address + 4 * intr->num_components, BASE + in.size)
            << "x " << in.x << " shift " << in.shift << " size " << in.size;
         for (unsigned c = 0; c < intr->num_components; ++c)
            def[c].u32 = memory_at(address + 4 * c);
         ++loads;
         break;
      }
      default:
         FAIL() << nir_intrinsic_infos[intr->intrinsic].name;
      }
   }
};

unsigned
count_ifs(nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s))
      n += nir_block_get_following_if(block) != NULL;
   return n;
}

/* Every offset near a wrap, the clamp and the end of the buffer reads what the
 * separate loads did. Returns the loads the in-bounds case takes.
 */
unsigned
check(const std::vector<word> &words, enum shape shape, bool constant = false,
      bool uniform_shift = true)
{
   nir_builder a = build(words, shape, constant, uniform_shift);
   nir_builder b = build(words, shape, constant, uniform_shift);

   EXPECT_TRUE(agx_nir_opt_clamped_words(b.shader));
   nir_validate_shader(b.shader, "clamped words");
   EXPECT_EQ(count_ifs(b.shader), 1u);

   const uint32_t sizes[] = {0,     4,         100,        1002,      CLAMP - 4,
                             CLAMP, CLAMP + 4, 0x7ffffff0, 0xffffffff};
   const uint32_t shifts[] = {0, 4, 12};

   for (uint32_t size : sizes) {
      for (uint32_t shift : shifts) {
         const uint32_t centers[] = {0, 256, size, CLAMP, 0x80000040};

         for (uint32_t center : centers) {
            for (int delta = -80; delta <= 80; ++delta) {
               /* Words that are not aligned down start out aligned. */
               uint32_t x = center + (uint32_t)delta;
               if (shape == SHAPE_UNALIGNED)
                  x &= ~3u;

               const struct inputs in = {x, shift, size};
               interpreter before(a.shader, in), after(b.shader, in);
               EXPECT_EQ(before.out, after.out)
                  << "x " << x << " shift " << shift << " size " << size;
               if (::testing::Test::HasFailure())
                  return 0;
            }
         }
      }
   }

   const unsigned loads = interpreter(b.shader, {256, 4, 4096}).loads;
   ralloc_free(a.shader);
   ralloc_free(b.shader);
   return loads;
}

class ClampedWords : public ::testing::Test {
 protected:
   ClampedWords()
   {
      glsl_type_singleton_init_or_ref();
   }
   ~ClampedWords()
   {
      glsl_type_singleton_decref();
   }
};

const std::vector<word> pairs = {
   {0x18, 0}, {0x18, 4}, {0x10, 0}, {0x10, 4},
   {0x20, 0}, {0x20, 4}, {0x28, 4}, {0x28, 0},
};

const std::vector<word> negative = {
   {(uint32_t)-8, 0}, {(uint32_t)-4, 0}, {0, 0}, {4, 0}, {8, 0},
};

} /* namespace */

TEST_F(ClampedWords, SharedShift)
{
   EXPECT_EQ(check(pairs, SHAPE_INNER), 2u);
   EXPECT_EQ(check(pairs, SHAPE_INNER, true), 2u);
   EXPECT_EQ(check(pairs, SHAPE_INNER, false, false), 2u);
   EXPECT_EQ(check(negative, SHAPE_INNER), 2u);
}

TEST_F(ClampedWords, AlignedAfterShift)
{
   EXPECT_EQ(check(pairs, SHAPE_OUTER), 2u);
   EXPECT_EQ(check(negative, SHAPE_OUTER), 2u);
}

TEST_F(ClampedWords, ConstantLimit)
{
   EXPECT_EQ(check(pairs, SHAPE_CONST_LIMIT), 2u);
   EXPECT_EQ(check(negative, SHAPE_CONST_LIMIT), 2u);
}

TEST_F(ClampedWords, AlignedIndex)
{
   EXPECT_EQ(check(pairs, SHAPE_UNALIGNED), 2u);
}

/* A hole costs less than another load. */
TEST_F(ClampedWords, Holes)
{
   EXPECT_EQ(check({{0, 0}, {8, 0}, {12, 0}, {16, 0}, {28, 0}}, SHAPE_INNER),
             2u);
}

static void
expect_unchanged(const std::vector<word> &words, bool store_between = false)
{
   nir_builder b = build(words, SHAPE_INNER, false, true, store_between);
   EXPECT_FALSE(agx_nir_opt_clamped_words(b.shader));
   EXPECT_EQ(count_ifs(b.shader), 0u);
   ralloc_free(b.shader);
}

TEST_F(ClampedWords, Unprofitable)
{
   /* Too few words, and words no vector load covers together. */
   expect_unchanged({{0, 0}, {4, 0}, {8, 0}});
   expect_unchanged({{0, 0}, {32, 0}, {64, 0}, {96, 0}});

   /* Words whose alignment below four bytes differs are not adjacent. */
   expect_unchanged({{0, 0}, {5, 0}, {10, 0}, {15, 0}});
}

TEST_F(ClampedWords, StoreBetween)
{
   expect_unchanged({{0, 0}, {4, 0}, {8, 0}, {12, 0}}, true);
}

/* The second group is indexed by a word of the first. */
TEST_F(ClampedWords, DependentGroups)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "dependent clamped words");
   nir_def *base = nir_imm_int64(&b, BASE);
   nir_def *size = nir_imm_int(&b, 4096);
   nir_def *x = nir_load_local_invocation_index(&b);
   nir_def *sum = nir_imm_int(&b, 0);

   for (unsigned g = 0; g < 2; ++g) {
      nir_def *next = NULL;
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *o = nir_iand_imm(
            &b, nir_umin_imm(&b, nir_iadd_imm(&b, x, i * 4), CLAMP), ~3u);
         next = nir_load_global_bounded(&b, 1, 32, base, o, size,
                                        .access = ACCESS_CAN_REORDER,
                                        .align_mul = 4);
         sum = nir_iadd(&b, sum, next);
      }
      x = next;
   }
   nir_store_shared(&b, sum, nir_imm_int(&b, 0), .align_mul = 4);
   nir_opt_constant_folding(b.shader);
   nir_opt_cse(b.shader);

   EXPECT_TRUE(agx_nir_opt_clamped_words(b.shader));
   nir_validate_shader(b.shader, "dependent clamped words");
   EXPECT_EQ(count_ifs(b.shader), 2u);
   ralloc_free(b.shader);
}

/* The fast-path guard tests the wrapped 32-bit offset before tagging the
 * vector loads ACCESS_IN_BOUNDS. Untrusted SPIR-V NoUnsignedWrap flags and
 * 32-bit amul on the checked index or shift must be cleared so
 * agx_nir_lower_address() with checked offsets cannot widen a wrapping shift
 * or multiply into a 64-bit out-of-bounds read.
 */
TEST_F(ClampedWords, WrappingIndexClearsNowrapForCheckedAddressLowering)
{
   enum index_kind {
      KIND_ISHL_NUW,
      KIND_IAND_ISHL_NUW,
      KIND_IOR_ISHL_NUW,
      KIND_AMUL,
   };

   auto build_case = [](enum index_kind kind, enum shape shape,
                        const std::vector<word> &words, nir_def **idx_op_out) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "clamped words nowrap");

      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, nir_imm_int64(&b, DESC), .align_mul = 16);
      nir_def *base = nir_pack_64_2x32(&b, nir_channels(&b, desc, 0x3));
      nir_def *size = nir_channel(&b, desc, 2);
      /* Unbounded 32-bit index so range analysis cannot prove the shift safe. */
      nir_def *i = nir_load_preamble(&b, 1, 32, .base = 0);

      nir_def *x = NULL;
      nir_def *idx_op = NULL;
      switch (kind) {
      case KIND_ISHL_NUW:
         idx_op = nir_ishl_imm(&b, i, 4);
         nir_def_as_alu(idx_op)->no_unsigned_wrap = true;
         x = idx_op;
         break;
      case KIND_IAND_ISHL_NUW:
         idx_op = nir_ishl_imm(&b, i, 4);
         nir_def_as_alu(idx_op)->no_unsigned_wrap = true;
         x = nir_iand_imm(&b, idx_op, ~3u);
         break;
      case KIND_IOR_ISHL_NUW:
         idx_op = nir_ishl_imm(&b, i, 4);
         nir_def_as_alu(idx_op)->no_unsigned_wrap = true;
         x = nir_ior_imm(&b, idx_op, 4u);
         break;
      case KIND_AMUL:
         idx_op = nir_amul_imm(&b, i, 16);
         x = idx_op;
         break;
      }
      if (idx_op_out)
         *idx_op_out = idx_op;

      nir_def *limit = nir_imm_int(&b, CLAMP);
      for (unsigned w = 0; w < words.size(); ++w) {
         nir_def *o =
            nir_umin(&b, nir_iadd_imm(&b, x, words[w].c), limit);
         if (shape == SHAPE_CONST_LIMIT)
            o = nir_iand_imm(&b, o, ~3u);
         o = nir_iadd_imm(&b, o, words[w].k);

         nir_def *v = nir_load_global_bounded(
            &b, 1, 32, base, o, size,
            .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                            ACCESS_CAN_REORDER),
            .align_mul = 4);
         nir_store_shared(&b, v, nir_imm_int(&b, w * 4), .align_mul = 4);
      }

      nir_opt_constant_folding(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_cse(b.shader);
      nir_opt_dce(b.shader);
      return b;
   };

   const std::vector<word> zero_based = {{0, 0}, {4, 0}, {8, 0}, {12, 0}};
   const std::vector<word> offset_based = {
      {0x10, 0}, {0x14, 0}, {0x18, 0}, {0x1c, 0},
   };

   struct test_case {
      enum index_kind kind;
      enum shape shape;
      const std::vector<word> *words;
      uint32_t wrap_i;
   };

   const test_case cases[] = {
      {KIND_ISHL_NUW, SHAPE_UNALIGNED, &zero_based, 0x10000000u},
      {KIND_ISHL_NUW, SHAPE_CONST_LIMIT, &zero_based, 0x10000000u},
      {KIND_IAND_ISHL_NUW, SHAPE_UNALIGNED, &zero_based, 0x10000000u},
      {KIND_IOR_ISHL_NUW, SHAPE_UNALIGNED, &zero_based, 0x10000000u},
      {KIND_AMUL, SHAPE_UNALIGNED, &zero_based, 0x10000000u},
      {KIND_AMUL, SHAPE_UNALIGNED, &offset_based, 0x0fffffffu},
   };

   for (const test_case &tc : cases) {
      for (bool agx3 : {true, false}) {
         nir_builder ref = build_case(tc.kind, tc.shape, *tc.words, NULL);
         nir_def *idx_op = NULL;
         nir_builder opt = build_case(tc.kind, tc.shape, *tc.words, &idx_op);

         ASSERT_TRUE(agx_nir_opt_clamped_words(opt.shader));
         nir_validate_shader(opt.shader, "clamped words nowrap opt");
         EXPECT_EQ(count_ifs(opt.shader), 1u);

         nir_alu_instr *alu = nir_def_as_alu(idx_op);
         EXPECT_FALSE(alu->no_unsigned_wrap);
         EXPECT_FALSE(alu->no_signed_wrap);
         if (tc.kind == KIND_AMUL) {
            EXPECT_EQ(alu->op, nir_op_imul);
         }

         nir_opt_algebraic(opt.shader);
         agx_nir_fold_aligned_masks(opt.shader);
         nir_opt_copy_prop(opt.shader);
         nir_opt_constant_folding(opt.shader);
         nir_opt_dce(opt.shader);
         agx_nir_lower_address(opt.shader, agx3, agx3, true);
         nir_validate_shader(opt.shader, "clamped words nowrap lowered");

         const uint32_t test_indices[] = {tc.wrap_i, tc.wrap_i + 1u, 0u, 1u,
                                          256u};
         for (uint32_t idx : test_indices) {
            const struct inputs in = {idx, 0, 4096};
            interpreter before(ref.shader, in), after(opt.shader, in);
            EXPECT_EQ(before.out, after.out)
               << "kind " << tc.kind << " shape " << tc.shape << " agx3 "
               << agx3 << " i " << std::hex << idx;
            if (idx == tc.wrap_i) {
               EXPECT_EQ(after.loads, 1u);
            }
         }

         ralloc_free(ref.shader);
         ralloc_free(opt.shader);
      }
   }
}

TEST_F(ClampedWords, WrappingShiftClearsNowrapForCheckedAddressLowering)
{
   for (bool uniform_shift : {true, false}) {
      for (bool use_amul : {false, true}) {
         auto build_shift_case = [&](nir_def **shift_op_out) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "clamped words shift");

            nir_def *desc = nir_load_global_constant(
               &b, 4, 32, nir_imm_int64(&b, DESC), .align_mul = 16);
            nir_def *base = nir_pack_64_2x32(&b, nir_channels(&b, desc, 0x3));
            nir_def *size = nir_channel(&b, desc, 2);
            nir_def *raw_s =
               uniform_shift
                  ? nir_load_global_constant(
                       &b, 1, 32, nir_imm_int64(&b, SHIFT), .align_mul = 4)
                  : nir_load_preamble(&b, 1, 32, .base = 4);
            nir_def *shift = use_amul ? nir_amul_imm(&b, raw_s, 4)
                                      : nir_ishl_imm(&b, raw_s, 2);
            if (!use_amul)
               nir_def_as_alu(shift)->no_unsigned_wrap = true;
            if (shift_op_out)
               *shift_op_out = shift;

            nir_def *x = nir_load_local_invocation_index(&b);
            nir_def *limit =
               nir_iadd(&b, nir_imm_int(&b, CLAMP), nir_ineg(&b, shift));

            for (unsigned w = 0; w < 4; ++w) {
               nir_def *o = nir_umin(&b, nir_iadd_imm(&b, x, w * 4), limit);
               o = nir_iand_imm(&b, o, ~3u);
               o = nir_iadd(&b, o, shift);

               nir_def *v = nir_load_global_bounded(
                  &b, 1, 32, base, o, size,
                  .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                  ACCESS_CAN_REORDER),
                  .align_mul = 4);
               nir_store_shared(&b, v, nir_imm_int(&b, w * 4), .align_mul = 4);
            }

            nir_opt_constant_folding(b.shader);
            nir_opt_copy_prop(b.shader);
            nir_opt_cse(b.shader);
            nir_opt_dce(b.shader);
            return b;
         };

         nir_builder ref = build_shift_case(NULL);
         nir_def *shift_op = NULL;
         nir_builder opt = build_shift_case(&shift_op);

         ASSERT_TRUE(agx_nir_opt_clamped_words(opt.shader));
         nir_validate_shader(opt.shader, "clamped words shift opt");
         EXPECT_EQ(count_ifs(opt.shader), 1u);

         nir_alu_instr *alu = nir_def_as_alu(shift_op);
         EXPECT_FALSE(alu->no_unsigned_wrap);
         EXPECT_FALSE(alu->no_signed_wrap);
         if (use_amul) {
            EXPECT_EQ(alu->op, nir_op_imul);
         }

         nir_opt_algebraic(opt.shader);
         agx_nir_fold_aligned_masks(opt.shader);
         nir_opt_copy_prop(opt.shader);
         nir_opt_constant_folding(opt.shader);
         nir_opt_dce(opt.shader);
         agx_nir_lower_address(opt.shader, true, true, true);
         nir_validate_shader(opt.shader, "clamped words shift lowered");

         /* raw_s = 0x40000001 wraps raw_s * 4 to 4 in 32-bit arithmetic. */
         const struct inputs in = {0u, 0x40000001u, 4096u};
         interpreter before(ref.shader, in), after(opt.shader, in);
         EXPECT_EQ(before.out, after.out)
            << "uniform_shift " << uniform_shift << " use_amul " << use_amul;
         EXPECT_EQ(after.loads, 1u);

         ralloc_free(ref.shader);
         ralloc_free(opt.shader);
      }
   }
}

TEST_F(ClampedWords, AliasingStoreAndBarrierHazards)
{
   /* 0: aliased RO load_global_bounded (no RESTRICT) across store_global -> blocked
    * 1: restrict RO load_global_bounded across barrier -> blocked
    * 2: restrict RO load_global_bounded across store_global -> optimizes
    * 3: load_global_constant_bounded across store_global + barrier -> optimizes */
   for (unsigned mode = 0; mode < 4; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "clamped_words_hazards");

      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, nir_imm_int64(&b, DESC), .align_mul = 16);
      nir_def *base = nir_pack_64_2x32(&b, nir_channels(&b, desc, 0x3));
      nir_def *size = nir_channel(&b, desc, 2);
      nir_def *out_base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_local_invocation_index(&b);
      nir_def *limit = nir_imm_int(&b, CLAMP);

      const gl_access_qualifier acc = (gl_access_qualifier)(
         ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
         ((mode == 1 || mode == 2) ? ACCESS_RESTRICT : 0));

      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned w = 0; w < 4; ++w) {
         nir_def *o =
            nir_iand_imm(&b, nir_umin(&b, nir_iadd_imm(&b, x, w * 4), limit), ~3u);
         nir_def *v =
            mode == 3
               ? nir_load_global_constant_bounded(&b, 1, 32, base, o, size,
                                                  .align_mul = 4)
               : nir_load_global_bounded(&b, 1, 32, base, o, size,
                                         .access = acc, .align_mul = 4);
         sum = nir_iadd(&b, sum, v);
         if (w == 1) {
            if (mode == 0 || mode == 2 || mode == 3) {
               nir_store_global(&b, sum, out_base, .write_mask = 1,
                                .align_mul = 4);
            }
            if (mode == 1 || mode == 3) {
               nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                           .memory_scope = SCOPE_WORKGROUP,
                           .memory_semantics = NIR_MEMORY_ACQ_REL,
                           .memory_modes = nir_var_mem_global);
            }
         }
      }
      nir_store_shared(&b, sum, nir_imm_int(&b, 0), .align_mul = 4);
      nir_opt_constant_folding(b.shader);
      nir_opt_cse(b.shader);

      const bool expect_opt = mode >= 2;
      EXPECT_EQ(agx_nir_opt_clamped_words(b.shader), expect_opt);
      nir_validate_shader(b.shader, "clamped_words_hazards");
      EXPECT_EQ(count_ifs(b.shader), expect_opt ? 1u : 0u);
      ralloc_free(b.shader);
   }
}

TEST_F(ClampedWords, FoldAlignedMasksAndMergeGlobalU16x2)
{
   /* 1. Positive algebraic folds: amul/imul aligned ushr, redundant high-bit
    * masks, aligned ubitfield_extract<<s, and no-carry iand(iadd(a, c), m). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "aligned_masks_pos");
      nir_def *x = nir_load_local_invocation_index(&b);
      nir_def *m2 = nir_ishl_imm(&b, x, 1);
      nir_def *m4 = nir_ishl_imm(&b, x, 2);
      nir_def *m8 = nir_ishl_imm(&b, x, 3);
      nir_def *m16 = nir_ishl_imm(&b, x, 4);

      nir_def *r0 = nir_amul(&b, nir_ushr_imm(&b, m4, 2), nir_imm_int(&b, 2));
      nir_def *r1 = nir_imul(&b, nir_ushr_imm(&b, m4, 2), nir_imm_int(&b, 2));
      nir_def *r2 = nir_amul(&b, nir_ushr_imm(&b, m2, 1), nir_imm_int(&b, 2));
      nir_def *r2b = nir_imul(&b, nir_ushr_imm(&b, m2, 1), nir_imm_int(&b, 2));
      nir_def *r3 = nir_imul(&b, nir_ushr_imm(&b, m4, 2), nir_imm_int(&b, 4));
      nir_def *r4 = nir_iand_imm(&b, m8, 0xfffffff8u);
      nir_def *r5 = nir_ishl_imm(
         &b, nir_ubitfield_extract(&b, m16, nir_imm_int(&b, 4), nir_imm_int(&b, 2)),
         2);
      nir_def *r6 = nir_iand_imm(&b, nir_iadd_imm(&b, m8, 6), 8);

      nir_def *acc = nir_iadd(&b, r0, r1);
      acc = nir_iadd(&b, acc, r2);
      acc = nir_iadd(&b, acc, r2b);
      acc = nir_iadd(&b, acc, r3);
      acc = nir_iadd(&b, acc, r4);
      acc = nir_iadd(&b, acc, r5);
      acc = nir_iadd(&b, acc, r6);
      nir_store_shared(&b, acc, nir_imm_int(&b, 0), .align_mul = 4);

      unsigned pre_amuls = 0, pre_imuls = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_amul)
               pre_amuls++;
            else if (alu->op == nir_op_imul)
               pre_imuls++;
         }
      }
      ASSERT_EQ(pre_amuls, 2u);
      ASSERT_EQ(pre_imuls, 3u);

      nir_shader *ref = nir_shader_clone(NULL, b.shader);
      ASSERT_TRUE(agx_nir_fold_aligned_masks(b.shader));
      nir_opt_constant_folding(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "aligned_masks_pos");

      unsigned muls = 0, iadds_const6 = 0, shl_ubfe = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_amul || alu->op == nir_op_imul)
               muls++;
            if (alu->op == nir_op_iadd) {
               for (unsigned s = 0; s < 2; ++s) {
                  nir_scalar sc = nir_scalar_chase_alu_src(
                     nir_get_scalar(&alu->def, 0), s);
                  if (nir_scalar_is_const(sc) && nir_scalar_as_uint(sc) == 6u)
                     iadds_const6++;
               }
            }
            if (alu->op == nir_op_ishl &&
                nir_scalar_is_alu(
                   nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0)) &&
                nir_scalar_alu_op(nir_scalar_chase_alu_src(
                   nir_get_scalar(&alu->def, 0), 0)) ==
                   nir_op_ubitfield_extract)
               shl_ubfe++;
         }
      }
      EXPECT_EQ(muls, 0u);
      EXPECT_EQ(iadds_const6, 0u);
      EXPECT_EQ(shl_ubfe, 0u);

      for (uint32_t v : {0u, 1u, 3u, 7u, 15u, 0x12345678u, 0x1fffffffu}) {
         interpreter before(ref, {v, 0, 0}), after(b.shader, {v, 0, 0});
         EXPECT_EQ(before.out[0], after.out[0]) << "v=" << v;
      }
      ralloc_free(ref);
      ralloc_free(b.shader);
   }

   /* 2. Negative controls: unaligned inputs, out-of-range ubfe width, possible
    * carry into masked bit, and overlapping addend/mask bits must NOT fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "aligned_masks_neg");
      nir_def *x = nir_load_local_invocation_index(&b);
      nir_def *m4 = nir_ishl_imm(&b, x, 2);
      nir_def *m8 = nir_ishl_imm(&b, x, 3);
      nir_def *m24 = nir_ishl_imm(&b, x, 24);

      /* Unaligned amul(ushr(x, 2), 2) */
      nir_def *n0 = nir_amul(&b, nir_ushr_imm(&b, x, 2), nir_imm_int(&b, 2));
      /* Unaligned ubfe<<2 */
      nir_def *n1 = nir_ishl_imm(
         &b, nir_ubitfield_extract(&b, x, nir_imm_int(&b, 4), nir_imm_int(&b, 2)),
         2);
      /* Out-of-bounds ubfe (off + bits = 40 > 32) */
      nir_def *n2 = nir_ishl_imm(
         &b,
         nir_ubitfield_extract(&b, m24, nir_imm_int(&b, 24), nir_imm_int(&b, 16)),
         2);
      /* Carry possible: m4 can have bit 2 set, so (m4 + 6) carries into bit 3 */
      nir_def *n3 = nir_iand_imm(&b, nir_iadd_imm(&b, m4, 6), 8);
      /* Disjointness violated: (6 & 10) == 2 != 0 */
      nir_def *n4 = nir_iand_imm(&b, nir_iadd_imm(&b, m8, 6), 10);

      nir_def *acc = nir_iadd(&b, n0, n1);
      acc = nir_iadd(&b, acc, n2);
      acc = nir_iadd(&b, acc, n3);
      acc = nir_iadd(&b, acc, n4);
      nir_store_shared(&b, acc, nir_imm_int(&b, 0), .align_mul = 4);

      EXPECT_FALSE(agx_nir_fold_aligned_masks(b.shader));
      nir_validate_shader(b.shader, "aligned_masks_neg");
      ralloc_free(b.shader);
   }

   /* 2b. Vector lane alignment & reordered-swizzle regression tests:
    * agx_is_multiple_of_* must verify every matched lane via swizzle[i], not
    * only swizzle[0]. */
   {
      /* Negative: mixed-alignment vec2(x << 1, y) and reordered swizzles where
       * lane 0 of the matched source is aligned but lane 1 is unaligned. */
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "aligned_masks_vec_neg");
      nir_def *x = nir_load_local_invocation_index(&b);
      nir_def *y = nir_load_subgroup_id(&b);
      nir_def *a = nir_vec2(&b, nir_ishl_imm(&b, x, 1), y);
      nir_def *c = nir_vec2(&b, y, nir_ishl_imm(&b, x, 1));
      const unsigned swz_yx[2] = {1, 0};

      /* a = (x << 1, y): lane 0 aligned, lane 1 unaligned. */
      nir_def *v0 = nir_iand_imm(&b, a, 0xfffffffeu);
      nir_def *v1 =
         nir_imul(&b, nir_ushr_imm(&b, a, 1), nir_imm_ivec2(&b, 2, 2));
      /* c.yx = (x << 1, y) via direct ALU source swizzle: swizzle[0]=1 is
       * aligned, swizzle[1]=0 is unaligned. */
      nir_def *v2 = nir_iand_imm(&b, c, 0xfffffffeu);
      nir_def_as_alu(v2)->src[0].swizzle[0] = 1;
      nir_def_as_alu(v2)->src[0].swizzle[1] = 0;
      /* c.yx via explicit mov swizzle under (c.yx >> 1) * 2. */
      nir_def *c_yx = nir_swizzle(&b, c, swz_yx, 2);
      nir_def *v3 =
         nir_imul(&b, nir_ushr_imm(&b, c_yx, 1), nir_imm_ivec2(&b, 2, 2));
      /* a.yx = (y, x << 1): lane 0 unaligned, lane 1 aligned. */
      nir_def *a_yx = nir_swizzle(&b, a, swz_yx, 2);
      nir_def *v4 = nir_iand_imm(&b, a_yx, 0xfffffffeu);

      nir_store_shared(&b, nir_channel(&b, v0, 0), nir_imm_int(&b, 0), .align_mul = 4);
      nir_store_shared(&b, nir_channel(&b, v0, 1), nir_imm_int(&b, 4), .align_mul = 4);
      nir_store_shared(&b, nir_channel(&b, v1, 0), nir_imm_int(&b, 8), .align_mul = 4);
      nir_store_shared(&b, nir_channel(&b, v1, 1), nir_imm_int(&b, 12), .align_mul = 4);
      nir_store_shared(&b, nir_channel(&b, v2, 0), nir_imm_int(&b, 16), .align_mul = 4);
      nir_store_shared(&b, nir_channel(&b, v2, 1), nir_imm_int(&b, 20), .align_mul = 4);
      nir_store_shared(&b, nir_channel(&b, v3, 0), nir_imm_int(&b, 24), .align_mul = 4);
      nir_store_shared(&b, nir_channel(&b, v3, 1), nir_imm_int(&b, 28), .align_mul = 4);
      nir_store_shared(&b, nir_channel(&b, v4, 0), nir_imm_int(&b, 32), .align_mul = 4);
      nir_store_shared(&b, nir_channel(&b, v4, 1), nir_imm_int(&b, 36), .align_mul = 4);

      EXPECT_FALSE(agx_nir_fold_aligned_masks(b.shader));
      nir_validate_shader(b.shader, "aligned_masks_vec_neg");

      /* For x = 1, y = 3: (2, 3) & ~1 == (2, 2), NOT (2, 3). */
      interpreter eval(b.shader, {1u, 3u, 0u});
      EXPECT_EQ(eval.out[0], 2u);
      EXPECT_EQ(eval.out[1], 2u);
      EXPECT_EQ(eval.out[2], 2u);
      EXPECT_EQ(eval.out[3], 2u);
      EXPECT_EQ(eval.out[4], 2u);
      EXPECT_EQ(eval.out[5], 2u);
      EXPECT_EQ(eval.out[6], 2u);
      EXPECT_EQ(eval.out[7], 2u);
      EXPECT_EQ(eval.out[8], 2u);
      EXPECT_EQ(eval.out[9], 2u);
      ralloc_free(b.shader);
   }
   {
      /* Positive: all matched lanes aligned under identity, reordered `.yx`,
       * and broadcast `.yy` swizzles MUST fold cleanly and stay bit-exact. */
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "aligned_masks_vec_pos");
      nir_def *x = nir_load_local_invocation_index(&b);
      nir_def *y = nir_load_subgroup_id(&b);
      nir_def *aligned2 =
         nir_vec2(&b, nir_ishl_imm(&b, x, 2), nir_ishl_imm(&b, y, 2));
      nir_def *mixed = nir_vec2(&b, y, nir_ishl_imm(&b, x, 1));
      const unsigned swz_yx[2] = {1, 0};
      const unsigned swz_yy[2] = {1, 1};

      nir_def *p0 = nir_iand_imm(&b, aligned2, 0xfffffffcu);
      nir_def_as_alu(p0)->src[0].swizzle[0] = 1;
      nir_def_as_alu(p0)->src[0].swizzle[1] = 0;

      nir_def *aligned_yx = nir_swizzle(&b, aligned2, swz_yx, 2);
      nir_def *p1 = nir_imul(&b, nir_ushr_imm(&b, aligned_yx, 2),
                             nir_imm_ivec2(&b, 4, 4));

      /* mixed.yy selects only aligned lane 1 for both components. */
      nir_def *mixed_yy = nir_swizzle(&b, mixed, swz_yy, 2);
      nir_def *p2 = nir_iand_imm(&b, mixed_yy, 0xfffffffeu);

      nir_store_shared(&b, nir_channel(&b, p0, 0), nir_imm_int(&b, 0), .align_mul = 4);
      nir_store_shared(&b, nir_channel(&b, p0, 1), nir_imm_int(&b, 4), .align_mul = 4);
      nir_store_shared(&b, nir_channel(&b, p1, 0), nir_imm_int(&b, 8), .align_mul = 4);
      nir_store_shared(&b, nir_channel(&b, p1, 1), nir_imm_int(&b, 12), .align_mul = 4);
      nir_store_shared(&b, nir_channel(&b, p2, 0), nir_imm_int(&b, 16), .align_mul = 4);
      nir_store_shared(&b, nir_channel(&b, p2, 1), nir_imm_int(&b, 20), .align_mul = 4);

      nir_shader *ref = nir_shader_clone(NULL, b.shader);
      ASSERT_TRUE(agx_nir_fold_aligned_masks(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "aligned_masks_vec_pos");

      unsigned masks_or_muls = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_op op = nir_instr_as_alu(instr)->op;
            if (op == nir_op_iand || op == nir_op_imul || op == nir_op_ushr)
               masks_or_muls++;
         }
      }
      EXPECT_EQ(masks_or_muls, 0u);

      for (uint32_t xv : {0u, 1u, 5u, 0x12345u}) {
         for (uint32_t yv : {0u, 3u, 7u, 0x23456u}) {
            interpreter before(ref, {xv, yv, 0u}), after(b.shader, {xv, yv, 0u});
            for (unsigned i = 0; i < 6; ++i)
               EXPECT_EQ(before.out[i], after.out[i])
                  << "x=" << xv << " y=" << yv << " out=" << i;
         }
      }
      ralloc_free(ref);
      ralloc_free(b.shader);
   }

   /* 2c. Ambiguity regression tests for fold_aligned_masks predicates:
    * - Vector-produced scalar component of imul in cancelling-mul-add must be
    *   counted toward matches (both inner operand orders), so
    *   `imul(x,-3) + (imul(x,3) + imul(x.xx, vec2(5,7)).x)` stays `5*x` (not
    *   `3*x`).
    * - Both-constant `iand`s must be rejected by agx_extract_iand_const() so
    *   `(7 & 1) + ((7 & 2) + (1 & 3))` stays `4` (not `3`). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cancelling_mul_vec_ambig");
      nir_def *x = nir_load_local_invocation_index(&b);
      const unsigned swz_xx[2] = {0, 0};
      nir_def *p = nir_imul(&b, x, nir_imm_int(&b, -3));
      nir_def *q = nir_imul(&b, x, nir_imm_int(&b, 3));
      nir_def *v = nir_imul(&b, nir_swizzle(&b, x, swz_xx, 2),
                            nir_imm_ivec2(&b, 5, 7));
      nir_def *vx = nir_channel(&b, v, 0);
      /* Order A: q first, v.x second. */
      nir_def *r0 = nir_iadd(&b, p, nir_iadd(&b, q, vx));
      /* Order B: v.x first, q second. */
      nir_def *r1 = nir_iadd(&b, p, nir_iadd(&b, vx, q));

      nir_store_shared(&b, r0, nir_imm_int(&b, 0), .align_mul = 4);
      nir_store_shared(&b, r1, nir_imm_int(&b, 4), .align_mul = 4);

      /* Fold `nir_swizzle`/`nir_channel` movs directly into ALU swizzles so
       * `v` is directly `imul(x.xx, vec2(5, 7))` and `r0`/`r1` consume `v.x`. */
      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "cancelling_mul_vec_ambig_pre");

      EXPECT_FALSE(agx_nir_fold_aligned_masks(b.shader));
      nir_validate_shader(b.shader, "cancelling_mul_vec_ambig");

      for (uint32_t xv : {0u, 1u, 2u, 7u}) {
         interpreter eval(b.shader, {xv, 0u, 0u});
         EXPECT_EQ(eval.out[0], xv * 5u) << "x=" << xv;
         EXPECT_EQ(eval.out[1], xv * 5u) << "x=" << xv;
      }
      ralloc_free(b.shader);
   }
   {
      /* Positive vector-component cancelling-mul-add: when v.x is the sole
       * matching imul(x, const) operand in the inner iadd, it cancels cleanly. */
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cancelling_mul_vec_pos");
      nir_def *x = nir_load_local_invocation_index(&b);
      nir_def *y = nir_load_subgroup_id(&b);
      const unsigned swz_xx[2] = {0, 0};
      nir_def *p = nir_imul(&b, x, nir_imm_int(&b, -3));
      nir_def *v = nir_imul(&b, nir_swizzle(&b, x, swz_xx, 2),
                            nir_imm_ivec2(&b, 3, 7));
      nir_def *r = nir_iadd(&b, p, nir_iadd(&b, y, nir_channel(&b, v, 0)));
      nir_store_shared(&b, r, nir_imm_int(&b, 0), .align_mul = 4);

      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "cancelling_mul_vec_pos_pre");

      nir_shader *ref = nir_shader_clone(NULL, b.shader);
      ASSERT_TRUE(agx_nir_fold_aligned_masks(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "cancelling_mul_vec_pos");

      for (uint32_t xv : {0u, 1u, 5u}) {
         for (uint32_t yv : {0u, 3u, 11u}) {
            interpreter before(ref, {xv, yv, 0u}), after(b.shader, {xv, yv, 0u});
            EXPECT_EQ(before.out[0], after.out[0]);
            EXPECT_EQ(after.out[0], yv);
         }
      }
      ralloc_free(ref);
      ralloc_free(b.shader);
   }
   {
      /* Both-constant iand ambiguity in agx_iadd_disjoint_masks[_nested]:
       * `(7 & 1) + ((7 & 2) + (1 & 3))` == 1 + (2 + 1) == 4, must NOT fold to 3. */
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "disjoint_masks_both_const");
      nir_def *c7 = nir_imm_int(&b, 7);
      nir_def *c1 = nir_imm_int(&b, 1);
      nir_def *c2 = nir_imm_int(&b, 2);
      nir_def *c3 = nir_imm_int(&b, 3);
      nir_def *a0 = nir_iand(&b, c7, c1);
      nir_def *a1 = nir_iand(&b, c7, c2);
      nir_def *a2 = nir_iand(&b, c1, c3);
      nir_def *nested = nir_iadd(&b, a0, nir_iadd(&b, a1, a2));
      nir_def *pair = nir_iadd(&b, a0, a1);
      nir_store_shared(&b, nested, nir_imm_int(&b, 0), .align_mul = 4);
      nir_store_shared(&b, pair, nir_imm_int(&b, 4), .align_mul = 4);

      EXPECT_FALSE(agx_nir_fold_aligned_masks(b.shader));
      nir_validate_shader(b.shader, "disjoint_masks_both_const");

      interpreter eval(b.shader, {0u, 0u, 0u});
      EXPECT_EQ(eval.out[0], 4u);
      EXPECT_EQ(eval.out[1], 3u);
      ralloc_free(b.shader);
   }

   /* 3. End-to-end global u16x2 merge unlocked by pre-merge aligned-mask
    * folding (and negative control when the index is not aligned). */
   for (unsigned variant = 0; variant < 2; ++variant) {
      for (bool aligned : {true, false}) {
         SCOPED_TRACE(variant);
         SCOPED_TRACE(aligned);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "merge_u16x2");
         nir_def *desc = nir_load_global_constant(
            &b, 4, 32, nir_imm_int64(&b, DESC), .align_mul = 16);
         nir_def *base = nir_pack_64_2x32(&b, nir_channels(&b, desc, 0x3));
         nir_def *tid = nir_load_local_invocation_index(&b);

         nir_def *off0 = NULL, *off1 = NULL;
         if (variant == 0) {
            /* Adjacent 16-bit loads at (idx >> 1) * 2 and ((idx + 2) >> 1) * 2
             * fold to idx and idx + 2 only when idx is a multiple of 2,
             * unlocking u16x2 merging solely in the aligned case. */
            nir_def *idx = aligned ? nir_ishl_imm(&b, tid, 1) : tid;
            off0 = nir_amul(&b, nir_ushr_imm(&b, idx, 1), nir_imm_int(&b, 2));
            off1 = nir_amul(&b, nir_ushr_imm(&b, nir_iadd_imm(&b, idx, 2), 1),
                            nir_imm_int(&b, 2));
         } else {
            /* Adjacent 16-bit loads at (idx >> 2) * 4 and idx + 2 are both
             * always 2-byte aligned (idx is a multiple of 2 in both arms), but
             * merge to u16x2 only when idx is a multiple of 4 so (idx >> 2) * 4
             * folds to idx. */
            nir_def *idx = aligned ? nir_ishl_imm(&b, tid, 2)
                                   : nir_ishl_imm(&b, tid, 1);
            off0 = nir_amul(&b, nir_ushr_imm(&b, idx, 2), nir_imm_int(&b, 4));
            off1 = nir_iadd_imm(&b, idx, 2);
         }

         nir_def *addr0 = nir_iadd(&b, base, nir_u2u64(&b, off0));
         nir_def *addr1 = nir_iadd(&b, base, nir_u2u64(&b, off1));
         const gl_access_qualifier ro =
            (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
         nir_def *v0 =
            nir_load_global(&b, 1, 16, addr0, .access = ro, .align_mul = 2);
         nir_def *v1 =
            nir_load_global(&b, 1, 16, addr1, .access = ro, .align_mul = 2);
         nir_def *sum = nir_iadd(&b, nir_u2u32(&b, v0), nir_u2u32(&b, v1));
         nir_store_shared(&b, sum, nir_imm_int(&b, 0), .align_mul = 4);

         nir_opt_constant_folding(b.shader);
         nir_opt_cse(b.shader);

         agx_nir_merge_global_words_ex(b.shader, false);
         nir_opt_dce(b.shader);
         nir_validate_shader(b.shader, "merge_u16x2");

         unsigned u16x2_loads = 0, amuls = 0;
         nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_load_global &&
                      intr->def.bit_size == 16 &&
                      intr->def.num_components == 2)
                     u16x2_loads++;
               } else if (instr->type == nir_instr_type_alu) {
                  if (nir_instr_as_alu(instr)->op == nir_op_amul)
                     amuls++;
               }
            }
         }
         EXPECT_EQ(u16x2_loads, aligned ? 1u : 0u);
         EXPECT_EQ(amuls, aligned ? 0u : (variant == 0 ? 2u : 1u));
         ralloc_free(b.shader);
      }
   }
}
