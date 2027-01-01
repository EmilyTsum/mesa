/*
 * Copyright 2027 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

class PromoteLoopTempDeref : public ::testing::Test {
protected:
   void SetUp() override { glsl_type_singleton_init_or_ref(); }
   void TearDown() override { glsl_type_singleton_decref(); }
};

static unsigned
count_deref_intrinsics_in_loops(nir_shader *shader, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         bool in_loop = false;
         for (const nir_cf_node *node = block->cf_node.parent; node;
              node = node->parent) {
            if (node->type == nir_cf_node_loop) {
               in_loop = true;
               break;
            }
         }
         if (!in_loop)
            continue;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != op)
               continue;
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (d && d->deref_type == nir_deref_type_array &&
                !nir_src_is_const(d->arr.index))
               n++;
         }
      }
   }
   return n;
}

static unsigned
count_total_ifs(nir_shader *shader)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         if (block->cf_node.parent &&
             block->cf_node.parent->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(block->cf_node.parent);
            if (block == nir_if_first_then_block(nif))
               n++;
         }
      }
   }
   return n;
}

static unsigned
count_deref_ops_on_var(nir_shader *shader, nir_variable *var,
                       nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != op)
               continue;
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (d && nir_deref_instr_get_variable(d) == var)
               n++;
         }
      }
   }
   return n;
}

TEST_F(PromoteLoopTempDeref, Promotes1DAnd2DLoopInvariantRmw)
{
   /* 2D accumulator array `float acc[4][4]` indexed by loop-invariant (j, n)
    * inside a dynamic inner loop (matching mul_mat_vec_tq1_0). */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "promote_2d_rmw");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   const struct glsl_type *row_t = glsl_array_type(glsl_float_type(), 4, 4);
   const struct glsl_type *mat_t = glsl_array_type(row_t, 4, 16);
   nir_variable *acc = nir_local_variable_create(b.impl, mat_t, "acc");

   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *j = nir_iand_imm(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 3);
   nir_def *n = nir_iand_imm(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 1), 3);
   nir_def *trip = nir_load_global(&b, 1, 32, addr);

   /* Zero-initialize acc[j][n] before the inner loop. */
   nir_deref_instr *init_d = nir_build_deref_array(
      &b, nir_build_deref_array(&b, nir_build_deref_var(&b, acc), j), n);
   nir_store_deref(&b, init_d, nir_imm_float(&b, 0.0f), 0x1);

   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 0x1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_push_if(&b, nir_uge(&b, i, trip));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      /* 8 repeated RMWs inside the inner loop on the same invariant element. */
      for (unsigned k = 0; k < 8; k++) {
         nir_deref_instr *d = nir_build_deref_array(
            &b, nir_build_deref_array(&b, nir_build_deref_var(&b, acc), j), n);
         nir_def *cur = nir_load_deref(&b, d);
         nir_def *x = nir_load_global(
            &b, 1, 32, nir_iadd(&b, addr, nir_u2u64(&b, nir_iadd_imm(&b, i, k * 4))));
         nir_store_deref(&b, d, nir_fadd(&b, cur, x), 0x1);
      }

      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 0x1);
   }
   nir_pop_loop(&b, loop);

   nir_deref_instr *fin_d = nir_build_deref_array(
      &b, nir_build_deref_array(&b, nir_build_deref_var(&b, acc), j), n);
   nir_def *res = nir_load_deref(&b, fin_d);
   nir_store_global(&b, res, nir_iadd_imm(&b, addr, 64));

   nir_lower_vars_to_ssa(b.shader);
   nir_validate_shader(b.shader, "before promote 2d");
   ASSERT_EQ(count_deref_intrinsics_in_loops(b.shader, nir_intrinsic_load_deref), 8u);
   ASSERT_EQ(count_deref_intrinsics_in_loops(b.shader, nir_intrinsic_store_deref), 8u);

   EXPECT_TRUE(agx_nir_opt_promote_loop_temp_deref(b.shader));
   nir_validate_shader(b.shader, "after promote 2d");
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after promote 2d ssa+dce");

   EXPECT_EQ(count_deref_intrinsics_in_loops(b.shader, nir_intrinsic_load_deref), 0u);
   EXPECT_EQ(count_deref_intrinsics_in_loops(b.shader, nir_intrinsic_store_deref), 0u);
   /* Preheader load + post-loop read + initial store + dirty-guarded writeback. */
   EXPECT_EQ(count_deref_ops_on_var(b.shader, acc, nir_intrinsic_load_deref), 2u);
   EXPECT_EQ(count_deref_ops_on_var(b.shader, acc, nir_intrinsic_store_deref), 2u);

   /* Verify full AGX3 compile across G18G, G17S, G17P, G17G with 0 spills. */
   static const struct {
      enum agx_chip chip;
      enum agx_isa_encoding enc;
   } targets[] = {
      {AGX_CHIP_G18G, AGX_ISA_ENCODING_AGX3C},
      {AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C},
      {AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B},
      {AGX_CHIP_G17G, AGX_ISA_ENCODING_AGX3C},
   };
   for (const auto &t : targets) {
      nir_shader *clone = nir_shader_clone(NULL, b.shader);
      agx_preprocess_nir(clone);

      struct agx_shader_key key = {};
      key.dev.chip = t.chip;
      key.dev.encoding = t.enc;
      key.no_preamble = true;
      key.reserved_preamble = 16;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(clone, &key, &part));
      EXPECT_EQ(part.info.stats.spills + part.info.stats.fills, 0u);
      EXPECT_GT(part.info.stats.instrs, 0u);
      free(part.binary);
      ralloc_free(clone);
   }

   ralloc_free(b.shader);
}

TEST_F(PromoteLoopTempDeref, ReadOnlyHoistsSinglePreheaderLoad)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "promote_ro");
   const struct glsl_type *arr_t = glsl_array_type(glsl_float_type(), 8, 4);
   nir_variable *arr = nir_local_variable_create(b.impl, arr_t, "arr");

   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *j = nir_iand_imm(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 7);
   for (unsigned k = 0; k < 8; k++) {
      nir_store_deref(
         &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, arr), k),
         nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, k * 4)), 0x1);
   }

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *v0 = nir_load_deref(
         &b, nir_build_deref_array(&b, nir_build_deref_var(&b, arr), j));
      nir_def *v1 = nir_load_deref(
         &b, nir_build_deref_array(&b, nir_build_deref_var(&b, arr), j));
      nir_store_global(&b, nir_fadd(&b, v0, v1), nir_iadd_imm(&b, addr, 64));
      nir_jump(&b, nir_jump_break);
   }
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before ro");
   const unsigned ifs_before = count_total_ifs(b.shader);
   EXPECT_TRUE(agx_nir_opt_promote_loop_temp_deref(b.shader));
   nir_validate_shader(b.shader, "after ro");

   EXPECT_EQ(count_deref_intrinsics_in_loops(b.shader, nir_intrinsic_load_deref), 0u);
   /* Single preheader load, no dirty-guarded if block emitted. */
   EXPECT_EQ(count_deref_ops_on_var(b.shader, arr, nir_intrinsic_load_deref), 1u);
   EXPECT_EQ(count_total_ifs(b.shader), ifs_before);
   ralloc_free(b.shader);
}

TEST_F(PromoteLoopTempDeref, PartialVectorStoreInitializesPreheader)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "promote_partial_vec4");
   const struct glsl_type *arr_t = glsl_array_type(glsl_vec4_type(), 4, 16);
   nir_variable *arr = nir_local_variable_create(b.impl, arr_t, "arr");

   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *j = nir_iand_imm(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 3);
   nir_def *v = nir_load_global(&b, 4, 32, addr);

   nir_loop *loop = nir_push_loop(&b);
   {
      /* Partial write mask (only .xy) with no load inside the loop: preheader
       * MUST still load arr[j] so .zw are preserved on writeback. */
      nir_store_deref(
         &b, nir_build_deref_array(&b, nir_build_deref_var(&b, arr), j), v, 0x3);
      nir_jump(&b, nir_jump_break);
   }
   nir_pop_loop(&b, loop);

   nir_def *out = nir_load_deref(
      &b, nir_build_deref_array(&b, nir_build_deref_var(&b, arr), j));
   nir_store_global(&b, out, nir_iadd_imm(&b, addr, 32));

   nir_validate_shader(b.shader, "before partial vec4");
   EXPECT_TRUE(agx_nir_opt_promote_loop_temp_deref(b.shader));
   nir_validate_shader(b.shader, "after partial vec4");

   EXPECT_EQ(count_deref_intrinsics_in_loops(b.shader, nir_intrinsic_store_deref), 0u);
   /* 1 preheader init load + 1 post-loop read = 2 loads on arr. */
   EXPECT_EQ(count_deref_ops_on_var(b.shader, arr, nir_intrinsic_load_deref), 2u);
   ralloc_free(b.shader);
}

TEST_F(PromoteLoopTempDeref, NestedLoopsPromoteOutOfBoth)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "promote_nested");
   const struct glsl_type *arr_t = glsl_array_type(glsl_float_type(), 4, 4);
   nir_variable *arr = nir_local_variable_create(b.impl, arr_t, "arr");

   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *j = nir_iand_imm(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 3);

   nir_loop *outer = nir_push_loop(&b);
   {
      nir_loop *inner = nir_push_loop(&b);
      {
         nir_deref_instr *d =
            nir_build_deref_array(&b, nir_build_deref_var(&b, arr), j);
         nir_def *cur = nir_load_deref(&b, d);
         nir_store_deref(&b, d, nir_fadd_imm(&b, cur, 1.0f), 0x1);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, inner);
      nir_jump(&b, nir_jump_break);
   }
   nir_pop_loop(&b, outer);

   nir_def *out = nir_load_deref(
      &b, nir_build_deref_array(&b, nir_build_deref_var(&b, arr), j));
   nir_store_global(&b, out, addr);

   nir_validate_shader(b.shader, "before nested");
   EXPECT_TRUE(agx_nir_opt_promote_loop_temp_deref(b.shader));
   nir_validate_shader(b.shader, "after nested");

   EXPECT_EQ(count_deref_intrinsics_in_loops(b.shader, nir_intrinsic_load_deref), 0u);
   EXPECT_EQ(count_deref_intrinsics_in_loops(b.shader, nir_intrinsic_store_deref), 0u);
   ralloc_free(b.shader);
}

TEST_F(PromoteLoopTempDeref, ScratchSizedArrayBoundsSafety)
{
   /* 128 floats = 512 bytes > AGX_SCRATCH_ARRAY_THRESHOLD_B (256B). */
   const struct glsl_type *big_t = glsl_array_type(glsl_float_type(), 128, 4);

   /* Positive: provably in-bounds index (iand(idx, 63) < 128) promotes. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "scratch_in_bounds");
      nir_variable *big = nir_local_variable_create(b.impl, big_t, "big");
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *j = nir_iand_imm(
         &b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 63);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_deref_instr *d =
            nir_build_deref_array(&b, nir_build_deref_var(&b, big), j);
         nir_store_deref(&b, d, nir_fadd_imm(&b, nir_load_deref(&b, d), 1.0f), 0x1);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      nir_store_global(
         &b, nir_load_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, big), j)),
         addr);
      nir_validate_shader(b.shader, "before scratch in-bounds");
      EXPECT_TRUE(agx_nir_opt_promote_loop_temp_deref(b.shader));
      nir_validate_shader(b.shader, "after scratch in-bounds");
      EXPECT_EQ(count_deref_intrinsics_in_loops(b.shader, nir_intrinsic_load_deref), 0u);
      ralloc_free(b.shader);
   }

   /* Negative: unbounded index on scratch-sized array must NOT hoist a
    * speculative preheader load. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "scratch_unbounded");
      nir_variable *big = nir_local_variable_create(b.impl, big_t, "big");
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *j = nir_load_global(&b, 1, 32, addr);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_deref_instr *d =
            nir_build_deref_array(&b, nir_build_deref_var(&b, big), j);
         nir_store_deref(&b, d, nir_fadd_imm(&b, nir_load_deref(&b, d), 1.0f), 0x1);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      nir_store_global(
         &b, nir_load_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, big), j)),
         nir_iadd_imm(&b, addr, 4));
      nir_validate_shader(b.shader, "before scratch unbounded");
      EXPECT_FALSE(agx_nir_opt_promote_loop_temp_deref(b.shader));
      nir_validate_shader(b.shader, "after scratch unbounded");
      ralloc_free(b.shader);
   }

   /* Positive: write-only full-mask store on scratch-sized array with
    * unbounded index does not load in preheader and guards exit store with
    * dirty, so promotion introduces zero speculative memory accesses. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "scratch_write_only");
      nir_variable *big = nir_local_variable_create(b.impl, big_t, "big");
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *j = nir_load_global(&b, 1, 32, addr);
      nir_def *cond = nir_ult_imm(&b, j, 128);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_push_if(&b, cond);
         nir_store_deref(
            &b, nir_build_deref_array(&b, nir_build_deref_var(&b, big), j),
            nir_imm_float(&b, 3.0f), 0x1);
         nir_pop_if(&b, NULL);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      nir_store_global(
         &b, nir_load_deref(&b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, big), 0)),
         nir_iadd_imm(&b, addr, 4));
      nir_validate_shader(b.shader, "before scratch write-only");
      EXPECT_TRUE(agx_nir_opt_promote_loop_temp_deref(b.shader));
      nir_validate_shader(b.shader, "after scratch write-only");
      EXPECT_EQ(count_deref_intrinsics_in_loops(b.shader, nir_intrinsic_store_deref), 0u);
      /* Only the final constant-index read at [0] remains; no preheader load. */
      EXPECT_EQ(count_deref_ops_on_var(b.shader, big, nir_intrinsic_load_deref), 1u);
      ralloc_free(b.shader);
   }
}

TEST_F(PromoteLoopTempDeref, NegativeControls)
{
   const struct glsl_type *arr_t = glsl_array_type(glsl_float_type(), 8, 4);

   /* 1. Loop-variant index (phi inside loop) must not be promoted. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_variant_idx");
      nir_variable *arr = nir_local_variable_create(b.impl, arr_t, "arr");
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 0x1);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, iv);
         nir_deref_instr *d =
            nir_build_deref_array(&b, nir_build_deref_var(&b, arr), i);
         nir_store_deref(&b, d, nir_fadd_imm(&b, nir_load_deref(&b, d), 1.0f), 0x1);
         nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 0x1);
         nir_push_if(&b, nir_uge_imm(&b, i, 7));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
      }
      nir_pop_loop(&b, loop);

      nir_lower_vars_to_ssa(b.shader);
      nir_validate_shader(b.shader, "before neg variant");
      EXPECT_FALSE(agx_nir_opt_promote_loop_temp_deref(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Two distinct invariant indices on the same array (aliasing safety). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_aliasing_indices");
      nir_variable *arr = nir_local_variable_create(b.impl, arr_t, "arr");
      nir_def *j = nir_iand_imm(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 7);
      nir_def *k = nir_iand_imm(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 1), 7);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *v = nir_load_deref(
            &b, nir_build_deref_array(&b, nir_build_deref_var(&b, arr), j));
         nir_store_deref(
            &b, nir_build_deref_array(&b, nir_build_deref_var(&b, arr), k), v, 0x1);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before neg alias");
      EXPECT_FALSE(agx_nir_opt_promote_loop_temp_deref(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Mixed constant and indirect access on the same variable. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_mixed_const_indirect");
      nir_variable *arr = nir_local_variable_create(b.impl, arr_t, "arr");
      nir_def *j = nir_iand_imm(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 7);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *v = nir_load_deref(
            &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, arr), 0));
         nir_store_deref(
            &b, nir_build_deref_array(&b, nir_build_deref_var(&b, arr), j), v, 0x1);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before neg mixed");
      EXPECT_FALSE(agx_nir_opt_promote_loop_temp_deref(b.shader));
      ralloc_free(b.shader);
   }

   /* 4. Constant-only index inside loop is a no-op (handled by vars_to_ssa). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_const_only");
      nir_variable *arr = nir_local_variable_create(b.impl, arr_t, "arr");

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_deref_instr *d =
            nir_build_deref_array_imm(&b, nir_build_deref_var(&b, arr), 2);
         nir_store_deref(&b, d, nir_fadd_imm(&b, nir_load_deref(&b, d), 1.0f), 0x1);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before neg const only");
      EXPECT_FALSE(agx_nir_opt_promote_loop_temp_deref(b.shader));
      ralloc_free(b.shader);
   }

   /* 5. Non-load/store deref use (copy_deref) disqualifies the variable. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_copy_deref");
      nir_variable *arr = nir_local_variable_create(b.impl, arr_t, "arr");
      nir_variable *dst = nir_local_variable_create(b.impl, glsl_float_type(), "dst");
      nir_def *j = nir_iand_imm(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 7);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_copy_deref(
            &b, nir_build_deref_var(&b, dst),
            nir_build_deref_array(&b, nir_build_deref_var(&b, arr), j));
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before neg copy_deref");
      EXPECT_FALSE(agx_nir_opt_promote_loop_temp_deref(b.shader));
      ralloc_free(b.shader);
   }

   /* 6. Loop with early return must not be promoted. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_return_in_loop");
      nir_variable *arr = nir_local_variable_create(b.impl, arr_t, "arr");
      nir_def *j = nir_iand_imm(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 7);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_deref_instr *d =
            nir_build_deref_array(&b, nir_build_deref_var(&b, arr), j);
         nir_store_deref(&b, d, nir_fadd_imm(&b, nir_load_deref(&b, d), 1.0f), 0x1);
         nir_push_if(&b, nir_ieq_imm(&b, j, 0));
         nir_jump(&b, nir_jump_return);
         nir_pop_if(&b, NULL);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before neg return");
      EXPECT_FALSE(agx_nir_opt_promote_loop_temp_deref(b.shader));
      ralloc_free(b.shader);
   }

   /* 7. Infinite loop (unreachable after_loop) must not be promoted. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_infinite_loop");
      nir_variable *arr = nir_local_variable_create(b.impl, arr_t, "arr");
      nir_def *j = nir_iand_imm(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 7);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_deref_instr *d =
            nir_build_deref_array(&b, nir_build_deref_var(&b, arr), j);
         nir_store_deref(&b, d, nir_fadd_imm(&b, nir_load_deref(&b, d), 1.0f), 0x1);
      }
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before neg infinite");
      EXPECT_FALSE(agx_nir_opt_promote_loop_temp_deref(b.shader));
      ralloc_free(b.shader);
   }

   /* 8. Pre-loop pointer escape via cast to generic pointer must disqualify
    * the variable even when the in-loop cast deref itself lives outside the
    * loop. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_preloop_cast_escape");
      nir_variable *arr = nir_local_variable_create(b.impl, arr_t, "arr");
      nir_def *j = nir_iand_imm(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 7);
      nir_deref_instr *escaped = nir_build_deref_cast(
         &b, &nir_build_deref_var(&b, arr)->def, nir_var_mem_generic,
         glsl_float_type(), 4);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_deref_instr *d =
            nir_build_deref_array(&b, nir_build_deref_var(&b, arr), j);
         nir_def *cur = nir_load_deref(&b, d);
         nir_store_deref(&b, escaped, nir_fadd_imm(&b, cur, 1.0f), 0x1);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before neg preloop cast escape");
      EXPECT_FALSE(agx_nir_opt_promote_loop_temp_deref(b.shader));
      nir_validate_shader(b.shader, "after neg preloop cast escape");
      ralloc_free(b.shader);
   }

   /* 9. Unreachable loop must not hoist loop-defined indices into an
    * unreachable preheader. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_unreachable_loop");
      nir_variable *arr = nir_local_variable_create(b.impl, arr_t, "arr");
      nir_def *cond = nir_ieq_imm(
         &b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 0);

      nir_jump(&b, nir_jump_return);
      nir_push_if(&b, cond);
      nir_pop_if(&b, NULL);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *in_idx = nir_iand_imm(
            &b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 7);
         nir_deref_instr *d =
            nir_build_deref_array(&b, nir_build_deref_var(&b, arr), in_idx);
         nir_store_deref(&b, d, nir_fadd_imm(&b, nir_load_deref(&b, d), 1.0f),
                         0x1);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before neg unreachable loop");
      EXPECT_FALSE(agx_nir_opt_promote_loop_temp_deref(b.shader));
      nir_validate_shader(b.shader, "after neg unreachable loop");
      ralloc_free(b.shader);
   }
}

TEST_F(PromoteLoopTempDeref, Promotes64BitPointerDerefs)
{
   const struct glsl_type *row_t = glsl_array_type(glsl_float_type(), 4, 4);
   const struct glsl_type *mat_t = glsl_array_type(row_t, 2, 16);

   /* Case 1: MESA_SHADER_KERNEL with 64-bit pointers (OpenCL). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_KERNEL, &agx_nir_options, "promote_64bit_kernel");
      b.shader->info.cs.ptr_size = 64;
      nir_variable *acc = nir_local_variable_create(b.impl, mat_t, "acc");

      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *j64 = nir_u2u64(
         &b, nir_iand_imm(
                &b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 3));

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_deref_instr *row =
            nir_build_deref_array_imm(&b, nir_build_deref_var(&b, acc), 1);
         nir_deref_instr *d = nir_build_deref_array(&b, row, j64);
         nir_store_deref(&b, d, nir_fadd_imm(&b, nir_load_deref(&b, d), 1.0f),
                         0x1);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      nir_deref_instr *fin = nir_build_deref_array(
         &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, acc), 1),
         j64);
      nir_store_global(&b, nir_load_deref(&b, fin), addr);

      nir_validate_shader(b.shader, "before 64bit kernel");
      EXPECT_TRUE(agx_nir_opt_promote_loop_temp_deref(b.shader));
      nir_validate_shader(b.shader, "after 64bit kernel");
      EXPECT_EQ(count_deref_intrinsics_in_loops(b.shader, nir_intrinsic_load_deref), 0u);
      EXPECT_EQ(count_deref_intrinsics_in_loops(b.shader, nir_intrinsic_store_deref), 0u);
      ralloc_free(b.shader);
   }

   /* Case 2: libagx / asahi_clc pattern — MESA_SHADER_COMPUTE shader (where
    * nir_get_ptr_bitsize() returns 32) containing 64-bit OpenCL deref chains
    * cloned from a MESA_SHADER_KERNEL library. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_KERNEL, &agx_nir_options, "promote_64bit_libagx_compute");
      b.shader->info.cs.ptr_size = 64;
      nir_variable *acc = nir_local_variable_create(b.impl, mat_t, "acc");

      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *j64 = nir_u2u64(
         &b, nir_iand_imm(
                &b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 3));

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_deref_instr *row =
            nir_build_deref_array_imm(&b, nir_build_deref_var(&b, acc), 1);
         nir_deref_instr *d = nir_build_deref_array(&b, row, j64);
         nir_store_deref(&b, d, nir_fadd_imm(&b, nir_load_deref(&b, d), 2.0f),
                         0x1);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      nir_deref_instr *fin = nir_build_deref_array(
         &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, acc), 1),
         j64);
      nir_store_global(&b, nir_load_deref(&b, fin), addr);

      /* Simulate nir_precompiled_build_variant() lowering the entry stage to
       * MESA_SHADER_COMPUTE while existing deref chains remain 64-bit. */
      b.shader->info.stage = MESA_SHADER_COMPUTE;

      nir_validate_shader(b.shader, "before 64bit libagx compute");
      EXPECT_TRUE(agx_nir_opt_promote_loop_temp_deref(b.shader));
      nir_validate_shader(b.shader, "after 64bit libagx compute");
      EXPECT_EQ(count_deref_intrinsics_in_loops(b.shader, nir_intrinsic_load_deref), 0u);
      EXPECT_EQ(count_deref_intrinsics_in_loops(b.shader, nir_intrinsic_store_deref), 0u);

      /* Also verify full agx_preprocess_nir + G18G compilation succeeds. */
      agx_preprocess_nir(b.shader);
      nir_validate_shader(b.shader, "after 64bit libagx preprocess");
      ralloc_free(b.shader);
   }
}

TEST_F(PromoteLoopTempDeref, RangeCacheDoesNotLeakAcrossFunctionImpls)
{
   /* Regression test: nir_unsigned_upper_bound() keys its range cache on
    * per-impl local SSA def->index + component. If impl1 populates the cache
    * for a tightly bounded index and then declines promotion on a second
    * dimension, impl2 reusing the same local SSA index for an unbounded index
    * inside a guarded/zero-trip loop must NOT inherit impl1's tight bound and
    * speculatively hoist an out-of-range preheader scratch load. */
   nir_builder b1 = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "range_cache_two_impls");
   nir_shader *shader = b1.shader;

   const struct glsl_type *row2_t = glsl_array_type(glsl_float_type(), 2, 4);
   const struct glsl_type *big2d_t = glsl_array_type(row2_t, 64, 8);
   const struct glsl_type *big1d_t = glsl_array_type(glsl_float_type(), 128, 4);

   /* impl1: 2D scratch-sized array (512B > 256B). Step 0 (idx1) is provably
    * <= 31 < 64, populating ranges[idx1->index]; step 1 (unbounded1) fails
    * bounds check so impl1 declines promotion without clearing ranges. */
   nir_variable *big1 = nir_local_variable_create(b1.impl, big2d_t, "big1");
   nir_def *addr1 = agx_test_load_preamble(&b1, 1, 64, 0);
   nir_def *unbounded1 = nir_load_global(&b1, 1, 32, addr1);
   nir_def *idx1 = nir_iand_imm(
      &b1, nir_channel(&b1, nir_load_local_invocation_id(&b1), 0), 31);

   nir_loop *loop1 = nir_push_loop(&b1);
   {
      nir_deref_instr *d = nir_build_deref_array(
         &b1, nir_build_deref_array(&b1, nir_build_deref_var(&b1, big1), idx1),
         unbounded1);
      nir_store_deref(&b1, d, nir_fadd_imm(&b1, nir_load_deref(&b1, d), 1.0f),
                      0x1);
      nir_jump(&b1, nir_jump_break);
   }
   nir_pop_loop(&b1, loop1);

   /* impl2: second function in the same shader with a 1D scratch-sized array
    * (512B > 256B) indexed by an unbounded SSA value whose local def->index
    * matches idx1->index inside a guarded loop. */
   nir_function *fn2 = nir_function_create(shader, "helper_fn2");
   nir_function_impl *impl2 = nir_function_impl_create(fn2);
   nir_builder b2 = nir_builder_at(nir_before_impl(impl2));

   nir_variable *big2 = nir_local_variable_create(impl2, big1d_t, "big2");
   nir_def *addr2 = agx_test_load_preamble(&b2, 1, 64, 0);
   while (impl2->ssa_alloc < idx1->index)
      nir_imm_int(&b2, 0);
   nir_def *idx2 = nir_load_global(&b2, 1, 32, addr2);
   nir_def *cond2 = nir_ult_imm(&b2, idx2, 128);

   nir_loop *loop2 = nir_push_loop(&b2);
   {
      nir_push_if(&b2, cond2);
      nir_deref_instr *d =
         nir_build_deref_array(&b2, nir_build_deref_var(&b2, big2), idx2);
      nir_store_deref(&b2, d, nir_fadd_imm(&b2, nir_load_deref(&b2, d), 1.0f),
                      0x1);
      nir_pop_if(&b2, NULL);
      nir_jump(&b2, nir_jump_break);
   }
   nir_pop_loop(&b2, loop2);

   nir_index_ssa_defs(b1.impl);
   nir_index_ssa_defs(impl2);
   ASSERT_EQ(idx1->index, idx2->index);

   nir_validate_shader(shader, "before two-impl range cache test");
   EXPECT_FALSE(agx_nir_opt_promote_loop_temp_deref(shader));
   nir_validate_shader(shader, "after two-impl range cache test");
   EXPECT_EQ(count_deref_intrinsics_in_loops(shader, nir_intrinsic_load_deref), 2u);
   ralloc_free(shader);
}

TEST_F(PromoteLoopTempDeref, GuardedDynamicUmodDoesNotSpeculateScratchLoad)
{
   /* Regression test: for a scratch-sized array float a[128] (512B > 256B),
    * d = input & 127; j = umod(n, d); inside a loop guarded by if (d == 0)
    * break;, nir_unsigned_upper_bound(j) returns 126 < 128, but after
    * nir_lower_idiv() d == 0 evaluates umod(n, 0) to n (potentially >= 128).
    * Speculatively hoisting a[j] into the preheader before the d == 0 guard
    * would perform an OOB scratch load. Verify promotion is refused and no
    * scratch load is hoisted into the preheader even through nir_lower_idiv. */
   const struct glsl_type *big_t = glsl_array_type(glsl_float_type(), 128, 4);
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "guarded_dynamic_umod_scratch");
   nir_variable *big = nir_local_variable_create(b.impl, big_t, "big");

   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *n = nir_load_global(&b, 1, 32, addr);
   nir_def *input = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4));
   nir_def *d = nir_iand_imm(&b, input, 127);
   nir_def *j = nir_umod(&b, n, d);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_push_if(&b, nir_ieq_imm(&b, d, 0));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_deref_instr *elem =
         nir_build_deref_array(&b, nir_build_deref_var(&b, big), j);
      nir_def *v = nir_load_deref(&b, elem);
      nir_store_global(&b, v, nir_iadd_imm(&b, addr, 8));
      nir_jump(&b, nir_jump_break);
   }
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before guarded dynamic umod");
   EXPECT_FALSE(agx_nir_opt_promote_loop_temp_deref(b.shader));
   nir_validate_shader(b.shader, "after guarded dynamic umod");
   EXPECT_EQ(count_deref_intrinsics_in_loops(b.shader, nir_intrinsic_load_deref), 1u);

   /* Lower through scratch + nir_lower_idiv and confirm no load_scratch is
    * placed in the entry/preheader block before the loop. */
   nir_lower_vars_to_scratch(b.shader, AGX_SCRATCH_ARRAY_THRESHOLD_B,
                             glsl_get_natural_size_align_bytes,
                             glsl_get_word_size_align_bytes);
   nir_lower_idiv_options idiv_opts = {.allow_fp16 = false};
   nir_lower_idiv(b.shader, &idiv_opts);
   nir_validate_shader(b.shader, "after guarded dynamic umod scratch+idiv");

   nir_block *preheader = nir_start_block(b.impl);
   unsigned preheader_scratch_loads = 0;
   nir_foreach_instr(instr, preheader) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_scratch)
         preheader_scratch_loads++;
   }
   EXPECT_EQ(preheader_scratch_loads, 0u);
   ralloc_free(b.shader);
}

} // namespace
