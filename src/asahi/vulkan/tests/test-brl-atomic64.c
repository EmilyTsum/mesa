/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "../hk_shader.c"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

/* Two different words 4 GiB apart have the same lock. The subgroup vote
 * must compare the original 64-bit addresses, before hashing or truncation. */
static void
check_lock(nir_atomic_op op, bool use_result, bool is_volatile, bool combine)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "lock");
   b.shader->info.workgroup_size[0] = 32;
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *addr = nir_pack_64_2x32_split(&b, nir_imm_int(&b, 0x1000),
                                          nir_iand_imm(&b, lane, 1));
   nir_def *old =
      nir_global_atomic(&b, 64, addr, nir_u2u64(&b, lane), .atomic_op = op,
                        .access = is_volatile ? ACCESS_VOLATILE : 0);
   if (use_result)
      nir_store_global(&b, old, nir_imm_int64(&b, 0x8000), .align_mul = 8);

   CHECK(nir_shader_intrinsics_pass(b.shader, hk_lower_atomic64,
                                    nir_metadata_none, NULL));
   nir_lower_vars_to_ssa(b.shader);
   nir_validate_shader(b.shader, "atomic64 lock");
   CHECK(hk_nir_root_size(b.shader, sizeof(struct hk_root_descriptor_table)) ==
         hk_root_descriptor_offset(atomic64_locks) + sizeof(uint64_t));

   unsigned votes = 0, elections = 0, sums = 0, locks = 0, unlocks = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_vote_ieq:
            CHECK(intr->src[0].ssa == addr);
            votes++;
            break;
         case nir_intrinsic_elect:
            elections++;
            break;
         case nir_intrinsic_reduce:
            CHECK(intr->def.bit_size == 64 &&
                  nir_intrinsic_reduction_op(intr) == nir_op_iadd);
            sums++;
            break;
         case nir_intrinsic_global_atomic_swap:
            CHECK(intr->def.bit_size == 32);
            CHECK(block->cf_node.parent->type == nir_cf_node_loop);
            CHECK((block->cf_node.parent->parent->type == nir_cf_node_if) ==
                  combine);
            locks++;
            break;
         case nir_intrinsic_global_atomic:
            CHECK(intr->def.bit_size == 32 &&
                  nir_intrinsic_atomic_op(intr) == nir_atomic_op_xchg);
            CHECK(nir_block_ends_in_break(block));
            unlocks++;
            break;
         default:
            break;
         }
      }
   }
   CHECK(locks == 1 && unlocks == 1);
   CHECK(votes == combine && elections == combine);
   CHECK(sums == (combine && op == nir_atomic_op_iadd));
   ralloc_free(b.shader);
}

static void
check_atomic_access(bool store, bool is_volatile)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "access");
   b.shader->info.workgroup_size[0] = 32;
   nir_def *addr = nir_imm_int64(&b, 0x1000);
   const enum gl_access_qualifier access =
      ACCESS_ATOMIC | (is_volatile ? ACCESS_VOLATILE : 0);
   if (store) {
      nir_store_global(&b, nir_imm_int64(&b, 1), addr, .align_mul = 8,
                       .access = access);
   } else {
      nir_def *old =
         nir_load_global(&b, 1, 64, addr, .align_mul = 8, .access = access);
      nir_store_global(&b, old, nir_imm_int64(&b, 0x8000), .align_mul = 8);
   }
   CHECK(nir_shader_intrinsics_pass(b.shader, hk_lower_atomic64,
                                    nir_metadata_none, NULL));
   nir_lower_vars_to_ssa(b.shader);
   nir_validate_shader(b.shader, "atomic64 access");
   CHECK(
      hk_nir_reads_intrinsic(b.shader, nir_intrinsic_read_first_invocation) ==
      (!store && !is_volatile));
   CHECK(hk_nir_reads_intrinsic(b.shader, nir_intrinsic_elect) == !is_volatile);
   ralloc_free(b.shader);
}

static void
check_image_loop(unsigned bits)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "image");
   const struct glsl_type *type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false,
                      bits == 64 ? GLSL_TYPE_UINT64 : GLSL_TYPE_UINT);
   nir_variable *img =
      nir_variable_create(b.shader, nir_var_image, type, "img");
   nir_loop *loop = nir_push_loop(&b);
   nir_image_deref_atomic(
      &b, bits, &nir_build_deref_var(&b, img)->def,
      nir_imm_ivec4(&b, 0, 0, 0, 0), nir_imm_int(&b, 0),
      nir_imm_intN_t(&b, 1, bits), .image_dim = GLSL_SAMPLER_DIM_2D,
      .format = bits == 64 ? PIPE_FORMAT_R64_UINT : PIPE_FORMAT_R32_UINT,
      .atomic_op = nir_atomic_op_iadd);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);
   hk_keep_atomic64_loop(loop);
   CHECK((loop->control == nir_loop_control_dont_unroll) == (bits == 64));
   loop->control = nir_loop_control_unroll;
   hk_keep_atomic64_loop(loop);
   CHECK(loop->control == nir_loop_control_unroll);
   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_lock(nir_atomic_op_iadd, false, false, true);
   check_lock(nir_atomic_op_xchg, false, false, true);
   check_lock(nir_atomic_op_iadd, true, false, false);
   check_lock(nir_atomic_op_xchg, true, false, false);
   check_lock(nir_atomic_op_iadd, false, true, false);
   check_atomic_access(false, false);
   check_atomic_access(false, true);
   check_atomic_access(true, false);
   check_atomic_access(true, true);
   check_image_loop(64);
   check_image_loop(32);
   glsl_type_singleton_decref();
   return 0;
}
