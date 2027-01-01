/*
 * Copyright 2027 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Promote loop-invariant indirect nir_var_function_temp derefs out of loops
 * before nir_lower_vars_to_scratch() and
 * nir_lower_indirect_derefs_to_if_else_trees().
 *
 * Shaders such as nested-loop matrix/vector accumulators write patterns like:
 *
 *    for (j = 0; j < M; ++j)
 *       for (i = 0; i < K; ++i)
 *          acc[j] += ...;
 *
 * When the outer loop cannot be unrolled around the dynamic inner loop, every
 * read-modify-write of acc[j] inside the inner loop would otherwise lower into
 * a full bcsel mux/demux tree (for register arrays) or repeated scratch
 * loads/stores (for scratch arrays).
 *
 * When every access to a function_temp variable inside a loop L uses the exact
 * same deref path whose array indices are all constants or SSA values
 * dominating L's preheader (and at least one index is non-constant), promote
 * that element into a scalar/vector local variable across L:
 *   - Load the initial element in L's preheader (when L reads it or performs a
 *     partial-component store).
 *   - Rewrite all loads/stores inside L to access the promoted local variable.
 *   - Track whether any store executed in L via a boolean dirty variable and
 *     write the promoted value back in L's exit block only when dirty is true.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_deref.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"

#define MAX_DEREF_PATH 16

struct deref_step {
   nir_deref_type type;
   unsigned struct_idx;
   bool is_const;
   uint64_t const_idx;
   nir_def *ssa_idx;
   const struct glsl_type *parent_type;
};

struct var_loop_info {
   nir_variable *var;
   const struct glsl_type *elem_type;
   unsigned ptr_bit_size;
   unsigned path_len;
   struct deref_step path[MAX_DEREF_PATH];
   bool has_path;
   bool has_indirect;
   bool has_load;
   bool has_store;
   bool has_partial_store;
   bool disqualified;
   struct util_dynarray accesses; /* nir_intrinsic_instr * */
};

static bool
type_contains_cmat_or_unsized(const struct glsl_type *type)
{
   if (glsl_type_is_cmat(type) || glsl_type_is_unsized_array(type))
      return true;
   if (glsl_type_is_array(type))
      return type_contains_cmat_or_unsized(glsl_get_array_element(type));
   if (glsl_type_is_struct_or_ifc(type)) {
      const unsigned n = glsl_get_length(type);
      for (unsigned i = 0; i < n; i++) {
         if (type_contains_cmat_or_unsized(glsl_get_struct_field(type, i)))
            return true;
      }
   }
   return false;
}

static bool
extract_invariant_path(nir_deref_instr *leaf, nir_block *preheader,
                       struct deref_step *steps_out, unsigned *len_out,
                       bool *has_indirect_out)
{
   nir_deref_instr *chain[MAX_DEREF_PATH + 1];
   unsigned depth = 0;

   for (nir_deref_instr *d = leaf; d; d = nir_deref_instr_parent(d)) {
      if (depth >= ARRAY_SIZE(chain))
         return false;
      chain[depth++] = d;
      if (d->deref_type == nir_deref_type_var)
         break;
   }

   if (depth < 2 || chain[depth - 1]->deref_type != nir_deref_type_var)
      return false;

   unsigned len = 0;
   bool has_indirect = false;
   for (unsigned i = depth - 1; i > 0; i--) {
      nir_deref_instr *parent = chain[i];
      nir_deref_instr *d = chain[i - 1];
      struct deref_step step = {
         .type = d->deref_type,
         .parent_type = parent->type,
      };

      switch (d->deref_type) {
      case nir_deref_type_struct:
         step.struct_idx = d->strct.index;
         break;
      case nir_deref_type_array:
         if (nir_src_is_const(d->arr.index)) {
            step.is_const = true;
            step.const_idx = nir_src_as_uint(d->arr.index);
         } else {
            nir_def *idx = d->arr.index.ssa;
            if (!nir_block_dominates(nir_def_instr(idx)->block, preheader))
               return false;
            step.is_const = false;
            step.ssa_idx = idx;
            has_indirect = true;
         }
         break;
      default:
         return false;
      }

      steps_out[len++] = step;
   }

   *len_out = len;
   *has_indirect_out = has_indirect;
   return true;
}

static bool
paths_equal(const struct deref_step *a, unsigned len_a,
            const struct deref_step *b, unsigned len_b)
{
   if (len_a != len_b)
      return false;

   for (unsigned i = 0; i < len_a; i++) {
      if (a[i].type != b[i].type)
         return false;
      if (a[i].type == nir_deref_type_struct) {
         if (a[i].struct_idx != b[i].struct_idx)
            return false;
      } else if (a[i].type == nir_deref_type_array) {
         if (a[i].is_const != b[i].is_const)
            return false;
         if (a[i].is_const) {
            if (a[i].const_idx != b[i].const_idx)
               return false;
         } else {
            if (a[i].ssa_idx != b[i].ssa_idx)
               return false;
         }
      }
   }

   return true;
}

static nir_deref_instr *
build_deref_from_path(nir_builder *b, nir_variable *var,
                      unsigned ptr_bit_size,
                      const struct deref_step *path, unsigned len)
{
   nir_deref_instr *d = nir_build_deref_var(b, var);
   d->def.bit_size = ptr_bit_size;
   for (unsigned i = 0; i < len; i++) {
      if (path[i].type == nir_deref_type_struct) {
         d = nir_build_deref_struct(b, d, path[i].struct_idx);
      } else {
         assert(path[i].type == nir_deref_type_array);
         if (path[i].is_const) {
            d = nir_build_deref_array_imm(b, d, path[i].const_idx);
         } else {
            nir_def *idx = nir_i2iN(b, path[i].ssa_idx, d->def.bit_size);
            d = nir_build_deref_array(b, d, idx);
         }
      }
   }
   return d;
}

/*
 * Compute a strictly speculation-safe and lowering-safe unsigned upper bound
 * for `s`. Unlike nir_unsigned_upper_bound(), this never relies on undefined
 * behavior assumptions (such as non-zero divisors in umod/udiv, nuw flags, or
 * undef == 0) that could produce an out-of-bounds value after nir_lower_idiv()
 * when a load is hoisted speculatively above a loop guard.
 */
static uint32_t
speculation_safe_uub(nir_shader *nir, nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size > 32)
      return UINT32_MAX;

   const uint32_t max =
      s.def->bit_size == 32 ? UINT32_MAX : BITFIELD_MASK(s.def->bit_size);
   if (nir_scalar_is_const(s))
      return (uint32_t)nir_scalar_as_uint(s) & max;
   if (depth == 0)
      return max;

   if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_local_invocation_id:
         if (!nir->info.workgroup_size_variable && s.comp < 3 &&
             nir->info.workgroup_size[s.comp] > 0)
            return MIN2(nir->info.workgroup_size[s.comp] - 1u, max);
         return max;
      case nir_intrinsic_load_local_invocation_index:
         if (!nir->info.workgroup_size_variable) {
            uint64_t wg = (uint64_t)nir->info.workgroup_size[0] *
                          nir->info.workgroup_size[1] *
                          nir->info.workgroup_size[2];
            if (wg > 0 && wg - 1 <= max)
               return (uint32_t)(wg - 1);
         }
         return max;
      case nir_intrinsic_load_subgroup_invocation:
         if (nir->info.max_subgroup_size > 0)
            return MIN2(nir->info.max_subgroup_size - 1u, max);
         return max;
      default:
         return max;
      }
   }

   if (!nir_scalar_is_alu(s))
      return max;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_iand:
   case nir_op_umin: {
      uint32_t a = speculation_safe_uub(nir, nir_scalar_chase_alu_src(s, 0),
                                        depth - 1);
      uint32_t b = speculation_safe_uub(nir, nir_scalar_chase_alu_src(s, 1),
                                        depth - 1);
      return MIN2(a, b) & max;
   }
   case nir_op_umax: {
      uint32_t a = speculation_safe_uub(nir, nir_scalar_chase_alu_src(s, 0),
                                        depth - 1);
      uint32_t b = speculation_safe_uub(nir, nir_scalar_chase_alu_src(s, 1),
                                        depth - 1);
      return MAX2(a, b) & max;
   }
   case nir_op_ior:
   case nir_op_ixor: {
      uint32_t a = speculation_safe_uub(nir, nir_scalar_chase_alu_src(s, 0),
                                        depth - 1);
      uint32_t b = speculation_safe_uub(nir, nir_scalar_chase_alu_src(s, 1),
                                        depth - 1);
      return BITFIELD_MASK(util_last_bit(a | b)) & max;
   }
   case nir_op_ushr: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return max;
      uint64_t shift = nir_scalar_as_uint(sh);
      if (shift >= s.def->bit_size)
         return max;
      uint32_t a = speculation_safe_uub(nir, nir_scalar_chase_alu_src(s, 0),
                                        depth - 1);
      return (a >> shift) & max;
   }
   case nir_op_u2u8:
   case nir_op_u2u16:
   case nir_op_u2u32: {
      uint32_t a = speculation_safe_uub(nir, nir_scalar_chase_alu_src(s, 0),
                                        depth - 1);
      return MIN2(a, max);
   }
   case nir_op_b2i8:
   case nir_op_b2i16:
   case nir_op_b2i32:
      return 1;
   case nir_op_iadd: {
      uint32_t a = speculation_safe_uub(nir, nir_scalar_chase_alu_src(s, 0),
                                        depth - 1);
      uint32_t b = speculation_safe_uub(nir, nir_scalar_chase_alu_src(s, 1),
                                        depth - 1);
      uint64_t sum = (uint64_t)a + b;
      return sum <= max ? (uint32_t)sum : max;
   }
   case nir_op_bcsel:
   case nir_op_b32csel: {
      uint32_t a = speculation_safe_uub(nir, nir_scalar_chase_alu_src(s, 1),
                                        depth - 1);
      uint32_t b = speculation_safe_uub(nir, nir_scalar_chase_alu_src(s, 2),
                                        depth - 1);
      return MAX2(a, b) & max;
   }
   default:
      return max;
   }
}

static bool
path_indices_in_bounds(nir_shader *nir, const struct deref_step *path,
                       unsigned len)
{
   for (unsigned i = 0; i < len; i++) {
      if (path[i].type != nir_deref_type_array)
         continue;
      const unsigned arr_len = glsl_get_length(path[i].parent_type);
      if (arr_len == 0)
         return false;
      if (path[i].is_const) {
         if (path[i].const_idx >= arr_len)
            return false;
      } else {
         if (path[i].ssa_idx->bit_size > 32)
            return false;
         const uint32_t ub =
            speculation_safe_uub(nir, nir_get_scalar(path[i].ssa_idx, 0), 8);
         if (ub >= arr_len)
            return false;
      }
   }
   return true;
}

static struct var_loop_info *
get_var_info(struct hash_table *var_map, struct util_dynarray *var_order,
             void *mem_ctx, nir_variable *var)
{
   struct hash_entry *he = _mesa_hash_table_search(var_map, var);
   if (he)
      return he->data;

   struct var_loop_info *info = rzalloc(mem_ctx, struct var_loop_info);
   info->var = var;
   util_dynarray_init(&info->accesses, mem_ctx);
   _mesa_hash_table_insert(var_map, var, info);
   util_dynarray_append(var_order, info);
   return info;
}

static bool
scan_cf_list_for_loop(struct exec_list *cf_list, nir_block *preheader,
                      const struct set *complex_vars,
                      struct hash_table *var_map,
                      struct util_dynarray *var_order, void *mem_ctx)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_call ||
                instr->type == nir_instr_type_cmat_call)
               return false;

            if (instr->type == nir_instr_type_jump) {
               nir_jump_type jt = nir_instr_as_jump(instr)->type;
               if (jt != nir_jump_break && jt != nir_jump_continue)
                  return false;
               continue;
            }

            if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *d = nir_instr_as_deref(instr);
               if (!nir_deref_mode_may_be(d, nir_var_function_temp))
                  continue;
               nir_variable *var = nir_deref_instr_get_variable(d);
               if (!var)
                  return false;
               if (d->deref_type != nir_deref_type_var &&
                   d->deref_type != nir_deref_type_struct &&
                   d->deref_type != nir_deref_type_array) {
                  get_var_info(var_map, var_order, mem_ctx, var)->disqualified =
                     true;
               }
               continue;
            }

            if (instr->type == nir_instr_type_phi) {
               nir_phi_instr *phi = nir_instr_as_phi(instr);
               nir_foreach_phi_src(src, phi) {
                  nir_deref_instr *d = nir_src_as_deref(src->src);
                  if (d && nir_deref_mode_may_be(d, nir_var_function_temp)) {
                     nir_variable *var = nir_deref_instr_get_variable(d);
                     if (!var)
                        return false;
                     get_var_info(var_map, var_order, mem_ctx, var)
                        ->disqualified = true;
                  }
               }
               continue;
            }

            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            const unsigned num_srcs =
               nir_intrinsic_infos[intr->intrinsic].num_srcs;
            for (unsigned s = 0; s < num_srcs; s++) {
               nir_deref_instr *d = nir_src_as_deref(intr->src[s]);
               if (!d || !nir_deref_mode_may_be(d, nir_var_function_temp))
                  continue;

               nir_variable *var = nir_deref_instr_get_variable(d);
               if (!var)
                  return false;

               struct var_loop_info *info =
                  get_var_info(var_map, var_order, mem_ctx, var);
               if (info->disqualified)
                  continue;

               if (_mesa_set_search(complex_vars, var)) {
                  info->disqualified = true;
                  continue;
               }

               const bool is_load =
                  intr->intrinsic == nir_intrinsic_load_deref && s == 0;
               const bool is_store =
                  intr->intrinsic == nir_intrinsic_store_deref && s == 0;
               if ((!is_load && !is_store) ||
                   (nir_intrinsic_has_access(intr) &&
                    (nir_intrinsic_access(intr) &
                     (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))) {
                  info->disqualified = true;
                  continue;
               }

               if (var->data.mode != nir_var_function_temp ||
                   type_contains_cmat_or_unsized(var->type) ||
                   !glsl_type_is_vector_or_scalar(d->type) ||
                   glsl_type_is_cmat(d->type)) {
                  info->disqualified = true;
                  continue;
               }

               const unsigned expected_bit_size = glsl_get_bit_size(d->type);
               const unsigned actual_bit_size =
                  is_load ? intr->def.bit_size : intr->src[1].ssa->bit_size;
               if (actual_bit_size != expected_bit_size) {
                  info->disqualified = true;
                  continue;
               }

               struct deref_step path[MAX_DEREF_PATH];
               unsigned path_len = 0;
               bool has_indirect = false;
               if (!extract_invariant_path(d, preheader, path, &path_len,
                                           &has_indirect)) {
                  info->disqualified = true;
                  continue;
               }

               if (!info->has_path) {
                  info->has_path = true;
                  info->elem_type = d->type;
                  info->ptr_bit_size = d->def.bit_size;
                  info->path_len = path_len;
                  memcpy(info->path, path, path_len * sizeof(*path));
                  info->has_indirect = has_indirect;
               } else if (info->elem_type != d->type ||
                          info->ptr_bit_size != d->def.bit_size ||
                          !paths_equal(info->path, info->path_len, path,
                                       path_len)) {
                  info->disqualified = true;
                  continue;
               }

               if (is_load) {
                  info->has_load = true;
               } else {
                  info->has_store = true;
                  const unsigned full_mask =
                     nir_component_mask(glsl_get_vector_elements(d->type));
                  if (nir_intrinsic_write_mask(intr) != full_mask)
                     info->has_partial_store = true;
               }
               util_dynarray_append(&info->accesses, intr);
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (!scan_cf_list_for_loop(&nif->then_list, preheader, complex_vars,
                                    var_map, var_order, mem_ctx) ||
             !scan_cf_list_for_loop(&nif->else_list, preheader, complex_vars,
                                    var_map, var_order, mem_ctx))
            return false;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *nested = nir_cf_node_as_loop(node);
         if (!scan_cf_list_for_loop(&nested->body, preheader, complex_vars,
                                    var_map, var_order, mem_ctx) ||
             !scan_cf_list_for_loop(&nested->continue_list, preheader,
                                    complex_vars, var_map, var_order, mem_ctx))
            return false;
         break;
      }
      default:
         return false;
      }
   }

   return true;
}

static bool
promote_loop(nir_shader *nir, nir_function_impl *impl, nir_loop *loop,
             const struct set *complex_vars)
{
   nir_cf_node *prev = nir_cf_node_prev(&loop->cf_node);
   nir_cf_node *next = nir_cf_node_next(&loop->cf_node);
   if (!prev || prev->type != nir_cf_node_block || !next ||
       next->type != nir_cf_node_block)
      return false;

   nir_block *preheader = nir_cf_node_as_block(prev);
   nir_block *after_loop = nir_cf_node_as_block(next);
   if (nir_block_ends_in_jump(preheader) ||
       nir_block_is_unreachable(preheader) ||
       nir_block_is_unreachable(after_loop))
      return false;

   void *mem_ctx = ralloc_context(NULL);
   struct hash_table *var_map = _mesa_pointer_hash_table_create(mem_ctx);
   struct util_dynarray var_order;
   util_dynarray_init(&var_order, mem_ctx);

   if (!scan_cf_list_for_loop(&loop->body, preheader, complex_vars, var_map,
                              &var_order, mem_ctx) ||
       !scan_cf_list_for_loop(&loop->continue_list, preheader, complex_vars,
                              var_map, &var_order, mem_ctx)) {
      ralloc_free(mem_ctx);
      return false;
   }

   struct util_dynarray candidates;
   util_dynarray_init(&candidates, mem_ctx);

   util_dynarray_foreach(&var_order, struct var_loop_info *, pinfo) {
      struct var_loop_info *info = *pinfo;
      if (info->disqualified || !info->has_path || !info->has_indirect)
         continue;

      const bool needs_preheader_load =
         info->has_load || info->has_partial_store;
      if (needs_preheader_load) {
         unsigned var_size = 0;
         UNUSED unsigned var_align = 0;
         glsl_get_natural_size_align_bytes(info->var->type, &var_size,
                                           &var_align);
         if (var_size > AGX_SCRATCH_ARRAY_THRESHOLD_B &&
             !path_indices_in_bounds(nir, info->path, info->path_len))
            continue;
      }

      util_dynarray_append(&candidates, info);
   }

   if (util_dynarray_num_elements(&candidates, struct var_loop_info *) == 0) {
      ralloc_free(mem_ctx);
      return false;
   }

   nir_builder b_pre = nir_builder_at(nir_after_block_before_jump(preheader));
   nir_builder b_after = nir_builder_at(nir_after_phis(after_loop));

   util_dynarray_foreach(&candidates, struct var_loop_info *, pinfo) {
      struct var_loop_info *info = *pinfo;

      if (!info->has_store) {
         /* Read-only inside the loop: hoist a single load to the preheader. */
         nir_deref_instr *pre_deref =
            build_deref_from_path(&b_pre, info->var, info->ptr_bit_size,
                                  info->path, info->path_len);
         nir_def *val = nir_load_deref(&b_pre, pre_deref);

         util_dynarray_foreach(&info->accesses, nir_intrinsic_instr *, pintr) {
            nir_intrinsic_instr *load = *pintr;
            nir_deref_instr *old_deref = nir_src_as_deref(load->src[0]);
            nir_def_rewrite_uses(&load->def, val);
            nir_instr_remove(&load->instr);
            if (old_deref)
               nir_deref_instr_remove_if_unused(old_deref);
         }
         continue;
      }

      nir_variable *tmp_var =
         nir_local_variable_create(impl, info->elem_type, "loop_prom");
      nir_variable *dirty_var =
         nir_local_variable_create(impl, glsl_bool_type(), "loop_prom_dirty");

      if (info->has_load || info->has_partial_store) {
         nir_deref_instr *pre_deref =
            build_deref_from_path(&b_pre, info->var, info->ptr_bit_size,
                                  info->path, info->path_len);
         nir_def *init = nir_load_deref(&b_pre, pre_deref);
         nir_store_var(&b_pre, tmp_var, init,
                       nir_component_mask(glsl_get_vector_elements(
                          info->elem_type)));
      }
      nir_store_var(&b_pre, dirty_var, nir_imm_false(&b_pre), 0x1);

      util_dynarray_foreach(&info->accesses, nir_intrinsic_instr *, pintr) {
         nir_intrinsic_instr *intr = *pintr;
         nir_deref_instr *old_deref = nir_src_as_deref(intr->src[0]);
         nir_builder b_in = nir_builder_at(nir_before_instr(&intr->instr));
         nir_deref_instr *tmp_deref = nir_build_deref_var(&b_in, tmp_var);

         if (intr->intrinsic == nir_intrinsic_load_deref) {
            nir_src_rewrite(&intr->src[0], &tmp_deref->def);
         } else {
            assert(intr->intrinsic == nir_intrinsic_store_deref);
            nir_src_rewrite(&intr->src[0], &tmp_deref->def);
            nir_store_var(&b_in, dirty_var, nir_imm_true(&b_in), 0x1);
         }
         if (old_deref)
            nir_deref_instr_remove_if_unused(old_deref);
      }

      nir_def *dirty = nir_load_var(&b_after, dirty_var);
      nir_push_if(&b_after, dirty);
      nir_deref_instr *post_deref =
         build_deref_from_path(&b_after, info->var, info->ptr_bit_size,
                               info->path, info->path_len);
      nir_def *final_val = nir_load_var(&b_after, tmp_var);
      nir_store_deref(&b_after, post_deref, final_val,
                      nir_component_mask(glsl_get_vector_elements(
                         info->elem_type)));
      nir_pop_if(&b_after, NULL);
   }

   ralloc_free(mem_ctx);
   return true;
}

static bool
process_cf_list(nir_shader *nir, nir_function_impl *impl,
                struct exec_list *cf_list, const struct set *complex_vars)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |=
            process_cf_list(nir, impl, &nif->then_list, complex_vars);
         progress |=
            process_cf_list(nir, impl, &nif->else_list, complex_vars);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         bool inner =
            process_cf_list(nir, impl, &loop->body, complex_vars);
         inner |=
            process_cf_list(nir, impl, &loop->continue_list, complex_vars);
         if (inner) {
            progress = true;
            nir_progress(true, impl, nir_metadata_none);
            nir_metadata_require(impl, nir_metadata_dominance);
         }
         if (promote_loop(nir, impl, loop, complex_vars)) {
            progress = true;
            nir_progress(true, impl, nir_metadata_none);
            nir_metadata_require(impl, nir_metadata_dominance);
         }
      }
   }

   return progress;
}

static struct set *
find_complex_temp_vars(nir_function_impl *impl)
{
   struct set *complex_vars = _mesa_pointer_set_create(NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *d = nir_instr_as_deref(instr);
         if (d->deref_type == nir_deref_type_var &&
             nir_deref_mode_may_be(d, nir_var_function_temp) &&
             nir_deref_instr_has_complex_use(d, 0)) {
            _mesa_set_add(complex_vars, d->var);
         }
      }
   }

   return complex_vars;
}

static bool
impl_has_loop(nir_function_impl *impl)
{
   nir_foreach_block(b, impl) {
      if (b->cf_node.parent && b->cf_node.parent->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

bool
agx_nir_opt_promote_loop_temp_deref(nir_shader *nir)
{
   bool any_progress = false;

   nir_foreach_function_impl(impl, nir) {
      if (exec_list_is_empty(&impl->locals) || !impl_has_loop(impl)) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_dominance);
      struct set *complex_vars = find_complex_temp_vars(impl);
      bool progress = process_cf_list(nir, impl, &impl->body, complex_vars);
      _mesa_set_destroy(complex_vars, NULL);
      if (progress) {
         nir_progress(true, impl, nir_metadata_none);
         any_progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return any_progress;
}
