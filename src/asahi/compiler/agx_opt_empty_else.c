/*
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include <string.h>
#include "util/bitset.h"
#include "util/list.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_opcodes.h"

/*
 * Detect blocks with the sole contents:
 *
 *    else n=1
 *    [jmp_exec_none_after -> blk]
 *    pop_exec n=1
 *
 * The else instruction (and any skip directly to pop_exec) is a no-op. To see
 * that, consider the pseudocode for "else n=1; pop_exec n=1":
 *
 *   # else n=1
 *   if r0l == 0:
 *     r0l = 1
 *   elif r0l == 1:
 *     if [...]:
 *       r0l = 0
 *     else:
 *       r0l = 1
 *   exec_mask[thread] = (r0l == 0)
 *
 *   # pop_exec n=1
 *   if r0l > 0:
 *     r0l -= 1
 *   exec_mask[thread] = (r0l == 0)
 *
 * That logic simplifies to:
 *
 *   if r0l > 0:
 *     r0l = r0l - 1
 *   exec_mask[thread] = (r0l == 0)
 *
 * which is just "pop_exec n=1".
 *
 * Additionally, parallel-copy lowering for phis of the form
 * phi(then: x, else: imm/pre_val) often leaves an otherwise-empty else block
 * containing only a few pure register MOV / MOV_IMM instructions. When every
 * half-register written by those moves is dead on entry to the then region
 * (i.e. not read in then or after then before being overwritten on every path)
 * and not read by the controlling if_*cmp, hoisting those default-value moves
 * immediately before if_*cmp leaves inactive lanes (r0l > 0) untouched, gives
 * else-lanes their default value while masked off during then, and lets
 * then-lanes overwrite the register in then. The else block then becomes empty
 * and the else_*cmp is eliminated.
 *
 * Logically, eliminating empty else blocks creates critical edges, so this pass
 * can only run late (post-RA).
 */

/* Stay strictly below agx_opt_jmp_none's AGX3 jump threshold (COST_JMP_AGX3 * 2
 * = 10), where all-then warps would otherwise execute the predicated-off moves
 * anyway rather than jumping over them. */
#define AGX_MAX_HOIST_ELSE_MOVES 8

static bool
is_else_n1(const agx_instr *I)
{
   return (I->op == AGX_OPCODE_ELSE_ICMP || I->op == AGX_OPCODE_ELSE_FCMP) &&
          I->nest == 1;
}

static bool
is_unconditional_else_n1(const agx_instr *I)
{
   if (I->nest != 1 || I->invert_cond || I->nr_srcs != 2)
      return false;

   if (I->op == AGX_OPCODE_ELSE_FCMP) {
      return I->fcond == AGX_FCOND_EQ &&
             agx_is_equiv(I->src[0], agx_zero()) &&
             agx_is_equiv(I->src[1], agx_zero());
   }

   if (I->op == AGX_OPCODE_ELSE_ICMP) {
      return (I->icond == AGX_ICOND_UEQ || I->icond == AGX_ICOND_SEQ) &&
             agx_is_equiv(I->src[0], I->src[1]);
   }

   return false;
}

static bool
is_pop_exec_n1(const agx_instr *I)
{
   return I->op == AGX_OPCODE_POP_EXEC && I->nest == 1;
}

static bool
is_noop_else_jmp(const agx_instr *I, const agx_block *blk)
{
   return I->op == AGX_OPCODE_JMP_EXEC_NONE_AFTER && I->target == blk;
}

static bool
is_hoistable_else_move(const agx_instr *I)
{
   if (I->op != AGX_OPCODE_MOV && I->op != AGX_OPCODE_MOV_IMM)
      return false;

   if (I->nr_dests != 1 || I->saturate || I->shift || I->invert_cond)
      return false;

   const agx_index dst = I->dest[0];
   if (dst.type != AGX_INDEX_REGISTER || dst.memory || dst.abs || dst.neg)
      return false;

   const unsigned count = agx_index_size_16(dst);
   /* Never touch r0l (half 0), the execution-mask nesting counter. */
   if (count == 0 || dst.value == 0 || dst.value + count > AGX_NUM_REGS)
      return false;

   if (I->op == AGX_OPCODE_MOV) {
      if (I->nr_srcs != 1)
         return false;

      const agx_index src = I->src[0];
      if (src.memory)
         return false;

      if (src.type == AGX_INDEX_REGISTER) {
         const unsigned src_count = agx_index_size_16(src);
         if (src_count == 0 || src.value + src_count > AGX_NUM_REGS)
            return false;
      } else if (src.type != AGX_INDEX_UNIFORM &&
                 src.type != AGX_INDEX_IMMEDIATE) {
         return false;
      }
   }

   return true;
}

static void
compute_postra_reg_liveness(agx_context *ctx)
{
   agx_foreach_block(ctx, blk) {
      BITSET_ZERO(blk->reg_live_in);
      BITSET_ZERO(blk->reg_live_out);
   }

   bool changed;
   do {
      changed = false;
      agx_foreach_block_rev(ctx, blk) {
         BITSET_DECLARE(live_out, AGX_NUM_REGS);
         BITSET_ZERO(live_out);

         agx_foreach_successor(blk, succ)
            BITSET_OR(live_out, live_out, succ->reg_live_in);

         BITSET_DECLARE(live, AGX_NUM_REGS);
         memcpy(live, live_out, sizeof(live));

         agx_foreach_instr_in_block_rev(blk, I) {
            if ((I->op == AGX_OPCODE_BREAK ||
                 I->op == AGX_OPCODE_BREAK_IF_ICMP ||
                 I->op == AGX_OPCODE_BREAK_IF_FCMP) &&
                I->target) {
               BITSET_OR(live, live, I->target->reg_live_in);
            }

            agx_foreach_reg_dest(I, d) {
               if (I->dest[d].memory)
                  continue;
               unsigned reg = I->dest[d].value;
               unsigned count = agx_index_size_16(I->dest[d]);
               if (count && reg + count <= AGX_NUM_REGS)
                  BITSET_CLEAR_COUNT(live, reg, count);
            }

            agx_foreach_reg_src(I, s) {
               if (I->src[s].memory)
                  continue;
               unsigned reg = I->src[s].value;
               unsigned count = agx_index_size_16(I->src[s]);
               if (count && reg + count <= AGX_NUM_REGS)
                  BITSET_SET_COUNT(live, reg, count);
            }
         }

         memcpy(blk->reg_live_out, live_out, sizeof(live_out));
         if (!BITSET_EQUAL(blk->reg_live_in, live)) {
            memcpy(blk->reg_live_in, live, sizeof(live));
            changed = true;
         }
      }
   } while (changed);
}

static bool
bitset_intersects(const BITSET_WORD *a, const BITSET_WORD *b, unsigned words)
{
   for (unsigned w = 0; w < words; ++w) {
      if (a[w] & b[w])
         return true;
   }
   return false;
}

static bool
try_hoist_else_phi_copies(agx_block *else_blk)
{
   if (list_is_empty(&else_blk->instructions))
      return false;

   agx_instr *else_instr = agx_first_instr(else_blk);
   agx_instr *pop_instr = agx_last_instr(else_blk);
   if (else_instr == pop_instr || !is_unconditional_else_n1(else_instr) ||
       !is_pop_exec_n1(pop_instr))
      return false;

   if (else_instr->target && else_instr->target != else_blk)
      return false;

   if (else_blk->successors[1] != NULL || agx_num_predecessors(else_blk) != 1)
      return false;

   agx_block *if_hdr = *util_dynarray_element(&else_blk->predecessors,
                                              agx_block *, 0);
   if (!if_hdr || if_hdr == else_blk || list_is_empty(&if_hdr->instructions))
      return false;

   agx_block *then_blk = if_hdr->successors[0];
   if (!then_blk || then_blk == else_blk || if_hdr->successors[1] != else_blk ||
       agx_next_block(if_hdr) != then_blk)
      return false;

   agx_instr *if_instr = agx_last_instr(if_hdr);
   if (if_instr->op == AGX_OPCODE_JMP_EXEC_NONE &&
       if_instr->target == else_blk) {
      if (if_instr->link.prev == &if_hdr->instructions)
         return false;
      if_instr = list_entry(if_instr->link.prev, agx_instr, link);
   }

   if ((if_instr->op != AGX_OPCODE_IF_ICMP &&
        if_instr->op != AGX_OPCODE_IF_FCMP) ||
       if_instr->nest != 1 ||
       (if_instr->target && if_instr->target != else_blk))
      return false;

   agx_instr *moves[AGX_MAX_HOIST_ELSE_MOVES];
   unsigned nr_moves = 0;
   BITSET_DECLARE(written, AGX_NUM_REGS);
   BITSET_ZERO(written);

   bool seen_jmp = false;
   agx_foreach_instr_in_block(else_blk, I) {
      if (I == else_instr || I == pop_instr)
         continue;

      if (nr_moves == 0 && !seen_jmp && is_noop_else_jmp(I, else_blk)) {
         seen_jmp = true;
         continue;
      }

      if (nr_moves >= AGX_MAX_HOIST_ELSE_MOVES || !is_hoistable_else_move(I))
         return false;

      const unsigned reg = I->dest[0].value;
      const unsigned count = agx_index_size_16(I->dest[0]);
      BITSET_SET_COUNT(written, reg, count);
      moves[nr_moves++] = I;
   }

   if (nr_moves == 0)
      return false;

   /* Do not clobber any register read by if_*cmp itself. */
   agx_foreach_reg_src(if_instr, s) {
      if (if_instr->src[s].memory)
         continue;
      unsigned reg = if_instr->src[s].value;
      unsigned count = agx_index_size_16(if_instr->src[s]);
      if (count && reg + count <= AGX_NUM_REGS &&
          BITSET_TEST_RANGE(written, reg, reg + count - 1))
         return false;
   }

   /* Every destination half-register must be dead on entry to the entire then
    * region (covering nested ifs/loops and any exit/merge reachable from then).
    */
   if (bitset_intersects(written, then_blk->reg_live_in,
                         BITSET_WORDS(AGX_NUM_REGS)))
      return false;

   for (unsigned i = 0; i < nr_moves; ++i) {
      list_del(&moves[i]->link);
      list_addtail(&moves[i]->link, &if_instr->link);
   }

   return true;
}

static bool
match_empty_else_block(agx_block *blk, agx_instr **jmp_out)
{
   *jmp_out = NULL;
   if (list_is_empty(&blk->instructions))
      return false;

   agx_instr *else_instr = agx_first_instr(blk);
   agx_instr *pop_instr = agx_last_instr(blk);
   if (else_instr == pop_instr || !is_else_n1(else_instr) ||
       !is_pop_exec_n1(pop_instr))
      return false;

   agx_foreach_instr_in_block(blk, I) {
      if (I == else_instr || I == pop_instr)
         continue;
      if (!*jmp_out && is_noop_else_jmp(I, blk)) {
         *jmp_out = I;
         continue;
      }
      return false;
   }

   return true;
}

void
agx_opt_empty_else(agx_context *ctx)
{
   bool any_candidate = false;
   agx_foreach_block(ctx, blk) {
      if (!list_is_empty(&blk->instructions)) {
         agx_instr *first = agx_first_instr(blk);
         agx_instr *last = agx_last_instr(blk);
         if (first != last && is_unconditional_else_n1(first) &&
             is_pop_exec_n1(last) && first->link.next != &last->link) {
            any_candidate = true;
            break;
         }
      }
   }

   if (any_candidate) {
      compute_postra_reg_liveness(ctx);
      agx_foreach_block(ctx, blk)
         try_hoist_else_phi_copies(blk);
   }

   agx_foreach_block(ctx, blk) {
      agx_instr *jmp_instr = NULL;
      if (match_empty_else_block(blk, &jmp_instr)) {
         agx_instr *else_instr = agx_first_instr(blk);
         assert(is_else_n1(else_instr) && "block matched");

         agx_remove_instruction(else_instr);
         if (jmp_instr)
            agx_remove_instruction(jmp_instr);
      }
   }
}
