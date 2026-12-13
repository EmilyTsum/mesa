/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_test.h"

#include <gtest/gtest.h>

class OptEmptyElse : public testing::Test {
 protected:
   OptEmptyElse()
   {
      mem_ctx = ralloc_context(NULL);
   }

   ~OptEmptyElse()
   {
      ralloc_free(mem_ctx);
   }

   unsigned count_op(agx_context *ctx, enum agx_opcode op)
   {
      unsigned count = 0;
      agx_foreach_instr_global(ctx, I) {
         if (I->op == op)
            count++;
      }
      return count;
   }

   void *mem_ctx;
};

TEST_F(OptEmptyElse, EmptyElseWithJmpExecNoneAfter)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *hdr = agx_start_block(ctx);
   agx_block *then_blk = agx_test_block(ctx);
   agx_block *else_blk = agx_test_block(ctx);
   agx_block *after = agx_test_block(ctx);

   agx_block_add_successor(hdr, then_blk);
   agx_block_add_successor(hdr, else_blk);
   agx_block_add_successor(then_blk, after);
   agx_block_add_successor(else_blk, after);

   agx_index cond = agx_register(2, AGX_SIZE_32);
   agx_index dst = agx_register(4, AGX_SIZE_32);

   b->cursor = agx_after_block(hdr);
   agx_if_icmp(b, cond, agx_zero(), 1, AGX_ICOND_UEQ, true, else_blk);

   b->cursor = agx_after_block(then_blk);
   agx_mov_imm_to(b, dst, 1);

   b->cursor = agx_after_block(else_blk);
   agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, else_blk);
   agx_jmp_exec_none_after(b, else_blk);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(after);
   agx_unit_test(b, dst);

   agx_opt_empty_else(ctx);

   EXPECT_EQ(count_op(ctx, AGX_OPCODE_ELSE_FCMP), 0u);
   EXPECT_EQ(count_op(ctx, AGX_OPCODE_JMP_EXEC_NONE_AFTER), 0u);
   EXPECT_EQ(count_op(ctx, AGX_OPCODE_POP_EXEC), 1u);
}

TEST_F(OptEmptyElse, HoistMovOnlyElsePhiCopies)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *hdr = agx_start_block(ctx);
   agx_block *then_blk = agx_test_block(ctx);
   agx_block *else_blk = agx_test_block(ctx);
   agx_block *after = agx_test_block(ctx);

   agx_block_add_successor(hdr, then_blk);
   agx_block_add_successor(hdr, else_blk);
   agx_block_add_successor(then_blk, after);
   agx_block_add_successor(else_blk, after);

   agx_index cond = agx_register(2, AGX_SIZE_32);
   agx_index dst0 = agx_register(4, AGX_SIZE_32);
   agx_index dst1 = agx_register(6, AGX_SIZE_32);
   agx_index src_u = agx_uniform(10, AGX_SIZE_32);

   b->cursor = agx_after_block(hdr);
   agx_if_icmp(b, cond, agx_zero(), 1, AGX_ICOND_UEQ, true, else_blk);

   b->cursor = agx_after_block(then_blk);
   agx_fadd_to(b, dst0, cond, agx_register(8, AGX_SIZE_32));
   agx_mov_imm_to(b, dst1, 0x3f800000);

   b->cursor = agx_after_block(else_blk);
   agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, else_blk);
   agx_mov_imm_to(b, dst0, 0);
   agx_mov_to(b, dst1, src_u);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(after);
   agx_unit_test(b, dst0);
   agx_unit_test(b, dst1);

   agx_opt_empty_else(ctx);

   /* Both moves hoisted before if_icmp in hdr, else_fcmp eliminated. */
   EXPECT_EQ(count_op(ctx, AGX_OPCODE_ELSE_FCMP), 0u);
   EXPECT_EQ(list_length(&else_blk->instructions), 1u);
   EXPECT_EQ(agx_first_instr(else_blk)->op, AGX_OPCODE_POP_EXEC);

   ASSERT_EQ(list_length(&hdr->instructions), 3u);
   agx_instr *i0 = agx_first_instr(hdr);
   agx_instr *i1 = list_entry(i0->link.next, agx_instr, link);
   agx_instr *i2 = agx_last_instr(hdr);
   EXPECT_EQ(i0->op, AGX_OPCODE_MOV_IMM);
   EXPECT_EQ(i0->dest[0].value, 4u);
   EXPECT_EQ(i1->op, AGX_OPCODE_MOV);
   EXPECT_EQ(i1->dest[0].value, 6u);
   EXPECT_EQ(i2->op, AGX_OPCODE_IF_ICMP);
}

TEST_F(OptEmptyElse, DoNotHoistWhenThenReadsBeforeOverwrite)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *hdr = agx_start_block(ctx);
   agx_block *then_blk = agx_test_block(ctx);
   agx_block *else_blk = agx_test_block(ctx);
   agx_block *after = agx_test_block(ctx);

   agx_block_add_successor(hdr, then_blk);
   agx_block_add_successor(hdr, else_blk);
   agx_block_add_successor(then_blk, after);
   agx_block_add_successor(else_blk, after);

   agx_index cond = agx_register(2, AGX_SIZE_32);
   agx_index dst = agx_register(4, AGX_SIZE_32);
   agx_index other = agx_register(8, AGX_SIZE_32);

   b->cursor = agx_after_block(hdr);
   agx_if_icmp(b, cond, agx_zero(), 1, AGX_ICOND_UEQ, true, else_blk);

   /* then reads dst BEFORE overwriting it! Hoisting dst = 0 would clobber it. */
   b->cursor = agx_after_block(then_blk);
   agx_fadd_to(b, dst, dst, other);

   b->cursor = agx_after_block(else_blk);
   agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, else_blk);
   agx_mov_imm_to(b, dst, 0);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(after);
   agx_unit_test(b, dst);

   agx_opt_empty_else(ctx);

   EXPECT_EQ(count_op(ctx, AGX_OPCODE_ELSE_FCMP), 1u);
   EXPECT_EQ(list_length(&hdr->instructions), 1u);
   EXPECT_EQ(list_length(&else_blk->instructions), 3u);
}

TEST_F(OptEmptyElse, DoNotHoistWhenThenPassesThroughWithoutWrite)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *hdr = agx_start_block(ctx);
   agx_block *then_blk = agx_test_block(ctx);
   agx_block *else_blk = agx_test_block(ctx);
   agx_block *after = agx_test_block(ctx);

   agx_block_add_successor(hdr, then_blk);
   agx_block_add_successor(hdr, else_blk);
   agx_block_add_successor(then_blk, after);
   agx_block_add_successor(else_blk, after);

   agx_index cond = agx_register(2, AGX_SIZE_32);
   agx_index dst = agx_register(4, AGX_SIZE_32);
   agx_index tmp = agx_register(8, AGX_SIZE_32);

   b->cursor = agx_after_block(hdr);
   agx_if_icmp(b, cond, agx_zero(), 1, AGX_ICOND_UEQ, true, else_blk);

   /* then does NOT write dst, passing pre-if dst through to after. */
   b->cursor = agx_after_block(then_blk);
   agx_mov_imm_to(b, tmp, 42);

   b->cursor = agx_after_block(else_blk);
   agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, else_blk);
   agx_mov_imm_to(b, dst, 0);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(after);
   agx_unit_test(b, dst);

   agx_opt_empty_else(ctx);

   EXPECT_EQ(count_op(ctx, AGX_OPCODE_ELSE_FCMP), 1u);
   EXPECT_EQ(list_length(&hdr->instructions), 1u);
}

TEST_F(OptEmptyElse, DoNotHoistOnPartialHalfRegisterClobber)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *hdr = agx_start_block(ctx);
   agx_block *then_blk = agx_test_block(ctx);
   agx_block *else_blk = agx_test_block(ctx);
   agx_block *after = agx_test_block(ctx);

   agx_block_add_successor(hdr, then_blk);
   agx_block_add_successor(hdr, else_blk);
   agx_block_add_successor(then_blk, after);
   agx_block_add_successor(else_blk, after);

   agx_index cond = agx_register(2, AGX_SIZE_32);
   agx_index dst32 = agx_register(4, AGX_SIZE_32);
   agx_index dst_lo = agx_register(4, AGX_SIZE_16);
   agx_index dst_hi = agx_register(5, AGX_SIZE_16);

   b->cursor = agx_after_block(hdr);
   agx_if_icmp(b, cond, agx_zero(), 1, AGX_ICOND_UEQ, true, else_blk);

   /* then only overwrites dst_lo; dst_hi is still live-in from before if! */
   b->cursor = agx_after_block(then_blk);
   agx_mov_imm_to(b, dst_lo, 1);

   b->cursor = agx_after_block(else_blk);
   agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, else_blk);
   agx_mov_imm_to(b, dst32, 0);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(after);
   agx_unit_test(b, dst_hi);

   agx_opt_empty_else(ctx);

   EXPECT_EQ(count_op(ctx, AGX_OPCODE_ELSE_FCMP), 1u);
   EXPECT_EQ(list_length(&hdr->instructions), 1u);
}

TEST_F(OptEmptyElse, DoNotHoistWhenIfReadsDestination)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *hdr = agx_start_block(ctx);
   agx_block *then_blk = agx_test_block(ctx);
   agx_block *else_blk = agx_test_block(ctx);
   agx_block *after = agx_test_block(ctx);

   agx_block_add_successor(hdr, then_blk);
   agx_block_add_successor(hdr, else_blk);
   agx_block_add_successor(then_blk, after);
   agx_block_add_successor(else_blk, after);

   agx_index cond = agx_register(4, AGX_SIZE_32);

   b->cursor = agx_after_block(hdr);
   agx_if_icmp(b, cond, agx_zero(), 1, AGX_ICOND_UEQ, true, else_blk);

   b->cursor = agx_after_block(then_blk);
   agx_mov_imm_to(b, cond, 1);

   b->cursor = agx_after_block(else_blk);
   agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, else_blk);
   agx_mov_imm_to(b, cond, 0);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(after);
   agx_unit_test(b, cond);

   agx_opt_empty_else(ctx);

   EXPECT_EQ(count_op(ctx, AGX_OPCODE_ELSE_FCMP), 1u);
   EXPECT_EQ(list_length(&hdr->instructions), 1u);
}

TEST_F(OptEmptyElse, NestedIfBothArmsOverwriteHoistsSafely)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *outer_hdr = agx_start_block(ctx);
   agx_block *inner_hdr = agx_test_block(ctx);
   agx_block *inner_then = agx_test_block(ctx);
   agx_block *inner_else = agx_test_block(ctx);
   agx_block *inner_after = agx_test_block(ctx);
   agx_block *outer_else = agx_test_block(ctx);
   agx_block *outer_after = agx_test_block(ctx);

   agx_block_add_successor(outer_hdr, inner_hdr);
   agx_block_add_successor(outer_hdr, outer_else);
   agx_block_add_successor(inner_hdr, inner_then);
   agx_block_add_successor(inner_hdr, inner_else);
   agx_block_add_successor(inner_then, inner_after);
   agx_block_add_successor(inner_else, inner_after);
   agx_block_add_successor(inner_after, outer_after);
   agx_block_add_successor(outer_else, outer_after);

   agx_index c1 = agx_register(2, AGX_SIZE_32);
   agx_index c2 = agx_register(4, AGX_SIZE_32);
   agx_index dst = agx_register(6, AGX_SIZE_32);

   b->cursor = agx_after_block(outer_hdr);
   agx_if_icmp(b, c1, agx_zero(), 1, AGX_ICOND_UEQ, true, outer_else);

   b->cursor = agx_after_block(inner_hdr);
   agx_if_icmp(b, c2, agx_zero(), 1, AGX_ICOND_UEQ, true, inner_else);

   b->cursor = agx_after_block(inner_then);
   agx_mov_imm_to(b, dst, 1);

   b->cursor = agx_after_block(inner_else);
   agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, inner_else);
   agx_mov_imm_to(b, dst, 2);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(outer_else);
   agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, outer_else);
   agx_mov_imm_to(b, dst, 3);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(outer_after);
   agx_unit_test(b, dst);

   agx_opt_empty_else(ctx);

   /* Both inner and outer else blocks are hoisted and eliminated. */
   EXPECT_EQ(count_op(ctx, AGX_OPCODE_ELSE_FCMP), 0u);
   EXPECT_EQ(list_length(&outer_hdr->instructions), 2u);
   EXPECT_EQ(list_length(&inner_hdr->instructions), 2u);
}

TEST_F(OptEmptyElse, NestedIfPartialOverwriteBlocksOuterHoist)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *outer_hdr = agx_start_block(ctx);
   agx_block *inner_hdr = agx_test_block(ctx);
   agx_block *inner_then = agx_test_block(ctx);
   agx_block *inner_else = agx_test_block(ctx);
   agx_block *inner_after = agx_test_block(ctx);
   agx_block *outer_else = agx_test_block(ctx);
   agx_block *outer_after = agx_test_block(ctx);

   agx_block_add_successor(outer_hdr, inner_hdr);
   agx_block_add_successor(outer_hdr, outer_else);
   agx_block_add_successor(inner_hdr, inner_then);
   agx_block_add_successor(inner_hdr, inner_else);
   agx_block_add_successor(inner_then, inner_after);
   agx_block_add_successor(inner_else, inner_after);
   agx_block_add_successor(inner_after, outer_after);
   agx_block_add_successor(outer_else, outer_after);

   agx_index c1 = agx_register(2, AGX_SIZE_32);
   agx_index c2 = agx_register(4, AGX_SIZE_32);
   agx_index dst = agx_register(6, AGX_SIZE_32);

   b->cursor = agx_after_block(outer_hdr);
   agx_if_icmp(b, c1, agx_zero(), 1, AGX_ICOND_UEQ, true, outer_else);

   b->cursor = agx_after_block(inner_hdr);
   agx_if_icmp(b, c2, agx_zero(), 1, AGX_ICOND_UEQ, true, inner_else);

   b->cursor = agx_after_block(inner_then);
   agx_mov_imm_to(b, dst, 1);

   /* inner_else does NOT overwrite dst, so dst is live-in to inner_hdr! */
   b->cursor = agx_after_block(inner_else);
   agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, inner_else);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(outer_else);
   agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, outer_else);
   agx_mov_imm_to(b, dst, 3);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(outer_after);
   agx_unit_test(b, dst);

   agx_opt_empty_else(ctx);

   /* inner_else was empty and removed, but outer_else MUST NOT be hoisted! */
   EXPECT_EQ(count_op(ctx, AGX_OPCODE_ELSE_FCMP), 1u);
   EXPECT_EQ(list_length(&outer_hdr->instructions), 1u);
   EXPECT_EQ(list_length(&outer_else->instructions), 3u);
}
