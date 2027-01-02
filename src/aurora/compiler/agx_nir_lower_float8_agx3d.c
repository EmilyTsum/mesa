/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx3_fltnorm_core.h"
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

/*
 * Native AGX3D (G18G) FP8 lowering using hardware `unpackhfp8` and `packhfp8`:
 *
 *  - `unpackhfp8` decodes 1 or 2 packed FP8 bytes (OCP E4M3FN or E5M2) from a
 *    16-bit half-register directly into 1 or 2 FP32 or BF16 values.
 *    Resolving packed half sources and emitting a 2-lane `unpack_hfp8_agx`
 *    lets NIR CSE merge paired low/high byte unpacks into a single 10-byte
 *    instruction; scalar single-byte unpacks keep 1-lane emission.
 *
 *  - `packhfp8` encodes 1 or 2 FP16, FP32, or BF16 values directly into 1 or 2
 *    packed FP8 bytes in a 16-bit half-register (exact RTNE, non-sat or satfn).
 *    Paired byte packs (`pack_32_4x8`, `pack_32_4x8_split`, or `lo | hi << 8`)
 *    fuse into a single 2-lane 12-byte `packhfp8`.
 *
 *  - 16x16 `cmat_muladd_agx` operands widened from FP8 to FP16 are upgraded to
 *    BF16 directly via `unpackhfp8` (every E4M3FN and E5M2 value is exact in
 *    BF16, and 16x16 GEMM natively supports BF16 and mixed BF16/FP16 inputs).
 *
 * Non-FTZ `f2f16(e5m22f(x))` is left for `agx_nir_lower_float8()` where a
 * single `shl 8` is cheaper than `unpackhfp8` + `f2f16`.
 */

static void
chase_scalar_def(nir_def **def_io, unsigned *comp_io)
{
   nir_def *def = *def_io;
   unsigned comp = *comp_io;

   for (unsigned depth = 0; depth < 8; ++depth) {
      nir_alu_instr *alu = nir_def_as_alu_or_null(def);
      if (!alu)
         break;
      if (alu->op == nir_op_mov) {
         comp = alu->src[0].swizzle[comp];
         def = alu->src[0].src.ssa;
         continue;
      }
      if (nir_op_is_vec(alu->op) && comp < nir_op_infos[alu->op].num_inputs) {
         unsigned next_comp = alu->src[comp].swizzle[0];
         def = alu->src[comp].src.ssa;
         comp = next_comp;
         continue;
      }
      break;
   }

   *def_io = def;
   *comp_io = comp;
}

static bool
resolve_fp8_unpack_src(nir_def *def, unsigned comp,
                       enum agx3_hfp8_format *fmt_out,
                       nir_def **fp8_def_out, unsigned *fp8_comp_out)
{
   chase_scalar_def(&def, &comp);
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   if (!alu)
      return false;

   if (alu->op == nir_op_e4m3fn2f)
      *fmt_out = AGX3_HFP8_E4M3FN;
   else if (alu->op == nir_op_e5m22f)
      *fmt_out = AGX3_HFP8_E5M2;
   else
      return false;

   *fp8_def_out = alu->src[0].src.ssa;
   *fp8_comp_out = alu->src[0].swizzle[comp];
   return true;
}

static bool
resolve_f16_fp8_unpack_src(nir_def *def, unsigned comp, bool ftz16,
                           enum agx3_hfp8_format *fmt_out,
                           nir_def **fp8_def_out, unsigned *fp8_comp_out)
{
   chase_scalar_def(&def, &comp);
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   if (!alu || (alu->op != nir_op_f2f16 && alu->op != nir_op_f2f16_rtne &&
                alu->op != nir_op_f2f16_rtz))
      return false;

   if (!resolve_fp8_unpack_src(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                               fmt_out, fp8_def_out, fp8_comp_out))
      return false;

   /* Under DenormFlushToZero(16), E5M2 subnormals (2^-16..3*2^-16) flush to
    * signed zero in f16, whereas BF16 preserves them as normals. E4M3FN
    * subnormals (>= 2^-9) are normal in both FP16 and BF16. */
   if (ftz16 && *fmt_out == AGX3_HFP8_E5M2)
      return false;

   return true;
}

static bool
resolve_packed_fp8_half(nir_builder *b, nir_def *def, unsigned comp,
                        nir_def **half_out, bool *hi_byte_out)
{
   chase_scalar_def(&def, &comp);
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   if (!alu)
      return false;

   if (alu->op == nir_op_unpack_32_4x8 && comp < 4) {
      nir_def *w =
         nir_channel(b, alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      *half_out = comp < 2 ? nir_unpack_32_2x16_split_x(b, w)
                           : nir_unpack_32_2x16_split_y(b, w);
      *hi_byte_out = (comp & 1) != 0;
      return true;
   }

   if (alu->op != nir_op_u2u8 && alu->op != nir_op_i2i8)
      return false;

   nir_def *sdef = alu->src[0].src.ssa;
   unsigned scomp = alu->src[0].swizzle[comp];
   if (sdef->bit_size != 16 && sdef->bit_size != 32)
      return false;

   chase_scalar_def(&sdef, &scomp);
   nir_alu_instr *salu = nir_def_as_alu_or_null(sdef);
   /* Strip redundant low-byte masking (e.g. `u2u8(x & 0xff)`), since `u2u8`
    * already discards upper bits. */
   if (salu && salu->op == nir_op_iand) {
      for (unsigned s = 0; s < 2; ++s) {
         if (nir_src_is_const(salu->src[s].src) &&
             (nir_src_comp_as_uint(salu->src[s].src,
                                   salu->src[s].swizzle[scomp]) & 0xffu) ==
                0xffu) {
            sdef = salu->src[1 - s].src.ssa;
            scomp = salu->src[1 - s].swizzle[scomp];
            chase_scalar_def(&sdef, &scomp);
            salu = nir_def_as_alu_or_null(sdef);
            break;
         }
      }
   }

   if (sdef->bit_size == 16) {
      if (salu && (salu->op == nir_op_ushr || salu->op == nir_op_ishr) &&
          nir_src_is_const(salu->src[1].src)) {
         uint64_t sh =
            nir_src_comp_as_uint(salu->src[1].src,
                                 salu->src[1].swizzle[scomp]) & 15u;
         if (sh == 8) {
            *half_out = nir_channel(b, salu->src[0].src.ssa,
                                    salu->src[0].swizzle[scomp]);
            *hi_byte_out = true;
            return true;
         }
      }
      if (salu &&
          (salu->op == nir_op_extract_u8 || salu->op == nir_op_extract_i8) &&
          nir_src_is_const(salu->src[1].src)) {
         uint64_t idx = nir_src_comp_as_uint(salu->src[1].src,
                                             salu->src[1].swizzle[scomp]);
         if (idx <= 1) {
            *half_out = nir_channel(b, salu->src[0].src.ssa,
                                    salu->src[0].swizzle[scomp]);
            *hi_byte_out = idx == 1;
            return true;
         }
      }
      if (salu &&
          (salu->op == nir_op_ubitfield_extract ||
           salu->op == nir_op_ibitfield_extract) &&
          nir_src_is_const(salu->src[1].src) &&
          nir_src_is_const(salu->src[2].src)) {
         uint64_t off = nir_src_comp_as_uint(salu->src[1].src,
                                             salu->src[1].swizzle[scomp]);
         uint64_t bits = nir_src_comp_as_uint(salu->src[2].src,
                                              salu->src[2].swizzle[scomp]);
         if ((off == 0 || off == 8) && bits >= 8) {
            *half_out = nir_channel(b, salu->src[0].src.ssa,
                                    salu->src[0].swizzle[scomp]);
            *hi_byte_out = off == 8;
            return true;
         }
      }
      if (salu && (salu->op == nir_op_u2u16 || salu->op == nir_op_i2i16) &&
          salu->src[0].src.ssa->bit_size == 8)
         return false;

      *half_out = nir_channel(b, sdef, scomp);
      *hi_byte_out = false;
      return true;
   }

   if (salu && (salu->op == nir_op_ushr || salu->op == nir_op_ishr) &&
       nir_src_is_const(salu->src[1].src)) {
      uint64_t sh =
         nir_src_comp_as_uint(salu->src[1].src,
                              salu->src[1].swizzle[scomp]) & 31u;
      if (sh == 8 || sh == 16 || sh == 24) {
         nir_def *w =
            nir_channel(b, salu->src[0].src.ssa, salu->src[0].swizzle[scomp]);
         *half_out = sh < 16 ? nir_unpack_32_2x16_split_x(b, w)
                             : nir_unpack_32_2x16_split_y(b, w);
         *hi_byte_out = (sh == 8 || sh == 24);
         return true;
      }
   }
   if (salu &&
       (salu->op == nir_op_extract_u8 || salu->op == nir_op_extract_i8) &&
       nir_src_is_const(salu->src[1].src)) {
      uint64_t idx =
         nir_src_comp_as_uint(salu->src[1].src, salu->src[1].swizzle[scomp]);
      if (idx <= 3) {
         nir_def *w =
            nir_channel(b, salu->src[0].src.ssa, salu->src[0].swizzle[scomp]);
         *half_out = idx < 2 ? nir_unpack_32_2x16_split_x(b, w)
                             : nir_unpack_32_2x16_split_y(b, w);
         *hi_byte_out = (idx & 1) != 0;
         return true;
      }
   }
   if (salu &&
       (salu->op == nir_op_ubitfield_extract ||
        salu->op == nir_op_ibitfield_extract) &&
       nir_src_is_const(salu->src[1].src) &&
       nir_src_is_const(salu->src[2].src)) {
      uint64_t off =
         nir_src_comp_as_uint(salu->src[1].src, salu->src[1].swizzle[scomp]);
      uint64_t bits =
         nir_src_comp_as_uint(salu->src[2].src, salu->src[2].swizzle[scomp]);
      if ((off == 0 || off == 8 || off == 16 || off == 24) && bits >= 8) {
         nir_def *w =
            nir_channel(b, salu->src[0].src.ssa, salu->src[0].swizzle[scomp]);
         *half_out = off < 16 ? nir_unpack_32_2x16_split_x(b, w)
                              : nir_unpack_32_2x16_split_y(b, w);
         *hi_byte_out = (off == 8 || off == 24);
         return true;
      }
   }
   if (salu && (salu->op == nir_op_u2u32 || salu->op == nir_op_i2i32) &&
       salu->src[0].src.ssa->bit_size == 8)
      return false;

   nir_def *w = nir_channel(b, sdef, scomp);
   *half_out = nir_unpack_32_2x16_split_x(b, w);
   *hi_byte_out = false;
   return true;
}

static nir_def *
emit_unpack_fp8_scalar(nir_builder *b, nir_def *fp8_def, unsigned fp8_comp,
                       enum agx3_hfp8_format fmt, unsigned dest_bit_size)
{
   nir_def *half = NULL;
   bool hi_byte = false;
   if (resolve_packed_fp8_half(b, fp8_def, fp8_comp, &half, &hi_byte)) {
      nir_def *pair =
         nir_unpack_hfp8_agx(b, 2, dest_bit_size, half, .base = (int)fmt);
      return nir_channel(b, pair, hi_byte ? 1 : 0);
   }

   nir_def *h = nir_u2u16(b, nir_channel(b, fp8_def, fp8_comp));
   return nir_unpack_hfp8_agx(b, 1, dest_bit_size, h, .base = (int)fmt);
}

static bool
upgrade_cmat_fp8_operands_to_bf16(nir_builder *b, nir_intrinsic_instr *intr,
                                  void *data)
{
   if (intr->intrinsic != nir_intrinsic_cmat_muladd_agx ||
       intr->def.num_components != 8)
      return false;

   const bool ftz16 = *(const bool *)data;
   bool progress = false;

   for (unsigned idx = 0; idx < 2; ++idx) {
      const nir_alu_type src_type =
         idx == 0 ? nir_intrinsic_src_type(intr)
                  : nir_intrinsic_src_type2(intr);
      nir_def *opnd = intr->src[idx].ssa;
      if (src_type != nir_type_float16 || opnd->num_components != 8 ||
          opnd->bit_size != 16)
         continue;

      enum agx3_hfp8_format fmts[8];
      nir_def *fp8_defs[8];
      unsigned fp8_comps[8];
      bool all_fp8 = true;
      for (unsigned c = 0; c < 8; ++c) {
         if (!resolve_f16_fp8_unpack_src(opnd, c, ftz16, &fmts[c],
                                         &fp8_defs[c], &fp8_comps[c])) {
            all_fp8 = false;
            break;
         }
      }
      if (!all_fp8)
         continue;

      b->cursor = nir_before_instr(&intr->instr);
      nir_def *bf16_lanes[8];
      for (unsigned c = 0; c < 8; ++c) {
         bf16_lanes[c] =
            emit_unpack_fp8_scalar(b, fp8_defs[c], fp8_comps[c], fmts[c], 16);
      }
      nir_src_rewrite(&intr->src[idx], nir_vec(b, bf16_lanes, 8));
      if (idx == 0)
         nir_intrinsic_set_src_type(intr, nir_type_uint16);
      else
         nir_intrinsic_set_src_type2(intr, nir_type_uint16);
      progress = true;
   }

   return progress;
}

static bool
is_fp8_to_bf16_op(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_f2bf || alu->src[0].src.ssa->bit_size != 32)
      return false;

   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      enum agx3_hfp8_format fmt = AGX3_HFP8_E4M3FN;
      nir_def *fp8_def = NULL;
      unsigned fp8_comp = 0;
      if (!resolve_fp8_unpack_src(alu->src[0].src.ssa, alu->src[0].swizzle[c],
                                  &fmt, &fp8_def, &fp8_comp))
         return false;
   }
   return true;
}

static nir_def *
lower_fp8_to_bf16_op(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   unsigned n = alu->def.num_components;
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned c = 0; c < n; ++c) {
      enum agx3_hfp8_format fmt = AGX3_HFP8_E4M3FN;
      nir_def *fp8_def = NULL;
      unsigned fp8_comp = 0;
      bool ok = resolve_fp8_unpack_src(alu->src[0].src.ssa,
                                       alu->src[0].swizzle[c], &fmt,
                                       &fp8_def, &fp8_comp);
      assert(ok);
      (void)ok;
      comps[c] = emit_unpack_fp8_scalar(b, fp8_def, fp8_comp, fmt, 16);
   }

   return nir_vec(b, comps, n);
}

static bool
all_uses_are_f2f16(const nir_def *def)
{
   bool any = false;
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;
      const nir_instr *parent = nir_src_use_instr(use);
      if (parent->type != nir_instr_type_alu)
         return false;
      const nir_alu_instr *alu = nir_instr_as_alu(parent);
      if (alu->op != nir_op_f2f16 && alu->op != nir_op_f2f16_rtne &&
          alu->op != nir_op_f2f16_rtz)
         return false;
      any = true;
   }
   return any;
}

static bool
is_fp8_unpack_op(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op == nir_op_e4m3fn2f)
      return true;

   if (alu->op == nir_op_e5m22f) {
      const bool ftz16 = *(const bool *)data;
      /* Without FTZ16, `agx_nir_lower_float8()` turns `f2f16(e5m22f(x))`
       * into a single `shl 8`, cheaper than `unpackhfp8` + `f2f16`. */
      if (!ftz16 && all_uses_are_f2f16(&alu->def))
         return false;
      return true;
   }

   return false;
}

static nir_def *
lower_fp8_unpack_op(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   const enum agx3_hfp8_format fmt =
      alu->op == nir_op_e4m3fn2f ? AGX3_HFP8_E4M3FN : AGX3_HFP8_E5M2;
   unsigned n = alu->def.num_components;
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned c = 0; c < n; ++c) {
      comps[c] = emit_unpack_fp8_scalar(b, alu->src[0].src.ssa,
                                        alu->src[0].swizzle[c], fmt, 32);
   }

   return nir_vec(b, comps, n);
}

static bool
is_fp8_pack_op(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   switch (nir_instr_as_alu(instr)->op) {
   case nir_op_f2e4m3fn:
   case nir_op_f2e4m3fn_sat:
   case nir_op_f2e4m3fn_satfn:
   case nir_op_f2e5m2:
   case nir_op_f2e5m2_sat:
      return true;
   default:
      return false;
   }
}

static nir_def *
clamp_inf_to_max_normal(nir_builder *b, nir_def *x, bool is_e5m2)
{
   unsigned save = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_no_fast_math;

   nir_def *abs_x = nir_fabs(b, x);
   nir_def *res;
   if (x->bit_size == 16) {
      nir_def *is_inf = nir_feq(b, abs_x, nir_imm_intN_t(b, 0x7c00, 16));
      uint16_t max_bits = is_e5m2 ? 0x7bffu : 0x5f00u; /* 57344 / 448 in f16 */
      nir_def *signed_max =
         nir_ior_imm(b, nir_iand_imm(b, x, 0x8000u), max_bits);
      res = nir_bcsel(b, is_inf, signed_max, x);
   } else {
      nir_def *is_inf = nir_feq(b, abs_x, nir_imm_int(b, 0x7f800000u));
      uint32_t max_bits = is_e5m2 ? 0x47600000u : 0x43e00000u;
      nir_def *signed_max =
         nir_ior_imm(b, nir_iand_imm(b, x, 0x80000000u), max_bits);
      res = nir_bcsel(b, is_inf, signed_max, x);
   }

   b->fp_math_ctrl = save;
   return res;
}

static nir_def *
lower_fp8_pack_op(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   const bool ftz16 = *(const bool *)data;

   enum agx3_hfp8_format fmt;
   bool sat = false;
   bool sat_clamp_inf = false;
   switch (alu->op) {
   case nir_op_f2e4m3fn:
      fmt = AGX3_HFP8_E4M3FN;
      break;
   case nir_op_f2e4m3fn_satfn:
      fmt = AGX3_HFP8_E4M3FN;
      sat = true;
      break;
   case nir_op_f2e4m3fn_sat:
      fmt = AGX3_HFP8_E4M3FN;
      sat = true;
      sat_clamp_inf = true;
      break;
   case nir_op_f2e5m2:
      fmt = AGX3_HFP8_E5M2;
      break;
   case nir_op_f2e5m2_sat:
      fmt = AGX3_HFP8_E5M2;
      sat = true;
      sat_clamp_inf = true;
      break;
   default:
      UNREACHABLE("unexpected fp8 pack op");
   }

   unsigned n = alu->def.num_components;
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned c = 0; c < n; ++c) {
      nir_def *sdef = alu->src[0].src.ssa;
      unsigned scomp = alu->src[0].swizzle[c];
      chase_scalar_def(&sdef, &scomp);

      enum agx3_hfp8_pack_src_type src_type = AGX3_HFP8_SRC_F32;
      nir_def *val = NULL;

      nir_alu_instr *salu = nir_def_as_alu_or_null(sdef);
      if (salu && salu->op == nir_op_f2f32 &&
          salu->src[0].src.ssa->bit_size == 16 &&
          !(ftz16 && fmt == AGX3_HFP8_E5M2)) {
         src_type = AGX3_HFP8_SRC_F16;
         val = nir_channel(b, salu->src[0].src.ssa,
                           salu->src[0].swizzle[scomp]);
      } else if (salu && salu->op == nir_op_bf2f && !sat_clamp_inf) {
         src_type = AGX3_HFP8_SRC_BF16;
         val = nir_channel(b, salu->src[0].src.ssa,
                           salu->src[0].swizzle[scomp]);
      } else {
         val = nir_channel(b, sdef, scomp);
      }

      if (sat_clamp_inf)
         val = clamp_inf_to_max_normal(b, val, fmt == AGX3_HFP8_E5M2);

      nir_def *undef = nir_undef(b, 1, val->bit_size);
      nir_def *packed = nir_pack_hfp8_agx(
         b, val, undef,
         .base = (int)agx3_hfp8_pack_imm(fmt, src_type, false),
         .saturate = sat,
         .flags = 1);
      comps[c] = nir_u2u8(b, packed);
   }

   return nir_vec(b, comps, n);
}

static bool
match_single_pack_hfp8_byte(nir_def *def, unsigned comp,
                            nir_intrinsic_instr **pack_out)
{
   chase_scalar_def(&def, &comp);
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   if (!alu || alu->op != nir_op_u2u8)
      return false;

   nir_def *sdef = alu->src[0].src.ssa;
   unsigned scomp = alu->src[0].swizzle[comp];
   chase_scalar_def(&sdef, &scomp);
   nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(sdef);
   if (!intr || intr->intrinsic != nir_intrinsic_pack_hfp8_agx ||
       !(nir_intrinsic_flags(intr) & 1))
      return false;

   *pack_out = intr;
   return true;
}

static bool
match_single_pack_hfp8_uext(nir_def *def, unsigned comp,
                            nir_intrinsic_instr **pack_out)
{
   chase_scalar_def(&def, &comp);
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   if (!alu)
      return false;

   if (alu->op == nir_op_u2u16 || alu->op == nir_op_u2u32) {
      nir_def *sdef = alu->src[0].src.ssa;
      unsigned scomp = alu->src[0].swizzle[comp];
      if (sdef->bit_size == 8)
         return match_single_pack_hfp8_byte(sdef, scomp, pack_out);
      if (sdef->bit_size == 16) {
         chase_scalar_def(&sdef, &scomp);
         nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(sdef);
         if (intr && intr->intrinsic == nir_intrinsic_pack_hfp8_agx &&
             (nir_intrinsic_flags(intr) & 1)) {
            *pack_out = intr;
            return true;
         }
      }
   }

   if (alu->op == nir_op_iand && alu->def.bit_size >= 16) {
      for (unsigned s = 0; s < 2; ++s) {
         if (nir_src_is_const(alu->src[s].src) &&
             nir_src_comp_as_uint(alu->src[s].src,
                                  alu->src[s].swizzle[comp]) == 0xffu) {
            return match_single_pack_hfp8_uext(
               alu->src[1 - s].src.ssa, alu->src[1 - s].swizzle[comp],
               pack_out);
         }
      }
   }

   return false;
}

static bool
packs_can_pair(const nir_intrinsic_instr *p0, const nir_intrinsic_instr *p1)
{
   return nir_intrinsic_base(p0) == nir_intrinsic_base(p1) &&
          nir_intrinsic_saturate(p0) == nir_intrinsic_saturate(p1) &&
          p0->src[0].ssa->bit_size == p1->src[0].ssa->bit_size;
}

static nir_def *
build_pack_pair_half(nir_builder *b, nir_def *b0, unsigned c0,
                     nir_def *b1, unsigned c1, bool *paired_out)
{
   nir_intrinsic_instr *p0 = NULL, *p1 = NULL;
   if (match_single_pack_hfp8_byte(b0, c0, &p0) &&
       match_single_pack_hfp8_byte(b1, c1, &p1) &&
       packs_can_pair(p0, p1)) {
      *paired_out = true;
      return nir_pack_hfp8_agx(b, p0->src[0].ssa, p1->src[0].ssa,
                               .base = nir_intrinsic_base(p0),
                               .saturate = nir_intrinsic_saturate(p0),
                               .flags = 0);
   }

   nir_def *lo = nir_u2u16(b, nir_channel(b, b0, c0));
   nir_def *hi = nir_ishl_imm(b, nir_u2u16(b, nir_channel(b, b1, c1)), 8);
   return nir_ior(b, lo, hi);
}

static bool
fuse_pack_hfp8_pairs(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op == nir_op_pack_32_4x8) {
      nir_intrinsic_instr *p0 = NULL, *p1 = NULL, *p2 = NULL, *p3 = NULL;
      bool pair_lo =
         match_single_pack_hfp8_byte(alu->src[0].src.ssa,
                                     alu->src[0].swizzle[0], &p0) &&
         match_single_pack_hfp8_byte(alu->src[0].src.ssa,
                                     alu->src[0].swizzle[1], &p1) &&
         packs_can_pair(p0, p1);
      bool pair_hi =
         match_single_pack_hfp8_byte(alu->src[0].src.ssa,
                                     alu->src[0].swizzle[2], &p2) &&
         match_single_pack_hfp8_byte(alu->src[0].src.ssa,
                                     alu->src[0].swizzle[3], &p3) &&
         packs_can_pair(p2, p3);
      if (!pair_lo && !pair_hi)
         return false;

      b->cursor = nir_before_instr(&alu->instr);
      bool dummy = false;
      nir_def *h0 = build_pack_pair_half(
         b, alu->src[0].src.ssa, alu->src[0].swizzle[0],
         alu->src[0].src.ssa, alu->src[0].swizzle[1], &dummy);
      nir_def *h1 = build_pack_pair_half(
         b, alu->src[0].src.ssa, alu->src[0].swizzle[2],
         alu->src[0].src.ssa, alu->src[0].swizzle[3], &dummy);
      nir_def_replace(&alu->def, nir_pack_32_2x16_split(b, h0, h1));
      return true;
   }

   if (alu->op == nir_op_pack_32_4x8_split && alu->def.num_components == 1) {
      nir_intrinsic_instr *p0 = NULL, *p1 = NULL, *p2 = NULL, *p3 = NULL;
      bool pair_lo =
         match_single_pack_hfp8_byte(alu->src[0].src.ssa,
                                     alu->src[0].swizzle[0], &p0) &&
         match_single_pack_hfp8_byte(alu->src[1].src.ssa,
                                     alu->src[1].swizzle[0], &p1) &&
         packs_can_pair(p0, p1);
      bool pair_hi =
         match_single_pack_hfp8_byte(alu->src[2].src.ssa,
                                     alu->src[2].swizzle[0], &p2) &&
         match_single_pack_hfp8_byte(alu->src[3].src.ssa,
                                     alu->src[3].swizzle[0], &p3) &&
         packs_can_pair(p2, p3);
      if (!pair_lo && !pair_hi)
         return false;

      b->cursor = nir_before_instr(&alu->instr);
      bool dummy = false;
      nir_def *h0 = build_pack_pair_half(
         b, alu->src[0].src.ssa, alu->src[0].swizzle[0],
         alu->src[1].src.ssa, alu->src[1].swizzle[0], &dummy);
      nir_def *h1 = build_pack_pair_half(
         b, alu->src[2].src.ssa, alu->src[2].swizzle[0],
         alu->src[3].src.ssa, alu->src[3].swizzle[0], &dummy);
      nir_def_replace(&alu->def, nir_pack_32_2x16_split(b, h0, h1));
      return true;
   }

   if (alu->op == nir_op_ior &&
       (alu->def.bit_size == 16 || alu->def.bit_size == 32) &&
       alu->def.num_components == 1) {
      for (unsigned s = 0; s < 2; ++s) {
         nir_def *hi_def = alu->src[s].src.ssa;
         unsigned hi_comp = alu->src[s].swizzle[0];
         chase_scalar_def(&hi_def, &hi_comp);
         nir_alu_instr *shl = nir_def_as_alu_or_null(hi_def);
         if (!shl || shl->op != nir_op_ishl ||
             !nir_src_is_const(shl->src[1].src))
            continue;

         const uint64_t sh = nir_src_comp_as_uint(shl->src[1].src,
                                                  shl->src[1].swizzle[hi_comp]);
         if (sh == 8u) {
            nir_intrinsic_instr *p0 = NULL, *p1 = NULL;
            if (!match_single_pack_hfp8_uext(alu->src[1 - s].src.ssa,
                                             alu->src[1 - s].swizzle[0], &p0) ||
                !match_single_pack_hfp8_uext(shl->src[0].src.ssa,
                                             shl->src[0].swizzle[hi_comp],
                                             &p1) ||
                !packs_can_pair(p0, p1))
               continue;

            b->cursor = nir_before_instr(&alu->instr);
            nir_def *packed = nir_pack_hfp8_agx(
               b, p0->src[0].ssa, p1->src[0].ssa,
               .base = nir_intrinsic_base(p0),
               .saturate = nir_intrinsic_saturate(p0),
               .flags = 0);
            if (alu->def.bit_size == 32)
               packed = nir_u2u32(b, packed);
            nir_def_replace(&alu->def, packed);
            return true;
         }

         if (sh == 24u && alu->def.bit_size == 32) {
            nir_def *other_def = alu->src[1 - s].src.ssa;
            unsigned other_comp = alu->src[1 - s].swizzle[0];
            chase_scalar_def(&other_def, &other_comp);
            nir_alu_instr *other_alu = nir_def_as_alu_or_null(other_def);
            if (!other_alu)
               continue;

            if (other_alu->op == nir_op_pack_32_2x16_split) {
               nir_intrinsic_instr *p2 = NULL, *p3 = NULL;
               if (!match_single_pack_hfp8_uext(
                      other_alu->src[1].src.ssa,
                      other_alu->src[1].swizzle[other_comp], &p2) ||
                   !match_single_pack_hfp8_uext(shl->src[0].src.ssa,
                                                shl->src[0].swizzle[hi_comp],
                                                &p3) ||
                   !packs_can_pair(p2, p3))
                  continue;

               b->cursor = nir_before_instr(&alu->instr);
               nir_def *lo_half = nir_channel(
                  b, other_alu->src[0].src.ssa,
                  other_alu->src[0].swizzle[other_comp]);
               nir_def *hi_half = nir_pack_hfp8_agx(
                  b, p2->src[0].ssa, p3->src[0].ssa,
                  .base = nir_intrinsic_base(p2),
                  .saturate = nir_intrinsic_saturate(p2),
                  .flags = 0);
               nir_def_replace(&alu->def,
                               nir_pack_32_2x16_split(b, lo_half, hi_half));
               return true;
            }

            if (other_alu->op == nir_op_ishl &&
                nir_src_is_const(other_alu->src[1].src) &&
                nir_src_comp_as_uint(other_alu->src[1].src,
                                     other_alu->src[1].swizzle[other_comp]) ==
                   16u) {
               nir_intrinsic_instr *p2 = NULL, *p3 = NULL;
               if (!match_single_pack_hfp8_uext(
                      other_alu->src[0].src.ssa,
                      other_alu->src[0].swizzle[other_comp], &p2) ||
                   !match_single_pack_hfp8_uext(shl->src[0].src.ssa,
                                                shl->src[0].swizzle[hi_comp],
                                                &p3) ||
                   !packs_can_pair(p2, p3))
                  continue;

               b->cursor = nir_before_instr(&alu->instr);
               nir_def *hi_half = nir_pack_hfp8_agx(
                  b, p2->src[0].ssa, p3->src[0].ssa,
                  .base = nir_intrinsic_base(p2),
                  .saturate = nir_intrinsic_saturate(p2),
                  .flags = 0);
               nir_def_replace(&alu->def,
                               nir_ishl_imm(b, nir_u2u32(b, hi_half), 16));
               return true;
            }
         }
      }
   }

   return false;
}

bool
agx_nir_fuse_pack_hfp8_agx3d(nir_shader *shader)
{
   return nir_shader_alu_pass(shader, fuse_pack_hfp8_pairs,
                              nir_metadata_control_flow, NULL);
}

bool
agx_nir_lower_float8_agx3d(nir_shader *shader)
{
   bool ftz16 = nir_is_denorm_flush_to_zero(
      shader->info.float_controls_execution_mode, 16);
   bool progress = false;

   progress |= nir_shader_intrinsics_pass(
      shader, upgrade_cmat_fp8_operands_to_bf16, nir_metadata_control_flow,
      &ftz16);

   progress |= nir_shader_lower_instructions(shader, is_fp8_to_bf16_op,
                                             lower_fp8_to_bf16_op, NULL);

   if (progress)
      nir_opt_dce(shader);

   progress |= nir_shader_lower_instructions(shader, is_fp8_unpack_op,
                                             lower_fp8_unpack_op, &ftz16);

   bool packed = nir_shader_lower_instructions(shader, is_fp8_pack_op,
                                               lower_fp8_pack_op, &ftz16);
   if (packed) {
      agx_nir_fuse_pack_hfp8_agx3d(shader);
      progress = true;
   }

   return progress;
}
