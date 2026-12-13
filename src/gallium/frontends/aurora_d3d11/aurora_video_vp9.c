/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Clean-room VP9 compressed-header boolean decoder, probability table packer,
 * and backward probability adaptation (VP9 Bitstream Specification Sections
 * 6.1.2, 6.3, 8.4, 9.2, 9.3) for Apple AVD (T8142 / Rev 4).
 */
#include "aurora_video_vp9.h"

#include <string.h>

#include "amd/common/ac_vcn_vp9_default.h"

/* Normative VP9 keyframe/intra-only UV mode probabilities (VP9 Spec 10.6). */
static const uint8_t aurora_vp9_kf_uv_mode_probs[10][9] = {
   { 144,  11,  54, 157, 195, 130,  46,  58, 108 },
   { 118,  15, 123, 148, 131, 101,  44,  93, 131 },
   { 113,  12,  23, 188, 226, 142,  26,  32, 125 },
   { 120,  11,  50, 123, 163, 135,  64,  77, 103 },
   { 113,   9,  36, 155, 111, 157,  32,  44, 161 },
   { 116,   9,  55, 176,  76,  96,  37,  61, 149 },
   { 115,   9,  28, 141, 161, 167,  21,  25, 193 },
   { 120,  12,  32, 145, 195, 142,  32,  38,  86 },
   { 116,  12,  64, 120, 140, 125,  49, 115, 121 },
   { 102,  19,  66, 162, 182, 122,  35,  59, 128 },
};

/* Normative VP9 keyframe/intra-only partition probabilities (VP9 Spec 10.6). */
static const uint8_t aurora_vp9_kf_partition_probs[16][3] = {
   { 158,  97,  94 }, {  93,  24,  99 }, {  85, 119,  44 }, {  62,  59,  67 },
   { 149,  53,  53 }, {  94,  20,  48 }, {  83,  53,  24 }, {  52,  18,  18 },
   { 150,  40,  39 }, {  78,  12,  26 }, {  67,  33,  11 }, {  24,   7,   5 },
   { 174,  35,  49 }, {  68,  11,  27 }, {  57,  15,   9 }, {  12,   3,   3 },
};

/* Normative VP9 binary syntax trees (VP9 Spec 9.3.1). */
static const int8_t vp9_tree_2[2] = { -0, -1 };
static const int8_t vp9_tree_3[4] = { -0, 2, -1, -2 };
static const int8_t vp9_tree_4[6] = { -0, 2, -1, 4, -2, -3 };
static const int8_t vp9_tree_inter_mode[6] = { -2, 2, -0, 4, -1, -3 };
static const int8_t vp9_tree_intra_mode[18] = {
   -0,  2, -9,  4, -1,  6,  8, 12, -2, 10,
   -4, -5, -3, 14, -8, 16, -6, -7,
};
static const int8_t vp9_tree_mv_class[20] = {
   -0,  2, -1,  4,  6,  8, -2, -3, 10, 12,
   -4, -5, -6, 14, 16, 18, -7, -8, -9, -10,
};

/* =========================================================================
 * Default Context Initialization
 * ========================================================================= */
static void
vp9_reset_ctx_defaults(struct aurora_vp9_frame_ctx *ctx)
{
   memset(ctx, 0, sizeof(*ctx));
   memcpy(ctx->tx8, default_tx_probs_8x8, sizeof(ctx->tx8));
   memcpy(ctx->tx16, default_tx_probs_16x16, sizeof(ctx->tx16));
   memcpy(ctx->tx32, default_tx_probs_32x32, sizeof(ctx->tx32));

   memcpy(ctx->coef[0], default_coef_probs_4x4, sizeof(default_coef_probs_4x4));
   memcpy(ctx->coef[1], default_coef_probs_8x8, sizeof(default_coef_probs_8x8));
   memcpy(ctx->coef[2], default_coef_probs_16x16, sizeof(default_coef_probs_16x16));
   memcpy(ctx->coef[3], default_coef_probs_32x32, sizeof(default_coef_probs_32x32));

   memcpy(ctx->skip, default_skip_probs, sizeof(ctx->skip));
   memcpy(ctx->inter_mode, default_inter_mode_probs, sizeof(ctx->inter_mode));
   memcpy(ctx->interp_filter, default_switchable_interp_prob, sizeof(ctx->interp_filter));
   memcpy(ctx->is_inter, default_intra_inter_p, sizeof(ctx->is_inter));
   memcpy(ctx->comp_mode, default_comp_inter_p, sizeof(ctx->comp_mode));
   memcpy(ctx->single_ref, default_single_ref_p, sizeof(ctx->single_ref));
   memcpy(ctx->comp_ref, default_comp_ref_p, sizeof(ctx->comp_ref));
   memcpy(ctx->y_mode, default_if_y_probs, sizeof(ctx->y_mode));
   memcpy(ctx->uv_mode, default_if_uv_probs, sizeof(ctx->uv_mode));
   memcpy(ctx->partition, default_partition_probs, sizeof(ctx->partition));

   memcpy(ctx->mv_joint, default_nmv_joints, sizeof(ctx->mv_joint));
   for (int i = 0; i < 2; ++i) {
      const uint8_t *c = default_nmv_components[i];
      ctx->mv_sign[i] = c[0];
      memcpy(ctx->mv_classes[i], &c[1], 10);
      ctx->mv_class0_bit[i] = c[11];
      memcpy(ctx->mv_bits[i], &c[12], 10);
      memcpy(ctx->mv_class0_fr[i][0], &c[22], 3);
      memcpy(ctx->mv_class0_fr[i][1], &c[25], 3);
      memcpy(ctx->mv_fr[i], &c[28], 3);
      ctx->mv_class0_hp[i] = c[31];
      ctx->mv_hp[i] = c[32];
   }
}

void
aurora_vp9_init_state(struct aurora_vp9_state *st)
{
   memset(st, 0, sizeof(*st));
   for (int i = 0; i < 4; ++i)
      vp9_reset_ctx_defaults(&st->frame_ctx[i]);
   st->ctx_initialized = true;
}

/* =========================================================================
 * VP9 Boolean Entropy Decoder (VP9 Spec Section 9.2)
 * ========================================================================= */
struct vp9_bool_dec {
   const uint8_t *buf;
   size_t size;
   size_t bit_pos;
   uint32_t range;
   uint32_t value;
   bool overrun;
};

static uint32_t
vp9_bd_read_bool(struct vp9_bool_dec *bd, uint32_t prob)
{
   uint32_t split = 1u + (((bd->range - 1u) * prob) >> 8);
   uint32_t bit;

   if (bd->value < split) {
      bd->range = split;
      bit = 0u;
   } else {
      bd->range -= split;
      bd->value -= split;
      bit = 1u;
   }

   while (bd->range < 128u) {
      bd->range <<= 1;
      uint32_t next_bit = 0u;
      if (bd->bit_pos < bd->size * 8u) {
         next_bit = (bd->buf[bd->bit_pos >> 3] >> (7u - (bd->bit_pos & 7u))) & 1u;
      } else {
         bd->overrun = true;
      }
      bd->bit_pos++;
      bd->value = (bd->value << 1) | next_bit;
   }
   return bit;
}

static uint32_t
vp9_bd_read_literal(struct vp9_bool_dec *bd, int nbits)
{
   uint32_t v = 0u;
   for (int i = 0; i < nbits; ++i)
      v = (v << 1) | vp9_bd_read_bool(bd, 128u);
   return v;
}

static bool
vp9_bd_init(struct vp9_bool_dec *bd, const uint8_t *data, size_t size)
{
   memset(bd, 0, sizeof(*bd));
   if (!data || size == 0u)
      return false;
   bd->buf = data;
   bd->size = size;
   bd->range = 255u;
   bd->value = data[0];
   bd->bit_pos = 8u;
   /* VP9 Spec 9.2.1: mandatory leading 0 marker bit. */
   if (vp9_bd_read_bool(bd, 128u) != 0u)
      return false;
   return true;
}

/* VP9 Spec 6.3.4 / 6.3.5 / 6.3.6: differential probability update. */
static uint32_t
vp9_decode_term_subexp(struct vp9_bool_dec *bd)
{
   if (vp9_bd_read_literal(bd, 1) == 0u)
      return vp9_bd_read_literal(bd, 4);
   if (vp9_bd_read_literal(bd, 1) == 0u)
      return vp9_bd_read_literal(bd, 4) + 16u;
   if (vp9_bd_read_literal(bd, 1) == 0u)
      return vp9_bd_read_literal(bd, 5) + 32u;
   uint32_t v = vp9_bd_read_literal(bd, 7);
   if (v < 65u)
      return v + 64u;
   uint32_t bit = vp9_bd_read_literal(bd, 1);
   return (v << 1) - 1u + bit;
}

static uint32_t
vp9_inv_map_delta(uint32_t idx)
{
   /* VP9 Spec 6.3.5 inv_map_table[255]:
    *   [0..19]   = 7 + 13 * i  (7, 20, 33, ..., 254)
    *   [20..253] = remaining integers in [1..253] in ascending order
    *   [254]     = 0 (guard for out-of-range input) */
   if (idx < 20u)
      return 7u + 13u * idx;
   if (idx >= 254u)
      return 0u;
   uint32_t rem = idx - 20u; /* 0..233 */
   /* Every 12 entries after index 6 skip one multiple of 13 + 7. */
   if (rem < 6u)
      return rem + 1u; /* 1..6 */
   uint32_t block = (rem - 6u) / 12u;
   uint32_t off = (rem - 6u) % 12u;
   return 8u + block * 13u + off;
}

static uint32_t
vp9_inv_recenter_nonneg(uint32_t v, uint32_t m)
{
   if (v > 2u * m)
      return v;
   if (v & 1u)
      return m - ((v + 1u) >> 1);
   return m + (v >> 1);
}

static uint8_t
vp9_inv_remap_prob(uint32_t delta_prob, uint8_t prob)
{
   uint32_t m = (uint32_t)prob - 1u;
   uint32_t v = vp9_inv_map_delta(delta_prob);
   uint32_t out;
   if ((m << 1) <= 255u)
      out = 1u + vp9_inv_recenter_nonneg(v, m);
   else
      out = 255u - vp9_inv_recenter_nonneg(v, 254u - m);
   if (out < 1u)
      out = 1u;
   if (out > 255u)
      out = 255u;
   return (uint8_t)out;
}

static inline void
vp9_diff_update_prob(struct vp9_bool_dec *bd, uint8_t *prob)
{
   if (vp9_bd_read_bool(bd, 252u) != 0u) {
      uint32_t delta = vp9_decode_term_subexp(bd);
      *prob = vp9_inv_remap_prob(delta, *prob);
   }
}

static inline void
vp9_update_mv_prob(struct vp9_bool_dec *bd, uint8_t *prob)
{
   if (vp9_bd_read_bool(bd, 252u) != 0u)
      *prob = (uint8_t)((vp9_bd_read_literal(bd, 7) << 1) | 1u);
}

/* =========================================================================
 * Compressed Header Parser & Hardware Probs Packer (VP9 Spec 6.3)
 * ========================================================================= */
static void
vp9_pack_avd_probs(struct aurora_vp9_avd_probs *dst,
                   const struct aurora_vp9_frame_ctx *probs,
                   const AURORA_DXVA_PicParams_VP9 *pic,
                   bool frame_is_intra)
{
   memset(dst, 0, sizeof(*dst));

   memcpy(dst->seg_tree_probs, pic->stVP9Segments.tree_probs, sizeof(dst->seg_tree_probs));
   if (pic->stVP9Segments.enabled && pic->stVP9Segments.temporal_update) {
      memcpy(dst->seg_pred_probs, pic->stVP9Segments.pred_probs, sizeof(dst->seg_pred_probs));
   } else {
      memset(dst->seg_pred_probs, 255, sizeof(dst->seg_pred_probs));
   }

   memcpy(dst->tx8, probs->tx8, sizeof(dst->tx8));
   memcpy(dst->tx16, probs->tx16, sizeof(dst->tx16));
   memcpy(dst->tx32, probs->tx32, sizeof(dst->tx32));

   uint32_t pos = 0u;
   for (int t = 0; t < 4; ++t) {
      for (int p = 0; p < 2; ++p) {
         for (int r = 0; r < 2; ++r) {
            for (int b = 0; b < 6; ++b) {
               int max_ctx = (b == 0) ? 3 : 6;
               for (int c = 0; c < max_ctx; ++c) {
                  dst->coef[pos++] = probs->coef[t][p][r][b][c][0];
                  dst->coef[pos++] = probs->coef[t][p][r][b][c][1];
                  dst->coef[pos++] = probs->coef[t][p][r][b][c][2];
               }
            }
         }
      }
   }

   memcpy(dst->skip, probs->skip, sizeof(dst->skip));
   memcpy(dst->inter_mode, probs->inter_mode, sizeof(dst->inter_mode));
   memcpy(dst->interp_filter, probs->interp_filter, sizeof(dst->interp_filter));
   memcpy(dst->is_inter, probs->is_inter, sizeof(dst->is_inter));
   memcpy(dst->comp_mode, probs->comp_mode, sizeof(dst->comp_mode));
   memcpy(dst->single_ref, probs->single_ref, sizeof(dst->single_ref));
   memcpy(dst->comp_ref, probs->comp_ref, sizeof(dst->comp_ref));
   memcpy(dst->y_mode, probs->y_mode, sizeof(dst->y_mode));

   memcpy(dst->uv_mode,
          frame_is_intra ? aurora_vp9_kf_uv_mode_probs : probs->uv_mode,
          sizeof(dst->uv_mode));
   memcpy(dst->partition,
          frame_is_intra ? aurora_vp9_kf_partition_probs : probs->partition,
          sizeof(dst->partition));

   memcpy(dst->mv_joint, probs->mv_joint, sizeof(dst->mv_joint));
   for (int i = 0; i < 2; ++i) {
      dst->mv_comp[i].sign = probs->mv_sign[i];
      memcpy(dst->mv_comp[i].classes, probs->mv_classes[i], sizeof(dst->mv_comp[i].classes));
      dst->mv_comp[i].class0_bit = probs->mv_class0_bit[i];
      memcpy(dst->mv_comp[i].bits, probs->mv_bits[i], sizeof(dst->mv_comp[i].bits));
      memcpy(dst->mv_fr[i].class0_fr, probs->mv_class0_fr[i], sizeof(dst->mv_fr[i].class0_fr));
      memcpy(dst->mv_fr[i].fr, probs->mv_fr[i], sizeof(dst->mv_fr[i].fr));
      dst->mv_hp[i].class0_hp = probs->mv_class0_hp[i];
      dst->mv_hp[i].hp = probs->mv_hp[i];
   }
}

bool
aurora_vp9_prepare_frame(struct aurora_vp9_state *st,
                         const AURORA_DXVA_PicParams_VP9 *pic,
                         const uint8_t *comp_hdr,
                         size_t comp_hdr_size,
                         struct aurora_vp9_avd_probs *out_probs,
                         uint8_t *out_tx_mode,
                         uint8_t *out_ref_mode,
                         uint8_t *out_active_ctx)
{
   bool key_frame = (pic->frame_type == 0u);
   bool intra_only = (pic->intra_only != 0u);
   bool frame_is_intra = key_frame || intra_only;
   bool err_res = (pic->error_resilient_mode != 0u);
   uint8_t active_ctx = (uint8_t)(pic->frame_context_idx & 3u);

   if (!st->ctx_initialized || key_frame || err_res ||
       (intra_only && pic->reset_frame_context == 3u)) {
      for (int i = 0; i < 4; ++i)
         vp9_reset_ctx_defaults(&st->frame_ctx[i]);
      st->ctx_initialized = true;
      active_ctx = 0u;
   } else if (intra_only && pic->reset_frame_context == 2u) {
      vp9_reset_ctx_defaults(&st->frame_ctx[active_ctx]);
   }

   /* Copy active persistent frame context into working probability state. */
   st->work_probs = st->frame_ctx[active_ctx];
   struct aurora_vp9_frame_ctx *p = &st->work_probs;

   uint8_t tx_mode = AURORA_VP9_TX_ONLY_4X4;
   uint8_t ref_mode = AURORA_VP9_REF_SINGLE;

   /* VP9 Spec 6.3: compressed_header() is parsed when first_partition_size > 0. */
   if (comp_hdr && comp_hdr_size > 0u) {
      struct vp9_bool_dec bd;
      if (!vp9_bd_init(&bd, comp_hdr, comp_hdr_size))
         return false;

      /* 6.3.1 read_tx_mode() */
      bool lossless = (pic->base_qindex == 0) &&
                      (pic->y_dc_delta_q == 0) &&
                      (pic->uv_dc_delta_q == 0) &&
                      (pic->uv_ac_delta_q == 0);
      if (lossless) {
         tx_mode = AURORA_VP9_TX_ONLY_4X4;
      } else {
         tx_mode = (uint8_t)vp9_bd_read_literal(&bd, 2);
         if (tx_mode == AURORA_VP9_TX_ALLOW_32X32)
            tx_mode = (uint8_t)(tx_mode + vp9_bd_read_literal(&bd, 1));
      }

      /* 6.3.2 tx_mode_probs() */
      if (tx_mode == AURORA_VP9_TX_MODE_SELECT) {
         for (int i = 0; i < 2; ++i)
            vp9_diff_update_prob(&bd, &p->tx8[i][0]);
         for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
               vp9_diff_update_prob(&bd, &p->tx16[i][j]);
         for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 3; ++j)
               vp9_diff_update_prob(&bd, &p->tx32[i][j]);
      }

      /* 6.3.7 read_coef_probs() */
      uint8_t max_tx = (tx_mode > 3u) ? 3u : tx_mode;
      for (uint8_t t = 0; t <= max_tx; ++t) {
         if (vp9_bd_read_literal(&bd, 1) != 0u) {
            for (int pl = 0; pl < 2; ++pl) {
               for (int r = 0; r < 2; ++r) {
                  for (int b = 0; b < 6; ++b) {
                     int max_ctx = (b == 0) ? 3 : 6;
                     for (int c = 0; c < max_ctx; ++c) {
                        for (int k = 0; k < 3; ++k)
                           vp9_diff_update_prob(&bd, &p->coef[t][pl][r][b][c][k]);
                     }
                  }
               }
            }
         }
      }

      /* 6.3.8 read_skip_prob() — present on all frames including intra/keyframes. */
      for (int i = 0; i < 3; ++i)
         vp9_diff_update_prob(&bd, &p->skip[i]);

      if (!frame_is_intra) {
         /* 6.3.9 read_inter_mode_probs() */
         for (int i = 0; i < 7; ++i)
            for (int j = 0; j < 3; ++j)
               vp9_diff_update_prob(&bd, &p->inter_mode[i][j]);

         /* 6.3.10 read_interp_filter_probs() */
         if (pic->interp_filter == AURORA_VP9_INTERP_SWITCHABLE) {
            for (int i = 0; i < 4; ++i)
               for (int j = 0; j < 2; ++j)
                  vp9_diff_update_prob(&bd, &p->interp_filter[i][j]);
         }

         /* 6.3.11 read_is_inter_probs() */
         for (int i = 0; i < 4; ++i)
            vp9_diff_update_prob(&bd, &p->is_inter[i]);

         /* 6.3.12 frame_reference_mode() */
         bool compound_allowed =
            (pic->ref_frame_sign_bias[1] != pic->ref_frame_sign_bias[2]) ||
            (pic->ref_frame_sign_bias[1] != pic->ref_frame_sign_bias[3]);
         if (compound_allowed) {
            if (vp9_bd_read_literal(&bd, 1) != 0u) {
               ref_mode = vp9_bd_read_literal(&bd, 1) ? AURORA_VP9_REF_SELECT
                                                      : AURORA_VP9_REF_COMPOUND;
            } else {
               ref_mode = AURORA_VP9_REF_SINGLE;
            }
         } else {
            ref_mode = AURORA_VP9_REF_SINGLE;
         }

         /* 6.3.13 frame_reference_mode_probs() */
         if (ref_mode == AURORA_VP9_REF_SELECT) {
            for (int i = 0; i < 5; ++i)
               vp9_diff_update_prob(&bd, &p->comp_mode[i]);
         }
         if (ref_mode != AURORA_VP9_REF_COMPOUND) {
            for (int i = 0; i < 5; ++i) {
               vp9_diff_update_prob(&bd, &p->single_ref[i][0]);
               vp9_diff_update_prob(&bd, &p->single_ref[i][1]);
            }
         }
         if (ref_mode != AURORA_VP9_REF_SINGLE) {
            for (int i = 0; i < 5; ++i)
               vp9_diff_update_prob(&bd, &p->comp_ref[i]);
         }

         /* 6.3.14 read_y_mode_probs() */
         for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 9; ++j)
               vp9_diff_update_prob(&bd, &p->y_mode[i][j]);

         /* 6.3.15 read_partition_probs() */
         for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 3; ++j)
               vp9_diff_update_prob(&bd, &p->partition[i][j]);

         /* 6.3.16 mv_probs() */
         for (int j = 0; j < 3; ++j)
            vp9_update_mv_prob(&bd, &p->mv_joint[j]);
         for (int i = 0; i < 2; ++i) {
            vp9_update_mv_prob(&bd, &p->mv_sign[i]);
            for (int j = 0; j < 10; ++j)
               vp9_update_mv_prob(&bd, &p->mv_classes[i][j]);
            vp9_update_mv_prob(&bd, &p->mv_class0_bit[i]);
            for (int j = 0; j < 10; ++j)
               vp9_update_mv_prob(&bd, &p->mv_bits[i][j]);
         }
         for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j)
               for (int k = 0; k < 3; ++k)
                  vp9_update_mv_prob(&bd, &p->mv_class0_fr[i][j][k]);
            for (int k = 0; k < 3; ++k)
               vp9_update_mv_prob(&bd, &p->mv_fr[i][k]);
         }
         if (pic->allow_high_precision_mv) {
            for (int i = 0; i < 2; ++i) {
               vp9_update_mv_prob(&bd, &p->mv_class0_hp[i]);
               vp9_update_mv_prob(&bd, &p->mv_hp[i]);
            }
         }
      }
   }

   vp9_pack_avd_probs(out_probs, p, pic, frame_is_intra);
   *out_tx_mode = tx_mode;
   *out_ref_mode = ref_mode;
   *out_active_ctx = active_ctx;
   return true;
}

/* =========================================================================
 * Backward Probability Adaptation (VP9 Spec Section 6.1.2 & Section 8.4)
 * ========================================================================= */
static inline uint8_t
vp9_merge_prob(uint8_t pre_prob, uint32_t ct0, uint32_t ct1,
               uint32_t count_sat, uint32_t max_uf)
{
   uint64_t den = (uint64_t)ct0 + (uint64_t)ct1;
   uint32_t prob;
   if (den == 0u) {
      prob = 128u;
   } else {
      uint64_t p = ((uint64_t)ct0 * 256u + (den >> 1)) / den;
      if (p < 1u)
         p = 1u;
      if (p > 255u)
         p = 255u;
      prob = (uint32_t)p;
   }
   uint32_t count = (den > count_sat) ? count_sat : (uint32_t)den;
   uint32_t factor = (max_uf * count) / count_sat;
   uint32_t out = ((uint32_t)pre_prob * (256u - factor) + prob * factor + 128u) >> 8;
   return (uint8_t)out;
}

static uint32_t
vp9_adapt_tree_node(const int8_t *tree, int node, uint8_t *probs,
                    const uint32_t *counts, uint32_t count_sat, uint32_t max_uf)
{
   int8_t left = tree[node];
   int8_t right = tree[node + 1];
   uint32_t ct0 = (left <= 0)
                     ? counts[-left]
                     : vp9_adapt_tree_node(tree, left, probs, counts, count_sat, max_uf);
   uint32_t ct1 = (right <= 0)
                     ? counts[-right]
                     : vp9_adapt_tree_node(tree, right, probs, counts, count_sat, max_uf);
   probs[node >> 1] = vp9_merge_prob(probs[node >> 1], ct0, ct1, count_sat, max_uf);
   return ct0 + ct1;
}

static inline void
vp9_adapt_tree(const int8_t *tree, uint8_t *probs, const uint32_t *counts)
{
   (void)vp9_adapt_tree_node(tree, 0, probs, counts, 20u, 128u);
}

static inline void
vp9_adapt_binary(uint8_t *prob, const uint32_t counts[2])
{
   *prob = vp9_merge_prob(*prob, counts[0], counts[1], 20u, 128u);
}

static void
vp9_adapt_coef_probs(struct aurora_vp9_frame_ctx *probs,
                     const struct aurora_vp9_avd_counts *cnts,
                     bool prev_was_key,
                     bool frame_is_intra)
{
   uint32_t max_uf = (!frame_is_intra && prev_was_key) ? 128u : 112u;
   uint32_t idx = 0u;

   for (int t = 0; t < 4; ++t) {
      for (int pl = 0; pl < 2; ++pl) {
         for (int r = 0; r < 2; ++r) {
            for (int b = 0; b < 6; ++b) {
               int max_ctx = (b == 0) ? 3 : 6;
               for (int c = 0; c < max_ctx; ++c) {
                  uint8_t *p = probs->coef[t][pl][r][b][c];
                  const uint32_t *rc = &cnts->ref_cnt[idx * 4u];
                  uint32_t eob_total = cnts->eob_0[idx];
                  uint32_t eob_taken = rc[3];
                  uint32_t more_ct = (eob_total >= eob_taken) ? (eob_total - eob_taken) : 0u;

                  p[0] = vp9_merge_prob(p[0], eob_taken, more_ct, 24u, max_uf);
                  p[1] = vp9_merge_prob(p[1], rc[0], rc[1] + rc[2], 24u, max_uf);
                  p[2] = vp9_merge_prob(p[2], rc[1], rc[2], 24u, max_uf);
                  idx++;
               }
            }
         }
      }
   }
}

static void
vp9_adapt_noncoef_probs(struct aurora_vp9_frame_ctx *probs,
                        const struct aurora_vp9_avd_counts *cnts,
                        uint8_t ref_mode,
                        uint8_t interp_filter,
                        uint8_t tx_mode,
                        bool high_prec_mv)
{
   if (tx_mode == AURORA_VP9_TX_MODE_SELECT) {
      for (int i = 0; i < 2; ++i) {
         vp9_adapt_tree(vp9_tree_2, probs->tx8[i], cnts->tx8p[i]);
         vp9_adapt_tree(vp9_tree_3, probs->tx16[i], cnts->tx16p[i]);
         vp9_adapt_tree(vp9_tree_4, probs->tx32[i], cnts->tx32p[i]);
      }
   }

   for (int i = 0; i < 3; ++i)
      vp9_adapt_binary(&probs->skip[i], cnts->skip[i]);

   for (int i = 0; i < 7; ++i)
      vp9_adapt_tree(vp9_tree_inter_mode, probs->inter_mode[i], cnts->mv_mode[i]);

   if (interp_filter == AURORA_VP9_INTERP_SWITCHABLE) {
      for (int i = 0; i < 4; ++i)
         vp9_adapt_tree(vp9_tree_3, probs->interp_filter[i], cnts->filter[i]);
   }

   for (int i = 0; i < 4; ++i)
      vp9_adapt_binary(&probs->is_inter[i], cnts->intra_inter[i]);

   if (ref_mode == AURORA_VP9_REF_SELECT) {
      for (int i = 0; i < 5; ++i)
         vp9_adapt_binary(&probs->comp_mode[i], cnts->comp[i]);
   }
   if (ref_mode != AURORA_VP9_REF_COMPOUND) {
      for (int i = 0; i < 5; ++i) {
         vp9_adapt_binary(&probs->single_ref[i][0], cnts->single_ref[i][0]);
         vp9_adapt_binary(&probs->single_ref[i][1], cnts->single_ref[i][1]);
      }
   }
   if (ref_mode != AURORA_VP9_REF_SINGLE) {
      for (int i = 0; i < 5; ++i)
         vp9_adapt_binary(&probs->comp_ref[i], cnts->comp_ref[i]);
   }

   for (int i = 0; i < 4; ++i)
      vp9_adapt_tree(vp9_tree_intra_mode, probs->y_mode[i], cnts->y_mode[i]);

   for (int i = 0; i < 10; ++i)
      vp9_adapt_tree(vp9_tree_intra_mode, probs->uv_mode[i], cnts->uv_mode[i]);

   for (int i = 0; i < 16; ++i)
      vp9_adapt_tree(vp9_tree_4, probs->partition[i], cnts->partition[i]);

   vp9_adapt_tree(vp9_tree_4, probs->mv_joint, cnts->mv_joint);
   for (int i = 0; i < 2; ++i) {
      vp9_adapt_binary(&probs->mv_sign[i], cnts->mv_comp[i].sign);
      vp9_adapt_tree(vp9_tree_mv_class, probs->mv_classes[i], cnts->mv_comp[i].classes);
      vp9_adapt_binary(&probs->mv_class0_bit[i], cnts->mv_comp[i].class0);
      for (int j = 0; j < 10; ++j)
         vp9_adapt_binary(&probs->mv_bits[i][j], cnts->mv_comp[i].bits[j]);
      for (int j = 0; j < 2; ++j)
         vp9_adapt_tree(vp9_tree_4, probs->mv_class0_fr[i][j], cnts->mv_fr[i].class0_fr[j]);
      vp9_adapt_tree(vp9_tree_4, probs->mv_fr[i], cnts->mv_fr[i].fr);
      if (high_prec_mv) {
         vp9_adapt_binary(&probs->mv_class0_hp[i], cnts->mv_hp[i].class0_hp);
         vp9_adapt_binary(&probs->mv_hp[i], cnts->mv_hp[i].hp);
      }
   }
}

void
aurora_vp9_adapt_frame(struct aurora_vp9_state *st,
                       const AURORA_DXVA_PicParams_VP9 *pic,
                       const struct aurora_vp9_avd_counts *cnts,
                       uint8_t tx_mode,
                       uint8_t ref_mode,
                       uint8_t active_ctx)
{
   if (!pic->refresh_frame_context || pic->error_resilient_mode)
      return;

   uint8_t idx = active_ctx & 3u;
   bool frame_is_intra = (pic->frame_type == 0u) || (pic->intra_only != 0u);

   if (!pic->frame_parallel_decoding_mode) {
      /* VP9 Spec 6.1.2: backward adaptation runs on top of the pre-forward-update
       * context loaded from frame_ctx[idx], except on intra frames where forward-
       * updated tx_probs and skip_probs are retained (load_probs2 is skipped). */
      uint8_t saved_tx8[2][1];
      uint8_t saved_tx16[2][2];
      uint8_t saved_tx32[2][3];
      uint8_t saved_skip[3];

      if (frame_is_intra) {
         memcpy(saved_tx8, st->work_probs.tx8, sizeof(saved_tx8));
         memcpy(saved_tx16, st->work_probs.tx16, sizeof(saved_tx16));
         memcpy(saved_tx32, st->work_probs.tx32, sizeof(saved_tx32));
         memcpy(saved_skip, st->work_probs.skip, sizeof(saved_skip));
      }

      st->work_probs = st->frame_ctx[idx];

      if (frame_is_intra) {
         memcpy(st->work_probs.tx8, saved_tx8, sizeof(saved_tx8));
         memcpy(st->work_probs.tx16, saved_tx16, sizeof(saved_tx16));
         memcpy(st->work_probs.tx32, saved_tx32, sizeof(saved_tx32));
         memcpy(st->work_probs.skip, saved_skip, sizeof(saved_skip));
      }

      bool prev_was_key = !st->last_valid || st->last_key_frame;
      vp9_adapt_coef_probs(&st->work_probs, cnts, prev_was_key, frame_is_intra);
      if (!frame_is_intra) {
         vp9_adapt_noncoef_probs(&st->work_probs, cnts, ref_mode,
                                 pic->interp_filter, tx_mode,
                                 pic->allow_high_precision_mv != 0u);
      }
   }

   st->frame_ctx[idx] = st->work_probs;
}
