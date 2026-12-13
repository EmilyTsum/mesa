/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * VP9 compressed-header entropy parser, probability tables, hardware DMA
 * layout, and backward probability adaptation for Apple AVD (T8142 / Rev 4).
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "aurora_dxva_structs.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AURORA_VP9_TX_ONLY_4X4     0u
#define AURORA_VP9_TX_ALLOW_8X8    1u
#define AURORA_VP9_TX_ALLOW_16X16  2u
#define AURORA_VP9_TX_ALLOW_32X32  3u
#define AURORA_VP9_TX_MODE_SELECT  4u

#define AURORA_VP9_REF_SINGLE      0u
#define AURORA_VP9_REF_COMPOUND    1u
#define AURORA_VP9_REF_SELECT      2u

#define AURORA_VP9_INTERP_SWITCHABLE 4u

/* Exact 1905-byte probability input DMA layout consumed by Apple AVD VP9 VP. */
struct aurora_vp9_avd_probs {
   uint8_t seg_tree_probs[7];
   uint8_t seg_pred_probs[3];
   uint8_t tx8[2][1];
   uint8_t tx16[2][2];
   uint8_t tx32[2][3];
   /* Flattened [4][2][2][k=6][k == 0 ? 3 : 6][3] = 1584 bytes. */
   uint8_t coef[1584];
   uint8_t skip[3];
   uint8_t inter_mode[7][3];
   uint8_t interp_filter[4][2];
   uint8_t is_inter[4];
   uint8_t comp_mode[5];
   uint8_t single_ref[5][2];
   uint8_t comp_ref[5];
   uint8_t y_mode[4][9];
   uint8_t uv_mode[10][9];
   uint8_t partition[16][3];
   uint8_t mv_joint[3];
   struct {
      uint8_t sign;
      uint8_t classes[10];
      uint8_t class0_bit;
      uint8_t bits[10];
   } mv_comp[2];
   struct {
      uint8_t class0_fr[2][3];
      uint8_t fr[3];
   } mv_fr[2];
   struct {
      uint8_t class0_hp;
      uint8_t hp;
   } mv_hp[2];
};

_Static_assert(sizeof(struct aurora_vp9_avd_probs) == 1905u,
               "Apple AVD VP9 probs DMA layout must be 1905 bytes");

/* Exact 12252-byte symbol count output DMA layout written by Apple AVD VP9 VP. */
struct aurora_vp9_avd_counts {
   uint32_t padding;
   uint32_t tx8p[2][2];
   uint32_t tx16p[2][3];
   uint32_t tx32p[2][4];
   /* Flattened [4][2][2][k=6][k == 0 ? 3 : 6] = 528 entries (total eob branch). */
   uint32_t eob_0[528];
   /* 528 * 4 entries: { coef_zero, coef_one, coef_more, eob_taken }. */
   uint32_t ref_cnt[2112];
   uint32_t skip[3][2];
   uint32_t mv_mode[7][4];
   uint32_t filter[4][3];
   uint32_t intra_inter[4][2];
   uint32_t comp[5][2];
   uint32_t single_ref[5][2][2];
   uint32_t comp_ref[5][2];
   uint32_t y_mode[4][10];
   uint32_t uv_mode[10][10];
   uint32_t partition[16][4];
   uint32_t mv_joint[4];
   struct {
      uint32_t sign[2];
      uint32_t classes[11];
      uint32_t class0[2];
      uint32_t bits[10][2];
   } mv_comp[2];
   struct {
      uint32_t class0_fr[2][4];
      uint32_t fr[4];
   } mv_fr[2];
   struct {
      uint32_t class0_hp[2];
      uint32_t hp[2];
   } mv_hp[2];
};

_Static_assert(sizeof(struct aurora_vp9_avd_counts) == 12252u,
               "Apple AVD VP9 symbol counts DMA layout must be 12252 bytes");

struct aurora_vp9_frame_ctx {
   uint8_t tx8[2][1];
   uint8_t tx16[2][2];
   uint8_t tx32[2][3];
   uint8_t coef[4][2][2][6][6][3];
   uint8_t skip[3];
   uint8_t inter_mode[7][3];
   uint8_t interp_filter[4][2];
   uint8_t is_inter[4];
   uint8_t comp_mode[5];
   uint8_t single_ref[5][2];
   uint8_t comp_ref[5];
   uint8_t y_mode[4][9];
   uint8_t uv_mode[10][9];
   uint8_t partition[16][3];
   uint8_t mv_joint[3];
   uint8_t mv_sign[2];
   uint8_t mv_classes[2][10];
   uint8_t mv_class0_bit[2];
   uint8_t mv_bits[2][10];
   uint8_t mv_class0_fr[2][2][3];
   uint8_t mv_fr[2][3];
   uint8_t mv_class0_hp[2];
   uint8_t mv_hp[2];
};

struct aurora_vp9_state {
   struct aurora_vp9_frame_ctx frame_ctx[4];
   struct aurora_vp9_frame_ctx work_probs;
   bool ctx_initialized;

   bool last_valid;
   bool last_key_frame;
   bool last_intra_only;
   bool last_show_frame;
   bool last_seg_enabled;
   uint32_t last_w;
   uint32_t last_h;
   uint32_t color_idx;
   uint32_t last_color_idx;

   /* Cached sub-buffer offsets inside dec->scratch_dma. */
   uint32_t scratch_w;
   uint32_t scratch_h;
   uint32_t scratch_bd;
   uint32_t pipe_state_off;
   uint32_t probs_off;
   uint32_t counts_off;
   uint32_t color_off[2];
   uint32_t seg_off;
   uint32_t seg_size;
   uint32_t ip_above_off;
   uint32_t lf_above_off;
   uint32_t lf_left_off;
   uint32_t lf_left_info_off;
   uint32_t az_left_off;
   uint32_t above_info_off;
   uint32_t scratch_total;
};

void aurora_vp9_init_state(struct aurora_vp9_state *st);

bool aurora_vp9_prepare_frame(struct aurora_vp9_state *st,
                              const AURORA_DXVA_PicParams_VP9 *pic,
                              const uint8_t *comp_hdr,
                              size_t comp_hdr_size,
                              struct aurora_vp9_avd_probs *out_probs,
                              uint8_t *out_tx_mode,
                              uint8_t *out_ref_mode,
                              uint8_t *out_active_ctx);

void aurora_vp9_adapt_frame(struct aurora_vp9_state *st,
                            const AURORA_DXVA_PicParams_VP9 *pic,
                            const struct aurora_vp9_avd_counts *cnts,
                            uint8_t tx_mode,
                            uint8_t ref_mode,
                            uint8_t active_ctx);

#ifdef __cplusplus
}
#endif
