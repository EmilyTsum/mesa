/* SPDX-License-Identifier: MIT */
#pragma once

#include "aurora/lib/agx_chip.h"
#include "aurora/layout/layout.h"

/* Apple GPU-tiled hardware tiles are 16 KiB, whereas Vulkan standard sparse
 * blocks are 64 KiB (4 hardware tiles). For 2x/8x MSAA on 8/32/128-bit
 * formats, the hardware tile is 2:1 (wider than tall) while Vulkan's standard
 * multisample block shape is 1:2 (taller than wide), so gang 1x4 hardware
 * tiles instead of 2x2. All other 2D and MSAA formats match 2x2.
 */
static inline struct ail_tile
hk_sparse_gang_tiles(struct ail_tile hw_tile, unsigned samples)
{
   if ((samples == 2 || samples == 8) && hw_tile.width_el != hw_tile.height_el)
      return (struct ail_tile){1, 4};

   return (struct ail_tile){2, 2};
}

/* Sparse binds have already converted texel coordinates to format elements.
 * Do not divide block-compressed coordinates by the block extent again.
 */
static inline uint64_t
hk_sparse_image_tile_offset_B(enum agx_chip chip, const struct ail_layout *layout,
                              unsigned level, unsigned x_el, unsigned y_el,
                              unsigned z)
{
   (void)chip;
   assert(x_el % layout->tilesize_el[level].width_el == 0);
   assert(y_el % layout->tilesize_el[level].height_el == 0);
   return z * layout->layer_stride_B +
          ail_get_tiled_element_B(layout, level, x_el, y_el, 0);
}
