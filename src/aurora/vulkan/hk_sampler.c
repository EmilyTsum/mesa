/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_sampler.h"

#include <math.h>

#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_image.h"
#include "hk_descriptor_set.h"
#include "hk_native_sampler.h"
#include "hk_nir_lower_sampler_minmax.h"
#include "hk_physical_device.h"

#include "vk_format.h"
#include "vk_sampler.h"

#include "util/u_atomic.h"

#include "aurora/genxml/agx_pack.h"

static inline uint32_t
translate_address_mode(VkSamplerAddressMode addr_mode)
{
#define MODE(VK, AGX_) [VK_SAMPLER_ADDRESS_MODE_##VK] = AGX_WRAP_##AGX_
   static const uint8_t translate[] = {
      MODE(REPEAT, REPEAT),
      MODE(MIRRORED_REPEAT, MIRRORED_REPEAT),
      MODE(CLAMP_TO_EDGE, CLAMP_TO_EDGE),
      MODE(CLAMP_TO_BORDER, CLAMP_TO_BORDER),
      MODE(MIRROR_CLAMP_TO_EDGE, MIRRORED_CLAMP_TO_EDGE),
   };
#undef MODE

   assert(addr_mode < ARRAY_SIZE(translate));
   return translate[addr_mode];
}

static uint32_t
translate_texsamp_compare_op(VkCompareOp op)
{
#define OP(VK, AGX_) [VK_COMPARE_OP_##VK] = AGX_COMPARE_FUNC_##AGX_
   static const uint8_t translate[] = {
      OP(NEVER, NEVER),
      OP(LESS, LESS),
      OP(EQUAL, EQUAL),
      OP(LESS_OR_EQUAL, LEQUAL),
      OP(GREATER, GREATER),
      OP(NOT_EQUAL, NOT_EQUAL),
      OP(GREATER_OR_EQUAL, GEQUAL),
      OP(ALWAYS, ALWAYS),
   };
#undef OP

   assert(op < ARRAY_SIZE(translate));
   return translate[op];
}

static enum agx_filter
translate_filter(VkFilter filter)
{
   static_assert((enum agx_filter)VK_FILTER_NEAREST == AGX_FILTER_NEAREST);
   static_assert((enum agx_filter)VK_FILTER_LINEAR == AGX_FILTER_LINEAR);

   return (enum agx_filter)filter;
}

static enum agx_mip_filter
translate_mipfilter(VkSamplerMipmapMode mode)
{
   switch (mode) {
   case VK_SAMPLER_MIPMAP_MODE_NEAREST:
      return AGX_MIP_FILTER_NEAREST;

   case VK_SAMPLER_MIPMAP_MODE_LINEAR:
      return AGX_MIP_FILTER_LINEAR;

   default:
      UNREACHABLE("Invalid filter");
   }
}

static bool
uses_border_state(const struct vk_sampler_state *state)
{
   return state->address_mode_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
          state->address_mode_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
          state->address_mode_w == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
}

static enum agx_border_colour
is_border_color_custom(VkBorderColor color, bool workaround_rgba4,
                       bool int_border_custom)
{
   switch (color) {
   case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
      /* We may need to workaround RGBA4 UNORM issues with opaque black. This
       * only affects float opaque black, there are no pure integer RGBA4
       * formats to worry about.
       */
      return workaround_rgba4;

   case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
   case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
      /* Native scaled views sample a normalized twin and rescale in the
       * shader; hardware opaque white would rescale to the format maximum
       * instead of integer 1
       * (pipeline.*.sampler.*.a2r10g10b10_uscaled_pack32.*clamp_to_border*),
       * so emulate integer borders like custom borders.
       */
      return int_border_custom;

   case VK_BORDER_COLOR_INT_CUSTOM_EXT:
   case VK_BORDER_COLOR_FLOAT_CUSTOM_EXT:
      return true;

   default:
      return false;
   }
}

/* Translate an American VkBorderColor into a Canadian agx_border_colour */
static enum agx_border_colour
translate_border_color(VkBorderColor color, bool custom_to_1,
                       bool workaround_rgba4, bool int_border_custom)
{
   if (is_border_color_custom(color, workaround_rgba4, int_border_custom)) {
      return custom_to_1 ? AGX_BORDER_COLOUR_OPAQUE_WHITE
                         : AGX_BORDER_COLOUR_TRANSPARENT_BLACK;
   }

   switch (color) {
   case VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK:
   case VK_BORDER_COLOR_INT_TRANSPARENT_BLACK:
      return AGX_BORDER_COLOUR_TRANSPARENT_BLACK;

   case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
   case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
      return AGX_BORDER_COLOUR_OPAQUE_BLACK;

   case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
   case VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE:
      return AGX_BORDER_COLOUR_OPAQUE_WHITE;

   default:
      UNREACHABLE("invalid");
   }
}

static enum hk_sampler_reduction_mode
translate_reduction_mode(VkSamplerReductionMode mode)
{
   switch (mode) {
   case VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE:
      return HK_SAMPLER_REDUCTION_WEIGHTED_AVERAGE;
   case VK_SAMPLER_REDUCTION_MODE_MIN:
      return HK_SAMPLER_REDUCTION_MINIMUM;
   case VK_SAMPLER_REDUCTION_MODE_MAX:
      return HK_SAMPLER_REDUCTION_MAXIMUM;
   default:
      return (enum hk_sampler_reduction_mode)~0u;
   }
}

static uint32_t
translate_max_anisotropy(bool enable, float max_anisotropy)
{
   if (!enable)
      return 1;
   if (!isfinite(max_anisotropy) || max_anisotropy > 16.0f)
      return 0;
   if (max_anisotropy <= 1.0f)
      return 1;
   return util_next_power_of_two((unsigned)max_anisotropy);
}

static bool
pack_sampler(struct hk_physical_device *pdev,
             const struct vk_sampler_state *in, bool custom_to_1,
             bool workaround_rgba4, bool int_border_custom,
             struct hk_native_sampler_descriptor *out)
{
   const struct hk_native_sampler_state state = {
      .minimum_lod = in->min_lod,
      .maximum_lod = in->max_lod,
      .lod_bias = in->mip_lod_bias,
      .maximum_anisotropy =
         translate_max_anisotropy(in->anisotropy_enable, in->max_anisotropy),
      .magnify = translate_filter(in->mag_filter),
      .minify = translate_filter(in->min_filter),
      .mip_filter =
         (in->mipmap_mode == VK_SAMPLER_MIPMAP_MODE_NEAREST &&
          in->min_lod == 0.0f && in->max_lod == 0.0f &&
          in->mip_lod_bias == 0.0f)
            ? AGX_MIP_FILTER_NONE
            : translate_mipfilter(in->mipmap_mode),
      .wrap_s = translate_address_mode(in->address_mode_u),
      .wrap_t = translate_address_mode(in->address_mode_v),
      .wrap_r = translate_address_mode(in->address_mode_w),
      .compare_func = in->compare_enable
                         ? translate_texsamp_compare_op(in->compare_op)
                         : AGX_COMPARE_FUNC_LEQUAL,
      .border_colour =
         uses_border_state(in)
            ? translate_border_color(in->border_color, custom_to_1,
                                     workaround_rgba4, int_border_custom)
            : AGX_BORDER_COLOUR_TRANSPARENT_BLACK,
      .reduction_mode = translate_reduction_mode(in->reduction_mode),
      .pixel_coordinates = in->unnormalized_coordinates,
      .compare_enable = in->compare_enable,
      .seamful_cube_maps =
         in->flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT,
   };

   /* A point sampler reads one texel, so min and max reduce to that texel. */
   struct hk_native_sampler_state point_state = state;
   if (in->mag_filter == VK_FILTER_NEAREST &&
       in->min_filter == VK_FILTER_NEAREST &&
       in->mipmap_mode == VK_SAMPLER_MIPMAP_MODE_NEAREST &&
       !in->anisotropy_enable && !in->compare_enable)
      point_state.reduction_mode = HK_SAMPLER_REDUCTION_WEIGHTED_AVERAGE;

   /* On Gen4/Gen4_HAL200, MIN/MAX reduction is emulated in NIR via
    * hk_nir_lower_sampler_minmax(); pack the hardware sampler word with
    * weighted average while preserving Gen5 native hardware reduction. */
   if ((point_state.reduction_mode == HK_SAMPLER_REDUCTION_MINIMUM ||
        point_state.reduction_mode == HK_SAMPLER_REDUCTION_MAXIMUM) &&
       !in->compare_enable &&
       !hk_chip_has_native_sampler_minmax(pdev->dev.chip))
      point_state.reduction_mode = HK_SAMPLER_REDUCTION_WEIGHTED_AVERAGE;

   return hk_pack_native_sampler(pdev->dev.chip, out, &point_state);
}

/* hk_pack_native_sampler() only reports success, so print the full sampler
 * state when the chip's packer refuses one. */
static VkResult
hk_sampler_pack_error(struct hk_device *dev, const struct vk_sampler_state *in,
                      const char *which)
{
   return vk_errorf(
      dev, VK_ERROR_FEATURE_NOT_PRESENT,
      "%s cannot pack a sampler (%s): mag=%u min=%u mip=%u wrap=%u/%u/%u "
      "aniso=%u/%f lod=%f..%f bias=%f compare=%u/%u border=%u reduction=%u "
      "unnorm=%u flags=0x%x",
      agx_chip_name(dev->dev.chip), which, in->mag_filter, in->min_filter,
      in->mipmap_mode, in->address_mode_u, in->address_mode_v,
      in->address_mode_w, in->anisotropy_enable, in->max_anisotropy,
      in->min_lod, in->max_lod, in->mip_lod_bias, in->compare_enable,
      in->compare_op, in->border_color, in->reduction_mode,
      in->unnormalized_coordinates, in->flags);
}

/* A heap sampler at its captured index when the sampler replays
 * (VK_EXT_descriptor_buffer), else shared or new. */
static VkResult
hk_sampler_add(struct hk_device *dev, const struct hk_sampler_capture *replay,
               bool capture, unsigned plane, bool unbiased,
               const struct hk_native_sampler_descriptor *desc,
               struct hk_rc_sampler **out)
{
   if (replay) {
      const uint16_t index =
         unbiased ? replay->unbiased[plane] : replay->hw[plane];
      if (!index)
         return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
      return hk_sampler_heap_add_at(dev, desc, index - 1, out);
   }
   if (capture)
      return hk_sampler_heap_add_capture(dev, desc, out);
   return hk_sampler_heap_add(dev, desc, out);
}

static void
hk_sampler_release_heap(struct hk_device *dev, struct hk_sampler *sampler)
{
   for (uint8_t plane = 0; plane < sampler->plane_count; plane++) {
      if (sampler->planes[plane].hw)
         hk_sampler_heap_remove(dev, sampler->planes[plane].hw);
      if (sampler->planes[plane].unbiased)
         hk_sampler_heap_remove(dev, sampler->planes[plane].unbiased);
      sampler->planes[plane].hw = NULL;
      sampler->planes[plane].unbiased = NULL;
   }
   sampler->plane_count = 0;
   if (sampler->rgba4_clamp_1_hw) {
      hk_sampler_heap_remove(dev, sampler->rgba4_clamp_1_hw);
      sampler->rgba4_clamp_1_hw = NULL;
   }
   if (sampler->rgba4_clamp_1_unbiased) {
      hk_sampler_heap_remove(dev, sampler->rgba4_clamp_1_unbiased);
      sampler->rgba4_clamp_1_unbiased = NULL;
   }
}

static VkResult
hk_sampler_init_from_state(struct hk_device *dev, struct hk_sampler *sampler,
                           const struct vk_sampler_state *in_state,
                           const struct hk_sampler_capture *replay,
                           bool capture)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   VkResult result;

   struct vk_sampler_state state = *in_state;
   const float api_mip_lod_bias = state.mip_lod_bias;
   const bool d3d_nearest_mip =
      hk_physical_device_instance(pdev)->drirc.misc.d3d_nearest_mip &&
      state.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_NEAREST;
   if (d3d_nearest_mip)
      state.mip_lod_bias += HK_D3D_NEAREST_MIP_BIAS;

   const VkSamplerReductionMode reduction_mode = state.reduction_mode;

   sampler->min_filter = state.min_filter;
   sampler->mag_filter = state.mag_filter;
   sampler->mip_lod_bias = state.mip_lod_bias;
   /* With nearest-mip filtering and zero API bias, hk_d3d_nearest_mip's +1/64
    * moves explicit level 0 to +1/64. Under any sampler [minLod, maxLod] and
    * view minLod clamp, both clamp either to the same value or into [0, 1/64],
    * which always selects mip level 0. When magnification and minification
    * share one isotropic, non-comparison, normalized, weighted-average filter
    * without YCbCr conversion, sampling at 0 and +1/64 is identical. */
   sampler->d3d_nearest_mip_noop_at_zero =
      d3d_nearest_mip && api_mip_lod_bias == 0.0f &&
      state.mag_filter == state.min_filter &&
      !state.anisotropy_enable &&
      !state.compare_enable &&
      !state.unnormalized_coordinates &&
      !state.has_ycbcr_conversion &&
      reduction_mode == VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;

   sampler->has_ycbcr = state.has_ycbcr_conversion;
   if (state.has_ycbcr_conversion) {
      sampler->ycbcr = state.ycbcr_conversion;
      /* Packed 4:2:2 views on native AGX3 and M5 are backed by plain RGBA word
       * textures (see hk_image_view.c) and lowered via lower_ycbcr_explicit() /
       * lower_packed_ycbcr_center(), since nir_vk_lower_ycbcr_tex() skips
       * packed formats. Keep this internal lowering flag enabled regardless of
       * advertised CHROMA_RECONSTRUCTION_EXPLICIT format features.
       */
      if (agx_chip_has_packed_ycbcr(dev->dev.chip) &&
          hk_packed_ycbcr_bits(sampler->ycbcr.format))
         sampler->ycbcr.force_explicit_reconstruction = true;
      /* Explicit nearest chroma maps luma (i,j) to (i/2,j/2), independent
       * of chroma location. Linear reconstruction retains the offset. */
      if (sampler->ycbcr.force_explicit_reconstruction &&
          sampler->ycbcr.chroma_filter == VK_FILTER_NEAREST)
         sampler->ycbcr.chroma_reconstruction = false;
   }

   /* Hardware probe on M4 Pro (G16S/G17P) confirms native
    * AGX_BORDER_COLOUR_OPAQUE_BLACK still returns (1,0,0,0) on R4G4B4A4_UNORM
    * and (0,0,1,0) on B4G4R4A4_UNORM, so workaround_rgba4 stays required.
    * Native INT_OPAQUE_BLACK/WHITE returns exact integer borders on all
    * UINT/SINT formats, so int_border_custom is only needed when scaled image
    * formats are sampleable. */
   const bool is_native_agx3 = agx_chip_native_agx3(dev->dev.chip);
   bool workaround_rgba4 = dev->vk.enabled_features.customBorderColors ||
                           is_native_agx3;
   bool int_border_custom = pdev->scaled_sampling;
   const bool is_minmax_reduction =
      reduction_mode == VK_SAMPLER_REDUCTION_MODE_MIN ||
      reduction_mode == VK_SAMPLER_REDUCTION_MODE_MAX;
   const bool is_point_sampler =
      state.mag_filter == VK_FILTER_NEAREST &&
      state.min_filter == VK_FILTER_NEAREST &&
      state.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_NEAREST &&
      !state.anisotropy_enable && !state.compare_enable;
   const bool needs_minmax_emu =
      is_minmax_reduction && !is_point_sampler &&
      !hk_chip_has_native_sampler_minmax(pdev->dev.chip);
   if (needs_minmax_emu) {
      sampler->minmax_flags =
         reduction_mode == VK_SAMPLER_REDUCTION_MODE_MIN
            ? HK_SAMPLER_REDUCTION_MODE_MIN
            : HK_SAMPLER_REDUCTION_MODE_MAX;
      if (!p_atomic_read(&pdev->minmax_emulation))
         p_atomic_set(&pdev->minmax_emulation, 1);
   }

   bool deferred_rgba4_border = false;
   /* Gen10 descriptors use the same alternate heap slots for deferred RGBA4
    * border emulation. Keep comparison samplers on the depth-gather path. */
   const bool defer_gen10 =
      agx_chip_gen10_deferred_border_sampler(dev->dev.chip) &&
      workaround_rgba4 && !state.compare_enable && !HK_PERF(dev, NOBORDER);
   if ((is_native_agx3 || defer_gen10) &&
       agx_chip_sampler_has_lod_bias(dev->dev.chip) &&
       uses_border_state(&state) &&
       state.border_color == VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK &&
       !capture && !replay && !state.has_ycbcr_conversion &&
       !needs_minmax_emu) {
      p_atomic_xchg(&pdev->has_rgba4_border_sampler, 1);
      if (!p_atomic_read(&pdev->has_rgba4_image) &&
          !p_atomic_read(&pdev->border_emulation)) {
         deferred_rgba4_border = true;
         workaround_rgba4 = false;
      }
   }
   bool custom_border =
      uses_border_state(&state) &&
      is_border_color_custom(state.border_color, workaround_rgba4,
                             int_border_custom);

   /* Shaders compiled from now on emulate the border colour, and shaders
    * compiled before switch to their emulating twins when bound or drawn
    * with. Publish before the sampler can reach a descriptor. */
   if (custom_border && !HK_PERF(dev, NOBORDER) &&
       !p_atomic_read(&pdev->border_emulation) &&
       p_atomic_cmpxchg(&pdev->border_emulation, 0, 1) == 0)
      hk_border_emulation_remember(pdev);

   /* On Gen4 samplers and AGX3 hardware-bias samplers, software LOD-bias
    * lowering is deferred until a sampler with a non-zero (or NaN) mipLodBias
    * (after any d3d_nearest_mip adjustment above) exists. On AGX3 hardware-bias
    * parts, a sampler whose bias is strictly hk_d3d_nearest_mip's +1/64 no-op
    * at explicit level 0 only sets HK_LOD_BIAS_EMU_NONZERO_ONLY so shaders
    * whose only eligible ops are txl(0.0) stay bias-free. Publish before the
    * sampler can reach a descriptor so earlier shaders switch to biased twins
    * on bind/draw. */
   if (!(state.mip_lod_bias == 0.0f)) {
      uint32_t lod_bias_bit = 0;
      if (agx_chip_sampler_generation(pdev->dev.chip) ==
          AGX_SAMPLER_GENERATION_GEN4) {
         lod_bias_bit = HK_LOD_BIAS_EMU_ALL;
      } else if (agx_chip_agx3_path(pdev->dev.chip) &&
                 agx_chip_sampler_has_lod_bias(pdev->dev.chip)) {
         lod_bias_bit = sampler->d3d_nearest_mip_noop_at_zero
                           ? HK_LOD_BIAS_EMU_NONZERO_ONLY
                           : HK_LOD_BIAS_EMU_ALL;
      }
      if (lod_bias_bit &&
          (p_atomic_read(&pdev->lod_bias_emulation) & lod_bias_bit) == 0) {
         const uint32_t prev =
            __atomic_fetch_or(&pdev->lod_bias_emulation, lod_bias_bit,
                              __ATOMIC_RELEASE);
         if ((prev & lod_bias_bit) == 0)
            hk_lod_bias_emulation_remember(pdev);
      }
   }

   /* Sanity check the noborder setting. There's no way to recover from it being
    * wrong but at least we can make noise to lint for errors in the driconf.
    */
   static bool warned_custom_border = false;
   if (HK_PERF(dev, NOBORDER) && custom_border && !warned_custom_border) {
      fprintf(stderr, "custom border colour used, but emulation is disabled\n");
      fprintf(stderr, "border %u\n", state.border_color);
      fprintf(stderr, "unnorm %X\n", state.unnormalized_coordinates);
      fprintf(stderr, "compare %X\n", state.compare_enable);
      fprintf(stderr, "value: %X, %X, %X, %X\n",
              state.border_color_value.uint32[0],
              state.border_color_value.uint32[1],
              state.border_color_value.uint32[2],
              state.border_color_value.uint32[3]);
      fprintf(stderr, "wraps: %X, %X, %X\n", state.address_mode_u,
              state.address_mode_v, state.address_mode_w);
      warned_custom_border = true;
   }

   const bool is_agx2_desc =
      hk_descriptor_generation_is_agx2(
         agx_chip_descriptor_generation(pdev->dev.chip));
   struct vk_sampler_state minmax_point_state = state;
   if (needs_minmax_emu) {
      minmax_point_state.mag_filter = VK_FILTER_NEAREST;
      minmax_point_state.min_filter = VK_FILTER_NEAREST;
      minmax_point_state.mipmap_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
      minmax_point_state.anisotropy_enable = false;
      minmax_point_state.max_anisotropy = 1.0f;
      minmax_point_state.min_lod = 0.0f;
      minmax_point_state.max_lod = VK_LOD_CLAMP_NONE;
      minmax_point_state.mip_lod_bias = 0.0f;
   }
   const struct vk_sampler_state *hw_state =
      (needs_minmax_emu && is_agx2_desc) ? &minmax_point_state : &state;

   struct hk_native_sampler_descriptor samp;
   if (needs_minmax_emu && is_agx2_desc) {
      if (!pack_sampler(pdev, &state, true, workaround_rgba4, int_border_custom,
                        &samp)) {
         hk_sampler_release_heap(dev, sampler);
         return hk_sampler_pack_error(dev, &state, "minmax original state");
      }
      memcpy(&sampler->minmax_orig_word, samp.opaque,
             sizeof(sampler->minmax_orig_word));
   }

   if (!pack_sampler(pdev, hw_state, true, workaround_rgba4, int_border_custom,
                     &samp)) {
      hk_sampler_release_heap(dev, sampler);
      return hk_sampler_pack_error(dev, hw_state, "base plane");
   }

   /* Gen4 has no bias field, so shaders fetch it from the descriptor set.
    * G17P explicit-bias samples use the separate full-precision software
    * field, to avoid losing precision when the two biases cancel. */
   sampler->lod_bias_fp16 =
      agx_chip_sampler_generation(pdev->dev.chip) ==
            AGX_SAMPLER_GENERATION_GEN4
         ? _mesa_float_to_half(state.mip_lod_bias)
         : _mesa_float_to_half(0.0f);

   result = hk_sampler_add(dev, replay, capture, sampler->plane_count, false,
                           &samp, &sampler->planes[sampler->plane_count].hw);
   if (result != VK_SUCCESS) {
      hk_sampler_release_heap(dev, sampler);
      return result;
   }

   sampler->plane_count++;

   /* In order to support CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT, we
    * need multiple sampler planes: at minimum we will need one for luminance
    * (the default), and one for chroma.  Each sampler plane needs its own
    * sampler table entry.  However, sampler table entries are very rare on
    * G13, and each plane would burn one of those. So we make sure to allocate
    * only the minimum amount that we actually need (i.e., either 1 or 2), and
    * then just copy the last sampler plane out as far as we need to fill the
    * number of image planes.
    */
   /* Packed conversion fetches raw words; chroma filtering runs in the
    * shader and does not consume a second sampler/descriptor plane. */
   if (state.has_ycbcr_conversion &&
       !(agx_chip_has_packed_ycbcr(dev->dev.chip) &&
         hk_packed_ycbcr_bits(sampler->ycbcr.format))) {
      assert(!uses_border_state(&state) &&
             "consequence of VUID-VkSamplerCreateInfo-addressModeU-01646");

      const VkFilter chroma_filter = state.ycbcr_conversion.chroma_filter;
      if (state.mag_filter != chroma_filter ||
          state.min_filter != chroma_filter) {
         struct vk_sampler_state plane2_state = state;
         plane2_state.mag_filter = chroma_filter;
         plane2_state.min_filter = chroma_filter;

         if (!pack_sampler(pdev, &plane2_state, false, workaround_rgba4,
                           int_border_custom, &samp)) {
            hk_sampler_release_heap(dev, sampler);
            return hk_sampler_pack_error(dev, &plane2_state, "chroma plane");
         }
         result = hk_sampler_add(dev, replay, capture, sampler->plane_count,
                                 false, &samp,
                                 &sampler->planes[sampler->plane_count].hw);

         if (result != VK_SUCCESS) {
            hk_sampler_release_heap(dev, sampler);
            return result;
         }

         sampler->plane_count++;
      }
   } else if (custom_border || deferred_rgba4_border) {
      /* If the sampler uses custom border colours, we need both clamp-to-1
       * and clamp-to-0 variants. We treat these as planes.
       * For a deferred G17P FLOAT_OPAQUE_BLACK sampler, planes[0] keeps
       * native OPAQUE_BLACK, planes[1] holds TRANSPARENT_BLACK, and
       * rgba4_clamp_1_hw holds OPAQUE_WHITE in case an RGBA4 view is created
       * later.
       */
      const bool border_rgba4 = workaround_rgba4 || deferred_rgba4_border;
      if (!pack_sampler(pdev, hw_state, false, border_rgba4, int_border_custom,
                        &samp)) {
         hk_sampler_release_heap(dev, sampler);
         return hk_sampler_pack_error(dev, hw_state,
                                      "custom border clamp-to-0 plane");
      }
      result = hk_sampler_add(dev, replay, capture, sampler->plane_count,
                              false, &samp,
                              &sampler->planes[sampler->plane_count].hw);

      if (result != VK_SUCCESS) {
         hk_sampler_release_heap(dev, sampler);
         return result;
      }

      sampler->plane_count++;

      if (deferred_rgba4_border) {
         if (!pack_sampler(pdev, &state, true, true, int_border_custom,
                           &samp)) {
            hk_sampler_release_heap(dev, sampler);
            return hk_sampler_pack_error(dev, &state,
                                         "deferred rgba4 clamp-to-1");
         }
         result = hk_sampler_heap_add(dev, &samp, &sampler->rgba4_clamp_1_hw);
         if (result != VK_SUCCESS) {
            hk_sampler_release_heap(dev, sampler);
            return result;
         }
      }

      /* VkSamplerCustomBorderColorIndexCreateInfoEXT allows registration
       * after creation. The application must supply the same color at use,
       * so always embed the inline value, even if the index is occupied.
       */
      VkClearColorValue bc = state.border_color_value;

      /* Descriptor generation 9 applies the image view's component mapping
       * to the border when the descriptor is written or sampled (see
       * hk_border_swizzle_word()), and the mapping given here must match
       * the view's, so swizzling here as well would apply it twice. */
      if (!agx_chip_has_border_color_swizzle_from_image(pdev->dev.chip)) {
         const bool is_int = vk_border_color_is_int(state.border_color);
         bc = vk_swizzle_color_value(bc, state.border_color_component_mapping,
                                     is_int);
      }

      sampler->custom_border = bc;
      sampler->has_border = true;
      sampler->deferred_rgba4_border = deferred_rgba4_border;
      sampler->border_is_int = vk_border_color_is_int(state.border_color);
   }

   if (needs_minmax_emu && !is_agx2_desc) {
      /* On Gen9 (G15/G16/G17P), planes[plane].hw holds the original sampler
       * state in the 32-byte sampler heap, while planes[plane].unbiased holds
       * the point-tap companion sampler used by hk_nir_lower_sampler_minmax(). */
      for (unsigned plane = 0; plane < sampler->plane_count; ++plane) {
         if (!pack_sampler(pdev, &minmax_point_state, plane == 0,
                           workaround_rgba4, int_border_custom, &samp)) {
            hk_sampler_release_heap(dev, sampler);
            return hk_sampler_pack_error(dev, &minmax_point_state,
                                         "minmax point-tap plane");
         }
         result = hk_sampler_add(dev, replay, capture, plane, true, &samp,
                                 &sampler->planes[plane].unbiased);
         if (result != VK_SUCCESS) {
            hk_sampler_release_heap(dev, sampler);
            return result;
         }
      }
   } else if (agx_chip_sampler_has_lod_bias(pdev->dev.chip) &&
              state.mip_lod_bias != 0.0f) {
      struct vk_sampler_state unbiased_state = state;
      unbiased_state.mip_lod_bias = 0.0f;

      for (unsigned plane = 0; plane < sampler->plane_count; ++plane) {
         if (plane && state.has_ycbcr_conversion) {
            unbiased_state.min_filter = unbiased_state.mag_filter =
               state.ycbcr_conversion.chroma_filter;
         }

         const bool plane_rgba4 =
            workaround_rgba4 || (deferred_rgba4_border && plane == 1);
         if (!pack_sampler(pdev, &unbiased_state, plane == 0,
                           plane_rgba4, int_border_custom, &samp)) {
            hk_sampler_release_heap(dev, sampler);
            return hk_sampler_pack_error(dev, &unbiased_state,
                                         "unbiased plane");
         }

         result = hk_sampler_add(dev, replay, capture, plane, true, &samp,
                                 &sampler->planes[plane].unbiased);
         if (result != VK_SUCCESS) {
            hk_sampler_release_heap(dev, sampler);
            return result;
         }
      }

      if (deferred_rgba4_border) {
         if (!pack_sampler(pdev, &unbiased_state, true, true, int_border_custom,
                           &samp)) {
            hk_sampler_release_heap(dev, sampler);
            return hk_sampler_pack_error(dev, &unbiased_state,
                                         "deferred rgba4 unbiased clamp-to-1");
         }
         result = hk_sampler_heap_add(dev, &samp,
                                      &sampler->rgba4_clamp_1_unbiased);
         if (result != VK_SUCCESS) {
            hk_sampler_release_heap(dev, sampler);
            return result;
         }
      }
   }

   return VK_SUCCESS;
}

VkResult
hk_sampler_create_from_state(struct hk_device *dev,
                             const struct vk_sampler_state *state,
                             struct hk_sampler **out)
{
   struct hk_sampler *sampler =
      vk_zalloc(&dev->vk.alloc, sizeof(*sampler), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!sampler)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result =
      hk_sampler_init_from_state(dev, sampler, state, NULL, false);
   if (result != VK_SUCCESS) {
      vk_free(&dev->vk.alloc, sampler);
      return result;
   }

   *out = sampler;
   return VK_SUCCESS;
}

void
hk_sampler_destroy_internal(struct hk_device *dev, struct hk_sampler *sampler)
{
   if (!sampler)
      return;

   hk_sampler_release_heap(dev, sampler);
   vk_free(&dev->vk.alloc, sampler);
}

static VkResult
hk_register_border(struct hk_device *dev, struct hk_sampler *owner,
                   bool request_index, uint32_t *index_out);

static void
hk_unregister_border(struct hk_device *dev, uint32_t index,
                     struct hk_sampler *owner);

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateSampler(VkDevice device,
                 const VkSamplerCreateInfo *info /* pCreateInfo */,
                 const VkAllocationCallbacks *pAllocator, VkSampler *pSampler)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (!info || !pSampler)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);

   struct vk_sampler_state state;
   vk_sampler_state_init(&state, info);

   VkSampler handle;
   VkResult result = hk_create_sampler(dev, info, &state, pAllocator, &handle);
   if (result != VK_SUCCESS)
      return result;

   /* Only application-created sampler objects implicitly register a color.
    * Heap writes and shader-internal samplers do not own registrations.
    */
   if (vk_border_color_is_custom(state.border_color) &&
       state.border_color_index == MESA_VK_MAX_CUSTOM_BORDER_COLOR) {
      VK_FROM_HANDLE(hk_sampler, sampler, handle);
      uint32_t index;
      result = hk_register_border(dev, sampler, false, &index);
      if (result != VK_SUCCESS) {
         hk_DestroySampler(device, handle, pAllocator);
         return result;
      }
      sampler->implicit_border_index_plus_one = index + 1;
   }

   *pSampler = handle;
   return VK_SUCCESS;
}

VkResult
hk_create_sampler(struct hk_device *dev, const VkSamplerCreateInfo *info,
                  const struct vk_sampler_state *state,
                  const VkAllocationCallbacks *pAllocator, VkSampler *pSampler)
{
   VkDevice device = hk_device_to_handle(dev);
   struct hk_sampler *sampler =
      vk_sampler_create(&dev->vk, info, pAllocator, sizeof(*sampler));
   if (!sampler)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   const VkOpaqueCaptureDescriptorDataCreateInfoEXT *replay_info =
      (info->flags & VK_SAMPLER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT)
         ? vk_find_struct_const(info->pNext,
                                OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT)
         : NULL;
   struct hk_sampler_capture replay_data;
   if (replay_info) {
      if (!replay_info->opaqueCaptureDescriptorData) {
         hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
         return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
      }
      memcpy(&replay_data, replay_info->opaqueCaptureDescriptorData,
             sizeof(replay_data));
   }
   const struct hk_sampler_capture *replay = replay_info ? &replay_data : NULL;
   const bool capture =
      info->flags & VK_SAMPLER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;

   VkResult result =
      hk_sampler_init_from_state(dev, sampler, state, replay, capture);
   if (result != VK_SUCCESS) {
      hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
      return result;
   }

   *pSampler = hk_sampler_to_handle(sampler);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroySampler(VkDevice device, VkSampler _sampler,
                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_sampler, sampler, _sampler);

   if (!sampler)
      return;

   if (sampler->implicit_border_index_plus_one)
      hk_unregister_border(dev, sampler->implicit_border_index_plus_one - 1,
                           sampler);

   hk_sampler_release_heap(dev, sampler);
   vk_sampler_destroy(&dev->vk, pAllocator, &sampler->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetSamplerOpaqueCaptureDescriptorDataEXT(
   VkDevice device, const VkSamplerCaptureDescriptorDataInfoEXT *pInfo,
   void *pData)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (!pInfo || !pData)
      return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   VK_FROM_HANDLE(hk_sampler, sampler, pInfo->sampler);
   if (!sampler)
      return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);

   struct hk_sampler_capture capture = {0};
   for (unsigned p = 0; p < sampler->plane_count; ++p) {
      if (sampler->planes[p].hw)
         capture.hw[p] = sampler->planes[p].hw->index + 1;
      if (sampler->planes[p].unbiased)
         capture.unbiased[p] = sampler->planes[p].unbiased->index + 1;
   }
   memcpy(pData, &capture, sizeof(capture));
   return VK_SUCCESS;
}

static VkResult
hk_register_border(struct hk_device *dev, struct hk_sampler *owner,
                   bool request_index, uint32_t *index_out)
{
   const uint32_t max_entries =
      hk_device_physical(dev)->vk.properties.maxCustomBorderColorSamplers;

   VkResult result = VK_SUCCESS;
   simple_mtx_lock(&dev->custom_border_lock);

   uint32_t idx;
   if (request_index) {
      if (*index_out >= max_entries ||
          (*index_out < dev->custom_border_color_count &&
           dev->custom_border_colors[*index_out].used)) {
         result = VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS;
         goto out;
      }
      idx = *index_out;
   } else {
      idx = dev->custom_border_first_free;
      if (idx >= max_entries) {
         result = VK_ERROR_TOO_MANY_OBJECTS;
         goto out;
      }
   }

   if (idx >= dev->custom_border_color_count) {
      size_t new_count = MAX2((size_t)dev->custom_border_color_count * 2, 16u);
      while (new_count <= idx) {
         if (new_count >= max_entries / 2) {
            new_count = max_entries;
            break;
         }
         new_count *= 2;
      }
      new_count = MIN2(new_count, (size_t)max_entries);
      if (new_count > SIZE_MAX / sizeof(*dev->custom_border_colors)) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto out;
      }
      struct hk_custom_border_entry *grown = realloc(
         dev->custom_border_colors, new_count * sizeof(*grown));
      if (!grown) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto out;
      }
      memset(grown + dev->custom_border_color_count, 0,
             (new_count - dev->custom_border_color_count) * sizeof(*grown));
      dev->custom_border_colors = grown;
      dev->custom_border_color_count = (uint32_t)new_count;
   }

   dev->custom_border_colors[idx].implicit_owner = owner;
   dev->custom_border_colors[idx].used = true;
   while (dev->custom_border_first_free < dev->custom_border_color_count &&
          dev->custom_border_colors[dev->custom_border_first_free].used)
      dev->custom_border_first_free++;
   *index_out = idx;

out:
   simple_mtx_unlock(&dev->custom_border_lock);
   return result == VK_SUCCESS ? VK_SUCCESS : vk_error(dev, result);
}

static void
hk_unregister_border(struct hk_device *dev, uint32_t index,
                     struct hk_sampler *owner)
{
   simple_mtx_lock(&dev->custom_border_lock);
   /* An explicitly unregistered index may already have been reused by
    * the time the original implicit owner is destroyed.
    */
   if (index < dev->custom_border_color_count &&
       (!owner || dev->custom_border_colors[index].implicit_owner == owner)) {
      dev->custom_border_colors[index] = (struct hk_custom_border_entry){0};
      dev->custom_border_first_free = MIN2(dev->custom_border_first_free, index);
   }
   simple_mtx_unlock(&dev->custom_border_lock);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_RegisterCustomBorderColorEXT(
   VkDevice device, const VkSamplerCustomBorderColorCreateInfoEXT *pBorderColor,
   VkBool32 requestIndex, uint32_t *pIndex)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (!pBorderColor || !pIndex)
      return vk_error(dev, VK_ERROR_VALIDATION_FAILED);

   return hk_register_border(dev, NULL, requestIndex, pIndex);
}

VKAPI_ATTR void VKAPI_CALL
hk_UnregisterCustomBorderColorEXT(VkDevice device, uint32_t index)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   hk_unregister_border(dev, index, NULL);
}
