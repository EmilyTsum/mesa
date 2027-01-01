/* SPDX-License-Identifier: MIT */
#include <stdio.h>

#include "zink_surface.h"

int
main(void)
{
   static const struct {
      const char *name;
      enum pipe_texture_target target;
      unsigned depth, array_size, level, first, last;
      bool single;
      enum pipe_texture_target expected;
   } cases[] = {
      {"3D, all slices", PIPE_TEXTURE_3D, 8, 1, 1, 0, 3, false, PIPE_TEXTURE_3D},
      {"3D, one slice of four", PIPE_TEXTURE_3D, 8, 1, 1, 3, 3, true, PIPE_TEXTURE_2D},
      {"3D, all of a level with one slice", PIPE_TEXTURE_3D, 8, 1, 3, 0, 0, false, PIPE_TEXTURE_3D},
      {"3D, the only slice of a level", PIPE_TEXTURE_3D, 8, 1, 3, 0, 0, true, PIPE_TEXTURE_2D},
      {"2D array, all layers", PIPE_TEXTURE_2D_ARRAY, 1, 4, 1, 0, 3, false, PIPE_TEXTURE_2D_ARRAY},
      {"2D array, one layer", PIPE_TEXTURE_2D_ARRAY, 1, 4, 1, 2, 2, true, PIPE_TEXTURE_2D},
      {"2D array, all of one layer", PIPE_TEXTURE_2D_ARRAY, 1, 1, 0, 0, 0, false, PIPE_TEXTURE_2D_ARRAY},
      {"2D array, the only layer", PIPE_TEXTURE_2D_ARRAY, 1, 1, 0, 0, 0, true, PIPE_TEXTURE_2D},
      {"2D array, a texture view of one layer", PIPE_TEXTURE_2D_ARRAY, 1, 4, 0, 2, 2, false, PIPE_TEXTURE_2D_ARRAY},
      {"1D array, a texture view of one layer", PIPE_TEXTURE_1D_ARRAY, 1, 4, 0, 2, 2, false, PIPE_TEXTURE_1D_ARRAY},
      {"1D array, the only layer", PIPE_TEXTURE_1D_ARRAY, 1, 1, 0, 0, 0, true, PIPE_TEXTURE_1D},
      {"2D", PIPE_TEXTURE_2D, 1, 1, 0, 0, 0, true, PIPE_TEXTURE_2D},
   };
   int ret = 0;

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      struct pipe_resource pres = {
         .target = cases[i].target,
         .depth0 = cases[i].depth,
         .array_size = cases[i].array_size,
      };
      struct pipe_image_view view = {.resource = &pres};
      view.u.tex.level = cases[i].level;
      view.u.tex.first_layer = cases[i].first;
      view.u.tex.last_layer = cases[i].last;
      view.u.tex.single_layer_view = cases[i].single;

      const enum pipe_texture_target target = zink_image_view_target(&view);
      if (target != cases[i].expected) {
         fprintf(stderr, "%s: target %u, expected %u\n", cases[i].name, target, cases[i].expected);
         ret = 1;
      }
   }
   return ret;
}
