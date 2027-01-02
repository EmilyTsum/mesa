/* SPDX-License-Identifier: MIT */

#pragma once

#include <stdbool.h>
#include <stdio.h>

struct clc_output {
   const char *path;
   char *tmp;
   FILE *fp;
};

/* Zero-initialize both outputs and always discard them, even on failure. */
bool clc_output_open(struct clc_output *out, const char *path);
bool clc_outputs_publish(struct clc_output *header, struct clc_output *source);
void clc_output_discard(struct clc_output *out);
