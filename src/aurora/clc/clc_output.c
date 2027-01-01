/* SPDX-License-Identifier: MIT */

#include "clc_output.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static bool
output_error(const struct clc_output *out)
{
   fprintf(stderr, "asahi_clc: %s: %s\n", out->path, strerror(errno));
   return false;
}

bool
clc_output_open(struct clc_output *out, const char *path)
{
   const char suffix[] = ".tmp.XXXXXX";
   out->path = path;
   size_t len = strlen(path);
   char *tmp = malloc(len + sizeof(suffix));
   if (!tmp)
      return output_error(out);

   memcpy(tmp, path, len);
   memcpy(tmp + len, suffix, sizeof(suffix));
   int fd = mkstemp(tmp);
   if (fd < 0) {
      output_error(out);
      free(tmp);
      return false;
   }

   out->tmp = tmp;
   out->fp = fdopen(fd, "w+b");
   if (!out->fp) {
      output_error(out);
      close(fd);
      return false;
   }

   return true;
}

void
clc_output_discard(struct clc_output *out)
{
   if (out->fp)
      fclose(out->fp);
   if (out->tmp && unlink(out->tmp))
      output_error(out);
   free(out->tmp);
}

/* Compare both streams through EOF, including a possible final short block.
 * A read error must never authorize replacing a previously good output.
 */
static bool
compare_output(FILE *old, FILE *generated, bool *same)
{
   if (fseek(generated, 0, SEEK_SET))
      return false;

   for (;;) {
      char a[16384], b[sizeof(a)];
      size_t na = fread(a, 1, sizeof(a), old);
      size_t nb = fread(b, 1, sizeof(b), generated);
      if (ferror(old) || ferror(generated))
         return false;

      *same = na == nb && !memcmp(a, b, na);
      if (!*same || na == 0)
         return true;
   }
}

static bool
prepare_output(struct clc_output *out)
{
   if (ferror(out->fp)) {
      errno = EIO;
      return output_error(out);
   }
   if (fflush(out->fp))
      return output_error(out);

   bool same = false;
   mode_t mode;
   struct stat st;
   if (lstat(out->path, &st) == 0) {
      /* Never replace a symlink, device or FIFO with generated code. */
      if (!S_ISREG(st.st_mode)) {
         errno = EINVAL;
         return output_error(out);
      }

      /* Require write access as before, without truncating the old file. */
      FILE *old = fopen(out->path, "r+b");
      if (!old)
         return output_error(out);

      bool ok = compare_output(old, out->fp, &same);
      if (!ok)
         output_error(out);
      if (fclose(old))
         return output_error(out);
      if (!ok)
         return false;
      mode = st.st_mode & 07777;
   } else if (errno == ENOENT) {
      /* Match fopen("w") on first creation. All workers have exited. */
      mode_t mask = umask(0777);
      umask(mask);
      mode = 0666 & ~mask;
   } else {
      return output_error(out);
   }

   if (!same) {
      int fd = fileno(out->fp);
      if (fchmod(fd, mode) || fstat(fd, &st))
         return output_error(out);

      /* Some filesystems silently clear mode bits on chmod. */
      if ((st.st_mode & 07777) != mode) {
         errno = EPERM;
         return output_error(out);
      }
   }

   int ret = fclose(out->fp);
   out->fp = NULL;
   if (ret)
      return output_error(out);

   if (same) {
      if (unlink(out->tmp))
         return output_error(out);
      free(out->tmp);
      out->tmp = NULL;
   }
   return true;
}

static bool
publish_output(struct clc_output *out)
{
   if (out->tmp && rename(out->tmp, out->path))
      return output_error(out);

   free(out->tmp);
   out->tmp = NULL;
   return true;
}

bool
clc_outputs_publish(struct clc_output *header, struct clc_output *source)
{
   /* Check both streams before either rename. Keep the old header until the
    * source has been published. Each replacement is individually atomic.
    */
   return prepare_output(header) && prepare_output(source) &&
          publish_output(source) && publish_output(header);
}
