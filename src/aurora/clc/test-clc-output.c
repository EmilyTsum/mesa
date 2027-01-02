/* SPDX-License-Identifier: MIT */

#include "clc_output.h"

#undef NDEBUG
#include <assert.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static bool
generate(const void *data, size_t size, const char *source_path, bool fail_write)
{
   struct clc_output header = {0}, source = {0};
   bool ok = false;
   if (clc_output_open(&header, "out.h") &&
       clc_output_open(&source, source_path)) {
      assert(fwrite(data, 1, size, header.fp) == size);
      if (fail_write) {
         /* Make the second output fail at write or flush time. */
         int fd = open("out.c", O_RDONLY);
         assert(fd >= 0);
         assert(dup2(fd, fileno(source.fp)) >= 0);
         assert(close(fd) == 0);
      }
      fputs("source", source.fp);
      ok = clc_outputs_publish(&header, &source);
   }
   clc_output_discard(&source);
   clc_output_discard(&header);
   return ok;
}

static struct stat
check_file(const char *path, const void *expected, size_t size, mode_t mode)
{
   struct stat st;
   assert(stat(path, &st) == 0);
   assert((st.st_mode & 07777) == mode);
   FILE *fp = fopen(path, "rb");
   assert(fp);
   char *buf = malloc(size + 1);
   assert(buf);
   assert(fread(buf, 1, size + 1, fp) == size);
   assert(!ferror(fp) && !memcmp(buf, expected, size));
   free(buf);
   assert(fclose(fp) == 0);
   return st;
}

int
main(void)
{
   char dir[] = "clc-output-XXXXXX";
   assert(mkdtemp(dir) && chdir(dir) == 0);
   mode_t mask = umask(0027);

   static char data[32768];
   data[sizeof(data) - 1] = 'x';
   assert(generate(data, sizeof(data), "out.c", false));
   umask(mask);
   check_file("out.h", data, sizeof(data), 0640);
   struct stat source = check_file("out.c", "source", 6, 0640);

   assert(chmod("out.h", 0604) == 0);
   const struct timespec stamp[2] = {{100, 0}, {200, 0}};
   assert(utimensat(AT_FDCWD, "out.h", stamp, 0) == 0);
   struct stat orig = check_file("out.h", data, sizeof(data), 0604);
   assert(generate(data, sizeof(data), "out.c", false));
   struct stat same = check_file("out.h", data, sizeof(data), 0604);
   assert(same.st_ino == orig.st_ino && same.st_mtime == orig.st_mtime);

   /* Neither a second open failure nor a late write failure may publish. */
   assert(!generate("bad", 3, "missing/out.c", false));
   assert(!generate("bad", 3, "out.c", true));
   assert(!generate("bad", 3, ".", false));
   assert(check_file("out.h", data, sizeof(data), 0604).st_ino == orig.st_ino);

   /* An open reader must keep seeing the old last byte across replacement. */
   int reader = open("out.h", O_RDONLY);
   assert(reader >= 0);
   data[sizeof(data) - 1] = 'y';
   assert(generate(data, sizeof(data), "out.c", false));
   assert(check_file("out.h", data, sizeof(data), 0604).st_ino != orig.st_ino);
   char last;
   assert(pread(reader, &last, 1, sizeof(data) - 1) == 1 && last == 'x');
   assert(close(reader) == 0);

   assert(generate(data, 0, "out.c", false));
   check_file("out.h", data, 0, 0604);
   assert(generate(data, 1, "out.c", false));
   assert(check_file("out.c", "source", 6, 0640).st_ino == source.st_ino);

   /* The other output can change independently as well. */
   struct stat short_header = check_file("out.h", data, 1, 0604);
   assert(truncate("out.c", 3) == 0);
   assert(generate(data, 1, "out.c", false));
   assert(check_file("out.c", "source", 6, 0640).st_ino != source.st_ino);
   assert(check_file("out.h", data, 1, 0604).st_ino == short_header.st_ino);

   assert(unlink("out.c") == 0 && unlink("out.h") == 0);
   assert(chdir("..") == 0 && rmdir(dir) == 0); /* No leftover siblings. */
   return 0;
}
