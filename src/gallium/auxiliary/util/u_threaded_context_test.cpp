/* Copyright 2027 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Buffer maps of the threaded context when something in them runs out of
 * memory: the map must fail and leave the context usable.
 */

#include <stdlib.h>
#include <string.h>
#include <vector>
#include <gtest/gtest.h>

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/os_misc.h"
#include "util/slab.h"
#include "util/u_inlines.h"
#include "util/set.h"
#include "util/u_threaded_context.h"
#include "util/u_upload_mgr.h"

/* The linker sends the allocations of Mesa's code here. */
static thread_local bool fail_malloc, fail_calloc;

extern "C" {
void *__real_malloc(size_t size);
void *__real_calloc(size_t n, size_t size);

void *
__wrap_malloc(size_t size)
{
   return fail_malloc ? NULL : __real_malloc(size);
}

void *
__wrap_calloc(size_t n, size_t size)
{
   return fail_calloc ? NULL : __real_calloc(n, size);
}
}

static constexpr unsigned SIZE = 4096;

struct buffer {
   struct threaded_resource b;
   uint8_t data[1]; /* width0 bytes */
};

static bool fail_driver_map, fail_resource_create;
static int live_buffers, live_transfers;

static struct pipe_resource *
resource_create(struct pipe_screen *screen, const struct pipe_resource *templ)
{
   if (fail_resource_create)
      return NULL;

   struct buffer *buf =
      (struct buffer *)calloc(1, sizeof(*buf) + templ->width0);
   struct pipe_resource *res = &buf->b.b;
   *res = *templ;
   res->screen = screen;
   res->next = NULL;
   pipe_reference_init(&res->reference, 1);
   threaded_resource_init(res, false);
   live_buffers++;
   return res;
}

static void
resource_destroy(struct pipe_screen *screen, struct pipe_resource *res)
{
   threaded_resource_deinit(res);
   live_buffers--;
   free(res);
}

static void *
buffer_map(struct pipe_context *pipe, struct pipe_resource *res, unsigned level,
           unsigned usage, const struct pipe_box *box,
           struct pipe_transfer **transfer)
{
   if (fail_driver_map)
      return NULL;

   struct threaded_transfer *t =
      (struct threaded_transfer *)calloc(1, sizeof(*t));
   pipe_resource_reference(&t->b.resource, res);
   t->b.usage = (enum pipe_map_flags)usage;
   t->b.box = *box;
   *transfer = &t->b;
   live_transfers++;
   return usage & PIPE_MAP_CLIENT_POINTER ? PIPE_TRANSFER_CLIENT_POINTER
                                          : ((struct buffer *)res)->data + box->x;
}

static void
buffer_unmap(struct pipe_context *pipe, struct pipe_transfer *transfer)
{
   pipe_resource_reference(&transfer->resource, NULL);
   live_transfers--;
   free(transfer);
}

/* Nothing here looks at the old buffer after it was replaced. */
static void
replace_storage(struct pipe_context *pipe, struct pipe_resource *dst,
                struct pipe_resource *src, unsigned num_rebinds,
                uint64_t rebind_mask, uint32_t delete_buffer_id)
{
}

class threaded_context_map : public ::testing::Test {
protected:
   void SetUp() override
   {
      os_set_option("GALLIUM_THREAD", "true", true);
      fail_malloc = fail_calloc = fail_driver_map = fail_resource_create = false;
      live_buffers = live_transfers = 0;

      /* pipe_screen has const members, so it has no default constructor. */
      screen = (struct pipe_screen *)calloc(1, sizeof(*screen));
      struct pipe_caps *caps = (struct pipe_caps *)&screen->caps;
      caps->prefer_real_buffer_in_constbuf0 = true;
      caps->min_map_buffer_alignment = 64;
      caps->constant_buffer_offset_alignment = 64;
      screen->resource_create = resource_create;
      screen->resource_destroy = resource_destroy;

      driver = (struct pipe_context *)calloc(1, sizeof(*driver));
      driver->screen = screen;
      driver->destroy = [](struct pipe_context *pipe) {
         u_upload_destroy(pipe->stream_uploader);
         free(pipe);
      };
      driver->buffer_map = buffer_map;
      driver->buffer_unmap = buffer_unmap;
      driver->transfer_flush_region = [](struct pipe_context *,
                                         struct pipe_transfer *,
                                         const struct pipe_box *) {};
      driver->resource_copy_region =
         [](struct pipe_context *, struct pipe_resource *dst, unsigned,
            unsigned x, unsigned, unsigned, struct pipe_resource *src, unsigned,
            const struct pipe_box *box) {
            memcpy(((struct buffer *)dst)->data + x,
                   ((struct buffer *)src)->data + box->x, box->width);
         };
      driver->flush = [](struct pipe_context *, struct pipe_fence_handle **,
                         unsigned) {};
      driver->buffer_subdata = [](struct pipe_context *,
                                  struct pipe_resource *dst, unsigned,
                                  unsigned offset, unsigned size,
                                  const void *data) {
         memcpy(((struct buffer *)dst)->data + offset, data, size);
      };
      driver->resource_release = u_default_resource_release;
      driver->stream_uploader = driver->const_uploader =
         u_upload_create_default(driver);

      slab_create_parent(&pool, sizeof(struct threaded_transfer), 4);
      ctx = threaded_context_create(driver, &pool, replace_storage, NULL, NULL);
      ASSERT_NE(ctx, nullptr);
      ASSERT_NE(ctx, driver);

      struct pipe_resource templ = {};
      templ.target = PIPE_BUFFER;
      templ.format = PIPE_FORMAT_R8_UNORM;
      templ.width0 = SIZE;
      templ.height0 = templ.depth0 = templ.array_size = 1;
      res = resource_create(screen, &templ);
   }

   void TearDown() override
   {
      pipe_resource_reference(&res, NULL);
      ctx->destroy(ctx);
      slab_destroy_parent(&pool);
      EXPECT_EQ(live_buffers, 0);
      EXPECT_EQ(live_transfers, 0);
      free(screen);
   }

   void *map(unsigned usage)
   {
      struct pipe_box box;
      u_box_1d(128, 64, &box);
      transfer = NULL;
      return ctx->buffer_map(ctx, res, 0, usage, &box, &transfer);
   }

   /* The same map works as soon as there is memory again. */
   void works(unsigned usage)
   {
      fail_malloc = fail_calloc = fail_driver_map = fail_resource_create = false;
      void *ptr = map(usage);
      ASSERT_NE(ptr, nullptr);
      ASSERT_NE(transfer, nullptr);
      if (usage & PIPE_MAP_CLIENT_POINTER)
         return; /* unmapped by destroying the context */
      if (usage & PIPE_MAP_WRITE)
         memset(ptr, 0x5a, 64);
      ctx->buffer_unmap(ctx, transfer);
      ctx->flush(ctx, NULL, 0);
      threaded_context_unwrap_sync(ctx);
      if (usage & PIPE_MAP_WRITE)
         EXPECT_EQ(((struct buffer *)res)->data[128 + 63], 0x5a);
   }

   /* Make the buffer look used, so that DISCARD_RANGE takes a staging buffer
    * and isn't turned into an unsynchronized map. */
   void staging_only()
   {
      res->flags |= PIPE_RESOURCE_FLAG_DONT_MAP_DIRECTLY;
   }

   struct pipe_screen *screen;
   struct pipe_context *driver, *ctx;
   struct slab_parent_pool pool;
   struct pipe_resource *res;
   struct pipe_transfer *transfer;
};

TEST_F(threaded_context_map, driver_map_fails)
{
   fail_driver_map = true;
   EXPECT_EQ(map(PIPE_MAP_READ), nullptr);
   EXPECT_EQ(map(PIPE_MAP_WRITE | PIPE_MAP_UNSYNCHRONIZED), nullptr);
   works(PIPE_MAP_READ);
   works(PIPE_MAP_WRITE);
}

TEST_F(threaded_context_map, staging_transfer_fails)
{
   staging_only();
   fail_malloc = true;
   void *ptr = map(PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE);
   fail_malloc = false;
   EXPECT_EQ(ptr, nullptr);
   works(PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE);
}

TEST_F(threaded_context_map, staging_buffer_fails)
{
   staging_only();
   fail_resource_create = true;
   EXPECT_EQ(map(PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE), nullptr);
   works(PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE);
}

TEST_F(threaded_context_map, cpu_storage_copy_fails)
{
   struct threaded_resource *tres = threaded_resource(res);
   memset(((struct buffer *)res)->data, 0x33, SIZE);
   util_range_add(res, &tres->valid_buffer_range, 0, SIZE);
   tres->allow_cpu_storage = true;

   /* Without the copy of the data, the buffer itself must be mapped. */
   fail_driver_map = true;
   EXPECT_EQ(map(PIPE_MAP_READ), nullptr);
   EXPECT_EQ(tres->cpu_storage, nullptr);
   fail_driver_map = false;
   void *ptr = map(PIPE_MAP_READ);
   ASSERT_NE(ptr, nullptr);
   EXPECT_EQ(*(uint8_t *)ptr, 0x33);
   ctx->buffer_unmap(ctx, transfer);
   threaded_context_unwrap_sync(ctx);
}

TEST_F(threaded_context_map, cpu_storage_transfer_fails)
{
   struct threaded_resource *tres = threaded_resource(res);
   tres->allow_cpu_storage = true;
   struct pipe_transfer *first;
   ASSERT_NE(map(PIPE_MAP_WRITE), nullptr); /* allocates the storage */
   first = transfer;

   /* Use up the transfers of the pool's page. */
   struct pipe_transfer *more[3];
   for (unsigned i = 0; i < 3; i++) {
      ASSERT_NE(map(PIPE_MAP_WRITE), nullptr);
      more[i] = transfer;
   }
   fail_malloc = true;
   void *ptr = map(PIPE_MAP_WRITE);
   fail_malloc = false;
   EXPECT_EQ(ptr, nullptr);
   EXPECT_NE(tres->cpu_storage, nullptr);

   ctx->buffer_unmap(ctx, first);
   for (unsigned i = 0; i < 3; i++)
      ctx->buffer_unmap(ctx, more[i]);
   threaded_context_unwrap_sync(ctx);
}

TEST_F(threaded_context_map, client_pointer_uploader_fails)
{
   staging_only();
   const unsigned usage =
      PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE | PIPE_MAP_CLIENT_POINTER;
   fail_calloc = true;
   void *ptr = map(usage);
   fail_calloc = false;
   EXPECT_EQ(ptr, nullptr);
   EXPECT_EQ(ctx->clientptr_uploader, nullptr);

   fail_resource_create = true;
   EXPECT_EQ(map(usage), nullptr);
   EXPECT_NE(ctx->clientptr_uploader, nullptr);
}

struct rp_snapshot {
   bool has_resolve;
   uint8_t cbuf_invalidate;
   bool zsbuf_invalidate;
   struct pipe_resource *resolve[2];
   struct pipe_box resolve_box;
};

struct rp_driver_state {
   struct threaded_context *tc;
   std::vector<rp_snapshot> draw_infos;
   std::vector<pipe_blit_info> blits;
};

static rp_driver_state *g_rp_state;

class threaded_context_renderpass : public ::testing::Test {
protected:
   void SetUp() override
   {
      os_set_option("GALLIUM_THREAD", "true", true);
      fail_malloc = fail_calloc = fail_driver_map = fail_resource_create = false;
      live_buffers = live_transfers = 0;

      state = {};
      g_rp_state = &state;

      screen = (struct pipe_screen *)calloc(1, sizeof(*screen));
      struct pipe_caps *caps = (struct pipe_caps *)&screen->caps;
      caps->prefer_real_buffer_in_constbuf0 = true;
      caps->min_map_buffer_alignment = 64;
      caps->constant_buffer_offset_alignment = 64;
      struct pipe_shader_caps *fs_caps =
         (struct pipe_shader_caps *)&screen->shader_caps[MESA_SHADER_FRAGMENT];
      fs_caps->max_texture_samplers = 16;
      fs_caps->max_shader_images = 8;
      screen->resource_create = resource_create;
      screen->resource_destroy = resource_destroy;

      driver = (struct pipe_context *)calloc(1, sizeof(*driver));
      driver->screen = screen;
      driver->destroy = [](struct pipe_context *pipe) {
         u_upload_destroy(pipe->stream_uploader);
         free(pipe);
      };
      driver->set_framebuffer_state =
         [](struct pipe_context *, const struct pipe_framebuffer_state *) {};
      driver->draw_vbo =
         [](struct pipe_context *, const struct pipe_draw_info *, unsigned,
            const struct pipe_draw_indirect_info *,
            const struct pipe_draw_start_count_bias *, unsigned) {
            const struct tc_renderpass_info *info =
               threaded_context_get_renderpass_info(g_rp_state->tc);
            rp_snapshot snap = {};
            snap.has_resolve = info->has_resolve;
            snap.cbuf_invalidate = info->cbuf_invalidate;
            snap.zsbuf_invalidate = info->zsbuf_invalidate;
            snap.resolve[0] = info->resolve[0];
            snap.resolve[1] = info->resolve[1];
            snap.resolve_box.x = info->resolve_geometry.x;
            snap.resolve_box.y = info->resolve_geometry.y;
            snap.resolve_box.z = info->resolve_geometry.z;
            snap.resolve_box.width = info->resolve_geometry.width;
            snap.resolve_box.height = info->resolve_geometry.height;
            snap.resolve_box.depth = info->resolve_geometry.depth;
            g_rp_state->draw_infos.push_back(snap);
         };
      driver->blit = [](struct pipe_context *, const struct pipe_blit_info *info) {
         g_rp_state->blits.push_back(*info);
      };
      driver->invalidate_resource =
         [](struct pipe_context *, struct pipe_resource *) {};
      driver->set_sampler_views =
         [](struct pipe_context *, mesa_shader_stage, unsigned, unsigned,
            unsigned, struct pipe_sampler_view **) {};
      driver->set_shader_images =
         [](struct pipe_context *, mesa_shader_stage, unsigned, unsigned,
            unsigned, const struct pipe_image_view *) {};
      driver->image_copy_buffer =
         [](struct pipe_context *, struct pipe_resource *,
            struct pipe_resource *, unsigned, unsigned, unsigned, unsigned,
            const struct pipe_box *) {};
      driver->flush = [](struct pipe_context *, struct pipe_fence_handle **,
                         unsigned) {};
      driver->resource_release = u_default_resource_release;
      driver->stream_uploader = driver->const_uploader =
         u_upload_create_default(driver);

      struct threaded_context_options opts = {};
      opts.parse_renderpass_info = true;
      opts.dsa_parse = [](void *, struct tc_renderpass_info *) {};
      opts.fs_parse = [](void *, struct tc_renderpass_info *) {};

      slab_create_parent(&pool, sizeof(struct threaded_transfer), 4);
      ctx = threaded_context_create(driver, &pool, replace_storage, &opts, &tc);
      ASSERT_NE(ctx, nullptr);
      ASSERT_NE(ctx, driver);
      state.tc = tc;

      ms_color = create_tex(PIPE_FORMAT_R8G8B8A8_UNORM, 4);
      dst_color = create_tex(PIPE_FORMAT_R8G8B8A8_UNORM, 1);
      other_tex = create_tex(PIPE_FORMAT_R8G8B8A8_UNORM, 1);
      ms_depth = create_tex(PIPE_FORMAT_Z24_UNORM_S8_UINT, 4);
      dst_depth = create_tex(PIPE_FORMAT_Z24_UNORM_S8_UINT, 1);
   }

   void TearDown() override
   {
      struct pipe_framebuffer_state empty = {};
      ctx->set_framebuffer_state(ctx, &empty);
      ctx->flush(ctx, NULL, 0);
      threaded_context_unwrap_sync(ctx);

      pipe_resource_reference(&ms_color, NULL);
      pipe_resource_reference(&dst_color, NULL);
      pipe_resource_reference(&other_tex, NULL);
      pipe_resource_reference(&ms_depth, NULL);
      pipe_resource_reference(&dst_depth, NULL);
      ctx->destroy(ctx);
      slab_destroy_parent(&pool);
      EXPECT_EQ(live_buffers, 0);
      EXPECT_EQ(live_transfers, 0);
      free(screen);
      g_rp_state = nullptr;
   }

   struct pipe_resource *create_tex(enum pipe_format fmt, unsigned samples)
   {
      struct pipe_resource templ = {};
      templ.target = PIPE_TEXTURE_2D;
      templ.format = fmt;
      templ.width0 = 512;
      templ.height0 = 512;
      templ.depth0 = 1;
      templ.array_size = 1;
      templ.nr_samples = samples;
      templ.nr_storage_samples = samples;
      return resource_create(screen, &templ);
   }

   void bind_fb(bool with_depth)
   {
      struct pipe_framebuffer_state fb = {};
      fb.width = 512;
      fb.height = 512;
      fb.nr_cbufs = 1;
      fb.cbufs[0].texture = ms_color;
      fb.cbufs[0].format = ms_color->format;
      if (with_depth) {
         fb.zsbuf.texture = ms_depth;
         fb.zsbuf.format = ms_depth->format;
      }
      ctx->set_framebuffer_state(ctx, &fb);
   }

   void draw()
   {
      struct pipe_draw_info info = {};
      info.mode = MESA_PRIM_TRIANGLES;
      info.instance_count = 1;
      struct pipe_draw_start_count_bias draw = {0, 3, 0};
      ctx->draw_vbo(ctx, &info, 0, NULL, &draw, 1);
   }

   void resolve(struct pipe_resource *src, struct pipe_resource *dst,
                int x, int y, int w, int h)
   {
      struct pipe_blit_info b = {};
      b.src.resource = src;
      b.src.format = src->format;
      u_box_2d(x, y, w, h, &b.src.box);
      b.dst.resource = dst;
      b.dst.format = dst->format;
      u_box_2d(x, y, w, h, &b.dst.box);
      b.mask = util_format_get_mask(src->format);
      ctx->blit(ctx, &b);
   }

   void bind_sampler_view(struct pipe_resource *tex)
   {
      ASSERT_LT(sv_count, ARRAY_SIZE(sv_storage));
      struct pipe_sampler_view *sv = &sv_storage[sv_count++];
      *sv = {};
      pipe_reference_init(&sv->reference, 1);
      sv->target = PIPE_TEXTURE_2D;
      sv->format = tex->format;
      sv->texture = tex;
      struct pipe_sampler_view *views[1] = {sv};
      ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0, views);
   }

   void sync()
   {
      ctx->flush(ctx, NULL, 0);
      threaded_context_unwrap_sync(ctx);
   }

   rp_driver_state state;
   struct pipe_screen *screen;
   struct pipe_context *driver, *ctx;
   struct threaded_context *tc;
   struct slab_parent_pool pool;
   struct pipe_resource *ms_color, *dst_color, *other_tex, *ms_depth, *dst_depth;
   struct pipe_sampler_view sv_storage[4];
   unsigned sv_count = 0;
};

TEST_F(threaded_context_renderpass, two_resolves_different_geometry)
{
   bind_fb(false);
   draw();
   resolve(ms_color, dst_color, 10, 20, 100, 80);
   resolve(ms_color, dst_color, 200, 220, 90, 70);
   ctx->invalidate_resource(ctx, ms_color);
   sync();

   ASSERT_EQ(state.draw_infos.size(), 1u);
   EXPECT_TRUE(state.draw_infos[0].has_resolve);
   EXPECT_EQ(state.draw_infos[0].cbuf_invalidate, 0u);
   EXPECT_EQ(state.draw_infos[0].resolve_box.x, 10);
   EXPECT_EQ(state.draw_infos[0].resolve_box.width, 100);

   ASSERT_EQ(state.blits.size(), 2u);
   EXPECT_EQ(state.blits[0].src.box.x, 10);
   EXPECT_EQ(state.blits[0].src.box.width, 100);
   EXPECT_EQ(state.blits[1].src.box.x, 200);
   EXPECT_EQ(state.blits[1].src.box.width, 90);
}

TEST_F(threaded_context_renderpass, two_resolves_same_geometry_deduplicated)
{
   bind_fb(false);
   draw();
   resolve(ms_color, dst_color, 10, 20, 100, 80);
   resolve(ms_color, dst_color, 10, 20, 100, 80);
   ctx->invalidate_resource(ctx, ms_color);
   sync();

   ASSERT_EQ(state.draw_infos.size(), 1u);
   EXPECT_TRUE(state.draw_infos[0].has_resolve);
   EXPECT_EQ(state.draw_infos[0].cbuf_invalidate, 1u);
   ASSERT_EQ(state.blits.size(), 1u);
   EXPECT_EQ(state.blits[0].src.box.x, 10);
}

TEST_F(threaded_context_renderpass, color_and_depth_resolve_same_geometry_enqueues_both)
{
   /* Pass 1: colour first, depth second, matching box -> both aspects are
    * recorded in renderpass_info AND both blits are enqueued so a driver that
    * rejects inline resolve still executes both. */
   bind_fb(true);
   draw();
   resolve(ms_color, dst_color, 0, 0, 512, 512);
   resolve(ms_depth, dst_depth, 0, 0, 512, 512);
   ctx->invalidate_resource(ctx, ms_color);
   ctx->invalidate_resource(ctx, ms_depth);

   /* Pass 2: depth first, colour second, matching box -> same guarantee. */
   draw();
   resolve(ms_depth, dst_depth, 0, 0, 256, 256);
   resolve(ms_color, dst_color, 0, 0, 256, 256);
   ctx->invalidate_resource(ctx, ms_color);
   ctx->invalidate_resource(ctx, ms_depth);
   sync();

   ASSERT_EQ(state.draw_infos.size(), 2u);
   EXPECT_TRUE(state.draw_infos[0].has_resolve);
   EXPECT_EQ(state.draw_infos[0].resolve[0], dst_color);
   EXPECT_EQ(state.draw_infos[0].resolve[1], dst_depth);
   EXPECT_EQ(state.draw_infos[0].cbuf_invalidate, 1u);
   EXPECT_TRUE(state.draw_infos[0].zsbuf_invalidate);

   EXPECT_TRUE(state.draw_infos[1].has_resolve);
   EXPECT_EQ(state.draw_infos[1].resolve[0], dst_color);
   EXPECT_EQ(state.draw_infos[1].resolve[1], dst_depth);
   EXPECT_EQ(state.draw_infos[1].cbuf_invalidate, 1u);
   EXPECT_TRUE(state.draw_infos[1].zsbuf_invalidate);

   ASSERT_EQ(state.blits.size(), 4u);
   EXPECT_EQ(state.blits[0].dst.resource, dst_color);
   EXPECT_EQ(state.blits[1].dst.resource, dst_depth);
   EXPECT_EQ(state.blits[2].dst.resource, dst_depth);
   EXPECT_EQ(state.blits[3].dst.resource, dst_color);
}

TEST_F(threaded_context_renderpass, color_and_depth_resolve_different_geometry)
{
   bind_fb(true);
   draw();
   resolve(ms_color, dst_color, 10, 20, 100, 80);
   resolve(ms_depth, dst_depth, 0, 0, 512, 512);
   ctx->invalidate_resource(ctx, ms_color);
   ctx->invalidate_resource(ctx, ms_depth);
   sync();

   ASSERT_EQ(state.draw_infos.size(), 1u);
   EXPECT_TRUE(state.draw_infos[0].has_resolve);
   EXPECT_EQ(state.draw_infos[0].resolve[0], dst_color);
   EXPECT_EQ(state.draw_infos[0].resolve[1], nullptr);
   EXPECT_EQ(state.draw_infos[0].cbuf_invalidate, 0u);
   EXPECT_FALSE(state.draw_infos[0].zsbuf_invalidate);

   ASSERT_EQ(state.blits.size(), 2u);
   EXPECT_EQ(state.blits[0].dst.resource, dst_color);
   EXPECT_EQ(state.blits[1].dst.resource, dst_depth);
   EXPECT_EQ(state.blits[1].src.box.width, 512);
}

TEST_F(threaded_context_renderpass, resolve_target_bound_mid_pass_not_inlined)
{
   bind_fb(false);
   draw();
   bind_sampler_view(dst_color);
   draw();
   resolve(ms_color, dst_color, 0, 0, 512, 512);
   ctx->invalidate_resource(ctx, ms_color);
   sync();

   ASSERT_EQ(state.draw_infos.size(), 2u);
   EXPECT_FALSE(state.draw_infos[0].has_resolve);
   EXPECT_EQ(state.draw_infos[0].cbuf_invalidate, 0u);
   EXPECT_EQ(state.draw_infos[0].resolve[0], nullptr);
   ASSERT_EQ(state.blits.size(), 1u);
   EXPECT_EQ(state.blits[0].dst.resource, dst_color);
}

TEST_F(threaded_context_renderpass, unrelated_texture_bound_mid_pass_keeps_inline_resolve)
{
   bind_fb(false);
   draw();
   bind_sampler_view(other_tex);
   draw();
   resolve(ms_color, dst_color, 101, 77, 203, 131);
   ctx->invalidate_resource(ctx, ms_color);
   sync();

   ASSERT_EQ(state.draw_infos.size(), 2u);
   EXPECT_TRUE(state.draw_infos[0].has_resolve);
   EXPECT_EQ(state.draw_infos[0].cbuf_invalidate, 1u);
   EXPECT_EQ(state.draw_infos[0].resolve[0], dst_color);
   EXPECT_EQ(state.draw_infos[0].resolve_box.x, 101);
   EXPECT_EQ(state.draw_infos[0].resolve_box.y, 77);
   EXPECT_EQ(state.draw_infos[0].resolve_box.width, 203);
   EXPECT_EQ(state.draw_infos[0].resolve_box.height, 131);
   ASSERT_EQ(state.blits.size(), 1u);
}

TEST_F(threaded_context_renderpass, two_passes_same_framebuffer_different_resolve_geometry)
{
   bind_fb(false);
   draw();
   resolve(ms_color, dst_color, 101, 77, 203, 131);
   ctx->invalidate_resource(ctx, ms_color);

   draw();
   resolve(ms_color, dst_color, 300, 290, 90, 170);
   ctx->invalidate_resource(ctx, ms_color);
   sync();

   ASSERT_EQ(state.draw_infos.size(), 2u);
   EXPECT_TRUE(state.draw_infos[0].has_resolve);
   EXPECT_EQ(state.draw_infos[0].cbuf_invalidate, 1u);
   EXPECT_EQ(state.draw_infos[0].resolve_box.x, 101);
   EXPECT_EQ(state.draw_infos[0].resolve_box.width, 203);

   EXPECT_TRUE(state.draw_infos[1].has_resolve);
   EXPECT_EQ(state.draw_infos[1].cbuf_invalidate, 1u);
   EXPECT_EQ(state.draw_infos[1].resolve_box.x, 300);
   EXPECT_EQ(state.draw_infos[1].resolve_box.width, 90);

   ASSERT_EQ(state.blits.size(), 2u);
   EXPECT_EQ(state.blits[0].src.box.x, 101);
   EXPECT_EQ(state.blits[1].src.box.x, 300);
}

TEST_F(threaded_context_renderpass, rp_bound_textures_null_fails_closed)
{
   struct threaded_context *tc = threaded_context(ctx);
   ASSERT_NE(tc->rp_bound_textures, nullptr);
   _mesa_set_destroy(tc->rp_bound_textures, NULL);
   tc->rp_bound_textures = NULL;
   tc->rp_bound_textures_unknown = true;

   /* Pass 1: mid-pass bind with NULL set must not crash and must fail closed. */
   bind_fb(false);
   draw();
   bind_sampler_view(other_tex);
   draw();
   resolve(ms_color, dst_color, 0, 0, 512, 512);
   ctx->invalidate_resource(ctx, ms_color);
   sync();

   ASSERT_EQ(state.draw_infos.size(), 2u);
   EXPECT_FALSE(state.draw_infos[0].has_resolve);
   EXPECT_EQ(state.draw_infos[0].cbuf_invalidate, 0u);
   EXPECT_EQ(state.draw_infos[0].resolve[0], nullptr);
   ASSERT_EQ(state.blits.size(), 1u);

   /* Pass 2: after pass reset, NULL set must remain fail closed. */
   draw();
   resolve(ms_color, dst_color, 0, 0, 512, 512);
   ctx->invalidate_resource(ctx, ms_color);
   sync();

   ASSERT_EQ(state.draw_infos.size(), 3u);
   EXPECT_FALSE(state.draw_infos[2].has_resolve);
   EXPECT_EQ(state.draw_infos[2].cbuf_invalidate, 0u);
   EXPECT_EQ(state.draw_infos[2].resolve[0], nullptr);
   ASSERT_EQ(state.blits.size(), 2u);
}

TEST_F(threaded_context_renderpass, rp_bound_textures_add_oom_fails_closed_and_resets)
{
   struct threaded_context *tc = threaded_context(ctx);
   struct set *set = tc->rp_bound_textures;
   ASSERT_NE(set, nullptr);

   bind_fb(false);
   draw();

   /* Saturate every slot of the initial table and clamp size_index past the
    * rehash table so _mesa_set_add() fails and returns NULL. */
   const uint32_t orig_size_index = set->size_index;
   const uint32_t orig_max_entries = set->max_entries;
   std::vector<char> dummy_keys(set->size);
   for (uint32_t i = 0; i < set->size; i++) {
      set->table[i].key = &dummy_keys[i];
      set->table[i].hash = i + 1;
   }
   set->entries = set->size;
   set->max_entries = set->size;
   set->size_index = 1000u;

   bind_sampler_view(dst_color);

   set->size_index = orig_size_index;
   set->max_entries = orig_max_entries;

   EXPECT_TRUE(tc->rp_bound_textures_unknown);
   EXPECT_EQ(_mesa_set_search(set, dst_color), nullptr);

   draw();
   resolve(ms_color, dst_color, 0, 0, 512, 512);
   ctx->invalidate_resource(ctx, ms_color);
   sync();

   /* Pass 1 must fail closed without inline resolve. */
   ASSERT_EQ(state.draw_infos.size(), 2u);
   EXPECT_FALSE(state.draw_infos[0].has_resolve);
   EXPECT_EQ(state.draw_infos[0].cbuf_invalidate, 0u);
   EXPECT_EQ(state.draw_infos[0].resolve[0], nullptr);
   ASSERT_EQ(state.blits.size(), 1u);

   /* Pass 2 starts fresh: rp_bound_textures_unknown is cleared and inline
    * resolve works again for unrelated mid-pass textures. */
   EXPECT_FALSE(tc->rp_bound_textures_unknown);
   draw();
   bind_sampler_view(other_tex);
   draw();
   resolve(ms_color, dst_color, 101, 77, 203, 131);
   ctx->invalidate_resource(ctx, ms_color);
   sync();

   ASSERT_EQ(state.draw_infos.size(), 4u);
   EXPECT_TRUE(state.draw_infos[2].has_resolve);
   EXPECT_EQ(state.draw_infos[2].cbuf_invalidate, 1u);
   EXPECT_EQ(state.draw_infos[2].resolve[0], dst_color);
   ASSERT_EQ(state.blits.size(), 2u);
}
