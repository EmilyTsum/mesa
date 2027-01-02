/* SPDX-License-Identifier: MIT */

#include <gtest/gtest.h>

#include "ir.h"
#include "builtin_functions.h"
#include "gl_nir_linker.h"
#include "glsl_parser_extras.h"
#include "linker_util.h"
#include "main/mtypes.h"
#include "nir.h"
#include "pipe/p_screen.h"
#include "program/program.h"
#include "standalone_scaffolding.h"

class glsl_invariance : public ::testing::Test {
protected:
   void SetUp() override
   {
      glsl_type_singleton_init_or_ref();
      _mesa_glsl_builtin_functions_init_or_ref();
      initialize_context_to_defaults(&ctx, API_OPENGL_COMPAT);
      ctx.Version = 42;
      ctx.Const.GLSLVersion = 420;
      ctx.Const.MaxVertexStreams = 1;
      ctx.Const.MaxUserAssignableUniformLocations = 1024;
      ctx.Const.Program[MESA_SHADER_VERTEX].MaxCombinedUniformComponents = 512;
      ctx.Const.Program[MESA_SHADER_TESS_CTRL].MaxCombinedUniformComponents = 64;
      ctx.Const.Program[MESA_SHADER_TESS_CTRL].MaxInputComponents = 64;
      ctx.Const.Program[MESA_SHADER_TESS_CTRL].MaxOutputComponents = 64;
      ctx.Const.Program[MESA_SHADER_TESS_EVAL].MaxCombinedUniformComponents = 64;
      ctx.Const.Program[MESA_SHADER_TESS_EVAL].MaxInputComponents = 64;
      ctx.Const.Program[MESA_SHADER_TESS_EVAL].MaxOutputComponents = 64;
      ctx.Const.Program[MESA_SHADER_FRAGMENT].MaxCombinedUniformComponents = 64;
      static const nir_shader_compiler_options options = {};
      ctx.screen->nir_options[MESA_SHADER_VERTEX] = &options;
      ctx.screen->nir_options[MESA_SHADER_TESS_CTRL] = &options;
      ctx.screen->nir_options[MESA_SHADER_TESS_EVAL] = &options;
      ctx.screen->nir_options[MESA_SHADER_FRAGMENT] = &options;
      program = standalone_create_shader_program();
   }

   void TearDown() override
   {
      if (program->_LinkedShaders[MESA_SHADER_VERTEX])
         ralloc_free(program->_LinkedShaders[MESA_SHADER_VERTEX]->Program->raster_pos_nir);
      standalone_destroy_shader_program(program);
      free(ctx.screen);
      _mesa_glsl_builtin_functions_decref();
      glsl_type_singleton_decref();
   }

   nir_shader *compile_and_maybe_link(const char *source, bool link,
                                      const char *fs_source = nullptr)
   {
      gl_shader *shader = standalone_add_shader_source(&ctx, program,
                                                      GL_VERTEX_SHADER, source);
      _mesa_glsl_compile_shader(&ctx, shader, NULL, false, false, true);
      EXPECT_EQ(shader->CompileStatus, COMPILE_SUCCESS) << shader->InfoLog;
      EXPECT_NE(shader->nir, nullptr);
      if (shader->CompileStatus != COMPILE_SUCCESS || !shader->nir)
         return nullptr;

      if (fs_source) {
         gl_shader *fs = standalone_add_shader_source(&ctx, program,
                                                      GL_FRAGMENT_SHADER,
                                                      fs_source);
         _mesa_glsl_compile_shader(&ctx, fs, NULL, false, false, true);
         EXPECT_EQ(fs->CompileStatus, COMPILE_SUCCESS) << fs->InfoLog;
         EXPECT_NE(fs->nir, nullptr);
         if (fs->CompileStatus != COMPILE_SUCCESS || !fs->nir)
            return nullptr;
      }

      if (!link)
         return shader->nir;

      _mesa_clear_shader_program_data(&ctx, program);
      program->data->LinkStatus = LINKING_SUCCESS;
      link_shaders_init(&ctx, program);
      gl_nir_link_glsl(&ctx, program);
      EXPECT_EQ(program->data->LinkStatus, LINKING_SUCCESS)
         << program->data->InfoLog;
      if (program->data->LinkStatus != LINKING_SUCCESS)
         return nullptr;

      return program->_LinkedShaders[MESA_SHADER_VERTEX]->Program->nir;
   }

   void check_shader(const char *source, bool exact, bool link = false)
   {
      nir_shader *nir = compile_and_maybe_link(source, link);
      ASSERT_NE(nir, nullptr);

      unsigned instructions = 0;
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op != nir_op_fmul && alu->op != nir_op_fadd &&
                   alu->op != nir_op_ffma)
                  continue;
               EXPECT_EQ(exact, nir_alu_instr_is_exact(alu))
                  << nir_op_infos[alu->op].name;
               instructions++;
            }
         }
      }
      ASSERT_GT(instructions, 0u);
   }

   gl_context ctx;
   gl_shader_program *program;
};

TEST_F(glsl_invariance, invariant_matrix_product)
{
   check_shader(R"(#version 120
      uniform mat4 a, b;
      attribute vec4 position;
      invariant gl_Position;
      void main() {
         gl_Position = (a * b) * position;
      }
   )", true);
}

TEST_F(glsl_invariance, precise_matrix_product)
{
   check_shader(R"(#version 400
      uniform mat4 a, b;
      in vec4 position;
      void main() {
         precise vec4 value = (a * b) * position;
         gl_Position = value;
      }
   )", true);
}

TEST_F(glsl_invariance, non_invariant_matrix_product)
{
   check_shader(R"(#version 120
      uniform mat4 a, b;
      attribute vec4 position;
      void main() {
         gl_Position = (a * b) * position;
      }
   )", false);
}

TEST_F(glsl_invariance, precise_double_dot)
{
   check_shader(R"(#version 400
      uniform dvec4 a, b;
      void main() {
         precise double value = dot(a, b);
         gl_Position = vec4(value);
      }
   )", true);
}

TEST_F(glsl_invariance, non_precise_double_dot)
{
   check_shader(R"(#version 400
      uniform dvec4 a, b;
      void main() {
         gl_Position = vec4(dot(a, b));
      }
   )", false);
}

TEST_F(glsl_invariance, invariant_out_parameter)
{
   check_shader(R"(#version 120
      attribute vec4 position, scale;
      invariant gl_Position;
      void transform(out vec4 clip) {
         clip = position * scale;
      }
      void main() {
         vec4 tmp;
         transform(tmp);
         gl_Position = tmp;
      }
   )", true, /* link */ true);
}

TEST_F(glsl_invariance, invariant_return_value)
{
   check_shader(R"(#version 120
      attribute vec4 position, scale;
      invariant gl_Position;
      vec4 transform(vec4 p) {
         return p * scale;
      }
      void main() {
         gl_Position = transform(position);
      }
   )", true, /* link */ true);
}

TEST_F(glsl_invariance, non_invariant_return_value)
{
   check_shader(R"(#version 120
      attribute vec4 position, scale;
      vec4 transform(vec4 p) {
         return p * scale;
      }
      void main() {
         gl_Position = transform(position);
      }
   )", false, /* link */ true);
}

TEST_F(glsl_invariance, unrelated_return_value)
{
   check_shader(R"(#version 120
      attribute vec4 position, scale;
      invariant gl_Position;
      vec4 transform(vec4 p) {
         return p * scale;
      }
      void main() {
         gl_Position = position;
         gl_PointSize = transform(position).x;
      }
   )", false, /* link */ true);
}

TEST_F(glsl_invariance, invariant_named_interface_block_member)
{
   nir_shader *nir = compile_and_maybe_link(R"(#version 420 core
      in vec4 position, scale, bias;
      out VertexOut {
         invariant vec4 inv_pos;
         vec4 other;
      } vout;
      void compute(out vec4 p, out vec4 o) {
         p = position * scale;
         o = position + bias;
      }
      void main() {
         vec4 p, o;
         compute(p, o);
         vout.inv_pos = p;
         vout.other = o;
         gl_Position = position;
      }
   )", /* link */ true, R"(#version 420 core
      in VertexOut {
         vec4 inv_pos;
         vec4 other;
      } vin;
      out vec4 frag_color;
      void main() {
         frag_color = vin.inv_pos + vin.other;
      }
   )");
   ASSERT_NE(nir, nullptr);

   unsigned fmul_count = 0, fadd_count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fmul) {
               EXPECT_TRUE(nir_alu_instr_is_exact(alu));
               EXPECT_TRUE(alu->fp_math_ctrl & nir_fp_preserve_nan);
               EXPECT_TRUE(alu->fp_math_ctrl & nir_fp_preserve_inf);
               fmul_count++;
            } else if (alu->op == nir_op_fadd) {
               EXPECT_FALSE(nir_alu_instr_is_exact(alu));
               fadd_count++;
            }
         }
      }
   }
   ASSERT_GT(fmul_count, 0u);
   ASSERT_GT(fadd_count, 0u);
}

TEST_F(glsl_invariance, invariant_unnamed_interface_block_member)
{
   check_shader(R"(#version 400
      in vec4 position, scale;
      out gl_PerVertex {
         invariant vec4 gl_Position;
      };
      vec4 transform(vec4 p) {
         return p * scale;
      }
      void main() {
         gl_Position = transform(position);
      }
   )", true, /* link */ true);
}

TEST_F(glsl_invariance, invariant_helper_branch_condition)
{
   nir_shader *nir = compile_and_maybe_link(R"(#version 400
      in vec4 position, scale, bias;
      uniform float a, b;
      invariant gl_Position;
      void compute(out vec4 clip) {
         if (a * b > 0.0)
            clip = position * scale;
         else
            clip = position + bias;
      }
      void main() {
         vec4 tmp;
         compute(tmp);
         gl_Position = tmp;
      }
   )", /* link */ true, R"(#version 400
      in vec4 v_color;
      out vec4 frag_color;
      void main() {
         frag_color = v_color;
      }
   )");
   ASSERT_NE(nir, nullptr);

   unsigned fmul_count = 0, fadd_count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fmul) {
               EXPECT_TRUE(nir_alu_instr_is_exact(alu));
               fmul_count++;
            } else if (alu->op == nir_op_fadd) {
               EXPECT_TRUE(nir_alu_instr_is_exact(alu));
               fadd_count++;
            }
         }
      }
   }
   /* Both the branch condition (a * b) and the branch body (position * scale)
    * must be marked exact.
    */
   ASSERT_GE(fmul_count, 2u);
   ASSERT_GT(fadd_count, 0u);
}

TEST_F(glsl_invariance, invariant_helper_loop)
{
   check_shader(R"(#version 400
      in vec4 position, scale;
      uniform int count;
      invariant gl_Position;
      void accumulate(out vec4 clip) {
         vec4 acc = position;
         for (int i = 0; i < count; i++)
            acc = acc * scale + position;
         clip = acc;
      }
      void main() {
         vec4 tmp;
         accumulate(tmp);
         gl_Position = tmp;
      }
   )", true, /* link */ true);
}

TEST_F(glsl_invariance, invariant_helper_mixed_unrelated_varying)
{
   nir_shader *nir = compile_and_maybe_link(R"(#version 400
      in vec4 position, scale, bias;
      invariant gl_Position;
      out vec4 v_color;
      void compute(out vec4 clip) {
         v_color = position + bias;
         clip = position * scale;
      }
      void main() {
         vec4 tmp;
         compute(tmp);
         gl_Position = tmp;
      }
   )", /* link */ true, R"(#version 400
      in vec4 v_color;
      out vec4 frag_color;
      void main() {
         frag_color = v_color;
      }
   )");
   ASSERT_NE(nir, nullptr);

   unsigned fmul_count = 0, fadd_count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fmul) {
               EXPECT_TRUE(nir_alu_instr_is_exact(alu));
               fmul_count++;
            } else if (alu->op == nir_op_fadd) {
               EXPECT_FALSE(nir_alu_instr_is_exact(alu));
               fadd_count++;
            }
         }
      }
   }
   ASSERT_GT(fmul_count, 0u);
   ASSERT_GT(fadd_count, 0u);
}

TEST_F(glsl_invariance, invariant_helper_preserves_nan_inf)
{
   nir_shader *nir = compile_and_maybe_link(R"(#version 400
      in vec4 position, bias;
      invariant gl_Position;
      vec4 compute(vec4 p) {
         return p * 0.0 + bias;
      }
      void main() {
         gl_Position = compute(position);
      }
   )", /* link */ true);
   ASSERT_NE(nir, nullptr);

   /* With nir_fp_preserve_nan | nir_fp_preserve_inf matching direct
    * assignment, p * 0.0 must not be folded away by nnan algebraic rules.
    */
   unsigned fmul_count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fmul) {
               EXPECT_TRUE(nir_alu_instr_is_exact(alu));
               EXPECT_TRUE(alu->fp_math_ctrl & nir_fp_preserve_nan);
               EXPECT_TRUE(alu->fp_math_ctrl & nir_fp_preserve_inf);
               fmul_count++;
            }
         }
      }
   }
   ASSERT_GT(fmul_count, 0u);
}

TEST_F(glsl_invariance, invariant_all_pragma_helper)
{
   check_shader(R"(#version 400
      #pragma STDGL invariant(all)
      in vec4 position, scale;
      out vec4 v_out;
      vec4 compute(vec4 p) {
         return p * scale;
      }
      void main() {
         v_out = compute(position);
         gl_Position = v_out;
      }
   )", true, /* link */ true);
}

TEST_F(glsl_invariance, invariant_interface_block_array_member)
{
   nir_shader *nir = compile_and_maybe_link(R"(#version 420 core
      in vec4 p, s, b;
      out B {
         invariant vec4 a;
         vec4 c;
      } v[2];
      vec4 scale_p(vec4 x) {
         return x * s;
      }
      void main() {
         v[0].a = scale_p(p);
         v[1].a = scale_p(p);
         v[0].c = p + b;
         v[1].c = p + b;
         gl_Position = p;
      }
   )", /* link */ true, R"(#version 420 core
      in B {
         vec4 a;
         vec4 c;
      } v[2];
      out vec4 o;
      void main() {
         o = v[0].a + v[1].a + v[0].c + v[1].c;
      }
   )");
   ASSERT_NE(nir, nullptr);

   unsigned fmul_count = 0, fadd_count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fmul) {
               EXPECT_TRUE(nir_alu_instr_is_exact(alu));
               fmul_count++;
            } else if (alu->op == nir_op_fadd) {
               EXPECT_FALSE(nir_alu_instr_is_exact(alu));
               fadd_count++;
            }
         }
      }
   }
   ASSERT_GT(fmul_count, 0u);
   ASSERT_GT(fadd_count, 0u);
}

TEST_F(glsl_invariance, invariant_all_pragma_interface_block_array)
{
   nir_shader *nir = compile_and_maybe_link(R"(#version 420 core
      #pragma STDGL invariant(all)
      in vec4 p, s;
      out B {
         vec4 a;
         vec4 c;
      } v[2];
      void main() {
         v[0].a = p * s;
         v[1].a = p * s;
         v[0].c = p;
         v[1].c = p;
         gl_Position = p;
      }
   )", /* link */ true, R"(#version 420 core
      in B {
         vec4 a;
         vec4 c;
      } v[2];
      out vec4 o;
      void main() {
         o = v[0].a + v[1].a + v[0].c;
      }
   )");
   ASSERT_NE(nir, nullptr);

   unsigned fmul_count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fmul) {
               EXPECT_TRUE(nir_alu_instr_is_exact(alu));
               EXPECT_TRUE(alu->fp_math_ctrl & nir_fp_preserve_nan);
               EXPECT_TRUE(alu->fp_math_ctrl & nir_fp_preserve_inf);
               fmul_count++;
            }
         }
      }
   }
   ASSERT_GT(fmul_count, 0u);
}

TEST_F(glsl_invariance, invariant_tessellation_interface_block_array)
{
   const char *vs_src = R"(#version 420 core
      in vec4 p;
      void main() {
         gl_Position = p;
      }
   )";
   const char *tcs_src = R"(#version 420 core
      layout(vertices = 3) out;
      out T {
         invariant vec4 a;
         vec4 c;
      } t[];
      vec4 helper(vec4 x) {
         return x * 2.0;
      }
      void main() {
         t[gl_InvocationID].a = helper(gl_in[gl_InvocationID].gl_Position);
         t[gl_InvocationID].c = gl_in[gl_InvocationID].gl_Position + vec4(1.0);
         gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
         gl_TessLevelOuter[0] = 1.0;
         gl_TessLevelOuter[1] = 1.0;
         gl_TessLevelOuter[2] = 1.0;
         gl_TessLevelInner[0] = 1.0;
      }
   )";
   const char *tes_src = R"(#version 420 core
      layout(triangles, equal_spacing, ccw) in;
      in T {
         vec4 a;
         vec4 c;
      } t[];
      out vec4 v_out;
      void main() {
         v_out = t[0].a + t[0].c;
         gl_Position = gl_in[0].gl_Position;
      }
   )";
   const char *fs_src = R"(#version 420 core
      in vec4 v_out;
      out vec4 o;
      void main() {
         o = v_out;
      }
   )";

   const struct {
      GLenum type;
      const char *src;
   } stages[] = {
      {GL_VERTEX_SHADER, vs_src},
      {GL_TESS_CONTROL_SHADER, tcs_src},
      {GL_TESS_EVALUATION_SHADER, tes_src},
      {GL_FRAGMENT_SHADER, fs_src},
   };
   for (const auto &s : stages) {
      gl_shader *sh = standalone_add_shader_source(&ctx, program, s.type, s.src);
      _mesa_glsl_compile_shader(&ctx, sh, NULL, false, false, true);
      ASSERT_EQ(sh->CompileStatus, COMPILE_SUCCESS) << sh->InfoLog;
      ASSERT_NE(sh->nir, nullptr);
   }

   _mesa_clear_shader_program_data(&ctx, program);
   program->data->LinkStatus = LINKING_SUCCESS;
   link_shaders_init(&ctx, program);
   gl_nir_link_glsl(&ctx, program);
   ASSERT_EQ(program->data->LinkStatus, LINKING_SUCCESS)
      << program->data->InfoLog;

   nir_shader *tcs_nir =
      program->_LinkedShaders[MESA_SHADER_TESS_CTRL]->Program->nir;
   ASSERT_NE(tcs_nir, nullptr);
   unsigned fmul_count = 0, fadd_count = 0;
   nir_foreach_function_impl(impl, tcs_nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fmul) {
               EXPECT_TRUE(nir_alu_instr_is_exact(alu));
               fmul_count++;
            } else if (alu->op == nir_op_fadd) {
               EXPECT_FALSE(nir_alu_instr_is_exact(alu));
               fadd_count++;
            }
         }
      }
   }
   ASSERT_GT(fmul_count, 0u);
   ASSERT_GT(fadd_count, 0u);
}

TEST_F(glsl_invariance, invariant_named_interface_block_compile_time)
{
   nir_shader *nir = compile_and_maybe_link(R"(#version 420 core
      uniform mat4 a, b;
      in vec4 position, c, d, e, f;
      out VertexOut {
         invariant vec4 inv_pos;
         invariant vec4 inv_const;
         invariant vec4 inv_tmp;
         vec4 other;
      } vout;
      void main() {
         vout.inv_pos = (a * b) * position;
         vout.inv_const = (position * 2.0) * 3.0;
         vec4 tmp = (c + d) + (e + f);
         vout.inv_tmp = tmp;
         vout.other = c - d;
         gl_Position = position;
      }
   )", /* link */ false);
   ASSERT_NE(nir, nullptr);

   /* Direct assignment (a * b) * position, constant reassociation guard
    * ((position * 2.0) * 3.0), and temporary propagation to vout.inv_tmp must
    * already be exact at compile time (before linking), while sibling member
    * vout.other (c - d) must remain non-exact.
    */
   unsigned exact_fmul = 0, exact_fadd = 0, non_exact_fsub = 0;
   bool folded_mul_const_to_6 = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_load_const) {
               nir_load_const_instr *lc = nir_instr_as_load_const(instr);
               if (lc->def.bit_size == 32) {
                  for (unsigned c = 0; c < lc->def.num_components; c++) {
                     if (lc->value[c].f32 == 6.0f)
                        folded_mul_const_to_6 = true;
                  }
               }
               continue;
            }
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fmul) {
               EXPECT_TRUE(nir_alu_instr_is_exact(alu));
               EXPECT_TRUE(alu->fp_math_ctrl & nir_fp_preserve_nan);
               EXPECT_TRUE(alu->fp_math_ctrl & nir_fp_preserve_inf);
               exact_fmul++;
            } else if (alu->op == nir_op_fadd) {
               EXPECT_TRUE(nir_alu_instr_is_exact(alu));
               EXPECT_TRUE(alu->fp_math_ctrl & nir_fp_preserve_nan);
               EXPECT_TRUE(alu->fp_math_ctrl & nir_fp_preserve_inf);
               exact_fadd++;
            } else if (alu->op == nir_op_fsub) {
               EXPECT_FALSE(nir_alu_instr_is_exact(alu));
               non_exact_fsub++;
            }
         }
      }
   }
   EXPECT_FALSE(folded_mul_const_to_6);
   ASSERT_GT(exact_fmul, 0u);
   ASSERT_GT(exact_fadd, 0u);
   ASSERT_GT(non_exact_fsub, 0u);
}

TEST_F(glsl_invariance, intrastage_interface_block_invariant_mismatch_desktop)
{
   const char *vs_main = R"(#version 420 core
      in vec4 p;
      out B {
         vec4 a;
      } v;
      void helper(vec4 x);
      void main() {
         helper(p);
         gl_Position = p;
      }
   )";
   const char *vs_helper = R"(#version 420 core
      out B {
         invariant vec4 a;
      } v;
      void helper(vec4 x) {
         v.a = x * 2.0;
      }
   )";

   gl_shader *sh1 = standalone_add_shader_source(&ctx, program,
                                                 GL_VERTEX_SHADER, vs_main);
   _mesa_glsl_compile_shader(&ctx, sh1, NULL, false, false, true);
   ASSERT_EQ(sh1->CompileStatus, COMPILE_SUCCESS) << sh1->InfoLog;

   gl_shader *sh2 = standalone_add_shader_source(&ctx, program,
                                                 GL_VERTEX_SHADER, vs_helper);
   _mesa_glsl_compile_shader(&ctx, sh2, NULL, false, false, true);
   ASSERT_EQ(sh2->CompileStatus, COMPILE_SUCCESS) << sh2->InfoLog;

   _mesa_clear_shader_program_data(&ctx, program);
   program->data->LinkStatus = LINKING_SUCCESS;
   link_shaders_init(&ctx, program);
   gl_nir_link_glsl(&ctx, program);
   EXPECT_EQ(program->data->LinkStatus, LINKING_FAILURE);
}

TEST_F(glsl_invariance, intrastage_interface_block_invariant_mismatch_es)
{
   gl_context es_ctx;
   initialize_context_to_defaults(&es_ctx, API_OPENGLES2);
   es_ctx.Version = 32;
   es_ctx.Const.GLSLVersion = 320;
   es_ctx.Const.MaxVertexStreams = 1;
   es_ctx.Const.MaxUserAssignableUniformLocations = 1024;
   es_ctx.Const.Program[MESA_SHADER_VERTEX].MaxCombinedUniformComponents = 64;
   es_ctx.Const.Program[MESA_SHADER_FRAGMENT].MaxCombinedUniformComponents = 64;
   static const nir_shader_compiler_options options = {};
   es_ctx.screen->nir_options[MESA_SHADER_VERTEX] = &options;
   es_ctx.screen->nir_options[MESA_SHADER_FRAGMENT] = &options;
   gl_shader_program *es_prog = standalone_create_shader_program();

   const char *vs_main = R"(#version 320 es
      in highp vec4 p;
      out B {
         highp vec4 a;
      } v;
      void helper(highp vec4 x);
      void main() {
         helper(p);
         gl_Position = p;
      }
   )";
   const char *vs_helper = R"(#version 320 es
      out B {
         invariant highp vec4 a;
      } v;
      void helper(highp vec4 x) {
         v.a = x * 2.0;
      }
   )";
   const char *fs_src = R"(#version 320 es
      in B {
         highp vec4 a;
      } v;
      out highp vec4 o;
      void main() {
         o = v.a;
      }
   )";

   gl_shader *sh1 = standalone_add_shader_source(&es_ctx, es_prog,
                                                 GL_VERTEX_SHADER, vs_main);
   _mesa_glsl_compile_shader(&es_ctx, sh1, NULL, false, false, true);
   ASSERT_EQ(sh1->CompileStatus, COMPILE_SUCCESS) << sh1->InfoLog;

   gl_shader *sh2 = standalone_add_shader_source(&es_ctx, es_prog,
                                                 GL_VERTEX_SHADER, vs_helper);
   _mesa_glsl_compile_shader(&es_ctx, sh2, NULL, false, false, true);
   ASSERT_EQ(sh2->CompileStatus, COMPILE_SUCCESS) << sh2->InfoLog;

   gl_shader *fs = standalone_add_shader_source(&es_ctx, es_prog,
                                                GL_FRAGMENT_SHADER, fs_src);
   _mesa_glsl_compile_shader(&es_ctx, fs, NULL, false, false, true);
   ASSERT_EQ(fs->CompileStatus, COMPILE_SUCCESS) << fs->InfoLog;

   _mesa_clear_shader_program_data(&es_ctx, es_prog);
   es_prog->data->LinkStatus = LINKING_SUCCESS;
   link_shaders_init(&es_ctx, es_prog);
   gl_nir_link_glsl(&es_ctx, es_prog);
   EXPECT_EQ(es_prog->data->LinkStatus, LINKING_FAILURE);

   standalone_destroy_shader_program(es_prog);
   free(es_ctx.screen);
}

TEST_F(glsl_invariance, invariant_output_preserves_mediump_locals)
{
   gl_context es_ctx;
   initialize_context_to_defaults(&es_ctx, API_OPENGLES2);
   es_ctx.Version = 31;
   es_ctx.Const.GLSLVersion = 310;
   es_ctx.Const.MaxVertexStreams = 1;
   es_ctx.Const.MaxUserAssignableUniformLocations = 1024;
   es_ctx.Const.Program[MESA_SHADER_VERTEX].MaxCombinedUniformComponents = 64;
   es_ctx.Const.Program[MESA_SHADER_FRAGMENT].MaxCombinedUniformComponents = 64;
   static const nir_shader_compiler_options options = {};
   es_ctx.screen->nir_options[MESA_SHADER_VERTEX] = &options;
   es_ctx.screen->nir_options[MESA_SHADER_FRAGMENT] = &options;
   ((struct pipe_shader_caps *)&es_ctx.screen->shader_caps[MESA_SHADER_VERTEX])->fp16 = true;
   ((struct pipe_shader_caps *)&es_ctx.screen->shader_caps[MESA_SHADER_VERTEX])->int16 = true;
   gl_shader_program *es_prog = standalone_create_shader_program();

   const char *vs_src = R"(#version 310 es
      in highp vec4 position, scale;
      in mediump vec4 in_c, in_d;
      invariant gl_Position;
      out mediump vec4 v_color;
      highp vec4 transform(highp vec4 p) {
         return p * scale;
      }
      void main() {
         mediump vec4 c = in_c;
         c = c + in_d;
         v_color = c;
         gl_Position = transform(position);
      }
   )";
   const char *fs_src = R"(#version 310 es
      in mediump vec4 v_color;
      out mediump vec4 o;
      void main() {
         o = v_color;
      }
   )";

   gl_shader *vs = standalone_add_shader_source(&es_ctx, es_prog,
                                                GL_VERTEX_SHADER, vs_src);
   _mesa_glsl_compile_shader(&es_ctx, vs, NULL, false, false, true);
   ASSERT_EQ(vs->CompileStatus, COMPILE_SUCCESS) << vs->InfoLog;

   gl_shader *fs = standalone_add_shader_source(&es_ctx, es_prog,
                                                GL_FRAGMENT_SHADER, fs_src);
   _mesa_glsl_compile_shader(&es_ctx, fs, NULL, false, false, true);
   ASSERT_EQ(fs->CompileStatus, COMPILE_SUCCESS) << fs->InfoLog;

   _mesa_clear_shader_program_data(&es_ctx, es_prog);
   es_prog->data->LinkStatus = LINKING_SUCCESS;
   link_shaders_init(&es_ctx, es_prog);
   gl_nir_link_glsl(&es_ctx, es_prog);
   ASSERT_EQ(es_prog->data->LinkStatus, LINKING_SUCCESS) << es_prog->data->InfoLog;

   nir_shader *nir = es_prog->_LinkedShaders[MESA_SHADER_VERTEX]->Program->nir;
   ASSERT_NE(nir, nullptr);

   unsigned exact_f32_fmul = 0, f16_fadd = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fmul && alu->def.bit_size == 32) {
               EXPECT_TRUE(nir_alu_instr_is_exact(alu));
               exact_f32_fmul++;
            } else if (alu->op == nir_op_fadd && alu->def.bit_size == 16) {
               EXPECT_FALSE(nir_alu_instr_is_exact(alu));
               f16_fadd++;
            }
         }
      }
   }
   EXPECT_GT(exact_f32_fmul, 0u);
   EXPECT_GT(f16_fadd, 0u);

   standalone_destroy_shader_program(es_prog);
   free(es_ctx.screen);
}
