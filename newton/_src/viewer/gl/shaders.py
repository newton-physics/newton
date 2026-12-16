# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import ctypes

import numpy as np

capsule_vertex_transform = """
// Constant per draw. Capsule instances encode (radius, radius, radius + half-height)
// in their transform scale; ordinary meshes retain the usual affine transform.
// The capsule prototype has unit radius and unit half-height along Z.
layout (location = 10) in float aCapsule;

vec3 mesh_position(vec3 position, mat4 transform)
{
    if (aCapsule > 0.5) {
        float ratio = length(transform[0].xyz) / max(length(transform[2].xyz), 1e-20);
        float end = sign(position.z);
        position.z = ratio * (position.z - end) + (1.0 - ratio) * end;
    }
    return position;
}

vec3 mesh_normal(vec3 normal, mat4 transform)
{
    if (aCapsule > 0.5)
        // Cancel axial inverse scaling: the caps scale uniformly with the radius.
        normal.z *= length(transform[2].xyz) / max(length(transform[0].xyz), 1e-20);
    return normal;
}
"""

shadow_vertex_shader = (
    """
#version 330 core
"""
    + capsule_vertex_transform
    + """
layout (location = 0) in vec3 aPos;

// column vectors of the instance transform matrix
layout (location = 3) in vec4 aInstanceTransform0;
layout (location = 4) in vec4 aInstanceTransform1;
layout (location = 5) in vec4 aInstanceTransform2;
layout (location = 6) in vec4 aInstanceTransform3;

uniform mat4 light_space_matrix;
uniform vec3 render_origin;

void main()
{
    mat4 transform = mat4(aInstanceTransform0, aInstanceTransform1, aInstanceTransform2, aInstanceTransform3);
    vec3 render_position = mat3(transform) * mesh_position(aPos, transform) + transform[3].xyz - render_origin;
    gl_Position = light_space_matrix * vec4(render_position, 1.0);
}
"""
)

shadow_fragment_shader = """
#version 330 core

void main() { }
"""


shape_vertex_shader = (
    """
#version 330 core
"""
    + capsule_vertex_transform
    + """
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoord;

// column vectors of the instance transform matrix
layout (location = 3) in vec4 aInstanceTransform0;
layout (location = 4) in vec4 aInstanceTransform1;
layout (location = 5) in vec4 aInstanceTransform2;
layout (location = 6) in vec4 aInstanceTransform3;

// colors to use for the checker_enable pattern
layout (location = 7) in vec3 aObjectColor;

// material properties
layout (location = 8) in vec4 aMaterial;

#ifdef ENABLE_TRANSPARENCY
layout (location = 9) in float aOpacity;
#endif

uniform mat4 view;
uniform mat4 projection;
uniform vec3 view_pos;

out vec3 Normal;
out vec3 LocalPos;
out vec2 TexCoord;
out vec3 ObjectColor;
out vec4 Material;
#ifdef ENABLE_TRANSPARENCY
out float Opacity;
out float ViewDepth;
#endif

void main()
{
    mat4 transform = mat4(aInstanceTransform0, aInstanceTransform1, aInstanceTransform2, aInstanceTransform3);

    // Subtract before rotating to avoid cancellation in a translated view matrix for large coordinates.
    vec3 camera_relative_position = mat3(transform) * mesh_position(aPos, transform) + transform[3].xyz - view_pos;
    vec3 view_position = mat3(view) * camera_relative_position;
    gl_Position = projection * vec4(view_position, 1.0);
    LocalPos = aPos;

    mat3 rotation = mat3(transform);
    // transpose(inverse(...)) handles non-uniform scale. The extra sign flip for
    // det < 0 keeps shading normals outward when the viewer caches a winding-
    // flipped variant of the source mesh for mirrored instances: the winding
    // swap exposes the originally-back side of the mesh as front-facing, and
    // negating here restores the outward-pointing normal in world space.
    mat3 normalMatrix = transpose(inverse(rotation));
    if (determinant(rotation) < 0.0) normalMatrix = -normalMatrix;
    Normal = normalMatrix * mesh_normal(aNormal, transform);
    TexCoord = aTexCoord;
    ObjectColor = aObjectColor;
    Material = aMaterial;
#ifdef ENABLE_TRANSPARENCY
    Opacity = clamp(aOpacity, 0.0, 1.0);
    ViewDepth = max(-view_position.z, 0.0);
#endif
}
"""
)

camera_relative_fragment = """
uniform mat4 view;
uniform mat4 projection;
uniform mat4 inverse_projection;
uniform vec2 viewport_size;
uniform vec2 viewport_origin;

vec3 ReconstructCameraRelativePosition()
{
    vec2 ndc_xy = (gl_FragCoord.xy - viewport_origin) / viewport_size * 2.0 - 1.0;
    vec4 near_h = inverse_projection * vec4(ndc_xy, -1.0, 1.0);
    vec3 near_view = near_h.xyz / near_h.w;

    // gl_FragCoord.w retains reciprocal clip-space W even when interpolated
    // clip-space depth loses precision across a triangle much larger than the
    // view frustum. Recover the view-space point along this pixel's camera ray.
    vec4 clip_w_row = vec4(projection[0][3], projection[1][3], projection[2][3], projection[3][3]);
    float denominator = dot(clip_w_row.xyz, near_view);
    if (abs(gl_FragCoord.w) < 1.0e-8 || abs(denominator) < 1.0e-8)
    {
        float ndc_z = gl_FragCoord.z * 2.0 - 1.0;
        vec4 view_h = inverse_projection * vec4(ndc_xy, ndc_z, 1.0);
        gl_FragDepth = gl_FragCoord.z;
        return transpose(mat3(view)) * (view_h.xyz / view_h.w);
    }

    float amount = (1.0 / gl_FragCoord.w - clip_w_row.w) / denominator;
    vec3 view_position = near_view * amount;
    vec4 clip_position = projection * vec4(view_position, 1.0);
    gl_FragDepth = clip_position.z / clip_position.w * 0.5 + 0.5;
    return transpose(mat3(view)) * view_position;
}
"""


shape_fragment_shader = (
    """
#version 330 core
#ifdef ENABLE_TRANSPARENCY
layout (location = 0) out vec4 FragColor;
layout (location = 1) out vec4 Revealage;
#else
out vec4 FragColor;
#endif

in vec3 Normal;
in vec3 LocalPos;
in vec2 TexCoord;
in vec3 ObjectColor;
in vec4 Material;
#ifdef ENABLE_TRANSPARENCY
in float Opacity;
in float ViewDepth;

// Reciprocal of the reference distance to the transparent content. Normalizing
// view depth by it keeps the OIT weight curve below independent of scene scale.
uniform float oit_inv_depth_reference;
// False when the GL context cannot drive the weighted-OIT accumulation buffers
// and transparency falls back to single-pass alpha blending.
uniform bool oit_enabled;
#endif

uniform vec3 view_pos;
uniform vec3 light_color;
uniform vec3 sky_color;
uniform vec3 ground_color;
uniform vec3 sun_direction;
uniform sampler2D shadow_map;
uniform sampler2D env_map;
uniform float env_intensity;
uniform sampler2D albedo_map;

uniform vec3 fogColor;
uniform int up_axis;

uniform mat4 light_space_matrix;

uniform float shadow_radius;
uniform bool enable_shadows;
uniform float shadow_strength;
uniform float diffuse_scale;
uniform float specular_scale;
uniform bool spotlight_enabled;
uniform float exposure;

const float PI = 3.14159265359;

float rand(vec2 co){
    return fract(sin(dot(co.xy ,vec2(12.9898,78.233))) * 43758.5453);
}

// Analytic filtering helpers for smooth checker_enable pattern
float filterwidth(vec2 v)
{
    vec2 fw = max(abs(dFdx(v)), abs(dFdy(v)));
    return max(fw.x, fw.y);
}

vec2 bump(vec2 x)
{
    return (floor(x / 2.0) + 2.0 * max(x / 2.0 - floor(x / 2.0) - 0.5, 0.0));
}

float checker(vec2 uv)
{
    float width = filterwidth(uv);
    vec2 p0 = uv - 0.5 * width;
    vec2 p1 = uv + 0.5 * width;

    vec2 i = (bump(p1) - bump(p0)) / width;
    return i.x * i.y + (1.0 - i.x) * (1.0 - i.y);
}

vec2 poissonDisk[16] = vec2[](
   vec2( -0.94201624, -0.39906216 ),
   vec2( 0.94558609, -0.76890725 ),
   vec2( -0.094184101, -0.92938870 ),
   vec2( 0.34495938, 0.29387760 ),
   vec2( -0.91588581, 0.45771432 ),
   vec2( -0.81544232, -0.87912464 ),
   vec2( -0.38277543, 0.27676845 ),
   vec2( 0.97484398, 0.75648379 ),
   vec2( 0.44323325, -0.97511554 ),
   vec2( 0.53742981, -0.47373420 ),
   vec2( -0.26496911, -0.41893023 ),
   vec2( 0.79197514, 0.19090188 ),
   vec2( -0.24188840, 0.99706507 ),
   vec2( -0.81409955, 0.91437590 ),
   vec2( 0.19984126, 0.78641367 ),
   vec2( 0.14383161, -0.14100790 )
);

"""
    + camera_relative_fragment
    + """

float ShadowCalculation(vec3 camera_to_fragment)
{
    vec4 light_space_pos = light_space_matrix * vec4(camera_to_fragment, 1.0);
    vec3 projCoords = light_space_pos.xyz/light_space_pos.w;

    // map to [0,1]
    projCoords = projCoords * 0.5 + 0.5;

    // Fit the receiver plane before divergent control flow. Each PCF tap needs
    // the receiver depth at its own texel center, especially on sloping ramps.
    // Differentiate before the orthographic depth translation to retain the
    // tiny depth differences of small triangles across a large depth range.
    vec3 dx = 0.5 * mat3(light_space_matrix) * dFdx(camera_to_fragment);
    vec3 dy = 0.5 * mat3(light_space_matrix) * dFdy(camera_to_fragment);
    float determinant = dx.x * dy.y - dx.y * dy.x;
    vec2 depthGradient = vec2(0.0);
    if (abs(determinant) > 1.0e-5 * length(dx.xy) * length(dy.xy))
        depthGradient = vec2(dy.y * dx.z - dx.y * dy.z,
                             dx.x * dy.z - dy.x * dx.z) / determinant;

    if (projCoords.z > 1.0)
        return 0.0;

    // Fade shadow to zero near edges of the shadow map to avoid hard rectangle
    float fade = 1.0;
    float margin = 0.15;
    fade *= smoothstep(0.0, margin, projCoords.x);
    fade *= smoothstep(0.0, margin, 1.0 - projCoords.x);
    fade *= smoothstep(0.0, margin, projCoords.y);
    fade *= smoothstep(0.0, margin, 1.0 - projCoords.y);

    // Leave only a small precision allowance. A large normalized-depth bias
    // or normal offset detaches shadows by centimeters on small objects.
    float depthBias = 2.0e-7;

    float shadow = 0.0;
    float radius = shadow_radius;
    vec2 texelSize = 1.0 / textureSize(shadow_map, 0);
    float angle = rand(gl_FragCoord.xy) * 2.0 * PI;
    float s = sin(angle);
    float c = cos(angle);
    mat2 rotationMatrix = mat2(c, -s, s, c);
    for(int i = 0; i < 16; i++)
    {
        vec2 offset = rotationMatrix * poissonDisk[i];
        vec2 sampleUV = projCoords.xy + offset * radius * texelSize;
        vec2 texelCenter = (floor(sampleUV / texelSize) + 0.5) * texelSize;
        float receiverDepth = projCoords.z + dot(depthGradient, texelCenter - projCoords.xy);
        // Keep sampling independent of implicit derivatives across divergent taps.
        float pcf_depth = textureLod(shadow_map, texelCenter, 0.0).r;
        if(pcf_depth < receiverDepth - depthBias)
        {
            // A concave receiver can rise above its tangent plane without
            // blocking the light. Check the sampled surface at the receiver too.
            // Use the smaller one-sided differences to avoid silhouette jumps.
            float left = pcf_depth - textureLod(shadow_map, texelCenter - vec2(texelSize.x, 0.0), 0.0).r;
            float right = textureLod(shadow_map, texelCenter + vec2(texelSize.x, 0.0), 0.0).r - pcf_depth;
            float down = pcf_depth - textureLod(shadow_map, texelCenter - vec2(0.0, texelSize.y), 0.0).r;
            float up = textureLod(shadow_map, texelCenter + vec2(0.0, texelSize.y), 0.0).r - pcf_depth;
            vec2 sampleSlope = vec2(abs(left) < abs(right) ? left : right,
                                    abs(down) < abs(up) ? down : up);
            float blockerDepth = pcf_depth + dot(sampleSlope, (projCoords.xy - texelCenter) / texelSize);
            if(blockerDepth < projCoords.z - depthBias)
                shadow += 1.0;
        }
    }
    shadow /= 16.0;
    return shadow * fade;
}

float SpotlightAttenuation(vec3 camera_to_fragment)
{
    if (!spotlight_enabled)
        return 1.0;

    // Vector from fragment to spotlight
    vec3 fragToLight = normalize(sun_direction * 20.0 - camera_to_fragment);

    // Angle between spotlight direction (towards origin) and vector from light to fragment
    float cosAngle = dot(normalize(sun_direction), fragToLight);

    // Fixed cone angles (inner: 30 degrees, outer: 45 degrees)
    float cosInnerAngle = cos(radians(30.0));
    float cosOuterAngle = cos(radians(45.0));

    // Smooth falloff between inner and outer cone
    float intensity = smoothstep(cosOuterAngle, cosInnerAngle, cosAngle);

    return intensity;
}

vec3 sample_env_map(vec3 dir, float lod)
{
    // dir assumed normalized
    // Convert to a Y-up reference frame before equirect sampling.
    vec3 dir_up = dir;
    if (up_axis == 0) {
        dir_up = vec3(-dir.y, dir.x, dir.z); // X-up -> Y-up
    } else if (up_axis == 2) {
        dir_up = vec3(dir.x, dir.z, -dir.y); // Z-up -> Y-up
    }
    float u = atan(dir_up.z, dir_up.x) / (2.0 * PI) + 0.5;
    float v = asin(clamp(dir_up.y, -1.0, 1.0)) / PI + 0.5;
    return textureLod(env_map, vec2(u, v), lod).rgb;
}

void main()
{
    // This reconstruction also corrects depth before the fragment is committed.
    vec3 camera_to_fragment = ReconstructCameraRelativePosition();

    // material properties from vertex shader
    float roughness = clamp(Material.x, 0.0, 1.0);
    float metallic = clamp(Material.y, 0.0, 1.0);
    float checker_enable = Material.z;
    float texture_enable = Material.w;
    float checker_scale = 1.0;

    // convert to linear space
    vec3 albedo = pow(ObjectColor, vec3(2.2));
    if (texture_enable > 0.5)
    {
        vec3 tex_color = texture(albedo_map, TexCoord).rgb;
        albedo *= pow(tex_color, vec3(2.2));
    }

    // Optional checker pattern in object-space so it follows instance transforms
    if (checker_enable > 0.0)
    {
        vec2 uv = LocalPos.xy * checker_scale;
        float cb = checker(uv);
        vec3 albedo2 = albedo*0.7;
        // pick between the two colors
        albedo = mix(albedo, albedo2, cb);
    }

    // Specular color: dielectrics ~0.04, metals use albedo.
    // Computed before desaturation so F0 reflects true material reflectance.
    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    // Metals appear paler/desaturated because their look is dominated by
    // bright specular reflections.  Without full IBL we approximate this by
    // lifting the albedo toward a brighter, less saturated version.
    float luma = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
    albedo = mix(albedo, vec3(luma * 1.4), metallic * 0.45);

    // surface vectors
    vec3 N = normalize(Normal);
    vec3 V = normalize(-camera_to_fragment);
    // Flip normal for backfacing triangles
    if (!gl_FrontFacing) N = -N;
    vec3 L = normalize(sun_direction);
    vec3 H = normalize(V + L);

    // Cook-Torrance PBR
    float NdotL = max(dot(N, L), 0.0);
    float NdotH = max(dot(N, H), 0.0);
    float NdotV = max(dot(N, V), 0.001);
    float HdotV = max(dot(H, V), 0.0);

    // GGX/Trowbridge-Reitz normal distribution
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * denom * denom);

    // Schlick-GGX geometry function (Smith method for both view and light)
    float k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    float G1_V = NdotV / (NdotV * (1.0 - k) + k);
    float G1_L = NdotL / (NdotL * (1.0 - k) + k);
    float G = G1_V * G1_L;

    // Schlick Fresnel, dampened by roughness to reduce edge aliasing
    vec3 F_max = mix(F0, vec3(1.0), 1.0 - roughness);
    vec3 F = F0 + (F_max - F0) * pow(1.0 - HdotV, 5.0);

    // Cook-Torrance specular BRDF
    vec3 spec = (D * G * F) / (4.0 * NdotV * NdotL + 0.0001);

    // Diffuse uses remaining energy not reflected
    vec3 kD = (1.0 - F) * (1.0 - metallic);
    vec3 diffuse = kD * albedo / PI;

    // Direct lighting
    vec3 Lo = (diffuse * diffuse_scale + spec * specular_scale) * light_color * NdotL * 3.0;

    // Hemispherical ambient (kept subtle for depth)
    vec3 up = vec3(0.0, 1.0, 0.0);
    if (up_axis == 0) up = vec3(1.0, 0.0, 0.0);
    if (up_axis == 2) up = vec3(0.0, 0.0, 1.0);
    float sky_fac = dot(N, up) * 0.5 + 0.5;
    vec3 ambient = mix(ground_color, sky_color, sky_fac) * albedo * 0.7;
    // Fresnel-weighted ambient specular — only significant for metals
    // (dielectrics need a prefiltered IBL for correct ambient specular)
    vec3 F_ambient = F0 + (F_max - F0) * pow(1.0 - NdotV, 5.0);
    vec3 kD_ambient = (1.0 - F_ambient) * (1.0 - metallic);
    vec3 ambient_spec = F_ambient * mix(ground_color, sky_color, sky_fac) * 0.35;
    ambient = kD_ambient * ambient + ambient_spec * metallic;

    // shadows
    float shadow = enable_shadows ? shadow_strength * ShadowCalculation(camera_to_fragment) : 0.0;

    float spotAttenuation = SpotlightAttenuation(camera_to_fragment);
    vec3 color = ambient + (1.0 - shadow) * spotAttenuation * Lo;

    // Environment / image-based lighting for metals
    vec3 R = reflect(-V, N);
    float env_lod = roughness * 8.0;
    vec3 env_color = pow(sample_env_map(R, env_lod), vec3(2.2));
    vec3 env_F = F0 + (F_max - F0) * pow(1.0 - NdotV, 5.0);
    vec3 env_spec = env_color * env_F * env_intensity;
    color += env_spec * metallic;

    // fog
    float dist = length(camera_to_fragment);
    float fog_start = 20.0;
    float fog_end   = 200.0;
    float fog_factor = clamp((dist - fog_start) / (fog_end - fog_start), 0.0, 1.0);
    color = mix(color, pow(fogColor, vec3(2.2)), fog_factor);

    // ACES filmic tone mapping
    color = color * exposure;
    vec3 x = color;
    color = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    color = clamp(color, 0.0, 1.0);

    // gamma correction (sRGB)
    color = pow(color, vec3(1.0 / 2.2));

#ifdef ENABLE_TRANSPARENCY
    if (Opacity <= 0.0) discard;
    float alpha = clamp(Opacity, 0.0, 1.0);
    if (oit_enabled)
    {
        // Weighted-blended OIT (McGuire & Bavoil 2013, eq. 9). The published
        // curve is tuned for meter-scale view depth; evaluating it on depth
        // normalized by the transparent content's reference distance keeps the
        // weight spread across its clamp range for any scene scale. Feeding it
        // the raw window-space depth instead pins every fragment to the clamp
        // ceiling, collapsing the resolve to a plain alpha-weighted average.
        float d = ViewDepth * oit_inv_depth_reference;
        float depth_weight = clamp(10.0 / (1e-5 + pow(2.0 * d, 2.0) + pow(0.6 * d, 6.0)), 1e-2, 3e3);
        float weight = alpha * depth_weight;
        FragColor = vec4(color * alpha, alpha) * weight;
        Revealage = vec4(alpha);
    }
    else
    {
        // Fallback: straight source-alpha blending into the shared color
        // target. Revealage has no bound draw buffer in this pass.
        FragColor = vec4(color, alpha);
        Revealage = vec4(alpha);
    }
#else
    FragColor = vec4(color, 1.0);
#endif
}
"""
)


sky_vertex_shader = """
#version 330 core

layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoord;

uniform mat4 view;
uniform mat4 projection;
uniform vec3 view_pos;

uniform float far_plane;

out vec3 FragPos;
out vec2 TexCoord;

void main()
{
    vec4 worldPos = vec4(aPos * far_plane + view_pos, 1.0);
    gl_Position = projection * view * worldPos;

    FragPos = vec3(worldPos);
    TexCoord = aTexCoord;
}
"""

sky_fragment_shader = """
#version 330 core

out vec4 FragColor;

in vec3 FragPos;
in vec2 TexCoord;

uniform vec3 sky_upper;
uniform vec3 sky_lower;
uniform float far_plane;

uniform vec3 sun_direction;
uniform int up_axis;

void main()
{
    float h = up_axis == 0 ? FragPos.x : (up_axis == 1 ? FragPos.y : FragPos.z);
    float height = max(0.0, h / far_plane);
    vec3 sky = mix(sky_lower, sky_upper, height);

    float diff = max(dot(sun_direction, normalize(FragPos)), 0.0);
    vec3 sun = pow(diff, 32) * vec3(1.0, 0.8, 0.6) * 0.5;

    FragColor = vec4(sky + sun, 1.0);
}
"""

frame_vertex_shader = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec2 aTexCoord;

out vec2 TexCoord;

void main() {
    gl_Position = vec4(aPos, 1.0);
    TexCoord = aTexCoord;
}
"""

frame_fragment_shader = """
#version 330 core
in vec2 TexCoord;

out vec4 FragColor;

uniform sampler2D texture_sampler;
uniform bool flip_y;

void main() {
    vec2 uv = vec2(TexCoord.x, flip_y ? 1.0 - TexCoord.y : TexCoord.y);
    FragColor = texture(texture_sampler, uv);
}
"""

oit_resolve_fragment_shader = """
#version 330 core
in vec2 TexCoord;

out vec4 FragColor;

uniform sampler2D accum_texture;
uniform sampler2D reveal_texture;

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float revealage = clamp(texelFetch(reveal_texture, pixel, 0).r, 0.0, 1.0);
    if (revealage >= 1.0)
        discard;

    vec4 accum = texelFetch(accum_texture, pixel, 0);
    float alpha = 1.0 - revealage;
    vec3 transparent_color = accum.a > 1e-5 ? accum.rgb / accum.a : vec3(0.0);

    FragColor = vec4(transparent_color * alpha, alpha);
}
"""


def str_buffer(string: str):
    """Convert string to C-style char pointer for OpenGL."""
    return ctypes.c_char_p(string.encode("utf-8"))


def arr_pointer(arr: np.ndarray):
    """Convert numpy array to C-style float pointer for OpenGL."""
    return arr.astype(np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _with_shader_define(source: str, define: str) -> str:
    return source.replace("#version 330 core\n", f"#version 330 core\n#define {define}\n", 1)


class ShaderGL:
    """Base class for OpenGL shader wrappers."""

    def __init__(self):
        self.shader_program = None
        self._gl = None

    def _get_uniform_location(self, name: str):
        """Get uniform location for given name."""
        if self.shader_program is None:
            raise RuntimeError("Shader not initialized")
        return self._gl.glGetUniformLocation(self.shader_program.id, str_buffer(name))

    def use(self):
        """Bind this shader for use."""
        if self.shader_program is None:
            raise RuntimeError("Shader not initialized")
        self._gl.glUseProgram(self.shader_program.id)

    def __enter__(self):
        """Context manager entry - bind shader."""
        self.use()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        pass  # OpenGL doesn't need explicit unbinding

    def destroy(self) -> None:
        """Release the shader program while its GL context is current."""
        if self.shader_program is not None:
            self.shader_program.delete()
            self.shader_program = None


class ShaderShape(ShaderGL):
    """Shader for rendering 3D shapes with lighting and shadows."""

    def __init__(self, gl, enable_transparency: bool = False):
        super().__init__()
        from pyglet.graphics.shader import Shader, ShaderProgram

        self._gl = gl
        vertex_shader, fragment_shader = self._shader_sources(enable_transparency)
        self.shader_program = ShaderProgram(Shader(vertex_shader, "vertex"), Shader(fragment_shader, "fragment"))
        self._cached_projection = None
        self._cached_inverse_projection = None

        # Get all uniform locations
        with self:
            self.loc_view = self._get_uniform_location("view")
            self.loc_projection = self._get_uniform_location("projection")
            self.loc_inverse_projection = self._get_uniform_location("inverse_projection")
            self.loc_viewport_size = self._get_uniform_location("viewport_size")
            self.loc_viewport_origin = self._get_uniform_location("viewport_origin")
            self.loc_view_pos = self._get_uniform_location("view_pos")
            self.loc_light_space_matrix = self._get_uniform_location("light_space_matrix")
            self.loc_shadow_map = self._get_uniform_location("shadow_map")
            self.loc_albedo_map = self._get_uniform_location("albedo_map")
            self.loc_env_map = self._get_uniform_location("env_map")
            self.loc_env_intensity = self._get_uniform_location("env_intensity")
            self.loc_fog_color = self._get_uniform_location("fogColor")
            self.loc_up_axis = self._get_uniform_location("up_axis")
            self.loc_sun_direction = self._get_uniform_location("sun_direction")
            self.loc_light_color = self._get_uniform_location("light_color")
            self.loc_ground_color = self._get_uniform_location("ground_color")
            self.loc_sky_color = self._get_uniform_location("sky_color")
            self.loc_shadow_radius = self._get_uniform_location("shadow_radius")
            self.loc_enable_shadows = self._get_uniform_location("enable_shadows")
            self.loc_shadow_strength = self._get_uniform_location("shadow_strength")
            self.loc_diffuse_scale = self._get_uniform_location("diffuse_scale")
            self.loc_specular_scale = self._get_uniform_location("specular_scale")
            self.loc_spotlight_enabled = self._get_uniform_location("spotlight_enabled")
            self.loc_exposure = self._get_uniform_location("exposure")
            self.loc_oit_inv_depth_reference = None
            self.loc_oit_enabled = None
            if enable_transparency:
                self.loc_oit_inv_depth_reference = self._get_uniform_location("oit_inv_depth_reference")
                self.loc_oit_enabled = self._get_uniform_location("oit_enabled")
                self._gl.glUniform1i(self.loc_oit_enabled, 1)

    @staticmethod
    def _shader_sources(enable_transparency: bool) -> tuple[str, str]:
        vertex, fragment = shape_vertex_shader, shape_fragment_shader
        if enable_transparency:
            vertex = _with_shader_define(vertex, "ENABLE_TRANSPARENCY")
            fragment = _with_shader_define(fragment, "ENABLE_TRANSPARENCY")
        return vertex, fragment

    def set_oit_enabled(self, enabled: bool):
        """Select weighted-OIT accumulation or the alpha-blended fallback.

        Args:
            enabled: Whether the weighted-OIT accumulation buffers are bound.
        """
        if self.loc_oit_enabled is None:
            return
        with self:
            self._gl.glUniform1i(self.loc_oit_enabled, int(enabled))

    def update(
        self,
        view_matrix: np.ndarray,
        projection_matrix: np.ndarray,
        viewport_size: tuple[int, int],
        view_pos: tuple[float, float, float],
        fog_color: tuple[float, float, float],
        up_axis: int,
        sun_direction: tuple[float, float, float],
        light_color: tuple[float, float, float] = (2.0, 2.0, 2.0),
        ground_color: tuple[float, float, float] = (0.3, 0.3, 0.35),
        sky_color: tuple[float, float, float] = (0.8, 0.8, 0.85),
        enable_shadows: bool = False,
        shadow_texture: int | None = None,
        light_space_matrix: np.ndarray | None = None,
        env_texture: int | None = None,
        env_intensity: float = 1.0,
        shadow_radius: float = 3.0,
        diffuse_scale: float = 1.0,
        specular_scale: float = 1.0,
        spotlight_enabled: bool = True,
        exposure: float = 1.6,
        oit_depth_reference: float = 1.0,
        viewport_origin: tuple[int, int] = (0, 0),
        *,
        shadow_strength: float = 1.0,
    ):
        """Update all shader uniforms.

        Args:
            shadow_strength: Fraction of shadow occlusion to apply, from zero
                (no darkening) to one (full shadows).
            oit_depth_reference: Reference distance [m] to the transparent
                content, used to normalize the weighted-OIT depth weight.
                Ignored unless this shader was built with transparency enabled.
        """
        with self:
            # Basic matrices
            self._gl.glUniformMatrix4fv(self.loc_view, 1, self._gl.GL_FALSE, arr_pointer(view_matrix))
            self._gl.glUniformMatrix4fv(self.loc_projection, 1, self._gl.GL_FALSE, arr_pointer(projection_matrix))
            projection_array = np.asarray(projection_matrix).reshape(4, 4)
            if self._cached_projection is None or not np.array_equal(projection_array, self._cached_projection):
                self._cached_projection = projection_array.copy()
                self._cached_inverse_projection = np.linalg.inv(projection_array).astype(np.float32)
            self._gl.glUniformMatrix4fv(
                self.loc_inverse_projection, 1, self._gl.GL_FALSE, arr_pointer(self._cached_inverse_projection)
            )
            self._gl.glUniform2f(self.loc_viewport_size, *viewport_size)
            self._gl.glUniform2f(self.loc_viewport_origin, *viewport_origin)
            self._gl.glUniform3f(self.loc_view_pos, *view_pos)

            # Lighting
            self._gl.glUniform3f(self.loc_sun_direction, *sun_direction)
            self._gl.glUniform3f(self.loc_light_color, *light_color)
            self._gl.glUniform3f(self.loc_ground_color, *ground_color)
            self._gl.glUniform3f(self.loc_sky_color, *sky_color)
            self._gl.glUniform1f(self.loc_shadow_radius, shadow_radius)
            self._gl.glUniform1i(self.loc_enable_shadows, int(enable_shadows))
            self._gl.glUniform1f(self.loc_shadow_strength, shadow_strength)
            self._gl.glUniform1f(self.loc_diffuse_scale, diffuse_scale)
            self._gl.glUniform1f(self.loc_specular_scale, specular_scale)
            self._gl.glUniform1i(self.loc_spotlight_enabled, int(spotlight_enabled))
            self._gl.glUniform1f(self.loc_exposure, exposure)
            if self.loc_oit_inv_depth_reference is not None:
                self._gl.glUniform1f(self.loc_oit_inv_depth_reference, 1.0 / max(float(oit_depth_reference), 1e-6))

            # Fog and rendering options
            self._gl.glUniform3f(self.loc_fog_color, *fog_color)
            self._gl.glUniform1i(self.loc_up_axis, up_axis)

            # Shadows
            # if enable_shadows and shadow_texture is not None and light_space_matrix is not None:
            self._gl.glActiveTexture(self._gl.GL_TEXTURE0)
            self._gl.glBindTexture(self._gl.GL_TEXTURE_2D, shadow_texture)
            self._gl.glUniform1i(self.loc_shadow_map, 0)
            self._gl.glUniformMatrix4fv(
                self.loc_light_space_matrix, 1, self._gl.GL_FALSE, arr_pointer(light_space_matrix)
            )
            self._gl.glUniform1i(self.loc_albedo_map, 1)
            self._gl.glActiveTexture(self._gl.GL_TEXTURE2)
            if env_texture is not None:
                self._gl.glBindTexture(self._gl.GL_TEXTURE_2D, env_texture)
            else:
                from .opengl import RendererGL  # noqa: PLC0415

                self._gl.glBindTexture(self._gl.GL_TEXTURE_2D, RendererGL.get_fallback_texture())
            self._gl.glUniform1i(self.loc_env_map, 2)
            self._gl.glUniform1f(self.loc_env_intensity, float(env_intensity))


class ShaderSky(ShaderGL):
    """Shader for rendering sky background."""

    def __init__(self, gl):
        super().__init__()
        from pyglet.graphics.shader import Shader, ShaderProgram

        self._gl = gl
        self.shader_program = ShaderProgram(
            Shader(sky_vertex_shader, "vertex"), Shader(sky_fragment_shader, "fragment")
        )

        # Get all uniform locations
        with self:
            self.loc_view = self._get_uniform_location("view")
            self.loc_projection = self._get_uniform_location("projection")
            self.loc_sky_upper = self._get_uniform_location("sky_upper")
            self.loc_sky_lower = self._get_uniform_location("sky_lower")
            self.loc_far_plane = self._get_uniform_location("far_plane")
            self.loc_view_pos = self._get_uniform_location("view_pos")
            self.loc_sun_direction = self._get_uniform_location("sun_direction")
            self.loc_up_axis = self._get_uniform_location("up_axis")

    def update(
        self,
        view_matrix: np.ndarray,
        projection_matrix: np.ndarray,
        camera_pos: tuple[float, float, float],
        camera_far: float,
        sky_upper: tuple[float, float, float],
        sky_lower: tuple[float, float, float],
        sun_direction: tuple[float, float, float],
        up_axis: int = 2,
    ):
        """Update all shader uniforms."""
        with self:
            # Matrices and view position
            self._gl.glUniformMatrix4fv(self.loc_view, 1, self._gl.GL_FALSE, arr_pointer(view_matrix))
            self._gl.glUniformMatrix4fv(self.loc_projection, 1, self._gl.GL_FALSE, arr_pointer(projection_matrix))
            self._gl.glUniform3f(self.loc_view_pos, *camera_pos)
            self._gl.glUniform1f(self.loc_far_plane, camera_far * 0.9)  # moves sphere slightly inside far clip plane

            # Sky colors and settings
            self._gl.glUniform3f(self.loc_sky_upper, *sky_upper)
            self._gl.glUniform3f(self.loc_sky_lower, *sky_lower)
            self._gl.glUniform3f(self.loc_sun_direction, *sun_direction)
            self._gl.glUniform1i(self.loc_up_axis, up_axis)


class ShadowShader(ShaderGL):
    """Shader for rendering shadow maps."""

    def __init__(self, gl):
        super().__init__()
        from pyglet.graphics.shader import Shader, ShaderProgram

        self._gl = gl
        self.shader_program = ShaderProgram(
            Shader(shadow_vertex_shader, "vertex"), Shader(shadow_fragment_shader, "fragment")
        )

        # Get uniform locations
        with self:
            self.loc_light_space_matrix = self._get_uniform_location("light_space_matrix")
            self.loc_render_origin = self._get_uniform_location("render_origin")

    def update(self, light_space_matrix: np.ndarray, render_origin: tuple[float, float, float]):
        """Update light space matrix for shadow rendering."""
        with self:
            self._gl.glUniformMatrix4fv(
                self.loc_light_space_matrix, 1, self._gl.GL_FALSE, arr_pointer(light_space_matrix)
            )
            self._gl.glUniform3f(self.loc_render_origin, *render_origin)


class FrameShader(ShaderGL):
    """Shader for rendering the final frame buffer to screen."""

    def __init__(self, gl):
        super().__init__()
        from pyglet.graphics.shader import Shader, ShaderProgram

        self._gl = gl
        self.shader_program = ShaderProgram(
            Shader(frame_vertex_shader, "vertex"), Shader(frame_fragment_shader, "fragment")
        )

        # Get uniform locations
        with self:
            self.loc_texture = self._get_uniform_location("texture_sampler")
            self.loc_flip_y = self._get_uniform_location("flip_y")

    def update(self, texture_unit: int = 0, flip_y: bool = False):
        """Update texture uniforms."""
        with self:
            self._gl.glUniform1i(self.loc_texture, texture_unit)
            self._gl.glUniform1i(self.loc_flip_y, int(flip_y))


class OITResolveShader(ShaderGL):
    """Shader for compositing weighted blended transparent accumulators."""

    def __init__(self, gl):
        super().__init__()
        from pyglet.graphics.shader import Shader, ShaderProgram

        self._gl = gl
        self.shader_program = ShaderProgram(
            Shader(frame_vertex_shader, "vertex"), Shader(oit_resolve_fragment_shader, "fragment")
        )

        with self:
            self.loc_accum_texture = self._get_uniform_location("accum_texture")
            self.loc_reveal_texture = self._get_uniform_location("reveal_texture")
            self._gl.glUniform1i(self.loc_accum_texture, 0)
            self._gl.glUniform1i(self.loc_reveal_texture, 1)


wireframe_vertex_shader = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aColor;
layout (location = 2) in vec3 normal0;
layout (location = 3) in vec3 normal1;

uniform mat4 view;
uniform mat4 projection;
uniform mat4 world;

out vec3 vertexColor;
out vec3 Facing;

void main()
{
    vec4 worldPos = world * vec4(aPos, 1.0);
    vertexColor = aColor;
    vec3 position = (view * worldPos).xyz;
    mat3 rotation = mat3(view * world);
    vec3 eye = normalize(-position);
    Facing = vec3(dot(rotation * normal0, eye), dot(rotation * normal1, eye), dot(normal0, normal1));
    gl_Position = projection * vec4(position, 1.0);
}
"""

_line_near_clip_shader = """
bool clip_line_near(inout vec4 start, inout vec4 end)
{
    // Clip before dividing by w or expanding a segment into screen-space quads.
    // One endpoint behind the eye must not discard the visible part of a line.
    float a = start.z + start.w;
    float b = end.z + end.w;
    if (a < 0.0 && b < 0.0) return false;
    if (a < 0.0) {
        start = mix(start, end, a / (a - b));
        start.z = -start.w;
    } else if (b < 0.0) {
        end = mix(end, start, b / (b - a));
        end.z = -end.w;
    }
    return start.w > 0.0 && end.w > 0.0;
}
"""

wireframe_geometry_shader = """
#version 330 core
layout (lines) in;
layout (triangle_strip, max_vertices = 6) out;

in vec3 vertexColor[2];
in vec3 Facing[2];

out vec3 lineColor;
flat out float Detail;
out float LineDepth;
noperspective out float InverseDepth;

uniform float inv_asp_ratio;
uniform float line_width;
uniform float adaptive_height;
uniform int selected_line;

void main()
{
    vec4 s = gl_in[0].gl_Position;
    vec4 e = gl_in[1].gl_Position;

    if (!clip_line_near(s, e)) return;

    vec2 s_ndc = s.xy / s.w;
    vec2 e_ndc = e.xy / e.w;
    float s_depth = s.z / s.w;
    float e_depth = e.z / e.w;

    // Compute perpendicular in screen (aspect-corrected) space so line
    // width is uniform on non-square viewports.
    float safe_asp = max(inv_asp_ratio, 1e-6);
    vec2 dir_ndc = e_ndc - s_ndc;
    vec2 dir_scr = vec2(dir_ndc.x / safe_asp, dir_ndc.y);
    if (length(dir_scr) < 1e-10) return;
    float detail = adaptive_height > 0.0 ? smoothstep(1.0, 14.0, length(dir_scr) * adaptive_height * 0.5) : 1.0;
    if (adaptive_height > 0.0) {
        vec3 facing = (Facing[0] + Facing[1]) * 0.5;
        bool contour = facing.x * facing.y < 0.0;
        float crease = 1.0 - smoothstep(0.85, 0.99, facing.z);
        // Preserve the envelope outline, but keep tessellation from obscuring
        // contacts. Rear-facing detail remains fainter than the front surface.
        detail = contour ? 1.0 : detail * mix(0.025, 0.28, crease);
        if (!contour && max(facing.x, facing.y) < 0.0) detail *= 0.35;
    }
    vec2 right_scr = normalize(vec2(dir_scr.y, -dir_scr.x));
    vec2 right = vec2(right_scr.x * safe_asp, right_scr.y);

    bool selected = gl_PrimitiveIDIn == selected_line;
    vec3 color = selected ? vec3(1.0, 0.45, 0.08) : 0.5 * (vertexColor[0] + vertexColor[1]);
    vec2 xy = 0.5 * line_width * (selected ? 1.8 : 1.0) * right;

    gl_Position = vec4(s_ndc - xy, s_depth, 1); lineColor = color; Detail = detail; LineDepth = s.w; InverseDepth = 1.0 / s.w;
    EmitVertex();
    gl_Position = vec4(e_ndc + xy, e_depth, 1); lineColor = color; Detail = detail; LineDepth = e.w; InverseDepth = 1.0 / e.w;
    EmitVertex();
    gl_Position = vec4(s_ndc + xy, s_depth, 1); lineColor = color; Detail = detail; LineDepth = s.w; InverseDepth = 1.0 / s.w;
    EmitVertex();
    EndPrimitive();

    gl_Position = vec4(s_ndc - xy, s_depth, 1); lineColor = color; Detail = detail; LineDepth = s.w; InverseDepth = 1.0 / s.w;
    EmitVertex();
    gl_Position = vec4(e_ndc - xy, e_depth, 1); lineColor = color; Detail = detail; LineDepth = e.w; InverseDepth = 1.0 / e.w;
    EmitVertex();
    gl_Position = vec4(e_ndc + xy, e_depth, 1); lineColor = color; Detail = detail; LineDepth = e.w; InverseDepth = 1.0 / e.w;
    EmitVertex();
    EndPrimitive();
}
""".replace("void main()", _line_near_clip_shader + "\nvoid main()")

wireframe_fragment_shader = """
#version 330 core
in vec3 lineColor;
noperspective in float InverseDepth;
out vec4 FragColor;

uniform float alpha;
uniform sampler2D scene_depth;
uniform bool use_scene_depth;
uniform vec2 viewport_size;

void main()
{
    if (use_scene_depth) {
        vec2 uv = gl_FragCoord.xy / max(viewport_size, vec2(1.0));
        uv.y = 1.0 - uv.y;
        float linear_depth = texture(scene_depth, uv).r;
        if (linear_depth > 0.0) {
            // Compare camera-space depths so tolerance stays bounded at distance.
            float tolerance = clamp(2e-5 * linear_depth, 1e-4, 0.01);
            if (1.0 / InverseDepth > linear_depth + tolerance)
                discard;
        }
    }
    FragColor = vec4(lineColor, alpha);
}
"""


class ShaderLine(ShaderGL):
    """Geometry-shader-based line renderer that expands GL_LINES into screen-space quads."""

    def __init__(self, gl):
        super().__init__()
        from pyglet.graphics.shader import Shader, ShaderProgram

        self._gl = gl
        self.shader_program = ShaderProgram(
            Shader(wireframe_vertex_shader, "vertex"),
            Shader(wireframe_geometry_shader, "geometry"),
            Shader(
                wireframe_fragment_shader.replace(
                    "in vec3 lineColor;",
                    "in vec3 lineColor;\nflat in float Detail;\nin float LineDepth;\nuniform bool oit;\nuniform float inv_reference;\nuniform float fade_distance;",
                )
                .replace(
                    "out vec4 FragColor;",
                    "layout(location=0) out vec4 FragColor;\nlayout(location=1) out vec4 Revealage;",
                )
                .replace(
                    "FragColor = vec4(lineColor, alpha);",
                    """float coverage = alpha * Detail;
                    if (fade_distance > 0.0)
                        coverage *= mix(1.0, 0.12, smoothstep(0.25, 2.0, LineDepth / fade_distance));
                    if (coverage < 0.003) discard;
                    if (oit) {
                        float depth = LineDepth * inv_reference;
                        float weight = coverage * clamp(10.0 / (1e-5 + pow(2.0 * depth, 2.0) + pow(0.6 * depth, 6.0)), 1e-2, 3e3);
                        FragColor = vec4(lineColor * coverage, coverage) * weight;
                        Revealage = vec4(coverage);
                    } else {
                        FragColor = vec4(lineColor, coverage);
                        Revealage = vec4(coverage);
                    }""",
                ),
                "fragment",
            ),
        )

        with self:
            self.loc_view = self._get_uniform_location("view")
            self.loc_projection = self._get_uniform_location("projection")
            self.loc_world = self._get_uniform_location("world")
            self.loc_inv_asp_ratio = self._get_uniform_location("inv_asp_ratio")
            self.loc_line_width = self._get_uniform_location("line_width")
            self.loc_oit = self._get_uniform_location("oit")
            self.loc_reference = self._get_uniform_location("inv_reference")
            self.loc_adaptive = self._get_uniform_location("adaptive_height")
            self.loc_selected_line = self._get_uniform_location("selected_line")
            self.loc_alpha = self._get_uniform_location("alpha")
            self.loc_scene_depth = self._get_uniform_location("scene_depth")
            self.loc_use_scene_depth = self._get_uniform_location("use_scene_depth")
            self.loc_viewport_size = self._get_uniform_location("viewport_size")
            self.loc_fade_distance = self._get_uniform_location("fade_distance")

    def update_frame(
        self,
        view_matrix: np.ndarray,
        projection_matrix: np.ndarray,
        inv_asp_ratio: float,
        line_width: float = 0.003,
        alpha: float = 0.7,
        scene_depth_texture_unit: int | None = None,
        viewport_size: tuple[int, int] = (1, 1),
    ):
        """Set per-frame uniforms (call once before rendering all wireframe shapes)."""
        self._gl.glUniformMatrix4fv(self.loc_view, 1, self._gl.GL_FALSE, arr_pointer(view_matrix))
        self._gl.glUniformMatrix4fv(self.loc_projection, 1, self._gl.GL_FALSE, arr_pointer(projection_matrix))
        self._gl.glUniform1f(self.loc_inv_asp_ratio, float(inv_asp_ratio))
        self._gl.glUniform1f(self.loc_line_width, float(line_width))
        self._gl.glUniform1f(self.loc_alpha, float(alpha))
        self._gl.glUniform1i(self.loc_scene_depth, int(scene_depth_texture_unit or 0))
        self._gl.glUniform1i(self.loc_use_scene_depth, scene_depth_texture_unit is not None)
        self._gl.glUniform2f(self.loc_viewport_size, float(viewport_size[0]), float(viewport_size[1]))
        self._gl.glUniform1f(self.loc_adaptive, 0.0)
        self._gl.glUniform1f(self.loc_fade_distance, 0.0)
        self._gl.glUniform1i(self.loc_selected_line, -1)
        self._gl.glUniform1i(self.loc_oit, False)

    def set_world(self, world: np.ndarray):
        """Set the per-shape world matrix uniform."""
        self._gl.glUniformMatrix4fv(self.loc_world, 1, self._gl.GL_FALSE, arr_pointer(world))


arrow_geometry_shader = """
#version 330 core
layout (lines) in;
layout (triangle_strip, max_vertices = 9) out;

in vec3 vertexColor[2];
out vec3 lineColor;
noperspective out float InverseDepth;

uniform float inv_asp_ratio;
uniform float line_width;
uniform float arrow_size;
uniform float max_length;

void main()
{
    vec4 s = gl_in[0].gl_Position;
    vec4 e = gl_in[1].gl_Position;
    // An unloaded contact has a zero force vector. Cull it before the
    // view-aligned fallback, which would otherwise cover its mode disk.
    if (all(equal(s, e))) return;
    bool tip_clipped = e.z + e.w < 0.0;
    if (!clip_line_near(s, e)) return;

    vec2 s_ndc = s.xy / s.w;
    vec2 e_ndc = e.xy / e.w;
    float s_depth = s.z / s.w;
    float e_depth = e.z / e.w;
    float s_inv_depth = 1.0 / s.w;
    float e_inv_depth = 1.0 / e.w;

    // Work in screen space (aspect-corrected) so arrows look correct on
    // non-square viewports.  screen_x = ndc_x / inv_asp_ratio.
    float safe_asp = max(inv_asp_ratio, 1e-6);
    vec2 dir_ndc = e_ndc - s_ndc;
    vec2 dir_scr = vec2(dir_ndc.x / safe_asp, dir_ndc.y);
    float len = length(dir_scr);

    if (max_length > 0.0 && len > max_length) {
        float fraction = max_length / len;
        e_ndc = mix(s_ndc, e_ndc, fraction);
        e_depth = mix(s_depth, e_depth, fraction);
        e_inv_depth = mix(s_inv_depth, e_inv_depth, fraction);
        dir_scr *= fraction;
        len = max_length;
    }

    vec3 color = 0.5 * (vertexColor[0] + vertexColor[1]);

    // Degenerate case: line points into/out of screen
    if (len < 1e-6) {
        if (tip_clipped) return;
        float r = arrow_size * 0.4;
        vec2 up = vec2(0.0, r);
        vec2 rt = vec2(r * safe_asp, 0.0);
        gl_Position = vec4(e_ndc + up, e_depth, 1); lineColor = color; InverseDepth = e_inv_depth; EmitVertex();
        gl_Position = vec4(e_ndc - rt, e_depth, 1); lineColor = color; InverseDepth = e_inv_depth; EmitVertex();
        gl_Position = vec4(e_ndc + rt, e_depth, 1); lineColor = color; InverseDepth = e_inv_depth; EmitVertex();
        EndPrimitive();
        return;
    }

    // fwd/right in screen space, then convert offsets back to NDC (scale x by safe_asp)
    vec2 fwd_scr = dir_scr / len;
    vec2 right_scr = vec2(fwd_scr.y, -fwd_scr.x);
    vec2 fwd   = vec2(fwd_scr.x * safe_asp, fwd_scr.y);
    vec2 right = vec2(right_scr.x * safe_asp, right_scr.y);

    // Shorten the line body so it ends at the arrowhead base
    // Short contact arrows must not grow a head longer than the vector itself.
    float head_size = tip_clipped ? 0.0 : min(arrow_size, len * 0.6);
    vec2 xy = 0.5 * (tip_clipped ? line_width : min(line_width, head_size * 0.6)) * right;
    vec2 e_body = e_ndc - fwd * head_size;
    float base_inv_depth = mix(e_inv_depth, s_inv_depth, head_size / len);

    gl_Position = vec4(s_ndc  - xy, s_depth, 1); lineColor = color; InverseDepth = s_inv_depth; EmitVertex();
    gl_Position = vec4(e_body + xy, e_depth, 1); lineColor = color; InverseDepth = base_inv_depth; EmitVertex();
    gl_Position = vec4(s_ndc  + xy, s_depth, 1); lineColor = color; InverseDepth = s_inv_depth; EmitVertex();
    EndPrimitive();

    gl_Position = vec4(s_ndc  - xy, s_depth, 1); lineColor = color; InverseDepth = s_inv_depth; EmitVertex();
    gl_Position = vec4(e_body - xy, e_depth, 1); lineColor = color; InverseDepth = base_inv_depth; EmitVertex();
    gl_Position = vec4(e_body + xy, e_depth, 1); lineColor = color; InverseDepth = base_inv_depth; EmitVertex();
    EndPrimitive();

    // Clipping the shaft must not invent an arrowhead at the camera plane.
    if (tip_clipped) return;
    // Triangle 3: arrowhead with tip exactly at the endpoint
    vec2 tip    = e_ndc;
    vec2 base_l = e_body - right * head_size * 0.5;
    vec2 base_r = e_body + right * head_size * 0.5;

    gl_Position = vec4(tip,    e_depth, 1); lineColor = color; InverseDepth = e_inv_depth; EmitVertex();
    gl_Position = vec4(base_l, e_depth, 1); lineColor = color; InverseDepth = base_inv_depth; EmitVertex();
    gl_Position = vec4(base_r, e_depth, 1); lineColor = color; InverseDepth = base_inv_depth; EmitVertex();
    EndPrimitive();
}
""".replace("void main()", _line_near_clip_shader + "\nvoid main()")


class ShaderArrow(ShaderGL):
    """Geometry-shader-based arrow renderer: wide line + arrowhead triangle per segment."""

    def __init__(self, gl):
        super().__init__()
        from pyglet.graphics.shader import Shader, ShaderProgram

        self._gl = gl
        self.shader_program = ShaderProgram(
            Shader(wireframe_vertex_shader, "vertex"),
            Shader(arrow_geometry_shader, "geometry"),
            Shader(wireframe_fragment_shader, "fragment"),
        )

        with self:
            self.loc_view = self._get_uniform_location("view")
            self.loc_projection = self._get_uniform_location("projection")
            self.loc_world = self._get_uniform_location("world")
            self.loc_inv_asp_ratio = self._get_uniform_location("inv_asp_ratio")
            self.loc_line_width = self._get_uniform_location("line_width")
            self.loc_arrow_size = self._get_uniform_location("arrow_size")
            self.loc_max_length = self._get_uniform_location("max_length")
            self.loc_alpha = self._get_uniform_location("alpha")
            self.loc_scene_depth = self._get_uniform_location("scene_depth")
            self.loc_use_scene_depth = self._get_uniform_location("use_scene_depth")
            self.loc_viewport_size = self._get_uniform_location("viewport_size")

    def update_frame(
        self,
        view_matrix: np.ndarray,
        projection_matrix: np.ndarray,
        inv_asp_ratio: float,
        line_width: float = 0.003,
        arrow_size: float = 0.01,
        alpha: float = 1.0,
        scene_depth_texture_unit: int | None = None,
        viewport_size: tuple[int, int] = (1, 1),
    ):
        """Set per-frame uniforms (call once before rendering all arrow batches)."""
        self._gl.glUniformMatrix4fv(self.loc_view, 1, self._gl.GL_FALSE, arr_pointer(view_matrix))
        self._gl.glUniformMatrix4fv(self.loc_projection, 1, self._gl.GL_FALSE, arr_pointer(projection_matrix))
        self._gl.glUniform1f(self.loc_inv_asp_ratio, float(inv_asp_ratio))
        self._gl.glUniform1f(self.loc_line_width, float(line_width))
        self._gl.glUniform1f(self.loc_arrow_size, float(arrow_size))
        self._gl.glUniform1f(self.loc_max_length, 0.0)
        self._gl.glUniform1f(self.loc_alpha, float(alpha))
        self._gl.glUniform1i(self.loc_scene_depth, int(scene_depth_texture_unit or 0))
        self._gl.glUniform1i(self.loc_use_scene_depth, scene_depth_texture_unit is not None)
        self._gl.glUniform2f(self.loc_viewport_size, float(viewport_size[0]), float(viewport_size[1]))

    def set_world(self, world: np.ndarray):
        """Set the per-shape world matrix uniform."""
        self._gl.glUniformMatrix4fv(self.loc_world, 1, self._gl.GL_FALSE, arr_pointer(world))


edge_fragment_shader = """
#version 330 core
out vec4 FragColor;
uniform vec4 edge_color;
void main()
{
    FragColor = edge_color;
}
"""


class ShaderEdge(ShaderGL):
    """Flat-color shader for the edge/wireframe overlay pass."""

    def __init__(self, gl):
        super().__init__()
        from pyglet.graphics.shader import Shader, ShaderProgram

        self._gl = gl
        self.shader_program = ShaderProgram(
            Shader(shape_vertex_shader, "vertex"), Shader(edge_fragment_shader, "fragment")
        )

        with self:
            self.loc_view = self._get_uniform_location("view")
            self.loc_projection = self._get_uniform_location("projection")
            self.loc_view_pos = self._get_uniform_location("view_pos")
            self.loc_edge_color = self._get_uniform_location("edge_color")

    def update(
        self,
        view_matrix: np.ndarray,
        projection_matrix: np.ndarray,
        view_pos: tuple[float, float, float],
        edge_color: tuple[float, float, float, float] = (0.05, 0.05, 0.05, 1.0),
    ):
        with self:
            self._gl.glUniformMatrix4fv(self.loc_view, 1, self._gl.GL_FALSE, arr_pointer(view_matrix))
            self._gl.glUniformMatrix4fv(self.loc_projection, 1, self._gl.GL_FALSE, arr_pointer(projection_matrix))
            self._gl.glUniform3f(self.loc_view_pos, *view_pos)
            self._gl.glUniform4f(self.loc_edge_color, *edge_color)
