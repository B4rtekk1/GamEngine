# Compiles one Slang entry module to SPIR-V and appends the output to the
# caller's `shader_outputs`.  slangc writes a depfile listing every imported
# module, so editing one shared .slang rebuilds only the shaders importing it.
#   SOURCE <file> OUTPUT <file> [PROFILE <profile>] [COMMENT <text>]
#   [DEFINES NAME=VALUE...] [EXTRA_ARGS <slangc args>...]
function(gameengine_compile_shader)
    cmake_parse_arguments(SHADER "" "SOURCE;OUTPUT;PROFILE;COMMENT" "DEFINES;EXTRA_ARGS" ${ARGN})
    if(NOT SHADER_PROFILE)
        set(SHADER_PROFILE glsl_460)
    endif()
    if(NOT SHADER_COMMENT)
        file(RELATIVE_PATH shader_relative "${ENGINE_SHADER_SOURCE_DIR}" "${SHADER_SOURCE}")
        set(SHADER_COMMENT "Compiling Slang shader ${shader_relative}")
    endif()
    set(shader_defines)
    foreach(shader_define IN LISTS SHADER_DEFINES)
        list(APPEND shader_defines -D "${shader_define}")
    endforeach()
    get_filename_component(shader_output_dir "${SHADER_OUTPUT}" DIRECTORY)
    set(shader_depfile "${SHADER_OUTPUT}.d")
    add_custom_command(OUTPUT "${SHADER_OUTPUT}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${shader_output_dir}"
        COMMAND ${SLANGC} "${SHADER_SOURCE}" -target spirv -profile ${SHADER_PROFILE} ${SHADER_EXTRA_ARGS}
                -emit-spirv-directly "$<$<CONFIG:Release,RelWithDebInfo>:-O3;-fp-mode;fast>" ${shader_debug_options}
                -matrix-layout-row-major -I "${ENGINE_SHADER_SOURCE_DIR}" ${shader_defines}
                -o "${SHADER_OUTPUT}" -depfile "${shader_depfile}"
        DEPENDS "${SHADER_SOURCE}"
        DEPFILE "${shader_depfile}"
        COMMENT "${SHADER_COMMENT}" COMMAND_EXPAND_LISTS VERBATIM)
    set(shader_outputs ${shader_outputs} "${SHADER_OUTPUT}" PARENT_SCOPE)
endfunction()

function(gameengine_add_engine_shaders)
    set(SLANGC "${GAMEENGINE_SLANGC}")
    # Nsight needs NonSemantic.Shader.DebugInfo in the SPIR-V handed to Vulkan.
    # Keep it in every configuration: multi-config builds share this output
    # directory, so a Release build can otherwise replace Debug's shaders.
    set(shader_debug_options -g2)
    set(ENGINE_SHADER_SOURCE_DIR "${PROJECT_SOURCE_DIR}/Engine/Shaders")
    set(SHADER_OUT_DIR "${CMAKE_BINARY_DIR}/resources/shaders" CACHE PATH "Compiled engine shader directory")
    # Only entry-point modules produce SPIR-V.  The remaining .slang files are
    # imports, tracked per output through slangc depfiles.
    set(shader_entries
        Culling/gpu_culling.slang Culling/gpu_instance_culling.slang Culling/meshlet_culling.slang Culling/meshlet_build_dispatch.slang Culling/meshlet_build_indirect.slang Culling/meshlet_build_indexed.slang Culling/meshlet_build_mesh_draws.slang Culling/meshlet_build_mesh_commands.slang Culling/shadow_meshlet_culling.slang Culling/shadow_meshlet_build_indirect.slang Culling/shadow_meshlet_refine.slang Culling/shadow_meshlet_build_mesh_commands.slang Culling/hiz_initialize.slang Culling/hiz_reduce.slang Glass/glass_depth_reduce.slang Glass/glass_depth_seed.slang Glass/glass_depth_downsample.slang Glass/glass_snapshot_downsample.slang Glass/glass_inputs_gate.slang Culling/clustered_light_culling.slang
        Grass/grass_generate.slang Grass/grass_cull.slang Grass/grass_packed_cull.slang Grass/grass_cluster_cull.slang Grass/grass_shadow_page_cull.slang Grass/grass_packed_bin.slang Grass/grass_packed_prefix.slang Grass/grass_packed_scatter.slang Grass/grass_packed_finalize.slang Grass/grass_classify.slang Grass/grass_build_dispatch.slang Grass/grass_forward.slang Grass/grass_shadow.slang Grass/grass_velocity.slang Grass/grass_build_indirect.slang Grass/grass_finalize_indirect.slang Grass/grass_prefix_sum.slang Grass/grass_scatter_instances.slang
        Environment/skybox.slang Weather/rain.slang Weather/rain_occlusion.slang Forward/forward_pbr.slang Forward/depth_velocity.slang Forward/view_mask.slang Particles/particle_billboard.slang Particles/particle_simulation.slang Water/water_page_cull.slang Water/water_depth_init.slang Water/water_page_build_indirect.slang Water/water_sssr_depth_init.slang Water/water_sssr_depth_reduce.slang Water/water_state_allocate.slang Water/water_state_update.slang Water/water_far_ocean_prepass.slang Water/water_authored_prepass.slang Water/water_virtual_prepass.slang Water/water_tile_classify.slang Water/water_tile_build_dispatch.slang Water/water_virtual_shade.slang Water/water_virtual_composite.slang PostProcess/aces_tonemap.slang PostProcess/bloom_downsample.slang PostProcess/bloom_upsample.slang PostProcess/gtao_prefilter_depth.slang PostProcess/gtao_denoise.slang PostProcess/gtao_upsample_compute.slang PostProcess/gtao_denoise_upsample.slang PostProcess/ssgi_capture.slang PostProcess/ssgi_prepare.slang PostProcess/ssgi_trace.slang PostProcess/ssgi_temporal.slang PostProcess/ssgi_resolve.slang PostProcess/fog_integrate.slang PostProcess/fog_apply.slang RayTracing/cluster_prepare.slang RayTracing/cluster_displace.slang RayTracing/ptlas_patch_instances.slang GI/ddgi_probe_select.slang GI/ddgi_probe_blend.slang PostProcess/temporal_aa.slang PostProcess/temporal_velocity.slang PostProcess/auto_exposure.slang Samples/basic_pbr.slang Shadow/shadow_map.slang Shadow/shadow_opaque.slang Shadow/vsm_page_marking.slang Shadow/vsm_page_compact.slang Shadow/rt_contact_shadow.slang Shadow/local_light_shadow.slang Shadow/local_light_shadow_denoise.slang Culling/tile_light_culling.slang Lighting/deferred_local_lights.slang Lighting/megalights_shade.slang Lighting/megalights_temporal.slang UI/canvas.slang)
    set(shader_outputs)
    foreach(shader_entry IN LISTS shader_entries)
        set(shader_source "${ENGINE_SHADER_SOURCE_DIR}/${shader_entry}")
        file(RELATIVE_PATH shader_relative "${ENGINE_SHADER_SOURCE_DIR}" "${shader_source}")
        string(REGEX REPLACE "\\.slang$" ".spv" shader_relative "${shader_relative}")
        # Runtime shader references use a flat `shaders/<name>.spv` layout.
        get_filename_component(shader_filename "${shader_relative}" NAME)
        set(shader_output "${SHADER_OUT_DIR}/${shader_filename}")
        gameengine_compile_shader(SOURCE "${shader_source}" OUTPUT "${shader_output}")
    endforeach()
    # Mesh-shader VSM casters: the refine pass lists meshlets instead of
    # indexed draws, and meshMain needs SPIR-V 1.4.
    set(shadow_refine_mesh_output "${SHADER_OUT_DIR}/shadow_meshlet_refine_mesh.spv")
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Culling/shadow_meshlet_refine.slang" OUTPUT "${shadow_refine_mesh_output}"
        DEFINES SHADOW_MESH_TASKS=1
        COMMENT "Compiling mesh-shader VSM meshlet refine")
    set(shadow_meshlet_mesh_output "${SHADER_OUT_DIR}/shadow_meshlet_mesh.spv")
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Shadow/shadow_meshlet_mesh.slang" OUTPUT "${shadow_meshlet_mesh_output}"
        PROFILE glsl_460+spirv_1_4
        COMMENT "Compiling mesh-shader VSM caster shader")
    set(shadow_meshlet_mesh_alpha_output "${SHADER_OUT_DIR}/shadow_meshlet_mesh_alpha.spv")
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Shadow/shadow_meshlet_mesh.slang" OUTPUT "${shadow_meshlet_mesh_alpha_output}"
        PROFILE glsl_460+spirv_1_4
        DEFINES SHADOW_MESH_ALPHA_TEST=1
        COMMENT "Compiling alpha-tested mesh-shader VSM caster shader")
    # Volumetric fog samples the directional VSM from compute: no derivatives.
    set(fog_inject_output "${SHADER_OUT_DIR}/fog_inject.spv")
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/PostProcess/fog_inject.slang" OUTPUT "${fog_inject_output}"
        DEFINES SHADOW_COMPUTE=1
        COMMENT "Compiling volumetric fog injection")
    set(directional_visibility_output "${SHADER_OUT_DIR}/directional_visibility.spv")
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Shadow/directional_visibility.slang" OUTPUT "${directional_visibility_output}"
        DEFINES SHADOW_COMPUTE=1
        COMMENT "Compiling directional visibility resolve")
    # Depth pyramid levels 0 and 1 in one dispatch: farthest (Hi-Z culling) and closest (SSR).
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Culling/hiz_initialize_reduce.slang"
        OUTPUT "${SHADER_OUT_DIR}/hiz_initialize_reduce_max.spv"
        COMMENT "Compiling Hi-Z initialize + reduce (max)")
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Culling/hiz_initialize_reduce.slang"
        OUTPUT "${SHADER_OUT_DIR}/hiz_initialize_reduce_min.spv"
        DEFINES HIZ_REDUCE_MIN=1
        COMMENT "Compiling Hi-Z initialize + reduce (min)")
    # Half resolution pre-pass and the edge-aware upsample that completes it.
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Shadow/directional_visibility.slang"
        OUTPUT "${SHADER_OUT_DIR}/directional_visibility_half.spv"
        DEFINES SHADOW_COMPUTE=1 DIRECTIONAL_VISIBILITY_HALF=1
        COMMENT "Compiling half resolution directional visibility")
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Shadow/directional_visibility.slang"
        OUTPUT "${SHADER_OUT_DIR}/directional_visibility_upsample.spv"
        DEFINES SHADOW_COMPUTE=1 DIRECTIONAL_VISIBILITY_UPSAMPLE=1
        COMMENT "Compiling directional visibility upsample")
    # Ray tracing pipeline with HitObject: shader execution reordering needs
    # SPIR-V 1.4+. The NV reorder capability keeps Slang's hit object type and
    # its GetClusterID (OpHitObjectGetClusterIdNV) consistent; with the EXT
    # capability Slang mixes an EXT hit object with the NV cluster opcode.
    set(ddgi_trace_output "${SHADER_OUT_DIR}/ddgi_trace.spv")
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/GI/ddgi_trace.slang" OUTPUT "${ddgi_trace_output}"
        PROFILE spirv_1_6
        EXTRA_ARGS -capability spvShaderInvocationReorderNV
        COMMENT "Compiling DDGI ray tracing pipeline")
    # Local light shadows traced through the cluster (Mega Geometry) scene.
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Shadow/local_light_shadow.slang"
        OUTPUT "${SHADER_OUT_DIR}/local_light_shadow_rt.spv"
        PROFILE spirv_1_6
        DEFINES LOCAL_SHADOW_RAYGEN=1
        COMMENT "Compiling local light shadow ray tracing pipeline")
    # Neural scope reconstruction: one variant per network tier (hidden width,
    # hidden layers) for cooperative vectors and for the scalar fallback, plus
    # a network-free upsample. Must match NetConfig.TIERS in
    # Tools/NeuralScope/neural_scope/config.py. Storage buffers used by
    # OpCooperativeVectorMatrixMulAddNV need SPIR-V 1.3+ (StorageBuffer class).
    set(neural_scope_source "${ENGINE_SHADER_SOURCE_DIR}/PostProcess/neural_scope_reconstruct.slang")
    foreach(neural_scope_tier IN ITEMS 16_2 32_2 64_2 64_3)
        string(REPLACE "_" ";" neural_scope_dims "${neural_scope_tier}")
        list(GET neural_scope_dims 0 neural_scope_hidden)
        list(GET neural_scope_dims 1 neural_scope_layers)
        set(neural_scope_name "neural_scope_h${neural_scope_hidden}_l${neural_scope_layers}")
        gameengine_compile_shader(SOURCE "${neural_scope_source}" OUTPUT "${SHADER_OUT_DIR}/${neural_scope_name}_coopvec.spv"
            PROFILE spirv_1_6
            DEFINES NS_HIDDEN=${neural_scope_hidden} NS_HIDDEN_LAYERS=${neural_scope_layers} NS_USE_COOPVEC=1
            EXTRA_ARGS -capability spvCooperativeVectorNV
            COMMENT "Compiling neural scope ${neural_scope_name} (cooperative vectors)")
        gameengine_compile_shader(SOURCE "${neural_scope_source}" OUTPUT "${SHADER_OUT_DIR}/${neural_scope_name}_scalar.spv"
            PROFILE spirv_1_6
            DEFINES NS_HIDDEN=${neural_scope_hidden} NS_HIDDEN_LAYERS=${neural_scope_layers} NS_USE_COOPVEC=0
            COMMENT "Compiling neural scope ${neural_scope_name} (scalar fallback)")
    endforeach()
    # Trained weights (Tools/NeuralScope/export_weights.py) ship beside the
    # shaders, so every runtime/test copy of the shader directory carries them.
    foreach(neural_scope_tier_name IN ITEMS low medium high ultra)
        set(neural_scope_weights "${PROJECT_SOURCE_DIR}/Engine/Assets/NeuralScope/neural_scope_${neural_scope_tier_name}.nsw")
        if(EXISTS "${neural_scope_weights}")
            set(neural_scope_weights_output "${SHADER_OUT_DIR}/neural_scope_${neural_scope_tier_name}.nsw")
            add_custom_command(OUTPUT "${neural_scope_weights_output}"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${neural_scope_weights}" "${neural_scope_weights_output}"
                DEPENDS "${neural_scope_weights}"
                COMMENT "Copying neural scope weights (${neural_scope_tier_name})" VERBATIM)
            list(APPEND shader_outputs "${neural_scope_weights_output}")
        endif()
    endforeach()
    gameengine_compile_shader(SOURCE "${neural_scope_source}" OUTPUT "${SHADER_OUT_DIR}/neural_scope_passthrough.spv"
        PROFILE spirv_1_6
        DEFINES NS_NETWORK=0
        COMMENT "Compiling neural scope network-free upsample")
    set(gtao_main_source "${ENGINE_SHADER_SOURCE_DIR}/PostProcess/gtao_main.slang")
    foreach(gtao_variant IN ITEMS low medium high ultra performance_half balanced_half)
        if(gtao_variant STREQUAL "low")
            set(gtao_directions 1)
            set(gtao_steps 2)
            set(gtao_half_res 0)
        elseif(gtao_variant STREQUAL "medium")
            set(gtao_directions 2)
            set(gtao_steps 2)
            set(gtao_half_res 0)
        elseif(gtao_variant STREQUAL "high")
            set(gtao_directions 3)
            set(gtao_steps 3)
            set(gtao_half_res 0)
        elseif(gtao_variant STREQUAL "ultra")
            set(gtao_directions 9)
            set(gtao_steps 3)
            set(gtao_half_res 0)
        elseif(gtao_variant STREQUAL "performance_half")
            set(gtao_directions 3)
            set(gtao_steps 2)
            set(gtao_half_res 1)
        else()
            set(gtao_directions 4)
            set(gtao_steps 3)
            set(gtao_half_res 1)
        endif()
        set(gtao_output "${SHADER_OUT_DIR}/gtao_main_${gtao_variant}.spv")
        gameengine_compile_shader(SOURCE "${gtao_main_source}" OUTPUT "${gtao_output}"
            DEFINES GTAO_DIRECTIONS=${gtao_directions} GTAO_STEPS=${gtao_steps} GTAO_HALF_RES=${gtao_half_res}
            COMMENT "Compiling GTAO ${gtao_variant} shader variant")
    endforeach()
    set(depth_velocity_no_velocity_output "${SHADER_OUT_DIR}/depth_velocity_no_velocity.spv")
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/depth_velocity.slang" OUTPUT "${depth_velocity_no_velocity_output}"
        DEFINES DEPTH_OUTPUT_VELOCITY=0
        COMMENT "Compiling depth-only shader without velocity")
    foreach(temporal_variant IN ITEMS skybox particle_billboard)
        set(temporal_variant_output "${SHADER_OUT_DIR}/${temporal_variant}_no_velocity.spv")
        if(temporal_variant STREQUAL "skybox")
            set(temporal_variant_define SKY_OUTPUT_VELOCITY=0)
            set(temporal_variant_source "${ENGINE_SHADER_SOURCE_DIR}/Environment/skybox.slang")
        else()
            set(temporal_variant_define PARTICLE_OUTPUT_VELOCITY=0)
            set(temporal_variant_source "${ENGINE_SHADER_SOURCE_DIR}/Particles/particle_billboard.slang")
        endif()
        gameengine_compile_shader(SOURCE "${temporal_variant_source}" OUTPUT "${temporal_variant_output}"
            DEFINES ${temporal_variant_define}
            COMMENT "Compiling color-only ${temporal_variant} shader")
    endforeach()
    foreach(pbr_class IN ITEMS normal extended foliage terrain)
        if(pbr_class STREQUAL "normal")
            set(pbr_class_define 3)
        elseif(pbr_class STREQUAL "extended")
            set(pbr_class_define 4)
        elseif(pbr_class STREQUAL "foliage")
            set(pbr_class_define 5)
        else()
            set(pbr_class_define 6)
        endif()
        foreach(velocity_variant IN ITEMS full no_velocity)
            if(velocity_variant STREQUAL "full")
                set(pbr_class_output "${SHADER_OUT_DIR}/forward_pbr_${pbr_class}.spv")
                set(pbr_velocity_define 1)
            else()
                set(pbr_class_output "${SHADER_OUT_DIR}/forward_pbr_${pbr_class}_no_velocity.spv")
                set(pbr_velocity_define 0)
            endif()
            gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/forward_pbr.slang" OUTPUT "${pbr_class_output}"
                DEFINES MATERIAL_VARIANT=${pbr_class_define} FORWARD_OUTPUT_VELOCITY=${pbr_velocity_define}
                COMMENT "Compiling forward PBR ${pbr_class} shader")
        endforeach()
    endforeach()
    foreach(resolved_class IN ITEMS basic normal extended foliage terrain)
        if(resolved_class STREQUAL "basic")
            set(resolved_define 0)
            set(resolved_stem forward_pbr)
        elseif(resolved_class STREQUAL "normal")
            set(resolved_define 3)
            set(resolved_stem forward_pbr_normal)
        elseif(resolved_class STREQUAL "extended")
            set(resolved_define 4)
            set(resolved_stem forward_pbr_extended)
        elseif(resolved_class STREQUAL "foliage")
            set(resolved_define 5)
            set(resolved_stem forward_pbr_foliage)
        else()
            set(resolved_define 6)
            set(resolved_stem forward_pbr_terrain)
        endif()
        foreach(resolved_velocity IN ITEMS full no_velocity)
            if(resolved_velocity STREQUAL "full")
                set(resolved_output "${SHADER_OUT_DIR}/${resolved_stem}_resolved.spv")
                set(resolved_velocity_define 1)
            else()
                set(resolved_output "${SHADER_OUT_DIR}/${resolved_stem}_no_velocity_resolved.spv")
                set(resolved_velocity_define 0)
            endif()
            gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/forward_pbr.slang" OUTPUT "${resolved_output}"
                DEFINES MATERIAL_VARIANT=${resolved_define} FORWARD_OUTPUT_VELOCITY=${resolved_velocity_define} FORWARD_RESOLVED_VSM=1
                COMMENT "Compiling resolved forward PBR ${resolved_class} shader")
        endforeach()
    endforeach()
    # Surface families share the forward material descriptor contract.  They
    # are separate SPIR-V modules so ForwardPass can select one pipeline per
    # MaterialShader without any per-entity shader file lookup.
    foreach(variant_name IN ITEMS unlit hologram)
        if(variant_name STREQUAL "unlit")
            set(variant_define 1)
        elseif(variant_name STREQUAL "hologram")
            set(variant_define 2)
        endif()
        set(variant_output "${SHADER_OUT_DIR}/forward_${variant_name}.spv")
        gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/forward_pbr.slang" OUTPUT "${variant_output}"
            DEFINES MATERIAL_VARIANT=${variant_define}
            COMMENT "Compiling forward ${variant_name} material shader")
    endforeach()
    set(water_shader_source "${ENGINE_SHADER_SOURCE_DIR}/Water/water_surface.slang")
    set(water_shader_output "${SHADER_OUT_DIR}/forward_water.spv")
    gameengine_compile_shader(SOURCE "${water_shader_source}" OUTPUT "${water_shader_output}"
        COMMENT "Compiling dedicated water surface shader")
    # The editor Scene View does not allocate a motion-vector target.  Build
    # matching forward modules whose fragment entry point writes color only.
    foreach(variant_name IN ITEMS pbr unlit hologram)
        if(variant_name STREQUAL "pbr")
            set(variant_define 0)
        elseif(variant_name STREQUAL "unlit")
            set(variant_define 1)
        elseif(variant_name STREQUAL "hologram")
            set(variant_define 2)
        endif()
        set(variant_output "${SHADER_OUT_DIR}/forward_${variant_name}_no_velocity.spv")
        gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/forward_pbr.slang" OUTPUT "${variant_output}"
            DEFINES MATERIAL_VARIANT=${variant_define} FORWARD_OUTPUT_VELOCITY=0
            COMMENT "Compiling color-only forward ${variant_name} material shader")
    endforeach()
    set(water_no_velocity_output "${SHADER_OUT_DIR}/forward_water_no_velocity.spv")
    gameengine_compile_shader(SOURCE "${water_shader_source}" OUTPUT "${water_no_velocity_output}"
        DEFINES FORWARD_OUTPUT_VELOCITY=0
        COMMENT "Compiling color-only dedicated water surface shader")
    # GlassPass draws transmissive materials over the lit scene with its own
    # attachments (colour only, private depth), so one module serves both views.
    set(glass_shader_output "${SHADER_OUT_DIR}/forward_glass.spv")
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Glass/glass_surface.slang" OUTPUT "${glass_shader_output}"
        COMMENT "Compiling glass surface shader")
    set(grass_no_velocity_output "${SHADER_OUT_DIR}/grass_forward_no_velocity.spv")
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Grass/grass_forward.slang" OUTPUT "${grass_no_velocity_output}"
        DEFINES FORWARD_OUTPUT_VELOCITY=0
        COMMENT "Compiling color-only grass forward shader")
    foreach(meshlet_depth_velocity IN ITEMS full no_velocity)
        if(meshlet_depth_velocity STREQUAL "full")
            set(meshlet_depth_suffix "")
            set(meshlet_depth_define 1)
        else()
            set(meshlet_depth_suffix "_no_velocity")
            set(meshlet_depth_define 0)
        endif()
        set(meshlet_depth_output "${SHADER_OUT_DIR}/depth_velocity${meshlet_depth_suffix}_meshlet.spv")
        gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/depth_velocity.slang" OUTPUT "${meshlet_depth_output}"
            DEFINES DEPTH_OUTPUT_VELOCITY=${meshlet_depth_define} FORWARD_MESHLET_INDEXED=1
            COMMENT "Compiling meshlet depth prepass shader")
        # VK_EXT_mesh_shader twins of the meshlet programs (`_meshshader`):
        # meshMain replaces the vertex stage and needs SPIR-V 1.4.
        # `_opaque` twins drop the alpha test and force early depth testing
        # for material slots without masked or blended materials.
        foreach(depth_alpha_test IN ITEMS 1 0)
            if(depth_alpha_test)
                set(depth_alpha_suffix "")
            else()
                set(depth_alpha_suffix "_opaque")
            endif()
            set(meshshader_depth_output "${SHADER_OUT_DIR}/depth_velocity${meshlet_depth_suffix}_meshshader${depth_alpha_suffix}.spv")
            gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/depth_velocity.slang" OUTPUT "${meshshader_depth_output}"
                PROFILE glsl_460+spirv_1_4
                DEFINES DEPTH_OUTPUT_VELOCITY=${meshlet_depth_define} FORWARD_MESH_SHADER=1 DEPTH_ALPHA_TEST=${depth_alpha_test}
                COMMENT "Compiling mesh-shader depth prepass shader")
        endforeach()
    endforeach()
    # Prepass variants for scenes without displaced materials (_flat).
    foreach(flat_depth_velocity IN ITEMS full no_velocity)
        if(flat_depth_velocity STREQUAL "full")
            set(flat_depth_suffix "")
            set(flat_depth_define 1)
        else()
            set(flat_depth_suffix "_no_velocity")
            set(flat_depth_define 0)
        endif()
        foreach(flat_depth_meshlet IN ITEMS 0 1)
            if(flat_depth_meshlet)
                set(flat_depth_output "${SHADER_OUT_DIR}/depth_velocity${flat_depth_suffix}_flat_meshlet.spv")
            else()
                set(flat_depth_output "${SHADER_OUT_DIR}/depth_velocity${flat_depth_suffix}_flat.spv")
            endif()
            gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/depth_velocity.slang" OUTPUT "${flat_depth_output}"
                DEFINES DEPTH_OUTPUT_VELOCITY=${flat_depth_define} FORWARD_MESHLET_INDEXED=${flat_depth_meshlet} DEPTH_DISPLACEMENT=0
                COMMENT "Compiling depth prepass shader without displacement")
        endforeach()
        foreach(depth_alpha_test IN ITEMS 1 0)
            if(depth_alpha_test)
                set(depth_alpha_suffix "")
            else()
                set(depth_alpha_suffix "_opaque")
            endif()
            set(flat_meshshader_output "${SHADER_OUT_DIR}/depth_velocity${flat_depth_suffix}_flat_meshshader${depth_alpha_suffix}.spv")
            gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/depth_velocity.slang" OUTPUT "${flat_meshshader_output}"
                PROFILE glsl_460+spirv_1_4
                DEFINES DEPTH_OUTPUT_VELOCITY=${flat_depth_define} FORWARD_MESH_SHADER=1 DEPTH_DISPLACEMENT=0 DEPTH_ALPHA_TEST=${depth_alpha_test}
                COMMENT "Compiling mesh-shader depth prepass shader without displacement")
        endforeach()
    endforeach()
    # Visibility buffer (default; GAMENGINE_VISBUFFER=0 disables it): the mesh-shader
    # prepass also writes triangle ids (_vis), and forward_pbr's extended PBR
    # program resolves them in compute; see VisibilityBufferPass.
    foreach(vis_displacement IN ITEMS 1 0)
        foreach(depth_alpha_test IN ITEMS 1 0)
            if(depth_alpha_test)
                set(depth_alpha_suffix "")
            else()
                set(depth_alpha_suffix "_opaque")
            endif()
            if(vis_displacement)
                set(vis_output "${SHADER_OUT_DIR}/depth_velocity_vis_meshshader${depth_alpha_suffix}.spv")
            else()
                set(vis_output "${SHADER_OUT_DIR}/depth_velocity_vis_flat_meshshader${depth_alpha_suffix}.spv")
            endif()
            gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/depth_velocity.slang" OUTPUT "${vis_output}"
                PROFILE glsl_460+spirv_1_4
                DEFINES DEPTH_OUTPUT_VELOCITY=1 FORWARD_MESH_SHADER=1 DEPTH_DISPLACEMENT=${vis_displacement} DEPTH_VISIBILITY_ID=1
                        DEPTH_ALPHA_TEST=${depth_alpha_test}
                COMMENT "Compiling mesh-shader depth prepass shader with visibility ids")
        endforeach()
    endforeach()
    # One resolve program per material class (visibilityClassOfSlot in
    # MeshletDraw.slang): standard, normal-mapped, extended and foliage PBR.
    foreach(vis_class_variant IN ITEMS "0;0" "1;3" "2;4" "3;5")
        list(GET vis_class_variant 0 vis_class)
        list(GET vis_class_variant 1 vis_variant)
        gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/forward_pbr.slang"
            OUTPUT "${SHADER_OUT_DIR}/visibility_resolve_class${vis_class}.spv"
            DEFINES MATERIAL_VARIANT=${vis_variant} VISIBILITY_CLASS=${vis_class} FORWARD_OUTPUT_VELOCITY=0
                    FORWARD_RESOLVED_VSM=1 FORWARD_DDGI=0 FORWARD_DISPLACEMENT=0 FORWARD_LOCAL_LIGHT_LOOP=0
                    FORWARD_VISIBILITY_RESOLVE=1
            COMMENT "Compiling visibility-buffer resolve shader, material class ${vis_class}")
        # The same without projected decals, debug views and thermal vision,
        # for frames that have none of them: those branches cost registers even when they
        # never run (~0.2 ms of the normal-mapped class at 1080p on Bistro).
        gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/forward_pbr.slang"
            OUTPUT "${SHADER_OUT_DIR}/visibility_resolve_class${vis_class}_lean.spv"
            DEFINES MATERIAL_VARIANT=${vis_variant} VISIBILITY_CLASS=${vis_class} FORWARD_OUTPUT_VELOCITY=0
                    FORWARD_RESOLVED_VSM=1 FORWARD_DDGI=0 FORWARD_DISPLACEMENT=0 FORWARD_LOCAL_LIGHT_LOOP=0
                    FORWARD_VISIBILITY_RESOLVE=1 FORWARD_DECALS=0 FORWARD_DEBUG_VIEWS=0 FORWARD_THERMAL=0
            COMMENT "Compiling visibility-buffer resolve shader, material class ${vis_class}, lean")
    endforeach()
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/visibility_classify.slang"
        OUTPUT "${SHADER_OUT_DIR}/visibility_classify.spv"
        COMMENT "Compiling visibility-buffer classification shader")
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/visibility_ssr.slang"
        OUTPUT "${SHADER_OUT_DIR}/visibility_ssr.spv"
        COMMENT "Compiling visibility-buffer screen-space reflection shader")
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/rt_reflections.slang"
        OUTPUT "${SHADER_OUT_DIR}/rt_reflections.spv"
        COMMENT "Compiling hybrid ray-traced reflection shader")
    gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/visibility_ripples.slang"
        OUTPUT "${SHADER_OUT_DIR}/visibility_ripples.spv"
        COMMENT "Compiling visibility-buffer raindrop ripple prepass")
    # Indexed meshlet draws use the same material fragment programs, but their
    # firstInstance directly addresses RendererInstanceData.
    foreach(meshlet_variant IN ITEMS pbr unlit hologram pbr_normal pbr_extended pbr_foliage pbr_terrain)
        if(meshlet_variant STREQUAL "pbr")
            set(meshlet_define 0)
        elseif(meshlet_variant STREQUAL "unlit")
            set(meshlet_define 1)
        elseif(meshlet_variant STREQUAL "hologram")
            set(meshlet_define 2)
        elseif(meshlet_variant STREQUAL "pbr_normal")
            set(meshlet_define 3)
        elseif(meshlet_variant STREQUAL "pbr_extended")
            set(meshlet_define 4)
        elseif(meshlet_variant STREQUAL "pbr_foliage")
            set(meshlet_define 5)
        else()
            set(meshlet_define 6)
        endif()
        foreach(meshlet_velocity IN ITEMS full no_velocity)
            if(meshlet_velocity STREQUAL "full")
                set(meshlet_velocity_suffix "")
                set(meshlet_velocity_define 1)
            else()
                set(meshlet_velocity_suffix "_no_velocity")
                set(meshlet_velocity_define 0)
            endif()
            foreach(meshlet_resolved IN ITEMS plain resolved)
                if(meshlet_resolved STREQUAL "plain")
                    set(meshlet_resolved_suffix "")
                    set(meshlet_resolved_define 0)
                else()
                    set(meshlet_resolved_suffix "_resolved")
                    set(meshlet_resolved_define 1)
                endif()
                set(meshlet_output "${SHADER_OUT_DIR}/forward_${meshlet_variant}${meshlet_velocity_suffix}${meshlet_resolved_suffix}_meshlet.spv")
                gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/forward_pbr.slang" OUTPUT "${meshlet_output}"
                    DEFINES MATERIAL_VARIANT=${meshlet_define} FORWARD_OUTPUT_VELOCITY=${meshlet_velocity_define} FORWARD_RESOLVED_VSM=${meshlet_resolved_define} FORWARD_MESHLET_INDEXED=1
                    COMMENT "Compiling forward ${meshlet_variant} meshlet shader")
                set(meshshader_output "${SHADER_OUT_DIR}/forward_${meshlet_variant}${meshlet_velocity_suffix}${meshlet_resolved_suffix}_meshshader.spv")
                gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/forward_pbr.slang" OUTPUT "${meshshader_output}"
                    PROFILE glsl_460+spirv_1_4
                    DEFINES MATERIAL_VARIANT=${meshlet_define} FORWARD_OUTPUT_VELOCITY=${meshlet_velocity_define} FORWARD_RESOLVED_VSM=${meshlet_resolved_define} FORWARD_MESH_SHADER=1
                    COMMENT "Compiling forward ${meshlet_variant} mesh shader")
                # Without the displacement interpolants (FORWARD_DISPLACEMENT=0),
                # selected while no material is displaced.
                set(flat_meshshader_output "${SHADER_OUT_DIR}/forward_${meshlet_variant}${meshlet_velocity_suffix}${meshlet_resolved_suffix}_flat_meshshader.spv")
                gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/forward_pbr.slang" OUTPUT "${flat_meshshader_output}"
                    PROFILE glsl_460+spirv_1_4
                    DEFINES MATERIAL_VARIANT=${meshlet_define} FORWARD_OUTPUT_VELOCITY=${meshlet_velocity_define} FORWARD_RESOLVED_VSM=${meshlet_resolved_define} FORWARD_MESH_SHADER=1 FORWARD_DISPLACEMENT=0
                    COMMENT "Compiling forward ${meshlet_variant} mesh shader without displacement")
            endforeach()
        endforeach()
    endforeach()
    # `_nolocal` twins of the indexed resolved no-velocity programs, for the
    # Scene View lighting pass: it has no deferred local light data target,
    # so these light every local light themselves and write colour only.
    foreach(nolocal_stem IN ITEMS forward_pbr forward_pbr_normal forward_pbr_extended forward_pbr_foliage forward_pbr_terrain)
        if(nolocal_stem STREQUAL "forward_pbr")
            set(nolocal_define 0)
        elseif(nolocal_stem STREQUAL "forward_pbr_normal")
            set(nolocal_define 3)
        elseif(nolocal_stem STREQUAL "forward_pbr_extended")
            set(nolocal_define 4)
        elseif(nolocal_stem STREQUAL "forward_pbr_foliage")
            set(nolocal_define 5)
        else()
            set(nolocal_define 6)
        endif()
        foreach(nolocal_ddgi IN ITEMS 1 0)
            if(nolocal_ddgi)
                set(nolocal_output "${SHADER_OUT_DIR}/${nolocal_stem}_no_velocity_resolved_nolocal.spv")
            else()
                set(nolocal_output "${SHADER_OUT_DIR}/${nolocal_stem}_no_velocity_resolved_nolocal_noddgi.spv")
            endif()
            gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/forward_pbr.slang" OUTPUT "${nolocal_output}"
                DEFINES MATERIAL_VARIANT=${nolocal_define} FORWARD_OUTPUT_VELOCITY=0 FORWARD_RESOLVED_VSM=1
                        FORWARD_DDGI=${nolocal_ddgi} FORWARD_DEFERRED_LOCAL=0
                COMMENT "Compiling colour-only resolved forward PBR shader ${nolocal_stem}")
        endforeach()
    endforeach()
    # Lighting-pass variants without the DDGI probe lookup (_noddgi). The
    # lighting pass reads the depth prepass (resolved VSM) and writes no
    # velocity, so only those programs need them.
    foreach(noddgi_class IN ITEMS basic normal extended foliage terrain)
        if(noddgi_class STREQUAL "basic")
            set(noddgi_define 0)
            set(noddgi_stem forward_pbr)
        elseif(noddgi_class STREQUAL "normal")
            set(noddgi_define 3)
            set(noddgi_stem forward_pbr_normal)
        elseif(noddgi_class STREQUAL "extended")
            set(noddgi_define 4)
            set(noddgi_stem forward_pbr_extended)
        elseif(noddgi_class STREQUAL "foliage")
            set(noddgi_define 5)
            set(noddgi_stem forward_pbr_foliage)
        else()
            set(noddgi_define 6)
            set(noddgi_stem forward_pbr_terrain)
        endif()
        foreach(noddgi_meshlet IN ITEMS 0 1)
            if(noddgi_meshlet)
                set(noddgi_output "${SHADER_OUT_DIR}/${noddgi_stem}_no_velocity_resolved_noddgi_meshlet.spv")
            else()
                set(noddgi_output "${SHADER_OUT_DIR}/${noddgi_stem}_no_velocity_resolved_noddgi.spv")
            endif()
            gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/forward_pbr.slang" OUTPUT "${noddgi_output}"
                DEFINES MATERIAL_VARIANT=${noddgi_define} FORWARD_OUTPUT_VELOCITY=0 FORWARD_RESOLVED_VSM=1
                        FORWARD_MESHLET_INDEXED=${noddgi_meshlet} FORWARD_DDGI=0
                COMMENT "Compiling forward PBR ${noddgi_class} shader without DDGI")
        endforeach()
        set(noddgi_meshshader_output "${SHADER_OUT_DIR}/${noddgi_stem}_no_velocity_resolved_noddgi_meshshader.spv")
        gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/forward_pbr.slang" OUTPUT "${noddgi_meshshader_output}"
            PROFILE glsl_460+spirv_1_4
            DEFINES MATERIAL_VARIANT=${noddgi_define} FORWARD_OUTPUT_VELOCITY=0 FORWARD_RESOLVED_VSM=1
                    FORWARD_MESH_SHADER=1 FORWARD_DDGI=0
            COMMENT "Compiling forward PBR ${noddgi_class} mesh shader without DDGI")
        set(noddgi_flat_meshshader_output "${SHADER_OUT_DIR}/${noddgi_stem}_no_velocity_resolved_noddgi_flat_meshshader.spv")
        gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/forward_pbr.slang" OUTPUT "${noddgi_flat_meshshader_output}"
            PROFILE glsl_460+spirv_1_4
            DEFINES MATERIAL_VARIANT=${noddgi_define} FORWARD_OUTPUT_VELOCITY=0 FORWARD_RESOLVED_VSM=1
                    FORWARD_MESH_SHADER=1 FORWARD_DDGI=0 FORWARD_DISPLACEMENT=0
            COMMENT "Compiling forward PBR ${noddgi_class} mesh shader without DDGI and displacement")
        # `_deferred` twins of the four lighting-pass mesh-shader programs,
        # used while the deferred compute pass adds the local lights: they
        # compile out the local light walk (FORWARD_LOCAL_LIGHT_LOOP=0).
        foreach(deferred_ddgi IN ITEMS 1 0)
            foreach(deferred_displacement IN ITEMS 1 0)
                set(deferred_name "${noddgi_stem}_no_velocity_resolved")
                if(NOT deferred_ddgi)
                    string(APPEND deferred_name "_noddgi")
                endif()
                string(APPEND deferred_name "_deferred")
                if(NOT deferred_displacement)
                    string(APPEND deferred_name "_flat")
                endif()
                gameengine_compile_shader(SOURCE "${ENGINE_SHADER_SOURCE_DIR}/Forward/forward_pbr.slang"
                    OUTPUT "${SHADER_OUT_DIR}/${deferred_name}_meshshader.spv"
                    PROFILE glsl_460+spirv_1_4
                    DEFINES MATERIAL_VARIANT=${noddgi_define} FORWARD_OUTPUT_VELOCITY=0 FORWARD_RESOLVED_VSM=1
                            FORWARD_MESH_SHADER=1 FORWARD_DDGI=${deferred_ddgi}
                            FORWARD_DISPLACEMENT=${deferred_displacement} FORWARD_LOCAL_LIGHT_LOOP=0
                    COMMENT "Compiling forward PBR ${noddgi_class} mesh shader without local lights")
            endforeach()
        endforeach()
    endforeach()
    add_custom_target(EngineShaders DEPENDS ${shader_outputs})
    set(GAMEENGINE_SHADER_OUTPUT_DIR "${SHADER_OUT_DIR}" PARENT_SCOPE)
endfunction()
