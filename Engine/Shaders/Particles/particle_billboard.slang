import Particles.ParticleTypes;
import Particles.SimulationMath;

#ifndef PARTICLE_OUTPUT_VELOCITY
#define PARTICLE_OUTPUT_VELOCITY 1
#endif

// Flipbook particles: every billboard plays an atlas of pre-rendered frames
// (fire and smoke, already lit and with their own alpha) over its life,
// cross-fading between neighbouring frames. Per particle: a mirror and a
// slight tilt so no two clouds look alike; it fades out close to the camera
// instead of filling the screen. Hot (orange) parts of the frames glow
// beyond 1.0 so they bloom.

[[vk::binding(0, 0)]] StructuredBuffer<Particle> particles;
[[vk::binding(2, 0)]] StructuredBuffer<uint> activeIndices;
[[vk::binding(1, 0)]] ConstantBuffer<ParticleFrameData> frame;
[[vk::binding(5, 0)]] Sampler2D flipbookAtlas;

struct ParticleVertexInput
{
    [[vk::location(0)]] float2 position : POSITION;
    [[vk::location(1)]] float2 uv : TEXCOORD0;
};

struct ParticleVertexOutput
{
    float4 position : SV_Position;
    // Billboard corner in [-1, 1].
    [[vk::location(0)]] float2 corner;
    [[vk::location(1)]] float4 color;
    // x: mirror (+1 / -1), y: unused, z: its age (0..1), w: near-camera fade.
    [[vk::location(2)]] float4 variation;
    [[vk::location(3)]] float2 screenCorner;
#if PARTICLE_OUTPUT_VELOCITY
    [[vk::location(4)]] noperspective float2 currentNdc;
    [[vk::location(5)]] float4 previousClip;
#endif
    // First and last frame this particle plays.
    [[vk::location(6)]] nointerpolation float2 frames;
};

[shader("vertex")]
ParticleVertexOutput vertexMain(ParticleVertexInput input, uint instanceIndex : SV_InstanceID)
{
    const uint id = activeIndices[instanceIndex];
    Particle particle = particles[id];
    // The clouds of an atlas cell fill ~45% of it: scale the quad so `size` is about the cloud's radius.
    const float extent = particle.velocitySize.w * 2.2;
    const float lifetime = max(particle.spawnData.z, 0.001);
    const float age = saturate(1.0 - particle.positionLife.w / lifetime);
    const float elapsed = lifetime - particle.positionLife.w;

    // A fixed tilt per particle (the plumes of the atlas rise upwards: no spinning)
    // and a random mirror.
    uint state = id * 747796405u + 2891336453u;
    const float angle = (particleRandom(state) - 0.5) * 0.4;
    const float mirror = particleRandom(state) < 0.5 ? -1.0 : 1.0;
    const float c = cos(angle);
    const float s = sin(angle);
    const float2 rotated = float2(input.position.x * c - input.position.y * s,
                                  input.position.x * s + input.position.y * c);

    float3 world = particle.positionLife.xyz + (frame.cameraRight * rotated.x + frame.cameraUp * rotated.y) * extent;

    ParticleVertexOutput output;
    output.position = mul(float4(world, 1.0), frame.viewProjection);
    output.corner = float2(input.position.x * mirror, input.position.y);
    output.screenCorner = rotated;
    output.color = particle.color;
    // Particles at the camera would cover the screen: fade them over the
    // first metre or so (plus their own size).
    const float centreDepth = mul(float4(particle.positionLife.xyz, 1.0), frame.viewProjection).w;
    const float nearFade = saturate((centreDepth - extent * 0.5 - 0.15) / (0.8 + extent));
    output.variation = float4(mirror, 0.0, age, nearFade);
    output.frames = particle.flipbookRange.xy;
#if PARTICLE_OUTPUT_VELOCITY
    // Simulation advances position by velocity * deltaTime before rendering.
    // Reconstruct the prior billboard using the previous camera basis too.
    float3 previousWorld = particle.positionLife.xyz - particle.velocitySize.xyz * frame.deltaTime +
        (frame.previousCameraRight * rotated.x + frame.previousCameraUp * rotated.y) * extent;
    output.currentNdc = output.position.xy / output.position.w;
    output.previousClip = mul(float4(previousWorld, 1.0), frame.previousViewProjection);
#endif
    return output;
}

struct ParticleFragmentInput
{
    [[vk::location(0)]] float2 corner;
    [[vk::location(1)]] float4 color;
    [[vk::location(2)]] float4 variation;
    [[vk::location(3)]] float2 screenCorner;
#if PARTICLE_OUTPUT_VELOCITY
    [[vk::location(4)]] noperspective float2 currentNdc;
    [[vk::location(5)]] float4 previousClip;
#endif
    [[vk::location(6)]] nointerpolation float2 frames;
};

struct ParticleFragmentOutput
{
    [[vk::location(0)]] float4 color : SV_Target;
#if PARTICLE_OUTPUT_VELOCITY
    [[vk::location(1)]] float2 velocity : SV_Target1;
#endif
};

// The atlas cell of a frame: uv inside the quad (0..1, y down) mapped to the atlas, inset by a
// texel-ish margin so neighbouring cells do not bleed in.
float4 sampleFrame(float frameIndex, float2 uv)
{
    const float columns = frame.flipbookGrid.x;
    const float rows = frame.flipbookGrid.y;
    const float row = floor(frameIndex / columns);
    const float column = frameIndex - row * columns;
    const float2 inset = float2(0.004, 0.004);
    const float2 cellUv = clamp(uv, inset, 1.0 - inset);
    const float2 atlasUv = (float2(column, row) + cellUv) / float2(columns, rows);
    return flipbookAtlas.Sample(atlasUv);
}

[shader("fragment")]
ParticleFragmentOutput fragmentMain(ParticleFragmentInput input)
{
    const float age = input.variation.z;
    const float2 uv = float2(input.corner.x * 0.5 + 0.5, 0.5 - input.corner.y * 0.5);

    float4 texel;
    float heat = 0.0;
    if (frame.flipbookStyle.w > 0.5)
    {
        // Frame over the particle's life, cross-faded with the next one.
        const float firstFrame = input.frames.x;
        const float lastFrame = max(input.frames.x, input.frames.y);
        const float position = lerp(firstFrame, lastFrame, saturate(age));
        const float current = floor(position);
        const float next = min(current + 1.0, lastFrame);
        const float blend = position - current;
        const float4 a = sampleFrame(current, uv);
        const float4 b = sampleFrame(next, uv);
        // Colour weighted by alpha: no dark fringes while a frame fades into the next.
        const float alpha = lerp(a.a, b.a, blend);
        const float3 colour = (lerp(a.rgb * a.a, b.rgb * b.a, blend)) / max(alpha, 1.0e-4);
        texel = float4(colour, alpha);
        // Fire is orange: red well above blue.
        heat = saturate((texel.r - texel.b) * 1.6) * saturate(texel.r * 1.2);
    }
    else
    {
        // No atlas: a soft round puff.
        const float radius2 = dot(input.corner, input.corner);
        const float soft = saturate(1.0 - radius2);
        texel = float4(0.55, 0.55, 0.55, soft * soft);
    }

    float3 colour = texel.rgb * input.color.rgb * frame.flipbookStyle.x;
    // The frames are lit; the sky ambient only tints them a little (smoke, not fire).
    const float ambientLuma = dot(frame.ambientTime.rgb, float3(0.333, 0.333, 0.333));
    colour *= lerp(1.0, saturate(0.45 + ambientLuma * 3.0), frame.flipbookStyle.z * (1.0 - heat));
    // Hot parts glow beyond 1.0 (HDR) and fade with the particle.
    colour *= 1.0 + heat * frame.flipbookStyle.y * (1.0 - age * 0.6);
    const float alpha = texel.a * input.color.a * input.variation.w;

    ParticleFragmentOutput output;
    output.color = float4(colour, alpha);
#if PARTICLE_OUTPUT_VELOCITY
    output.velocity = (input.currentNdc - input.previousClip.xy / input.previousClip.w) * 0.5;
#endif
    return output;
}
