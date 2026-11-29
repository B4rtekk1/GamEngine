struct Particle
{
    float4 positionLife;
    float4 velocitySize;
    float4 color;
    float4 spawnData;
    float4 flipbookRange;    // first frame, last frame, unused, unused
};

struct ParticleFrameData
{
    float4x4 viewProjection;
    float4x4 previousViewProjection;
    float3 cameraRight;
    float3 cameraUp;
    float3 previousCameraRight;
    float3 previousCameraUp;
    float deltaTime;
    float3 padding;
    // Lighting of the (unlit until now) billboards: they shade as soft
    // volumes of their colour, which is an albedo.
    float4 toSunIntensity;   // xyz: towards the sun, w: intensity (0: no sun)
    float4 sunColor;
    float4 ambientTime;      // rgb: sky/ambient irradiance, w: seconds (noise drift)
    float4 cameraForward;
    float4 flipbookGrid;     // columns, rows, first frame, last frame
    float4 flipbookStyle;    // brightness, emission, ambient influence, 1 when an atlas is bound
};
