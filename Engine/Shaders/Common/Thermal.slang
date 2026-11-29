// Thermal vision (Engine::ThermalVisionSettings).
//
// While frame.thermalParams.x is set the scene passes write apparent
// temperature instead of light: every HDR channel holds degrees Celsius plus
// ThermalEncodeOffset (positive, so the temporal filters never see negative
// values). PostProcess/aces_tonemap.slang maps the range to a palette.
//
// Apparent temperature follows a simple long-wave IR model: a surface emits
// at its own temperature with an emissivity close to 1 for dielectrics and
// far lower for bare metal, and reflects the rest from the environment (a
// cold sky above, the ground below). Its own temperature is the ambient air,
// raised by absorbed sunlight and by its own emission, lowered by wetness,
// or set outright by a ThermalSignatureComponent on its entity.
import Common.SceneData;

static const float ThermalEncodeOffset = 50.0;

bool thermalActive(RendererFrameData frame)
{
    return frame.thermalParams.x > 0.5;
}

float3 thermalEncode(float celsius)
{
    return max(celsius + ThermalEncodeOffset, 0.0).xxx;
}

// Apparent temperature of the environment seen in `direction`: the clear sky
// is far colder than the air near the horizon; the ground sits at ambient.
float thermalEnvironmentTemperature(RendererFrameData frame, float3 direction)
{
    const float ambient = frame.thermalParams.y;
    if (direction.y <= 0.0)
        return ambient;
    return lerp(ambient - 4.0, frame.thermalParams.z, sqrt(saturate(direction.y)));
}

// 1 while the sun is well above the horizon, 0 at night.
float thermalSunUp(RendererFrameData frame)
{
    const float3 toSun = normalize(-frame.lightDirectionIntensity.xyz);
    return frame.lightDirectionIntensity.w > 0.0 ? saturate(toSun.y * 4.0) : 0.0;
}

// ThermalSignatureComponent::encoded(): Kelvin plus 1000 * (weight * 1000).
bool thermalDecodeSignature(float encoded, out float celsius, out float weight)
{
    celsius = 0.0;
    weight = 0.0;
    if (encoded <= 0.0)
        return false;
    const float thousands = floor(encoded / 1000.0);
    celsius = encoded - thousands * 1000.0 - 273.15;
    weight = saturate(thousands / 1000.0);
    return weight > 0.0;
}

struct ThermalSurface
{
    float3 albedo;
    float metallic;
    float roughness;
    float3 normal;
    float3 viewDirection;
    // Sun cosine times its shadowing (0 in shadow or at night).
    float sunExposure;
    // Linear emitted radiance (lamps, glowing metal, fire).
    float3 emission;
    // 0 dry to 1 soaked.
    float wetness;
    // Added to the surface's own temperature (vegetation transpires).
    float offset;
    // Per-instance ThermalSignatureComponent value (0: none).
    float signature;
};

float thermalLuminance(float3 color)
{
    return dot(color, float3(0.2126, 0.7152, 0.0722));
}

float thermalSurfaceTemperature(RendererFrameData frame, ThermalSurface surface)
{
    const float ambient = frame.thermalParams.y;
    const float solarGain = frame.thermalParams.w;
    const float emissiveGain = frame.thermalParams2.x;
    // Dark surfaces absorb more of the sun and heat up further.
    const float absorptance = 1.0 - 0.75 * saturate(thermalLuminance(surface.albedo));
    float temperature = ambient + solarGain * thermalSunUp(frame) * saturate(surface.sunExposure) * absorptance;
    // Evaporation keeps wet surfaces below the air temperature.
    temperature -= 3.0 * saturate(surface.wetness);
    temperature += surface.offset;
    // Emitters are hot: compress their radiance so a lamp reads as warm and
    // a fire or a glowing impact as hot, without unbounded values.
    const float emitted = thermalLuminance(max(surface.emission, 0.0));
    temperature += emissiveGain * saturate(log2(1.0 + emitted) * 0.25);
    float signatureCelsius;
    float signatureWeight;
    if (thermalDecodeSignature(surface.signature, signatureCelsius, signatureWeight))
        temperature = lerp(temperature, signatureCelsius, signatureWeight);

    // Long-wave emissivity: ~0.95 for paint, wood, skin, soil and concrete;
    // bare metal reflects most of its surroundings, polished metal nearly all.
    const float metalEmissivity = lerp(0.05, 0.4, saturate(surface.roughness));
    float emissivity = lerp(0.95, metalEmissivity, saturate(surface.metallic));
    // Every material reflects more at grazing angles.
    const float cosine = saturate(dot(surface.normal, surface.viewDirection));
    emissivity *= 1.0 - 0.45 * pow(1.0 - cosine, 5.0);
    const float reflected =
        thermalEnvironmentTemperature(frame, reflect(-surface.viewDirection, surface.normal));
    return lerp(reflected, temperature, emissivity);
}

// Open water: close to its own temperature seen from above, a mirror of the
// environment at grazing angles.
float thermalWaterTemperature(RendererFrameData frame, float3 normal, float3 viewDirection)
{
    const float cosine = saturate(dot(normal, viewDirection));
    const float emissivity = 0.98 * (1.0 - 0.75 * pow(1.0 - cosine, 5.0));
    const float reflected = thermalEnvironmentTemperature(frame, reflect(-viewDirection, normal));
    return lerp(reflected, frame.thermalParams2.y, emissivity);
}
