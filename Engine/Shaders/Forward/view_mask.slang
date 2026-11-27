// Screen-space view mask for the depth prepass (ForwardPass::drawViewMask).
// Pixels of a view that are never displayed (the main view under the optical
// sight's lens, the scope view outside its round lens) are first covered with
// near depth, so no geometry reaches them, then reset to far depth: every later
// pass treats them as sky and skips them.
struct ViewMaskConstants
{
    float2 centre;
    float radiusSquared;
    // 1: mask inside the circle; 0: mask outside it.
    float inside;
    float depth;
};

[[vk::push_constant]]
ConstantBuffer<ViewMaskConstants> mask;

struct ViewMaskVertexOutput
{
    float4 position : SV_Position;
};

[shader("vertex")]
ViewMaskVertexOutput vertexMain(uint vertexIndex : SV_VertexID)
{
    ViewMaskVertexOutput output;
    const float2 position = float2((vertexIndex << 1) & 2, vertexIndex & 2);
    output.position = float4(position * 2.0 - 1.0, mask.depth, 1.0);
    return output;
}

[shader("fragment")]
void fragmentMain(ViewMaskVertexOutput input)
{
    const float2 offset = input.position.xy - mask.centre;
    const bool insideCircle = dot(offset, offset) < mask.radiusSquared;
    if (insideCircle != (mask.inside > 0.5))
        discard;
}
