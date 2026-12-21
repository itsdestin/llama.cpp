// The q8_1 quantization arithmetic, shared by quantize_q8_1.comp and the shaders that write q8_1 themselves
// (rms_norm.comp). WHY shared: a fused producer must give the same bytes as the separate pass. Written twice, the
// two compile to slightly different division/rounding sequences and a few near-tie values rounded differently.
void q8_1_scale(const float amax, out float d, out float d_inv) {
    d = amax / 127.0;
    d_inv = d != 0.0 ? 1.0 / d : 0.0;
}
float q8_1_quant(const float v, const float d_inv) {
    return round(v * d_inv);
}
vec4 q8_1_quant(const vec4 v, const float d_inv) {
    return round(v * d_inv);
}
