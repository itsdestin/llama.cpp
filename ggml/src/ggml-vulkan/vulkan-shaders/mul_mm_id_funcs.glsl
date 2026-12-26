#ifdef MUL_MAT_ID
uint _ne1;
#ifdef MMQ_REG_B
u16vec2 row_ids[BN];

void load_row_ids(uint row_begin) {
    [[unroll]] for (uint i = 0; i < BN; i++) {
        row_ids[i] = u16vec2(0);
        if (i < _ne1) {
            const uint packed_row_id = data_row_map[p.row_ids_offset + row_begin + i];
            row_ids[i] = u16vec2(packed_row_id & 0xffffu, packed_row_id >> 16);
        }
    }
}
#else
shared u16vec2 row_ids[BN];

void load_row_ids(uint row_begin) {
    for (uint i = gl_LocalInvocationIndex; i < _ne1; i += BLOCK_SIZE) {
        const uint packed_row_id = data_row_map[p.row_ids_offset + row_begin + i];
        row_ids[i] = u16vec2(packed_row_id & 0xffffu, packed_row_id >> 16);
    }
    barrier();
}
#endif
#endif // MUL_MAT_ID
