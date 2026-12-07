// clang --target=bpf -mcpu=v3 -O2 -fPIC -fno-builtin -c chain.c -o chain.o
typedef struct { const unsigned char *addr; unsigned long len; } SolBytes;
extern unsigned long sol_keccak256(const SolBytes *vals, unsigned long len, unsigned char *out);

/* Winternitz-style: walk each of 26 chains from the signature value to the end. */
int wots_recover(const unsigned char sig[26][32], const unsigned char *steps, unsigned char out[26][32]) {
    for (int c = 0; c < 26; c++) {
        unsigned char h[32];
        for (int k = 0; k < 32; k++) h[k] = sig[c][k];
        for (int s = steps[c]; s < 255; s++) {
            SolBytes v[1] = {{h, 32}};
            sol_keccak256(v, 1, h);
        }
        for (int k = 0; k < 32; k++) out[c][k] = h[k];
    }
    return 0;
}

/* Batch of Merkle proofs: the false positive to avoid. */
int merkle_batch(const unsigned char (*leaves)[32], const unsigned char (*proofs)[8][32], int n,
                 unsigned char (*roots)[32]) {
    for (int p = 0; p < n; p++) {
        unsigned char h[32];
        for (int k = 0; k < 32; k++) h[k] = leaves[p][k];
        for (int i = 0; i < 8; i++) {
            SolBytes v[2] = {{h, 32}, {proofs[p][i], 32}};
            sol_keccak256(v, 2, h);
        }
        for (int k = 0; k < 32; k++) roots[p][k] = h[k];
    }
    return 0;
}
