// review2: link stubs so moe-ffn-decode.cu (host-only) links without the HIP runtime; compiled with plain g++ (no hip headers)
extern "C" {
char __hip_fatbin_756ec05f3be946f3[1];
void * __hipRegisterFatBinary(const void *) { return nullptr; }
void __hipUnregisterFatBinary(void *) {}
void __hipRegisterFunction(void **, const void *, char *, const char *, unsigned, void *, void *, void *, void *, int *) {}
const char * hipGetErrorString(int) { return "stub"; }
int hipGetLastError() { return 0; }
int hipLaunchKernel(...) { return 0; }
int hipMalloc(void **, unsigned long) { return 0; }
int hipMemset(void *, int, unsigned long) { return 0; }
int hipOccupancyMaxActiveBlocksPerMultiprocessor(...) { return 0; }
int __hipPopCallConfiguration(...) { return 0; }
unsigned __hipPushCallConfiguration(...) { return 0; }
int hipStreamCreateWithFlags(...) { return 0; }
}
