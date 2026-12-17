#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include "cuda.h"

typedef CUresult (*pcuInit)(unsigned int flags);
typedef CUresult (*pcuDeviceGet)(CUdevice *device, int ordinal);
typedef CUresult (*pcuDeviceGetName)(char *name, int len, CUdevice dev);
typedef CUresult (*pcuDeviceComputeCapability)(int *major, int *minor, CUdevice dev);
typedef CUresult (*pcuDeviceGetUuid)(CUuuid *uuid, CUdevice dev);
typedef CUresult (*pcuGetExportTable)(const void** table, const CUuuid *id);
typedef CUresult (*pcuCtxCreate_v2)(CUcontext *pctx, unsigned int flags, CUdevice dev);

pcuInit cuInit;
pcuDeviceGet cuDeviceGet;
pcuDeviceGetName cuDeviceGetName;
pcuDeviceComputeCapability cuDeviceComputeCapability;
pcuDeviceGetUuid cuDeviceGetUuid;
pcuGetExportTable cuGetExportTable;
pcuCtxCreate_v2 cuCtxCreate_v2;

static const struct
{
    int size;
    cuuint32_t addrList[100]; // Should not overflow
} *addrTable = NULL;

// CUDA Relay UUID's
static const CUuuid UUID_Relay1                     = {{0x6B, 0xD5, 0xFB, 0x6C, 0x5B, 0xF4, 0xE7, 0x4A,
                                                        0x89, 0x87, 0xD9, 0x39, 0x12, 0xFD, 0x9D, 0xF9}};
                                                    // {6bd5fb6c-5bf4-e74a-8987-d93912fd9df9}
static const CUuuid UUID_Relay2                     = {{0xA0, 0x94, 0x79, 0x8C, 0x2E, 0x74, 0x2E, 0x74,
                                                        0x93, 0xF2, 0x08, 0x00, 0x20, 0x0C, 0x0A, 0x66}};
                                                    // {a094798c-2e74-2e74-93f2-0800200c0a66}
static const CUuuid UUID_Relay3                     = {{0x42, 0xD8, 0x5A, 0x81, 0x23, 0xF6, 0xCB, 0x47,
                                                        0x82, 0x98, 0xF6, 0xE7, 0x8A, 0x3A, 0xEC, 0xDC}};
                                                    // {42d85a81-23f6-cb47-8298-f6e78a3aecdc}
static const CUuuid UUID_ContextStorage             = {{0xC6, 0x93, 0x33, 0x6E, 0x11, 0x21, 0xDF, 0x11,
                                                        0xA8, 0xC3, 0x68, 0xF3, 0x55, 0xD8, 0x95, 0x93}};
                                                    // {c693336e-1121-df11-a8c3-68f355d89593}
static const CUuuid UUID_Relay5                     = {{0x0C, 0xA5, 0x0B, 0x8C, 0x10, 0x04, 0x92, 0x9A,
                                                        0x89, 0xA7, 0xD0, 0xDF, 0x10, 0xE7, 0x72, 0x86}};
                                                    // {0ca50b8c-1004-929a-89a7-f0ff10e77286}

static char* cuda_print_uuid(const CUuuid *id, char *buffer, int size)
{
    snprintf(buffer, size, "{%02x%02x%02x%02x-%02x%02x-%02x%02x-"\
                           "%02x%02x-%02x%02x%02x%02x%02x%02x}",
        id->bytes[0] & 0xFF, id->bytes[1] & 0xFF, id->bytes[2] & 0xFF, id->bytes[3] & 0xFF,
        id->bytes[4] & 0xFF, id->bytes[5] & 0xFF, id->bytes[6] & 0xFF, id->bytes[7] & 0xFF,
        id->bytes[8] & 0xFF, id->bytes[9] & 0xFF, id->bytes[10] & 0xFF, id->bytes[11] & 0xFF,
        id->bytes[12] & 0xFF, id->bytes[13] & 0xFF, id->bytes[14] & 0xFF, id->bytes[15] & 0xFF);
    return buffer;
}

int main() {
    CUresult ret;
    CUdevice dev;
    CUuuid uuid;
    CUcontext pctx;
    unsigned int flags = 0;
    char name[100];
    char buffer[128];
    int major = 0;
    int minor = 0;

    HMODULE hCuda = LoadLibraryA("nvcuda.dll");
    if (!hCuda)
    {
        printf("Failed to load nvcuda.dll\n");
        return 1;
    }

    #define LOAD_FUNCPTR(name) if ((*(void **)(&(name)) = (void *)GetProcAddress(hCuda, #name)) == NULL) { printf("Failed to get symbol: %s\n", #name); exit(1); }

    LOAD_FUNCPTR(cuInit);
    LOAD_FUNCPTR(cuDeviceGet);
    LOAD_FUNCPTR(cuDeviceGetName);
    LOAD_FUNCPTR(cuDeviceComputeCapability);
    LOAD_FUNCPTR(cuDeviceGetUuid);
    LOAD_FUNCPTR(cuGetExportTable);
    LOAD_FUNCPTR(cuCtxCreate_v2);

    #undef LOAD_FUNCPTR

    (ret = cuInit(0)) == CUDA_SUCCESS
    ? printf("cuInit success!\n")
    : (printf("cuInit returned error: %d\n", ret), exit(1));

    (ret = cuDeviceGet(&dev, 0)) == CUDA_SUCCESS // Only run on first device for now
    ? printf("cuDeviceGet found device: %d\n", dev)
    : (printf("cuDeviceGet returned error: %d\n", ret), exit(1));

    (ret = cuDeviceGetName(&name[0], sizeof(name), dev)) == CUDA_SUCCESS
    ? printf("Running tests on :\n==============================\n%s\n", name)
    : (printf("cuDeviceGetName returned error: %d\n", ret), exit(1));

    (ret = cuDeviceComputeCapability(&major, &minor, dev)) == CUDA_SUCCESS
    ? printf("SM version: %d.%d\n==============================\n", major, minor)
    : (printf("cuDeviceComputeCapability returned error: %d\n", ret), exit(1));

    (ret = cuDeviceGetUuid(&uuid, dev)) == CUDA_SUCCESS
    ? printf("Device %d UUID: %s\n", dev, cuda_print_uuid(&uuid, buffer, sizeof(buffer)))
    : (printf("cuDeviceGetLuid returned error: %d\n", ret), exit(1));

    (ret = cuGetExportTable((const void **)&addrTable, &UUID_Relay1)) != CUDA_SUCCESS || !addrTable
    ? printf("Failed to retrieve UUID_Relay1: %d\n", ret)
    : printf("UUID_Relay1 size: %d\n", addrTable->size);
    addrTable = NULL;

    (ret = cuGetExportTable((const void **)&addrTable, &UUID_Relay2)) != CUDA_SUCCESS || !addrTable
    ? printf("Failed to retrieve UUID_Relay2: %d\n", ret)
    : printf("UUID_Relay2 size: %d\n", addrTable->size);
    addrTable = NULL;

    (ret = cuGetExportTable((const void **)&addrTable, &UUID_Relay3)) != CUDA_SUCCESS || !addrTable
    ? printf("Failed to retrieve UUID_Relay3: %d\n", ret)
    : printf("UUID_Relay3 size: %d\n", addrTable->size);
    addrTable = NULL;

    (ret = cuGetExportTable((const void **)&addrTable, &UUID_ContextStorage)) != CUDA_SUCCESS || !addrTable
    ? printf("Failed to retrieve UUID_ContextStorage: %d\n", ret)
    : printf("UUID_ContextStorage success\n");
    addrTable = NULL;

    (ret = cuGetExportTable((const void **)&addrTable, &UUID_Relay5)) != CUDA_SUCCESS || !addrTable
    ? printf("Failed to retrieve UUID_Relay5: %d\n", ret)
    : printf("UUID_Relay5 size: %d\n", addrTable->size);
    addrTable = NULL;

    (ret = cuCtxCreate_v2(&pctx, flags, dev)) == CUDA_SUCCESS
    ? printf("CUcontext (%p) created successfully on dev: %d\n", pctx, dev)
    : printf("Context creation error: %d\n", ret);

    return 0;
}
