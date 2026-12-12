/*
 * Copyright (C) 2026 Sveinar Søpler
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301, USA
 */

#define COBJMACROS

#include "config.h"

#ifdef HAVE_PTHREAD_H
#include <pthread.h>
#endif

#include "wine/debug.h"
#include "cuda.h"
#include "nvcuda.h"
#include "nvcuda_d3d.h"
#include "d3d9.h"
#include "d3d11.h"
#include "dxgi.h"
#include "function_mappings.h"

WINE_DEFAULT_DEBUG_CHANNEL(nvcuda);

/*
 * Direct3D emulated functions
 */

/*
 * Direct3D 9
 */

CUresult WINAPI wine_cuD3D9CtxCreate(CUcontext *pCtx, CUdevice_v1 *pCudaDevice, unsigned int Flags, IDirect3DDevice9 *pD3DDevice)
{
    CUresult ret;
    CUdevice dev;

    FIXME("(%p, %p, %u, %p) - semi-stub\n", pCtx, pCudaDevice, Flags, pD3DDevice);

    ret = wine_cuDeviceGet(&dev, 0);
    if (ret) return ret;

    ret = wine_cuCtxCreate(pCtx, Flags, dev);
    if (ret) return ret;

    if (pCudaDevice)
        *pCudaDevice = dev;

    return CUDA_SUCCESS;
}

CUresult WINAPI wine_cuD3D9CtxCreate_v2(CUcontext *pCtx, CUdevice_v1 *pCudaDevice, unsigned int Flags, IDirect3DDevice9 *pD3DDevice)
{
    CUresult ret;
    CUdevice dev;

    FIXME("(%p, %p, %u, %p) - semi-stub\n", pCtx, pCudaDevice, Flags, pD3DDevice);

    ret = wine_cuDeviceGet(&dev, 0);
    if (ret) return ret;

    ret = wine_cuCtxCreate(pCtx, Flags, dev);
    if (ret) return ret;

    if (pCudaDevice)
        *pCudaDevice = dev;

    return CUDA_SUCCESS;
}

CUresult WINAPI wine_cuD3D9GetDevice(CUdevice_v1 *pCudaDevice, const char *pszAdapterName)
{
    FIXME("(%p, %s) - semi-stub\n", pCudaDevice, pszAdapterName);
    return wine_cuDeviceGet(pCudaDevice, 0);
}

CUresult WINAPI wine_cuD3D9GetDevices(unsigned int *pCudaDeviceCount, CUdevice_v1 *pCudaDevices, unsigned int cudaDeviceCount, IDirect3DDevice9 *pD3D9Device, CUd3d9DeviceList deviceList)
{
    ERR("(%p, %p, %u, %p, %u) - Not supported.\n", pCudaDeviceCount, pCudaDevices, cudaDeviceCount, pD3D9Device, deviceList);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuGraphicsD3D9RegisterResource(CUgraphicsResource *pCudaResource, IDirect3DResource9 *pD3DResource, unsigned int Flags)
{
    FIXME("(%p, %p, %u) - semi-stub\n", pCudaResource, pD3DResource, Flags);
    /* Not able to handle spesific flags at this time */
    if(Flags > 0)
      return CUDA_ERROR_INVALID_VALUE;

    /* pD3DResource is unknown at this time and cannot be "registered" */
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9CtxCreateOnDevice(CUcontext *pCtx, unsigned int flags, IDirect3DDevice9 *pD3DDevice, CUdevice_v1 cudaDevice)
{
    ERR("(%p, %u, %p, %d) - Not supported.\n", pCtx, flags, pD3DDevice, cudaDevice);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9GetDirect3DDevice(IDirect3DDevice9 **ppD3DDevice)
{
    ERR("(%p) - Not supported.\n", ppD3DDevice);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9RegisterResource(IDirect3DResource9 *pResource, unsigned int Flags)
{
    ERR("(%p, %u) - Not supported.\n", pResource, Flags);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9UnregisterResource(IDirect3DResource9 *pResource)
{
    ERR("(%p) - Not supported.\n", pResource);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9MapResources(unsigned int count, IDirect3DResource9 **ppResource)
{
    ERR("(%u, %p) - Not supported.\n", count, ppResource);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9UnmapResources(unsigned int count, IDirect3DResource9 **ppResource)
{
    ERR("(%u, %p) - Not supported.\n", count, ppResource);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9ResourceSetMapFlags(IDirect3DResource9 *pResource, unsigned int Flags)
{
    ERR("(%p, %u) - Not supported.\n", pResource, Flags);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9ResourceGetSurfaceDimensions(unsigned int *pWidth, unsigned int *pHeight, unsigned int *pDepth, IDirect3DResource9 *pResource, unsigned int Face, unsigned int Level)
{
    ERR("(%p, %p, %p, %p, %u, %u) - Not supported.\n", pWidth, pHeight, pDepth, pResource, Face, Level);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9ResourceGetSurfaceDimensions_v2(size_t *pWidth, size_t *pHeight, size_t *pDepth, IDirect3DResource9 *pResource, unsigned int Face, unsigned int Level)
{
    ERR("(%p, %p, %p, %p, %u, %u) - Not supported.\n", pWidth, pHeight, pDepth, pResource, Face, Level);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9ResourceGetMappedArray(CUarray *pArray, IDirect3DResource9 *pResource, unsigned int Face, unsigned int Level)
{
    ERR("(%p, %p, %u, %u) - Not supported.\n", pArray, pResource, Face, Level);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9ResourceGetMappedPointer(CUdeviceptr_v1 *pDevPtr, IDirect3DResource9 *pResource, unsigned int Face, unsigned int Level)
{
    ERR("(%p, %p, %u, %u) - Not supported.\n", pDevPtr, pResource, Face, Level);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9ResourceGetMappedPointer_v2(CUdeviceptr_v2 *pDevPtr, IDirect3DResource9 *pResource, unsigned int Face, unsigned int Level)
{
    ERR("(%p, %p, %u, %u) - Not supported.\n", pDevPtr, pResource, Face, Level);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9ResourceGetMappedSize(unsigned int *pSize, IDirect3DResource9 *pResource, unsigned int Face, unsigned int Level)
{
    ERR("(%p, %p, %u, %u) - Not supported.\n", pSize, pResource, Face, Level);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9ResourceGetMappedSize_v2(size_t *pSize, IDirect3DResource9 *pResource, unsigned int Face, unsigned int Level)
{
    ERR("(%p, %p, %u, %u) - Not supported.\n", pSize, pResource, Face, Level);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9ResourceGetMappedPitch(unsigned int *pPitch, unsigned int *pPitchSlice, IDirect3DResource9 *pResource, unsigned int Face, unsigned int Level)
{
    ERR("(%p, %p, %p, %u, %u) - Not supported.\n", pPitch, pPitchSlice, pResource, Face, Level);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9ResourceGetMappedPitch_v2(size_t *pPitch, size_t *pPitchSlice, IDirect3DResource9 *pResource, unsigned int Face, unsigned int Level)
{
    ERR("(%p, %p, %p, %u, %u) - Not supported.\n", pPitch, pPitchSlice, pResource, Face, Level);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9Begin(IDirect3DDevice9 *pDevice)
{
    ERR("(%p) - Not supported.\n", pDevice);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9End(void)
{
    FIXME("Stub\n");
    return CUDA_SUCCESS;
}

CUresult WINAPI wine_cuD3D9RegisterVertexBuffer(IDirect3DVertexBuffer9 *pVB)
{
    ERR("(%p) - Not supported.\n", pVB);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9MapVertexBuffer(CUdeviceptr_v1 *pDevPtr, unsigned int *pSize, IDirect3DVertexBuffer9 *pVB)
{
    ERR("(%p, %p, %p) - Not supported.\n", pDevPtr, pSize, pVB);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9MapVertexBuffer_v2(CUdeviceptr_v2 *pDevPtr, size_t *pSize, IDirect3DVertexBuffer9 *pVB)
{
    ERR("(%p, %p, %p) - Not supported.\n", pDevPtr, pSize, pVB);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9UnmapVertexBuffer(IDirect3DVertexBuffer9 *pVB)
{
    ERR("(%p) - Not supported.\n", pVB);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D9UnregisterVertexBuffer(IDirect3DVertexBuffer9 *pVB)
{
    ERR("(%p) - Not supported.\n", pVB);
    return CUDA_ERROR_NOT_SUPPORTED;
}

/*
 * Direct3D 10
 */

CUresult WINAPI wine_cuD3D10GetDevice(CUdevice *pCudaDevice, IDXGIAdapter *pAdapter)
{
    DXGI_ADAPTER_DESC desc;
    CUdevice device;
    CUresult ret;
    LUID cuda_luid;
    unsigned int node_mask;
    int count, i;
    const char *errName = NULL;

    TRACE("(%p, %p)\n", pCudaDevice, pAdapter);

    if (!pCudaDevice || !pAdapter)
        return CUDA_ERROR_INVALID_VALUE;

    if (FAILED(IDXGIAdapter_GetDesc(pAdapter, &desc)))
    {
        ERR("IDXGIAdapter_GetDesc failed.\n");
        return CUDA_ERROR_INVALID_VALUE;
    }

    if ((ret = wine_cuDeviceGetCount(&count)))
    {
        pcuGetErrorName(ret, &errName);
        ERR("cuDeviceGetCount failed: %d - %s\n", ret, errName);
        return ret;
    }

    TRACE("DXGI adapter LUID: %02x%02x%02x%02x-%02x%02x%02x%02x, CUDA device count: %d\n",
                (unsigned char)((char *)&desc.AdapterLuid)[0], (unsigned char)((char *)&desc.AdapterLuid)[1], (unsigned char)((char *)&desc.AdapterLuid)[2], (unsigned char)((char *)&desc.AdapterLuid)[3],
                (unsigned char)((char *)&desc.AdapterLuid)[4], (unsigned char)((char *)&desc.AdapterLuid)[5], (unsigned char)((char *)&desc.AdapterLuid)[6], (unsigned char)((char *)&desc.AdapterLuid)[7], count);

    for (i = 0; i < count; ++i)
    {
        if ((ret = wine_cuDeviceGet(&device, i)))
        {
            pcuGetErrorName(ret, &errName);
            TRACE("cuDeviceGet failed for ordinal %d: %d - %s\n", i, ret, errName);
            continue;
        }

        if ((ret = wine_cuDeviceGetLuid((char *)&cuda_luid, &node_mask, device)))
        {
            pcuGetErrorName(ret, &errName);
            TRACE("cuDeviceGetLuid failed for ordinal %d: %d - %s\n", i, ret, errName);
            continue;
        }

        if (memcmp(&desc.AdapterLuid, &cuda_luid, sizeof(LUID)) == 0)
        {
            *pCudaDevice = device;

            TRACE("Matched DXGI adapter to CUDA device %d\n", i);
            return CUDA_SUCCESS;
        }
    }

    ERR("No CUDA device matches the DXGI adapter LUID\n");
    return CUDA_ERROR_NO_DEVICE;
}

CUresult WINAPI wine_cuGraphicsD3D10RegisterResource(CUgraphicsResource *pCudaResource, ID3D10Resource *pD3DResource, unsigned int Flags)
{
    ERR("(%p, %p, %u) - Not supported\n", pCudaResource, pD3DResource, Flags);
    /* Not able to handle spesific flags at this time */
    if(Flags > 0)
      return CUDA_ERROR_INVALID_VALUE;

    /* pD3DResource is unknown at this time and cannot be "registered" */
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10GetDevices(unsigned int *pCudaDeviceCount, CUdevice_v1 *pCudaDevices, unsigned int cudaDeviceCount, ID3D10Device *pD3D10Device, CUd3d10DeviceList deviceList)
{
    ERR("(%p, %p, %u, %p, %u) - Not supported.\n", pCudaDeviceCount, pCudaDevices, cudaDeviceCount, pD3D10Device, deviceList);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10CtxCreate(CUcontext *pCtx, CUdevice_v1 *pCudaDevice, unsigned int Flags, ID3D10Device *pD3DDevice)
{
    ERR("(%p, %p, %u, %p) - Not supported\n", pCtx, pCudaDevice, Flags, pD3DDevice);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10CtxCreate_v2(CUcontext *pCtx, CUdevice_v1 *pCudaDevice, unsigned int Flags, ID3D10Device *pD3DDevice)
{
    ERR("(%p, %p, %u, %p) - Not supported\n", pCtx, pCudaDevice, Flags, pD3DDevice);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10CtxCreateOnDevice(CUcontext *pCtx, unsigned int flags, ID3D10Device *pD3DDevice, CUdevice_v1 cudaDevice)
{
    ERR("(%p, %u, %p, %d) - Not supported.\n", pCtx, flags, pD3DDevice, cudaDevice);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10GetDirect3DDevice(ID3D10Device **ppD3DDevice)
{
    ERR("(%p) - Not supported.\n", ppD3DDevice);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10RegisterResource(ID3D10Resource *pResource, unsigned int Flags)
{
    ERR("(%p, %u) - Not supported.\n", pResource, Flags);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10UnregisterResource(ID3D10Resource *pResource)
{
    ERR("(%p) - Not supported.\n", pResource);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10MapResources(unsigned int count, ID3D10Resource **ppResources)
{
    ERR("(%u, %p) - Not supported.\n", count, ppResources);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10UnmapResources(unsigned int count, ID3D10Resource **ppResources)
{
    ERR("(%u, %p) - Not supported.\n", count, ppResources);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10ResourceSetMapFlags(ID3D10Resource *pResource, unsigned int Flags)
{
    ERR("(%p, %u) Not supported.\n", pResource, Flags);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10ResourceGetMappedArray(CUarray *pArray, ID3D10Resource *pResource, unsigned int SubResource)
{
    ERR("(%p, %p, %u) - Not supported.\n", pArray, pResource, SubResource);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10ResourceGetMappedPointer(CUdeviceptr_v1 *pDevPtr, ID3D10Resource *pResource, unsigned int SubResource)
{
    ERR("(%p, %p, %u) - Not supported.\n", pDevPtr, pResource, SubResource);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10ResourceGetMappedPointer_v2(CUdeviceptr_v2 *pDevPtr, ID3D10Resource *pResource, unsigned int SubResource)
{
    ERR("(%p, %p, %u) - Not supported.\n", pDevPtr, pResource, SubResource);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10ResourceGetMappedSize(unsigned int *pSize, ID3D10Resource *pResource, unsigned int SubResource)
{
    ERR("(%p, %p, %u) - Not supported.\n", pSize, pResource, SubResource);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10ResourceGetMappedSize_v2(size_t *pSize, ID3D10Resource *pResource, unsigned int SubResource)
{
    ERR("(%p, %p, %u) - Not supported.\n", pSize, pResource, SubResource);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10ResourceGetMappedPitch(unsigned int *pPitch, unsigned int *pPitchSlice, ID3D10Resource *pResource, unsigned int SubResource)
{
    ERR("(%p, %p, %p, %u) - Not supported.\n", pPitch, pPitchSlice, pResource, SubResource);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10ResourceGetMappedPitch_v2(size_t *pPitch, size_t *pPitchSlice, ID3D10Resource *pResource, unsigned int SubResource)
{
    ERR("(%p, %p, %p, %u) - Not supported.\n", pPitch, pPitchSlice, pResource, SubResource);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10ResourceGetSurfaceDimensions(unsigned int *pWidth, unsigned int *pHeight, unsigned int *pDepth, ID3D10Resource *pResource, unsigned int SubResource)
{
    ERR("(%p, %p, %p, %p, %u) - Not supported.\n", pWidth, pHeight, pDepth, pResource, SubResource);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D10ResourceGetSurfaceDimensions_v2(size_t *pWidth, size_t *pHeight, size_t *pDepth, ID3D10Resource *pResource, unsigned int SubResource)
{
    ERR("(%p, %p, %p, %p, %u) - Not supported.\n", pWidth, pHeight, pDepth, pResource, SubResource);
    return CUDA_ERROR_NOT_SUPPORTED;
}

/*
 * Direct3D 11
 */


CUresult WINAPI wine_cuD3D11GetDevice(CUdevice_v1 *pCudaDevice, IDXGIAdapter *pAdapter)
{
    DXGI_ADAPTER_DESC desc;
    CUdevice device;
    CUresult ret;
    LUID cuda_luid;
    unsigned int node_mask;
    int count, i;
    const char *errName = NULL;

    TRACE("(%p, %p)\n", pCudaDevice, pAdapter);

    if (!pCudaDevice || !pAdapter)
        return CUDA_ERROR_INVALID_VALUE;

    if (FAILED(IDXGIAdapter_GetDesc(pAdapter, &desc)))
    {
        ERR("IDXGIAdapter_GetDesc failed.\n");
        return CUDA_ERROR_INVALID_VALUE;
    }

    if ((ret = wine_cuDeviceGetCount(&count)))
    {
        pcuGetErrorName(ret, &errName);
        ERR("cuDeviceGetCount failed: %d - %s\n", ret, errName);
        return ret;
    }

    TRACE("DXGI adapter LUID: %02x%02x%02x%02x-%02x%02x%02x%02x, CUDA device count: %d\n",
                (unsigned char)((char *)&desc.AdapterLuid)[0], (unsigned char)((char *)&desc.AdapterLuid)[1], (unsigned char)((char *)&desc.AdapterLuid)[2], (unsigned char)((char *)&desc.AdapterLuid)[3],
                (unsigned char)((char *)&desc.AdapterLuid)[4], (unsigned char)((char *)&desc.AdapterLuid)[5], (unsigned char)((char *)&desc.AdapterLuid)[6], (unsigned char)((char *)&desc.AdapterLuid)[7], count);

    for (i = 0; i < count; ++i)
    {
        if ((ret = wine_cuDeviceGet(&device, i)))
        {
            pcuGetErrorName(ret, &errName);
            TRACE("cuDeviceGet failed for ordinal %d: %d - %s\n", i, ret, errName);
            continue;
        }

        if ((ret = wine_cuDeviceGetLuid((char *)&cuda_luid, &node_mask, device)))
        {
            pcuGetErrorName(ret, &errName);
            TRACE("cuDeviceGetLuid failed for ordinal %d: %d - %s\n", i, ret, errName);
            continue;
        }

        if (memcmp(&desc.AdapterLuid, &cuda_luid, sizeof(LUID)) == 0)
        {
            *pCudaDevice = device;

            TRACE("Matched DXGI adapter to CUDA device %d\n", i);
            return CUDA_SUCCESS;
        }
    }

    ERR("No CUDA device matches the DXGI adapter LUID\n");
    return CUDA_ERROR_NO_DEVICE;
}


CUresult WINAPI wine_cuGraphicsD3D11RegisterResource(CUgraphicsResource *pCudaResource, ID3D11Resource *pD3DResource, unsigned int Flags)
{
    ERR("(%p, %p, %u) - Not supported\n", pCudaResource, pD3DResource, Flags);
    /* Not able to handle spesific flags at this time */
    if(Flags > 0)
      return CUDA_ERROR_INVALID_VALUE;

    /* pD3DResource is unknown at this time and cannot be "registered" */
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D11CtxCreate(CUcontext* pCtx, CUdevice* pCudaDevice, unsigned int Flags, ID3D11Device* pD3DDevice)
{
    FIXME("(%p, %p, %u, %p) - semi-stub\n", pCtx, pCudaDevice, Flags, pD3DDevice);
    /* Create a cuda context on the device - This will NOT actually be registered to the D3D11 device. */
    CUresult ret;
    const char *errName = NULL;

    if ((ret = wine_cuDeviceGet(pCudaDevice, 0)))
    {
        pcuGetErrorName(ret, &errName);
        ERR("Failed to get CUDA device, error: %d - %s\n", ret, errName);
        return ret;
    }

    if ((ret = wine_cuCtxCreate(pCtx, Flags, *pCudaDevice)))
    {
        pcuGetErrorName(ret, &errName);
        ERR("Failed to create cuda context, error: %d - %s\n", ret, errName);
    }
    return ret;
}

CUresult WINAPI wine_cuD3D11CtxCreate_v2(CUcontext* pCtx, CUdevice* pCudaDevice, unsigned int Flags, ID3D11Device* pD3DDevice)
{
    FIXME("(%p, %p, %u, %p) - semi-stub\n", pCtx, pCudaDevice, Flags, pD3DDevice);
    /* Create a cuda context on the device - This will NOT actually be registered to the D3D11 device. */
    CUresult ret;
    const char *errName = NULL;

    if ((ret = wine_cuDeviceGet(pCudaDevice, 0)))
    {
        pcuGetErrorName(ret, &errName);
        ERR("Failed to get CUDA device, error: %d - %s\n", ret, errName);
        return ret;
    }

    if ((ret = wine_cuCtxCreate_v2(pCtx, Flags, *pCudaDevice)))
    {
        pcuGetErrorName(ret, &errName);
        ERR("Failed to create cuda context, error: %d\n", ret);
    }
    return ret;
}

CUresult WINAPI wine_cuD3D11GetDevices(unsigned int *pCudaDeviceCount, CUdevice_v1 *pCudaDevices, unsigned int cudaDeviceCount, ID3D11Device *pD3D11Device, CUd3d11DeviceList deviceList)
{
    ERR("(%p, %p, %u, %p, %u) - Not supported.\n", pCudaDeviceCount, pCudaDevices, cudaDeviceCount, pD3D11Device, deviceList);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D11CtxCreateOnDevice(CUcontext *pCtx, unsigned int flags, ID3D11Device *pD3DDevice, CUdevice_v1 cudaDevice)
{
    ERR("(%p, %u, %p, %d) - Not supported.\n", pCtx, flags, pD3DDevice, cudaDevice);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI wine_cuD3D11GetDirect3DDevice(ID3D11Device **ppD3DDevice)
{
    ERR("(%p) - Not supported.\n", ppD3DDevice);
    return CUDA_ERROR_NOT_SUPPORTED;
}