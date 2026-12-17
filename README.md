# nvcuda
Version: v0.4.1  

Standalone version of nvcuda based from Wine-Staging  

This is a 32bit ONLY repo meant for older PhysX games  
that is 32bit. It will not receive updates for newer functions  
or updates as its "frozen" in this state for backward compatibility,  
except for bugfixes. (See Bugfix below).  
CUDA SDK > 9 is dropped, as in reality there is no PhysX enabled games  
that would support this. (In fact, probably no pure 32bit PhysX games  
support > 6).  

The DirectX implementation in the CUDA driver for linux is not  
available for this relay.  
Required driver is 396 series or newer.  

### Bugfix:
In NVIDIA driver series 620 and newer, there seems to be a bug where  
the 32-bit userspace libcuda.so library is not able to load the included  
kernels. This is potentially a packaging bug, but in Version v0.5 there  
is a workaround for this, making 32-bit work again (40xx series and older)  
gpu's.  
This is default enabled, but can be disabled with the ENV variable:  
`NVCUDA_LIB32_FIX=0`  

## Usage
You can install 32bit nvcuda.dll into your WINEPREFIX like this:  
`WINEPREFIX=/home/myname/my-prefix ./setup_nvcuda.sh install`

You can install 32bit nvcuda.dll into PROTON like this:  
`PROTON_LIBS='/home/myname/.steam/steam/steamapps/common/Proton - Experimental' ./proton_setup.sh`  

OBS! You must have 32bit NVIDIA driver libs installed, and some games  
requires custom installation of PhysX (needs --force option for winetricks).  
Using 32bit nvcuda will ALSO mean your WINE version MUST be built as a multilib,  
and NOT using wow64 mode. Your distro MUST also have 32bit library support.  
(Same goes for PROTON version).  

## Bottles
The `bottles_setup.sh` script support installing to bottles installed from flatpak.  

## Compatibility
50xx series cards does NOT have 32bit cuda support.  

## Optional build variables
If you put `--enable-tests` after the buildscript like this:  
`./package-release.sh packagename destdir --enable-tests`  
An executable will be placed in destdir/bin named cudatest.exe  

Run this using wine: `wine ./cudatest.exe` and it will perform some minor  
function tests to verify that your adapter is working with cuda.  

Building this test executable requires the build system have 32-bit (i686) mingw-w64 installed.  

If you put `--fakedll` after the buildscript like this:  
`./package-release.sh packagename destdir --fakedll`  
The library will be built as a winelib dll.so and a fakedll .dll placed in the  
output folder in typical wine folderstructure eg.  
`nvcuda-packagename/lib/wine/x86_64-windows and nvcuda-packagename/lib/wine/x86_64-unix`  
These can preferrably be used with the wine env variable WINEDLLPATH like this:  
`export WINEDLLPATH=nvcuda-packagename/lib/wine`  

This should make `wineboot -u` copy the fakedll to your WINEPREFIX automatically if you  
use wine > 10.0. Be aware that you must use this ENV variable whenever you use that  
WINEPREFIX for CUDA.  
The files can also be copied directly into the wine binary folders in the same folderstructure,  
and it should work the same way.  

## Build requirements:  
- [WINE] (version >= 10.0) [https://www.winehq.org/](https://www.winehq.org/)  
- [Meson] [http://mesonbuild.com/](http://mesonbuild.com/)  
- [NINJA] [https://ninja-build.org/](https://ninja-build.org/)  
- [MINGW-W64] [https://www.mingw-w64.org/](https://www.mingw-w64.org/)

Build by running the included script:  
`./package-release.sh packagename destdir`  
