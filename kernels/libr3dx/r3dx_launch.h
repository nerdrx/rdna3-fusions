/* r3dx_launch.h -- the one place a libr3dx unit writes a <<< >>>.
 *
 * Same idea as libr3d's r3d_launch.h: the macro is defined once per .hip and the kernels call it,
 * so a host build (the selftest's SIMT emulation) can redefine it and keep one source of truth.
 */
#ifndef R3DX_LAUNCH_H
#define R3DX_LAUNCH_H

#if defined(__HIPCC__)

#define R3DX_KLAUNCH(kernel, grid, block, stream, ...) \
    kernel<<<(grid), (block), 0, (hipStream_t)(stream)>>>(__VA_ARGS__)

/* Same, with dynamic LDS bytes (a kernel whose shared memory depends on n). */
#define R3DX_KLAUNCH_S(kernel, grid, block, shmem, stream, ...) \
    kernel<<<(grid), (block), (size_t)(shmem), (hipStream_t)(stream)>>>(__VA_ARGS__)

/* Wraps a kernel name that carries commas (a template argument list) so the pre-processor does
 * not split the launch macro's first argument: libr3d's R3D_KNAME, the same trick, a passthrough
 * rather than a stringize. */
#define R3DX_KNAME(...) __VA_ARGS__

#else

/* Host: a no-op stream and the same triple-bracket spelling, so the source compiles unchanged and
 * the selftest can drive the launch body directly. */
#define R3DX_KLAUNCH(kernel, grid, block, stream, ...) kernel(grid, block, stream, __VA_ARGS__)
#define R3DX_KLAUNCH_S(kernel, grid, block, shmem, stream, ...) kernel(grid, block, shmem, stream, __VA_ARGS__)
#define R3DX_KNAME(...) __VA_ARGS__

#endif

#endif  /* R3DX_LAUNCH_H */
