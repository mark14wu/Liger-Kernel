from liger_kernel.triton.monkey_patch import enable_liger_triton_launch_timing  # noqa: F401

# Always attempt to enable Triton launch timing instrumentation for debug builds.
enable_liger_triton_launch_timing()
