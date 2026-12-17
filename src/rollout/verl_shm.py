"""E8 单卡 WSL：通过 verl 平台扩展启用内置的主机共享内存权重传输。"""

from verl.plugin.platform import set_platform
from verl.plugin.platform.platform_cuda import PlatformCUDA


class SharedMemoryCUDA(PlatformCUDA):
    def is_ipc_supported(self) -> bool:
        # WSL 上 cuIpcOpenMemHandle 返回 INVALID_HANDLE，不能跨进程打开 CUDA 指针。
        return False


set_platform(SharedMemoryCUDA())
