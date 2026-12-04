# Apparatus inventory • 3 December 2026 UTC

Measurements are snapshots under the research account. PCI addresses below identify devices within a machine. Hardware identities combine Vulkan physical-device properties, amdgpu sysfs, PCI ancestry and KFD topology. No logical Vulkan device or command queue was created.

| Host | CPU, OS and storage | Physical RAM total / available | Accelerator and observed allocation |
|---|---|---|---|
| RX workstation | Ryzen 7 9700X, 8C/16T, L2 8 MiB, L3 32 MiB. CachyOS 7.3.7-1-cachyos. Samsung 990 PRO 2 TB NVMe, 769.47 GiB free on research home filesystem. | 60.48 / 51.14 GiB. 60.48 GiB configured zram swap. | RADV identifies RX 9070 XT, gfx1201. 15.922 GiB driver-visible, 794.62 MiB in use. All upstream segments 32 GT/s ×16. PCI identifies integrated Radeon 610M, separate 2 GiB reported heap. |
| R9700 host | Core i5-12400F, 6C/12T, L2 7.5 MiB, L3 18 MiB. Ubuntu 26.04.1 LTS, 7.0.0-43-generic. 500,107,862,016-byte WDC SSD, 93.97 GiB free on research home filesystem. | 14.95 / 12.41 GiB. 36.00 GiB configured file-backed swap. | Two RADV Radeon AI PRO R9700, gfx1201. Each has 31.859 GiB driver-visible and 57.16 MiB in use. Both reported 0% busy in the snapshot. |
