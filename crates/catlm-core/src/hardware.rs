use serde::{Deserialize, Serialize};
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};

/// Minimum dedicated VRAM (512 MiB) for an adapter to be considered viable for GPU offloading.
pub const MIN_VIABLE_VRAM_BYTES: u64 = 512 * 1024 * 1024;

/// Discrete GPU threshold for Intel/AMD adapters when distinguishing iGPU vs dGPU (1 GiB).
#[cfg(any(target_os = "windows", target_os = "linux"))]
const DISCRETE_VRAM_THRESHOLD_BYTES: u64 = 1024 * 1024 * 1024;

/// Host CPU topology and recommended inference thread count.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuInfo {
    /// Human-readable processor brand string (e.g., `"AMD Ryzen 9 7950X"`).
    pub brand: String,
    /// Target CPU architecture (e.g., `"x86_64"`, `"aarch64"`).
    pub arch: String,
    /// Number of physical CPU cores (at least 1).
    pub physical_cores: usize,
    /// Number of logical hardware threads (at least 1).
    pub logical_cores: usize,
    /// Recommended `-t` thread count for `llama-server` (physical cores, leaving headroom on large CPUs).
    pub recommended_threads: u32,
}

/// Host system RAM summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryInfo {
    /// Total installed physical RAM in bytes.
    pub total_ram_bytes: u64,
    /// Currently available RAM in bytes at probe time.
    pub available_ram_bytes: u64,
    /// True on unified-memory platforms (e.g., Apple Silicon) where CPU and GPU share RAM.
    pub unified_memory: bool,
}

/// Recognized GPU hardware vendors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Unknown,
}

impl GpuVendor {
    /// Maps a standard PCI vendor ID to [`GpuVendor`].
    pub fn from_pci_vendor_id(vendor_id: u32) -> Self {
        match vendor_id {
            0x10DE => Self::Nvidia,
            0x1002 | 0x1022 => Self::Amd,
            0x8086 => Self::Intel,
            0x106B => Self::Apple,
            _ => Self::Unknown,
        }
    }
}

/// Inference compute backend supported by `llama-server`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuBackend {
    Metal,
    Cuda,
    Vulkan,
    CpuOnly,
}

impl GpuBackend {
    /// Priority rank used to break ties when multiple GPUs have identical VRAM.
    fn priority(self) -> u8 {
        match self {
            Self::Metal => 3,
            Self::Cuda => 3,
            Self::Vulkan => 2,
            Self::CpuOnly => 0,
        }
    }
}

/// Detected GPU adapter and its VRAM capacity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuInfo {
    /// Adapter display name.
    pub name: String,
    /// GPU hardware vendor.
    pub vendor: GpuVendor,
    /// Recommended `llama-server` compute backend for this adapter.
    pub backend: GpuBackend,
    /// Total dedicated (or unified-budgeted) VRAM in bytes.
    pub vram_total_bytes: u64,
    /// Free VRAM in bytes when exposed by the OS/driver (e.g., NVML or sysfs).
    pub vram_free_bytes: Option<u64>,
    /// True if this adapter is an integrated GPU sharing system RAM.
    pub is_integrated: bool,
    /// True if this adapter uses a unified CPU/GPU memory pool (e.g., Apple Silicon).
    pub is_unified: bool,
    /// Zero-based enumeration index.
    pub device_index: usize,
}

/// Complete host hardware snapshot used for backend selection and model memory-fit estimation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    /// Operating system identifier (`"windows"`, `"macos"`, `"linux"`, etc.).
    pub os: String,
    /// Host CPU details.
    pub cpu: CpuInfo,
    /// Host system memory details.
    pub memory: MemoryInfo,
    /// All detected hardware GPU adapters (excluding software rasterizers).
    pub gpus: Vec<GpuInfo>,
    /// Index into `gpus` of the selected primary inference GPU, if any.
    pub primary_gpu_index: Option<usize>,
    /// Recommended compute backend for `llama-server`.
    pub recommended_backend: GpuBackend,
    /// Usable VRAM pool of the primary GPU in bytes (`0` if CPU-only).
    pub effective_vram_bytes: u64,
    /// Total system RAM in bytes.
    pub effective_ram_bytes: u64,
}

impl HardwareProfile {
    /// Constructs a [`HardwareProfile`] from probed or synthetic components,
    /// deterministically selecting the primary GPU and recommended backend.
    pub fn from_components(
        os: impl Into<String>,
        cpu: CpuInfo,
        memory: MemoryInfo,
        gpus: Vec<GpuInfo>,
    ) -> Self {
        let primary_gpu_index = select_primary_gpu(&gpus);
        let (recommended_backend, effective_vram_bytes) = match primary_gpu_index {
            Some(idx) => {
                let gpu = &gpus[idx];
                (gpu.backend, gpu.vram_total_bytes)
            }
            None => (GpuBackend::CpuOnly, 0),
        };
        let effective_ram_bytes = memory.total_ram_bytes;

        Self {
            os: os.into(),
            cpu,
            memory,
            gpus,
            primary_gpu_index,
            recommended_backend,
            effective_vram_bytes,
            effective_ram_bytes,
        }
    }

    /// Returns a reference to the selected primary GPU, if any.
    pub fn primary_gpu(&self) -> Option<&GpuInfo> {
        self.primary_gpu_index.and_then(|idx| self.gpus.get(idx))
    }
}

/// Computes the recommended `llama-server` CPU thread count from physical core count.
pub fn recommended_cpu_threads(physical_cores: usize) -> u32 {
    let cores = physical_cores.max(1);
    let recommended = if cores > 8 { cores - 2 } else { cores };
    u32::try_from(recommended).unwrap_or(u32::MAX)
}

/// Selects the best GPU adapter for LLM inference.
///
/// Ranking order:
/// 1. Discrete GPU (`!is_integrated && !is_unified`) with `vram_total_bytes >= MIN_VIABLE_VRAM_BYTES`
/// 2. Unified GPU (`is_unified`) with `vram_total_bytes >= MIN_VIABLE_VRAM_BYTES`
/// 3. Integrated GPU (`is_integrated`) with `vram_total_bytes >= MIN_VIABLE_VRAM_BYTES`
///
/// Within each tier, prefers higher `vram_total_bytes`, then higher backend priority.
fn select_primary_gpu(gpus: &[GpuInfo]) -> Option<usize> {
    gpus.iter()
        .enumerate()
        .filter(|(_, gpu)| {
            gpu.backend != GpuBackend::CpuOnly && gpu.vram_total_bytes >= MIN_VIABLE_VRAM_BYTES
        })
        .max_by_key(|(_, gpu)| {
            let class_rank: u8 = if !gpu.is_integrated && !gpu.is_unified {
                3
            } else if gpu.is_unified {
                2
            } else {
                1
            };
            (class_rank, gpu.vram_total_bytes, gpu.backend.priority())
        })
        .map(|(idx, _)| idx)
}

/// Probes host CPU, RAM, and GPU/VRAM using minimal-overhead OS-native APIs.
///
/// This function never panics and gracefully degrades to `GpuBackend::CpuOnly`
/// if GPU enumeration fails (e.g., headless server, missing driver, or sandboxed environment).
pub fn probe_hardware() -> HardwareProfile {
    let refresh = RefreshKind::nothing()
        .with_memory(MemoryRefreshKind::everything())
        .with_cpu(CpuRefreshKind::nothing());
    let sys = System::new_with_specifics(refresh);

    let logical_cores = sys.cpus().len().max(1);
    let physical_cores = sys.physical_core_count().unwrap_or(logical_cores).max(1);
    let brand = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Unknown CPU".to_string());

    let cpu = CpuInfo {
        brand,
        arch: std::env::consts::ARCH.to_string(),
        physical_cores,
        logical_cores,
        recommended_threads: recommended_cpu_threads(physical_cores),
    };

    let total_ram_bytes = sys.total_memory();
    let available_ram_bytes = sys.available_memory().min(total_ram_bytes);
    let unified_memory = cfg!(all(target_os = "macos", target_arch = "aarch64"));

    let memory = MemoryInfo {
        total_ram_bytes,
        available_ram_bytes,
        unified_memory,
    };

    let gpus = probe_gpus(&memory);

    HardwareProfile::from_components(std::env::consts::OS, cpu, memory, gpus)
}

#[cfg(target_os = "windows")]
fn probe_gpus(_memory: &MemoryInfo) -> Vec<GpuInfo> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_ERROR_NOT_FOUND,
    };

    let factory: IDXGIFactory1 = match unsafe { CreateDXGIFactory1() } {
        Ok(f) => f,
        Err(err) => {
            tracing::warn!(error = %err, "DXGI factory creation failed; falling back to CPU-only");
            return Vec::new();
        }
    };

    let mut gpus = Vec::new();
    let mut index: u32 = 0;

    loop {
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(a) => a,
            Err(err) if err.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(err) => {
                tracing::debug!(index, error = %err, "stopping DXGI adapter enumeration");
                break;
            }
        };
        index = index.saturating_add(1);

        let desc = match unsafe { adapter.GetDesc1() } {
            Ok(d) => d,
            Err(err) => {
                tracing::debug!(index, error = %err, "failed to read DXGI adapter description");
                continue;
            }
        };

        // Skip software rasterizers (e.g., Microsoft Basic Render Driver).
        if (desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0 {
            continue;
        }

        let nul_pos = desc
            .Description
            .iter()
            .position(|&ch| ch == 0)
            .unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..nul_pos])
            .trim()
            .to_string();

        let vendor = GpuVendor::from_pci_vendor_id(desc.VendorId);
        let dedicated_vram = desc.DedicatedVideoMemory as u64;

        let is_integrated = match vendor {
            GpuVendor::Intel => dedicated_vram < DISCRETE_VRAM_THRESHOLD_BYTES,
            GpuVendor::Amd => dedicated_vram < MIN_VIABLE_VRAM_BYTES,
            GpuVendor::Nvidia => false,
            GpuVendor::Apple => true,
            GpuVendor::Unknown => dedicated_vram < MIN_VIABLE_VRAM_BYTES,
        };

        let backend = match vendor {
            GpuVendor::Nvidia => GpuBackend::Cuda,
            GpuVendor::Amd | GpuVendor::Intel => GpuBackend::Vulkan,
            GpuVendor::Apple => GpuBackend::Metal,
            GpuVendor::Unknown => {
                if dedicated_vram >= MIN_VIABLE_VRAM_BYTES {
                    GpuBackend::Vulkan
                } else {
                    GpuBackend::CpuOnly
                }
            }
        };

        gpus.push(GpuInfo {
            name: if name.is_empty() {
                format!("GPU #{}", gpus.len())
            } else {
                name
            },
            vendor,
            backend,
            vram_total_bytes: dedicated_vram,
            vram_free_bytes: None,
            is_integrated,
            is_unified: false,
            device_index: gpus.len(),
        });
    }

    gpus
}

#[cfg(target_os = "macos")]
fn probe_gpus(memory: &MemoryInfo) -> Vec<GpuInfo> {
    if cfg!(target_arch = "aarch64") {
        let total_mem = sysctl_u64(c"hw.memsize").unwrap_or(memory.total_ram_bytes);
        // macOS Metal exposes roughly 75% of unified memory as recommended working set size.
        let vram_budget = total_mem.saturating_mul(3) / 4;
        let gpu_name = sysctl_string(c"machdep.cpu.brand_string")
            .map(|brand| format!("{brand} GPU"))
            .unwrap_or_else(|| "Apple Silicon GPU".to_string());

        vec![GpuInfo {
            name: gpu_name,
            vendor: GpuVendor::Apple,
            backend: GpuBackend::Metal,
            vram_total_bytes: vram_budget,
            vram_free_bytes: Some(memory.available_ram_bytes.min(vram_budget)),
            is_integrated: false,
            is_unified: true,
            device_index: 0,
        }]
    } else {
        // Intel Macs vary widely (integrated vs discrete AMD); avoid fabricating VRAM numbers
        // without Objective-C/Metal FFI and default conservatively to CPU-only.
        Vec::new()
    }
}

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &std::ffi::CStr) -> Option<u64> {
    let mut value: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    let ret = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut value as *mut u64).cast::<libc::c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret == 0 && size == std::mem::size_of::<u64>() {
        Some(value)
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
fn sysctl_string(name: &std::ffi::CStr) -> Option<String> {
    let mut size: usize = 0;
    let ret = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            std::ptr::null_mut(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret != 0 || size == 0 || size > 1024 {
        return None;
    }
    let mut buf = vec![0u8; size];
    let ret = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            buf.as_mut_ptr().cast::<libc::c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret != 0 {
        return None;
    }
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let s = String::from_utf8_lossy(&buf[..nul_pos]).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

#[cfg(target_os = "linux")]
fn probe_gpus(_memory: &MemoryInfo) -> Vec<GpuInfo> {
    let mut gpus = probe_linux_nvml();
    let has_nvml_nvidia = !gpus.is_empty();
    let sysfs_gpus = probe_linux_sysfs_drm(has_nvml_nvidia, gpus.len());
    gpus.extend(sysfs_gpus);
    gpus
}

#[cfg(target_os = "linux")]
fn probe_linux_nvml() -> Vec<GpuInfo> {
    use std::ffi::{c_char, c_int, c_uint, c_void, CStr};

    #[repr(C)]
    struct NvmlMemory {
        total: u64,
        free: u64,
        used: u64,
    }

    type NvmlReturn = c_int;
    type NvmlDevice = *mut c_void;
    type FnInit = unsafe extern "C" fn() -> NvmlReturn;
    type FnShutdown = unsafe extern "C" fn() -> NvmlReturn;
    type FnGetCount = unsafe extern "C" fn(*mut c_uint) -> NvmlReturn;
    type FnGetHandle = unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> NvmlReturn;
    type FnGetName = unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn;
    type FnGetMemory = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn;

    struct NvmlGuard {
        handle: *mut c_void,
        shutdown: Option<FnShutdown>,
        initialized: bool,
    }

    impl Drop for NvmlGuard {
        fn drop(&mut self) {
            if self.initialized {
                if let Some(shutdown) = self.shutdown {
                    unsafe {
                        let _ = shutdown();
                    }
                }
            }
            if !self.handle.is_null() {
                unsafe {
                    libc::dlclose(self.handle);
                }
            }
        }
    }

    let handle = unsafe {
        let h = libc::dlopen(
            c"libnvidia-ml.so.1".as_ptr(),
            libc::RTLD_LAZY | libc::RTLD_LOCAL,
        );
        if h.is_null() {
            libc::dlopen(
                c"libnvidia-ml.so".as_ptr(),
                libc::RTLD_LAZY | libc::RTLD_LOCAL,
            )
        } else {
            h
        }
    };

    if handle.is_null() {
        return Vec::new();
    }

    let mut guard = NvmlGuard {
        handle,
        shutdown: None,
        initialized: false,
    };

    unsafe fn load_sym<T>(handle: *mut c_void, name: &CStr) -> Option<T> {
        let ptr = unsafe { libc::dlsym(handle, name.as_ptr()) };
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute_copy(&ptr) })
        }
    }

    let Some(init) = (unsafe { load_sym::<FnInit>(handle, c"nvmlInit_v2") }) else {
        return Vec::new();
    };
    guard.shutdown = unsafe { load_sym::<FnShutdown>(handle, c"nvmlShutdown") };
    let Some(get_count) = (unsafe { load_sym::<FnGetCount>(handle, c"nvmlDeviceGetCount_v2") })
    else {
        return Vec::new();
    };
    let Some(get_handle) =
        (unsafe { load_sym::<FnGetHandle>(handle, c"nvmlDeviceGetHandleByIndex_v2") })
    else {
        return Vec::new();
    };
    let Some(get_name) = (unsafe { load_sym::<FnGetName>(handle, c"nvmlDeviceGetName") }) else {
        return Vec::new();
    };
    let Some(get_memory) = (unsafe { load_sym::<FnGetMemory>(handle, c"nvmlDeviceGetMemoryInfo") })
    else {
        return Vec::new();
    };

    if unsafe { init() } != 0 {
        return Vec::new();
    }
    guard.initialized = true;

    let mut count: c_uint = 0;
    if unsafe { get_count(&mut count) } != 0 || count == 0 {
        return Vec::new();
    }

    let mut gpus = Vec::new();
    for idx in 0..count {
        let mut dev: NvmlDevice = std::ptr::null_mut();
        if unsafe { get_handle(idx, &mut dev) } != 0 || dev.is_null() {
            continue;
        }

        let mut name_buf = [0 as c_char; 96];
        let name = if unsafe { get_name(dev, name_buf.as_mut_ptr(), name_buf.len() as c_uint) } == 0
        {
            unsafe { CStr::from_ptr(name_buf.as_ptr()) }
                .to_string_lossy()
                .trim()
                .to_string()
        } else {
            format!("NVIDIA GPU #{idx}")
        };

        let mut mem = NvmlMemory {
            total: 0,
            free: 0,
            used: 0,
        };
        if unsafe { get_memory(dev, &mut mem) } != 0 {
            continue;
        }

        gpus.push(GpuInfo {
            name,
            vendor: GpuVendor::Nvidia,
            backend: GpuBackend::Cuda,
            vram_total_bytes: mem.total,
            vram_free_bytes: Some(mem.free),
            is_integrated: false,
            is_unified: false,
            device_index: gpus.len(),
        });
    }

    gpus
}

#[cfg(target_os = "linux")]
fn probe_linux_sysfs_drm(skip_nvidia: bool, start_index: usize) -> Vec<GpuInfo> {
    use std::fs;
    use std::path::Path;

    let drm_dir = Path::new("/sys/class/drm");
    let Ok(entries) = fs::read_dir(drm_dir) else {
        return Vec::new();
    };

    let mut cards: Vec<_> = entries
        .filter_map(|e| e.ok())
        .filter(|e| {
            let name = e.file_name();
            let s = name.to_string_lossy();
            s.starts_with("card") && !s.contains('-')
        })
        .collect();
    cards.sort_by_key(|e| e.file_name());

    let mut gpus = Vec::new();
    for entry in cards {
        let device_dir = entry.path().join("device");
        let Ok(vendor_hex) = fs::read_to_string(device_dir.join("vendor")) else {
            continue;
        };
        let vendor_id = u32::from_str_radix(
            vendor_hex
                .trim()
                .trim_start_matches("0x")
                .trim_start_matches("0X"),
            16,
        )
        .unwrap_or(0);
        let vendor = GpuVendor::from_pci_vendor_id(vendor_id);

        if skip_nvidia && vendor == GpuVendor::Nvidia {
            continue;
        }

        let vram_total = fs::read_to_string(device_dir.join("mem_info_vram_total"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let vram_used = fs::read_to_string(device_dir.join("mem_info_vram_used"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        let vram_free = vram_used.map(|used| vram_total.saturating_sub(used));

        if vram_total == 0 {
            continue;
        }

        let is_integrated = match vendor {
            GpuVendor::Intel => vram_total < DISCRETE_VRAM_THRESHOLD_BYTES,
            GpuVendor::Amd => vram_total < MIN_VIABLE_VRAM_BYTES,
            GpuVendor::Nvidia => false,
            _ => vram_total < MIN_VIABLE_VRAM_BYTES,
        };

        let backend = match vendor {
            GpuVendor::Nvidia => GpuBackend::Cuda,
            GpuVendor::Amd | GpuVendor::Intel => GpuBackend::Vulkan,
            GpuVendor::Apple => GpuBackend::Metal,
            GpuVendor::Unknown => GpuBackend::Vulkan,
        };

        let card_name = entry.file_name().to_string_lossy().to_string();
        let name = format!("{vendor:?} GPU ({card_name})");

        gpus.push(GpuInfo {
            name,
            vendor,
            backend,
            vram_total_bytes: vram_total,
            vram_free_bytes: vram_free,
            is_integrated,
            is_unified: false,
            device_index: start_index + gpus.len(),
        });
    }

    gpus
}

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
fn probe_gpus(_memory: &MemoryInfo) -> Vec<GpuInfo> {
    Vec::new()
}
