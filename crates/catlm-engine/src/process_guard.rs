//! Cross-platform OS-level orphan protection and process-tree teardown.
//!
//! - **Windows:** Attaches the spawned sidecar to a Win32 Job Object configured with
//!   `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. If the parent process crashes, panics, or is
//!   force-killed, the Windows kernel immediately terminates the entire job tree.
//! - **Linux:** Configures `pre_exec` with `setpgid(0, 0)` and `prctl(PR_SET_PDEATHSIG, SIGTERM)`
//!   (followed by a `getppid()` race check) so the kernel signals the sidecar if the parent dies.
//! - **macOS:** Configures `pre_exec` with `setpgid(0, 0)` and terminates the entire process
//!   group (`SIGTERM` → `SIGKILL`) on unload or `Drop`.

use tokio::process::{Child, Command};

use crate::error::Result;

/// Configures OS-specific process creation flags before spawning `llama-server`.
pub fn configure_command(cmd: &mut Command) {
    #[cfg(windows)]
    {
        // `CREATE_NO_WINDOW` prevents a console window from flashing when launching
        // `llama-server.exe` from a GUI desktop application.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    #[cfg(unix)]
    {
        let parent_pid = std::process::id() as libc::pid_t;
        // SAFETY: Only async-signal-safe syscalls (`setpgid`, `prctl`, `getppid`) are invoked
        // inside `pre_exec` between `fork` and `exec`.
        unsafe {
            cmd.pre_exec(move || {
                // Place the sidecar in its own process group so `kill(-pgid, ...)` terminates
                // the sidecar and any worker subprocesses it spawns.
                if libc::setpgid(0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }

                #[cfg(target_os = "linux")]
                {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    // Guard against the race where the parent died between `fork()` and `prctl()`.
                    if libc::getppid() != parent_pid {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::BrokenPipe,
                            "parent process exited before sidecar exec",
                        ));
                    }
                }

                #[cfg(not(target_os = "linux"))]
                let _ = parent_pid;

                Ok(())
            });
        }
    }
}

/// RAII handle enforcing OS orphan protection and process-tree termination.
pub struct ProcessGuard {
    #[cfg(windows)]
    job: windows::Win32::Foundation::HANDLE,
    #[cfg(unix)]
    pgid: libc::pid_t,
    armed: bool,
}

// SAFETY: On Windows, a Win32 Job Object `HANDLE` is a kernel object handle that can be
// safely used (`TerminateJobObject`) and closed (`CloseHandle`) from any thread.
#[cfg(windows)]
unsafe impl Send for ProcessGuard {}
#[cfg(windows)]
unsafe impl Sync for ProcessGuard {}

impl ProcessGuard {
    /// Attaches OS-level orphan protection to `child`.
    ///
    /// On Windows, if creating or assigning the Job Object fails, the caller must kill
    /// `child` immediately so no unguarded sidecar process can leak.
    pub fn attach(child: &Child) -> Result<Self> {
        #[cfg(windows)]
        {
            Self::attach_windows(child)
        }

        #[cfg(unix)]
        {
            Self::attach_unix(child)
        }
    }

    /// Requests graceful termination of the sidecar process tree.
    ///
    /// On Unix this sends `SIGTERM` to `-pgid`. On Windows (where `CREATE_NO_WINDOW`
    /// disables console Ctrl-C delivery), this terminates the Job Object immediately.
    pub fn terminate_graceful(&self) {
        if !self.armed {
            return;
        }

        #[cfg(windows)]
        {
            self.terminate_job_windows();
        }

        #[cfg(unix)]
        {
            // SAFETY: Sending `SIGTERM` to a dedicated process group created by `setpgid(0, 0)`.
            unsafe {
                let _ = libc::kill(-self.pgid, libc::SIGTERM);
            }
        }
    }

    /// Forcefully terminates the entire sidecar process tree (`TerminateJobObject` / `SIGKILL`).
    pub fn terminate_force(&self) {
        if !self.armed {
            return;
        }

        #[cfg(windows)]
        {
            self.terminate_job_windows();
        }

        #[cfg(unix)]
        {
            // SAFETY: Sending `SIGKILL` to the dedicated process group.
            unsafe {
                let _ = libc::kill(-self.pgid, libc::SIGKILL);
            }
        }
    }

    /// Marks the child as already reaped so `Drop` will not send signals to a recycled PID.
    pub fn disarm(&mut self) {
        self.armed = false;
    }

    #[cfg(windows)]
    fn attach_windows(child: &Child) -> Result<Self> {
        use std::ffi::c_void;
        use std::mem::size_of;
        use windows::Win32::Foundation::{CloseHandle, HANDLE};
        use windows::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
            SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };

        use crate::error::EngineError;

        let raw_process = child.raw_handle().ok_or_else(|| {
            EngineError::ProcessGuardFailed(
                "child process already exited before guard attach".into(),
            )
        })?;

        // SAFETY: Win32 Job Object creation with null security attributes and anonymous name.
        let job = unsafe { CreateJobObjectW(None, None) }.map_err(|err| {
            EngineError::ProcessGuardFailed(format!("CreateJobObjectW failed: {err}"))
        })?;

        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

        // SAFETY: `info` is valid for `size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>()` bytes.
        let set_res = unsafe {
            SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                (&raw const info).cast::<c_void>(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if let Err(err) = set_res {
            unsafe {
                let _ = CloseHandle(job);
            }
            return Err(EngineError::ProcessGuardFailed(format!(
                "SetInformationJobObject(KILL_ON_JOB_CLOSE) failed: {err}"
            )));
        }

        // SAFETY: `raw_process` is a valid process handle owned by `child` for the duration of this call.
        let assign_res = unsafe { AssignProcessToJobObject(job, HANDLE(raw_process)) };
        if let Err(err) = assign_res {
            unsafe {
                let _ = CloseHandle(job);
            }
            return Err(EngineError::ProcessGuardFailed(format!(
                "AssignProcessToJobObject failed: {err}"
            )));
        }

        Ok(Self { job, armed: true })
    }

    #[cfg(windows)]
    fn terminate_job_windows(&self) {
        use windows::Win32::System::JobObjects::TerminateJobObject;
        if !self.job.is_invalid() {
            // SAFETY: `self.job` is a valid Job Object handle owned by `self`.
            unsafe {
                let _ = TerminateJobObject(self.job, 1);
            }
        }
    }

    #[cfg(unix)]
    fn attach_unix(child: &Child) -> Result<Self> {
        use crate::error::EngineError;

        let pid = child.id().ok_or_else(|| {
            EngineError::ProcessGuardFailed(
                "child process already exited before guard attach".into(),
            )
        })?;
        Ok(Self {
            pgid: pid as libc::pid_t,
            armed: true,
        })
    }
}

impl Drop for ProcessGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::CloseHandle;
            if !self.job.is_invalid() {
                // Closing the Job Object triggers `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`,
                // guaranteeing any still-running child or grandchild is terminated.
                unsafe {
                    let _ = CloseHandle(self.job);
                }
            }
        }

        #[cfg(unix)]
        {
            if self.armed {
                unsafe {
                    let _ = libc::kill(-self.pgid, libc::SIGKILL);
                }
            }
        }
    }
}
