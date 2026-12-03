// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! A cheap look at the machine: does it have the hardware an accelerator
//! drives? Nothing is opened and no driver is loaded; on Linux the answer
//! comes from device nodes, elsewhere it is [`Presence::Unknown`] and the
//! accelerator is simply tried. [`Presence::Absent`] only makes `auto` skip an
//! accelerator that would fail anyway; a named accelerator is always tried.

use crate::device::{Accelerator, Os, Platform};
use crate::select::Presence;
use std::path::Path;

fn any_entry(dir: &Path, prefix: &str) -> bool {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .any(|e| e.file_name().to_string_lossy().starts_with(prefix))
        })
        .unwrap_or(false)
}

/// Whether a render node of an Intel GPU exists (PCI vendor 0x8086).
fn intel_gpu(root: &Path) -> bool {
    let Ok(rd) = std::fs::read_dir(root.join("sys/class/drm")) else {
        return false;
    };
    rd.flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("renderD"))
        .any(|e| {
            std::fs::read_to_string(e.path().join("device/vendor"))
                .map(|v| v.trim().eq_ignore_ascii_case("0x8086"))
                .unwrap_or(false)
        })
}

/// [`presence`] against the file system under `root` (`/` in production).
pub fn presence_in(root: &Path, a: Accelerator, p: Platform) -> Presence {
    use Accelerator::*;
    use Presence::*;
    let yes = |b: bool| if b { Present } else { Absent };
    match (a, p.os) {
        (Cpu | OpenVinoCpu, _) => Present,

        (Cuda | TensorRt, Os::Linux) => yes(root.join("dev/nvidiactl").exists()),
        (Cuda | TensorRt, Os::Windows) => Unknown,
        (Cuda | TensorRt, _) => Absent,

        // A render node of any vendor, or the NVIDIA driver (which has no
        // render node on some setups). No node: only a software rasteriser
        // could answer, and that is never the right choice.
        (WebGpu, Os::Linux) => {
            yes(any_entry(&root.join("dev/dri"), "renderD") || root.join("dev/nvidiactl").exists())
        }
        (WebGpu, Os::MacOs) => {
            if p.aarch64 {
                Present
            } else {
                Unknown
            }
        }
        (WebGpu, _) => Unknown,

        (OpenVinoGpu, Os::Linux) => yes(intel_gpu(root)),
        (OpenVinoGpu, Os::Windows) => Unknown,
        (OpenVinoGpu, _) => Absent,

        // The kernel's intel_vpu driver creates /dev/accel/accel0.
        (OpenVinoNpu, Os::Linux) => yes(any_entry(&root.join("dev/accel"), "accel")),
        (OpenVinoNpu, Os::Windows) => Unknown,
        (OpenVinoNpu, _) => Absent,

        (MiGraphX, Os::Linux) => yes(root.join("dev/kfd").exists()),
        (MiGraphX, _) => Absent,

        (DirectMl | DirectMlNpu, Os::Windows) => Unknown,
        (DirectMl | DirectMlNpu, _) => Absent,

        (CoreMl, Os::MacOs) => Present,
        (CoreMl, _) => Absent,

        (Qnn, Os::Windows | Os::Linux) if p.aarch64 => Unknown,
        (Qnn, _) => Absent,
    }
}

/// Whether the machine this process runs on has the hardware for `a`.
pub fn presence(a: Accelerator, p: Platform) -> Presence {
    presence_in(Path::new("/"), a, p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    const LINUX: Platform = Platform {
        os: Os::Linux,
        x86_64: true,
        aarch64: false,
    };

    fn root(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("cmbd-probe-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn an_empty_machine_has_only_a_cpu() {
        let r = root("empty");
        for a in Accelerator::ALL {
            let want = if matches!(a, Accelerator::Cpu | Accelerator::OpenVinoCpu) {
                Presence::Present
            } else {
                Presence::Absent
            };
            assert_eq!(presence_in(&r, a, LINUX), want, "{a}");
        }
    }

    #[test]
    fn device_nodes_are_found() {
        let r = root("nodes");
        fs::create_dir_all(r.join("dev/dri")).unwrap();
        fs::write(r.join("dev/dri/renderD128"), "").unwrap();
        fs::create_dir_all(r.join("dev/accel")).unwrap();
        fs::write(r.join("dev/accel/accel0"), "").unwrap();
        fs::write(r.join("dev/nvidiactl"), "").unwrap();
        fs::write(r.join("dev/kfd"), "").unwrap();
        for a in [
            Accelerator::WebGpu,
            Accelerator::OpenVinoNpu,
            Accelerator::Cuda,
            Accelerator::MiGraphX,
        ] {
            assert_eq!(presence_in(&r, a, LINUX), Presence::Present, "{a}");
        }
        // No Intel GPU registered in sysfs.
        assert_eq!(
            presence_in(&r, Accelerator::OpenVinoGpu, LINUX),
            Presence::Absent
        );
    }

    #[test]
    fn an_intel_render_node_is_recognised_by_vendor() {
        let r = root("intel");
        let dev = r.join("sys/class/drm/renderD128/device");
        fs::create_dir_all(&dev).unwrap();
        fs::write(dev.join("vendor"), "0x8086\n").unwrap();
        assert_eq!(
            presence_in(&r, Accelerator::OpenVinoGpu, LINUX),
            Presence::Present
        );
        fs::write(dev.join("vendor"), "0x1002\n").unwrap();
        assert_eq!(
            presence_in(&r, Accelerator::OpenVinoGpu, LINUX),
            Presence::Absent
        );
    }

    #[test]
    fn windows_adapters_are_unknown_not_absent() {
        let w = Platform {
            os: Os::Windows,
            x86_64: true,
            aarch64: false,
        };
        let r = root("win");
        for a in [
            Accelerator::WebGpu,
            Accelerator::DirectMl,
            Accelerator::DirectMlNpu,
            Accelerator::OpenVinoNpu,
            Accelerator::Cuda,
        ] {
            assert_eq!(presence_in(&r, a, w), Presence::Unknown, "{a}");
        }
    }
}
