//! Guest sample counts the device does not take, drawn at the next count it does.
//!
//! iOS's own frameworks make 2-sample textures and pipelines without asking
//! `supportsTextureSampleCount:` first: every Apple GPU takes 2. A Vulkan device that renders 1,
//! 4 and 8 samples only (lavapipe, measured on Mesa 26.2.4 under WSL2) refuses a 2-sample depth
//! texture (`FramebufferDepthSampleCount(2)`), the guest gets nil, and the next render pass that
//! draws into it ends the process (`not implemented in the runtime yet: Render`).
//!
//! So each sample count the guest names, on a texture, a render or tile pipeline or a pass's
//! default raster count, that the device does not take is held at the smallest larger count it
//! takes. Every one is promoted alike, so a pass's attachments and the pipelines that draw into it
//! still agree. A device that takes the guest's count is untouched. What differs from Metal:
//! antialiasing is finer than asked, and a sample mask, a sample position or a shader that reads
//! the sample count sees the larger count. Announced once per process; a strict process
//! ([`crate::answer::strict`]) promotes nothing, and the device refuses the count as before.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use metal2vulkan_runtime as rt;

/// Bit `n` set: the device takes `n` samples (`supportsTextureSampleCount:`). 0: not learned yet,
/// so nothing is promoted.
static TAKEN: AtomicU32 = AtomicU32::new(0);
/// Whether the promotion was announced.
static ANNOUNCED: AtomicBool = AtomicBool::new(false);

/// The counts considered, in increasing order.
const COUNTS: [u32; 5] = [1, 2, 4, 8, 16];

/// Learns the sample counts a newly adopted device takes.
pub fn learn(properties: &rt::DeviceProperties) {
    let taken = COUNTS
        .iter()
        .filter(|&&n| properties.supports_texture_sample_count(u64::from(n)) == Ok(true))
        .fold(0u32, |mask, &n| mask | n);
    TAKEN.store(taken, Ordering::Relaxed);
}

/// The count to draw the guest's `count` samples at.
pub fn promoted(count: u64) -> u64 {
    let Ok(want) = u32::try_from(count) else {
        return count;
    };
    u64::from(promoted_u32(want))
}

/// [`promoted`] for a `u32` count.
pub fn promoted_u32(count: u32) -> u32 {
    let taken = TAKEN.load(Ordering::Relaxed);
    if count <= 1 || taken == 0 || !COUNTS.contains(&count) || taken & count != 0 {
        return count;
    }
    if crate::answer::strict() {
        return count;
    }
    match COUNTS
        .iter()
        .copied()
        .find(|&n| n > count && taken & n != 0)
    {
        Some(n) => {
            if !ANNOUNCED.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "reims-vgpu: the device takes no {count}-sample textures; the guest's \
                     {count}-sample textures, pipelines and passes are drawn at {n} samples"
                );
            }
            n
        }
        None => count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only a count the device lacks moves, to the next it takes, and only off strict.
    #[test]
    fn promotes_only_counts_the_device_lacks() {
        TAKEN.store(1 | 4 | 8, Ordering::Relaxed);
        assert_eq!(promoted_u32(2), 2, "a strict process promotes nothing");
        crate::answer::relaxed(|| {
            assert_eq!(promoted_u32(0), 0);
            assert_eq!(promoted_u32(1), 1);
            assert_eq!(promoted_u32(2), 4);
            assert_eq!(promoted_u32(4), 4);
            assert_eq!(promoted_u32(8), 8);
            assert_eq!(promoted_u32(16), 16, "no larger count taken");
            assert_eq!(promoted_u32(3), 3);
            assert_eq!(promoted(2), 4);
            TAKEN.store(1 | 2 | 4, Ordering::Relaxed);
            assert_eq!(promoted_u32(2), 2);
            TAKEN.store(0, Ordering::Relaxed);
            assert_eq!(promoted_u32(2), 2, "nothing learned");
        });
    }
}
