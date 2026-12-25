//! Scheduling for short batches on Linux ARM systems with different core speeds.

// Ignore small differences within a cluster. The GB10's Cortex-A725 cores
// report ~70% of the capacity of its Cortex-X925 cores.
#[cfg(any(test, all(target_os = "linux", target_arch = "aarch64")))]
fn mixed_capacity(capacities: impl Iterator<Item = u32>) -> bool {
    let (min, max) = capacities.fold((u32::MAX, 0), |(min, max), cap| {
        (min.min(cap), max.max(cap))
    });
    min > 0 && u64::from(min) * 4 <= u64::from(max) * 3
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub(crate) fn has_mixed_cores() -> bool {
    use rustix::thread::{sched_getaffinity, CpuSet};
    use std::sync::OnceLock;

    // Cache the hardware data, but respect the calling thread's current
    // affinity. A worker pinned to one cluster keeps the normal thresholds.
    static CAPACITY: [OnceLock<Option<u32>>; CpuSet::MAX_CPU] =
        [const { OnceLock::new() }; CpuSet::MAX_CPU];
    let Ok(allowed) = sched_getaffinity(None) else {
        return false;
    };
    let capacities = (0..CpuSet::MAX_CPU)
        .filter(|&cpu| allowed.is_set(cpu))
        .take(allowed.count() as usize)
        .filter_map(|cpu| {
            *CAPACITY[cpu].get_or_init(|| {
                std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity"))
                    .ok()?
                    .trim()
                    .parse::<u32>()
                    .ok()
            })
        });
    mixed_capacity(capacities)
}

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
pub(crate) fn has_mixed_cores() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguish_mixed_cores_from_one_cluster() {
        assert!(mixed_capacity([718, 731, 997, 1024].into_iter()));
        assert!(!mixed_capacity([997, 1017, 1024].into_iter()));
        assert!(!mixed_capacity([718, 731].into_iter()));
        assert!(!mixed_capacity([1024].into_iter()));
        assert!(!mixed_capacity([].into_iter()));
        assert!(!mixed_capacity([0, 1024].into_iter()));
        assert!(mixed_capacity([768, 1024].into_iter()));
        assert!(!mixed_capacity([769, 1024].into_iter()));
    }

    #[test]
    #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
    fn other_targets_keep_normal_thresholds() {
        assert!(!has_mixed_cores());
    }
}
