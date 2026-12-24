//! Runtime-dispatched kernels for portable x86-64 wheels.
use rayon::prelude::*;
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

// Split large images on pixel-block boundaries. Each worker owns a distinct
// output slice. Small conversions cost less than dispatching worker tasks.
const CHUNK_BLOCKS: usize = 8192;

fn parallelize(pixels: usize) -> bool {
    pixels >= 512 * 1024 && rayon::current_num_threads() >= 4
}

// Each group of four pixels expands from 12 to 16 bytes. Load the final
// group four bytes earlier so every load stays within the 48-byte block.
#[target_feature(enable = "ssse3")]
pub(crate) unsafe fn add_alpha(input: &[[u8; 3]], alpha: u8) -> Vec<u8> {
    let mut out = Vec::<[u8; 4]>::with_capacity(input.len());
    let (blocks, tail) = input.as_chunks::<16>();
    let dst = &mut out.spare_capacity_mut()[..16 * blocks.len()];
    if parallelize(input.len()) {
        blocks
            .par_chunks(CHUNK_BLOCKS)
            .zip(dst.par_chunks_mut(CHUNK_BLOCKS * 16))
            .for_each(|(src, dst)| add_alpha_blocks(src, dst, alpha));
    } else {
        add_alpha_blocks(blocks, dst, alpha);
    }
    // All complete blocks have been written into disjoint portions of the output.
    out.set_len(16 * blocks.len());
    out.extend(tail.iter().map(|&[r, g, b]| [r, g, b, alpha]));
    out.into_flattened()
}

#[target_feature(enable = "ssse3")]
unsafe fn add_alpha_blocks(blocks: &[[[u8; 3]; 16]], out: &mut [MaybeUninit<[u8; 4]>], alpha: u8) {
    let pick = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
    let last = _mm_setr_epi8(4, 5, 6, -1, 7, 8, 9, -1, 10, 11, 12, -1, 13, 14, 15, -1);
    let a = _mm_set1_epi32((alpha as i32) << 24);
    for (block, dst) in blocks.iter().zip(out.chunks_exact_mut(16)) {
        let src = block.as_ptr().cast::<u8>();
        let dst = dst.as_mut_ptr().cast::<__m128i>();
        for (i, (offset, mask)) in [(0, pick), (12, pick), (24, pick), (32, last)]
            .into_iter()
            .enumerate()
        {
            let bytes = _mm_loadu_si128(src.add(offset).cast());
            _mm_storeu_si128(dst.add(i), _mm_or_si128(a, _mm_shuffle_epi8(bytes, mask)));
        }
    }
}

#[target_feature(enable = "ssse3")]
pub(crate) unsafe fn remove_alpha(input: &[[u8; 4]]) -> Vec<u8> {
    let mut out = Vec::<[u8; 3]>::with_capacity(input.len());
    let (blocks, tail) = input.as_chunks::<16>();
    let dst = &mut out.spare_capacity_mut()[..16 * blocks.len()];
    if parallelize(input.len()) {
        blocks
            .par_chunks(CHUNK_BLOCKS)
            .zip(dst.par_chunks_mut(CHUNK_BLOCKS * 16))
            .for_each(|(src, dst)| remove_alpha_blocks(src, dst));
    } else {
        remove_alpha_blocks(blocks, dst);
    }
    // All complete blocks have been written into disjoint portions of the output.
    out.set_len(16 * blocks.len());
    out.extend(tail.iter().map(|&[r, g, b, _]| [r, g, b]));
    out.into_flattened()
}

#[target_feature(enable = "ssse3")]
unsafe fn remove_alpha_blocks(blocks: &[[[u8; 4]; 16]], out: &mut [MaybeUninit<[u8; 3]>]) {
    let pick = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    for (block, dst) in blocks.iter().zip(out.chunks_exact_mut(16)) {
        let src = block.as_ptr().cast::<__m128i>();
        let dst = dst.as_mut_ptr().cast::<__m128i>();
        // Pack four 12-byte groups into exactly three unaligned stores.
        let [a, b, c, d] =
            [0, 1, 2, 3].map(|i| _mm_shuffle_epi8(_mm_loadu_si128(src.add(i)), pick));
        _mm_storeu_si128(dst, _mm_or_si128(a, _mm_slli_si128::<12>(b)));
        _mm_storeu_si128(
            dst.add(1),
            _mm_or_si128(_mm_srli_si128::<4>(b), _mm_slli_si128::<8>(c)),
        );
        _mm_storeu_si128(
            dst.add(2),
            _mm_or_si128(_mm_srli_si128::<8>(c), _mm_slli_si128::<4>(d)),
        );
    }
}

// Sum unsigned bytes into four independent u64 lanes. The weights are
// applied only once, after reduction, to preserve exact channel sums.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sum_channels(data: &[u8], channels: usize) -> [u64; 3] {
    let zero = _mm256_setzero_si256();
    let mut acc = [zero; 3];
    let tail = if channels == 3 {
        // 32 bytes advance the RGB phase by two. At each byte position
        // the three successive vectors therefore contain all three colors.
        let first = _mm256_setr_epi8(
            -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0,
            0, -1, 0, 0, -1, 0,
        );
        let second = _mm256_setr_epi8(
            0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1,
            0, 0, -1, 0, 0, -1,
        );
        let (chunks, tail) = data.as_chunks::<96>();
        for chunk in chunks {
            let ptr = chunk.as_ptr().cast::<__m256i>();
            let a = _mm256_loadu_si256(ptr);
            let b = _mm256_loadu_si256(ptr.add(1));
            let c = _mm256_loadu_si256(ptr.add(2));
            for (sum, (x, y, z)) in acc.iter_mut().zip([(a, b, c), (c, a, b), (b, c, a)]) {
                let packed = _mm256_blendv_epi8(_mm256_blendv_epi8(z, x, first), y, second);
                *sum = _mm256_add_epi64(*sum, _mm256_sad_epu8(packed, zero));
            }
        }
        tail
    } else {
        debug_assert_eq!(channels, 4);
        let (chunks, tail) = data.as_chunks::<32>();
        for chunk in chunks {
            let bytes = _mm256_loadu_si256(chunk.as_ptr().cast());
            for (sum, mask) in acc.iter_mut().zip([0xff, 0xff00, 0xff0000]) {
                let values = _mm256_and_si256(bytes, _mm256_set1_epi32(mask));
                *sum = _mm256_add_epi64(*sum, _mm256_sad_epu8(values, zero));
            }
        }
        tail
    };
    let mut sums = acc.map(|v| {
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), v);
        lanes.into_iter().sum::<u64>()
    });
    for pixel in tail.chunks_exact(channels) {
        for i in 0..3 {
            sums[i] += pixel[i] as u64;
        }
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_conversion_preserves_partial_blocks() {
        if !std::is_x86_feature_detected!("ssse3") {
            return;
        }
        let rgb: Vec<[u8; 3]> = (0..(512 * 1024 + 49))
            .map(|i| [i as u8, (i / 31) as u8, (i / 256) as u8])
            .collect();
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                let rgba = unsafe { add_alpha(&rgb, 173) };
                assert_eq!(rgba.len(), 4 * rgb.len());
                for (actual, &[r, g, b]) in rgba.chunks_exact(4).zip(&rgb) {
                    assert_eq!(actual, [r, g, b, 173]);
                }
                let restored = unsafe { remove_alpha(rgba.as_chunks().0) };
                assert_eq!(restored, rgb.as_flattened());
            });
    }

    #[test]
    fn packed_pixels_match_scalar_for_every_tail() {
        let pixels: Vec<u8> = (0..4101).map(|i| (i * 109 + i / 7) as u8).collect();
        // Offsets exercise unaligned loads, including a partial last block.
        for offset in [0, 1, 7] {
            for n in (0..=97).chain([511, 1023]) {
                let rgb = &pixels[offset..offset + n * 3];
                let rgba = &pixels[offset..offset + n * 4];
                if std::is_x86_feature_detected!("ssse3") {
                    for alpha in [0, 127, 255] {
                        let expected: Vec<u8> = rgb
                            .chunks_exact(3)
                            .flat_map(|p| [p[0], p[1], p[2], alpha])
                            .collect();
                        assert_eq!(unsafe { add_alpha(rgb.as_chunks().0, alpha) }, expected);
                    }
                    let expected: Vec<u8> = rgba
                        .chunks_exact(4)
                        .flat_map(|p| [p[0], p[1], p[2]])
                        .collect();
                    assert_eq!(unsafe { remove_alpha(rgba.as_chunks().0) }, expected);
                }
                if std::is_x86_feature_detected!("avx2") {
                    for (data, channels) in [(rgb, 3), (rgba, 4)] {
                        let expected = std::array::from_fn(|c| {
                            data.chunks_exact(channels)
                                .map(|p| u64::from(p[c]))
                                .sum::<u64>()
                        });
                        assert_eq!(unsafe { sum_channels(data, channels) }, expected);
                    }
                }
            }
        }
    }
}
