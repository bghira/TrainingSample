use anyhow::Result;
use ndarray::{Array3, ArrayView3};

#[cfg(feature = "opencv")]
use opencv::{
    core::{AlgorithmHint, Mat},
    imgproc::{cvt_color, resize, COLOR_RGB2GRAY, INTER_LANCZOS4, INTER_LINEAR},
    prelude::*,
};

/// OpenCV-powered batch resize operations for maximum performance parity
#[cfg(feature = "opencv")]
pub struct OpenCVBatchProcessor;

#[cfg(feature = "opencv")]
impl Default for OpenCVBatchProcessor {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "opencv")]
impl OpenCVBatchProcessor {
    pub fn new() -> Self {
        Self
    }

    /// Batch resize using OpenCV's optimized implementation (benchmark winner)
    pub fn batch_resize_images(
        &self,
        images: &[ArrayView3<u8>],
        target_sizes: &[(u32, u32)], // (width, height)
    ) -> Result<Vec<Array3<u8>>> {
        self.batch_resize_images_with_interpolation(images, target_sizes, INTER_LINEAR)
    }

    fn batch_resize_images_with_interpolation(
        &self,
        images: &[ArrayView3<u8>],
        target_sizes: &[(u32, u32)], // (width, height)
        interpolation: i32,
    ) -> Result<Vec<Array3<u8>>> {
        use rayon::prelude::*;

        if images.len() != target_sizes.len() {
            anyhow::bail!("Number of images and target sizes must match");
        }

        let resize_one = |(image, &(width, height))| {
            self.resize_single_opencv(image, width, height, interpolation)
        };
        if Self::parallelize_resize(images, target_sizes, interpolation) {
            images
                .par_iter()
                .zip(target_sizes)
                .map(resize_one)
                .collect()
        } else {
            images.iter().zip(target_sizes).map(resize_one).collect()
        }
    }

    fn parallelize_resize(
        images: &[ArrayView3<u8>],
        target_sizes: &[(u32, u32)],
        interpolation: i32,
    ) -> bool {
        // Let OpenCV parallelize large outputs internally. Smaller resizes
        // benefit from working across images once scheduling costs amortize.
        const MAX_IMAGE_PIXELS: u64 = 256 * 256;
        const MIN_BATCH_PIXELS: u64 = 2 * MAX_IMAGE_PIXELS;
        let mut pixels = 0u64;
        for (image, &(width, height)) in images.iter().zip(target_sizes) {
            let area = u64::from(width) * u64::from(height);
            if area > MAX_IMAGE_PIXELS {
                return false;
            }
            // Same-size copies do not incur interpolation work.
            if image.dim() != (height as usize, width as usize, 3) {
                pixels = pixels.saturating_add(area);
            }
        }
        if pixels < MIN_BATCH_PIXELS {
            return false;
        }
        // On mixed ARM cores a short linear resize can finish before Rayon
        // wakes workers on both clusters. Lanczos is more expensive per pixel.
        if interpolation == INTER_LINEAR
            && pixels <= 4 * MAX_IMAGE_PIXELS
            && crate::arm_batch::has_mixed_cores()
        {
            return false;
        }
        rayon::current_num_threads() > 1
    }

    /// Batch video resize using OpenCV
    pub fn batch_resize_videos(
        &self,
        videos: &[ndarray::ArrayView4<u8>],
        target_sizes: &[(u32, u32)], // (width, height)
    ) -> Result<Vec<ndarray::Array4<u8>>> {
        if videos.len() != target_sizes.len() {
            anyhow::bail!("Number of videos and target sizes must match");
        }

        let mut results = Vec::with_capacity(videos.len());

        for (video, &(target_width, target_height)) in videos.iter().zip(target_sizes.iter()) {
            let (frames, src_height, src_width, channels) = video.dim();
            if channels != 3 {
                anyhow::bail!("Only 3-channel RGB videos are supported");
            }

            let src_height = i32::try_from(src_height)?;
            let src_width = i32::try_from(src_width)?;
            let dst_height = i32::try_from(target_height)?;
            let dst_width = i32::try_from(target_width)?;
            let mut video_result = ndarray::Array4::<u8>::zeros((
                frames,
                target_height as usize,
                target_width as usize,
                channels,
            ));
            let output = video_result
                .as_slice_mut()
                .ok_or_else(|| anyhow::anyhow!("Output video is not contiguous"))?;
            // At exactly half scale INTER_LINEAR samples aligned 2x2 blocks.
            // No block crosses a frame boundary, so OpenCV can schedule all
            // rows in one call. Bound the stacked dimensions by its i32 limits.
            let (video, src_height, dst_height) = if frames > 1
                && dst_height > 0
                && dst_width > 0
                && dst_height.checked_mul(2) == Some(src_height)
                && dst_width.checked_mul(2) == Some(src_width)
                && video.is_standard_layout()
                && video.len() <= i32::MAX as usize
            {
                let rows = src_height as usize * frames;
                (
                    video
                        .view()
                        .into_shape_with_order((1, rows, src_width as usize, channels))?,
                    rows as i32,
                    (rows / 2) as i32,
                )
            } else {
                (video.view(), src_height, dst_height)
            };
            let output_frame_len = (dst_height as usize)
                .checked_mul(target_width as usize)
                .and_then(|pixels| pixels.checked_mul(channels))
                .ok_or_else(|| anyhow::anyhow!("Target video dimensions are too large"))?;

            for frame_idx in 0..video.dim().0 {
                let frame = video.index_axis(ndarray::Axis(0), frame_idx);
                let input = frame
                    .as_slice()
                    .ok_or_else(|| anyhow::anyhow!("Video frame data is not contiguous"))?;
                let output_offset = frame_idx
                    .checked_mul(output_frame_len)
                    .ok_or_else(|| anyhow::anyhow!("Target video dimensions are too large"))?;
                let output_end = output_offset
                    .checked_add(output_frame_len)
                    .ok_or_else(|| anyhow::anyhow!("Target video dimensions are too large"))?;
                let output_len = output.len();
                let output_frame = output.get_mut(output_offset..output_end).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Output frame {} range {}..{} exceeds the video buffer length {}",
                        frame_idx,
                        output_offset,
                        output_end,
                        output_len
                    )
                })?;

                let src_mat = unsafe {
                    Mat::new_rows_cols_with_data_unsafe(
                        src_height,
                        src_width,
                        opencv::core::CV_8UC3,
                        input.as_ptr() as *mut std::ffi::c_void,
                        opencv::core::Mat_AUTO_STEP,
                    )?
                };
                let mut dst_mat = unsafe {
                    Mat::new_rows_cols_with_data_unsafe(
                        dst_height,
                        dst_width,
                        opencv::core::CV_8UC3,
                        output_frame.as_mut_ptr() as *mut std::ffi::c_void,
                        opencv::core::Mat_AUTO_STEP,
                    )?
                };

                resize(
                    &src_mat,
                    &mut dst_mat,
                    opencv::core::Size::new(dst_width, dst_height),
                    0.0,
                    0.0,
                    INTER_LINEAR,
                )?;
            }

            results.push(video_result);
        }

        Ok(results)
    }

    /// Batch resize using OpenCV's optimized LANCZOS4 implementation
    pub fn batch_resize_lanczos4(
        &self,
        images: &[ArrayView3<u8>],
        target_sizes: &[(u32, u32)], // (width, height)
    ) -> Result<Vec<Array3<u8>>> {
        self.batch_resize_images_with_interpolation(images, target_sizes, INTER_LANCZOS4)
    }

    /// Single image resize using OpenCV
    fn resize_single_opencv(
        &self,
        image: &ArrayView3<u8>,
        target_width: u32,
        target_height: u32,
        interpolation: i32,
    ) -> Result<Array3<u8>> {
        let (height, width, channels) = image.dim();

        if channels != 3 {
            anyhow::bail!("Only 3-channel RGB images are supported");
        }

        let data_slice = image
            .as_slice()
            .ok_or_else(|| anyhow::anyhow!("Image data is not contiguous"))?;
        let src_height = i32::try_from(height)
            .map_err(|_| anyhow::anyhow!("Source height {} exceeds OpenCV's limit", height))?;
        let src_width = i32::try_from(width)
            .map_err(|_| anyhow::anyhow!("Source width {} exceeds OpenCV's limit", width))?;
        let dst_height = i32::try_from(target_height).map_err(|_| {
            anyhow::anyhow!("Target height {} exceeds OpenCV's limit", target_height)
        })?;
        let dst_width = i32::try_from(target_width)
            .map_err(|_| anyhow::anyhow!("Target width {} exceeds OpenCV's limit", target_width))?;

        if !data_slice.is_empty() && src_width == dst_width && src_height == dst_height {
            // Match OpenCV's same-size copy without allocating a zeroed buffer.
            return Ok(image.to_owned());
        }

        // OpenCV only needs lightweight Mat headers here. Point them at the
        // ndarray storage so resize can read the input and write the final
        // output without copying either full image through an intermediate Mat.
        let src_mat = unsafe {
            Mat::new_rows_cols_with_data_unsafe(
                src_height,
                src_width,
                opencv::core::CV_8UC3,
                data_slice.as_ptr() as *mut std::ffi::c_void,
                opencv::core::Mat_AUTO_STEP,
            )?
        };

        let mut result =
            Array3::<u8>::zeros((target_height as usize, target_width as usize, channels));
        let mut dst_mat = unsafe {
            Mat::new_rows_cols_with_data_unsafe(
                dst_height,
                dst_width,
                opencv::core::CV_8UC3,
                result.as_mut_ptr() as *mut std::ffi::c_void,
                opencv::core::Mat_AUTO_STEP,
            )?
        };

        resize(
            &src_mat,
            &mut dst_mat,
            opencv::core::Size::new(dst_width, dst_height),
            0.0,
            0.0,
            interpolation,
        )?;

        Ok(result)
    }

    // Single video resize function removed - now using batch_resize_videos for all operations

    /// Batch luminance calculation using OpenCV's cvtColor
    pub fn batch_calculate_luminance_opencv(&self, images: &[ArrayView3<u8>]) -> Result<Vec<f64>> {
        images
            .iter()
            .map(|image| self.calculate_luminance_single_opencv(image))
            .collect()
    }

    /// Single image luminance using OpenCV
    fn calculate_luminance_single_opencv(&self, image: &ArrayView3<u8>) -> Result<f64> {
        let (_height, _width, channels) = image.dim();

        if channels != 3 {
            anyhow::bail!("Only 3-channel RGB images are supported");
        }

        // Convert to OpenCV Mat
        let src_mat = self.ndarray_to_mat(image)?;

        // Convert to grayscale using OpenCV's optimized implementation
        let mut gray_mat = Mat::default();
        cvt_color(
            &src_mat,
            &mut gray_mat,
            COLOR_RGB2GRAY,
            0,
            AlgorithmHint::ALGO_HINT_ACCURATE,
        )?;

        // Calculate mean (luminance)
        let mean_scalar = opencv::core::mean(&gray_mat, &opencv::core::no_array())?;
        Ok(mean_scalar[0])
    }

    /// Convert ndarray to OpenCV Mat (optimized for performance)
    fn ndarray_to_mat(&self, image: &ArrayView3<u8>) -> Result<Mat> {
        let (height, width, channels) = image.dim();

        if channels != 3 {
            anyhow::bail!("Only 3-channel RGB images are supported");
        }

        let data_slice = image
            .as_slice()
            .ok_or_else(|| anyhow::anyhow!("Image data is not contiguous"))?;

        // ULTRA-OPTIMIZED: Create Mat directly from contiguous data using bulk copy
        let mut mat = Mat::new_size_with_default(
            opencv::core::Size::new(width as i32, height as i32),
            opencv::core::CV_8UC3,
            opencv::core::Scalar::default(),
        )?;

        // Use bulk memory copy instead of pixel-by-pixel copying
        unsafe {
            let dst_ptr = mat.ptr_mut(0)?;
            std::ptr::copy_nonoverlapping(data_slice.as_ptr(), dst_ptr, height * width * channels);
        }

        Ok(mat)
    }
}

// HIGH-PERFORMANCE RESIZE WRAPPERS (REPLACE METAL GPU FUNCTIONS)
// These provide the same API as the removed Metal functions but use OpenCV

#[cfg(feature = "opencv")]
pub fn resize_bilinear_opencv(
    image: &ArrayView3<u8>,
    target_width: u32,
    target_height: u32,
) -> Result<Array3<u8>> {
    let processor = OpenCVBatchProcessor::new();
    processor.resize_single_opencv(image, target_width, target_height, INTER_LINEAR)
}

#[cfg(feature = "opencv")]
pub fn resize_lanczos4_opencv(
    image: &ArrayView3<u8>,
    target_width: u32,
    target_height: u32,
) -> Result<Array3<u8>> {
    let processor = OpenCVBatchProcessor::new();
    processor.resize_single_opencv(image, target_width, target_height, INTER_LANCZOS4)
}

#[cfg(not(feature = "opencv"))]
pub fn resize_bilinear_opencv(
    _image: &ArrayView3<u8>,
    _target_width: u32,
    _target_height: u32,
) -> Result<Array3<u8>> {
    anyhow::bail!("OpenCV feature not enabled. Rebuild with --features opencv")
}

#[cfg(not(feature = "opencv"))]
pub fn resize_lanczos4_opencv(
    _image: &ArrayView3<u8>,
    _target_width: u32,
    _target_height: u32,
) -> Result<Array3<u8>> {
    anyhow::bail!("OpenCV feature not enabled. Rebuild with --features opencv")
}

/// Fallback implementations when OpenCV is not available
#[cfg(not(feature = "opencv"))]
pub struct OpenCVBatchProcessor;

#[cfg(not(feature = "opencv"))]
impl Default for OpenCVBatchProcessor {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(not(feature = "opencv"))]
impl OpenCVBatchProcessor {
    pub fn new() -> Self {
        Self
    }

    pub fn batch_resize_images(
        &self,
        _images: &[ArrayView3<u8>],
        _target_sizes: &[(u32, u32)],
    ) -> Result<Vec<Array3<u8>>> {
        anyhow::bail!("OpenCV feature not enabled. Rebuild with --features opencv")
    }

    pub fn batch_resize_videos(
        &self,
        _videos: &[ndarray::ArrayView4<u8>],
        _target_sizes: &[(u32, u32)],
    ) -> Result<Vec<ndarray::Array4<u8>>> {
        anyhow::bail!("OpenCV feature not enabled. Rebuild with --features opencv")
    }

    pub fn batch_resize_lanczos4(
        &self,
        _images: &[ArrayView3<u8>],
        _target_sizes: &[(u32, u32)],
    ) -> Result<Vec<Array3<u8>>> {
        anyhow::bail!("OpenCV feature not enabled. Rebuild with --features opencv")
    }

    pub fn batch_calculate_luminance_opencv(&self, _images: &[ArrayView3<u8>]) -> Result<Vec<f64>> {
        anyhow::bail!("OpenCV feature not enabled. Rebuild with --features opencv")
    }
}
