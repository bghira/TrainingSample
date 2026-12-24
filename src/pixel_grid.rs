//! Exact RGB cell geometry. Coordinates are (row, column), sizes are (width, height).
use ndarray::Array2;
use rayon::prelude::*;

type AxisPair<T> = (T, T);
type Size = (usize, usize);

#[derive(Debug)]
#[cfg_attr(feature = "python-bindings", pyo3::pyclass(frozen))]
pub struct PixelGrid {
    pub pixel_size: Option<usize>,
    pub inferred_size: Option<usize>,
    pub offset: AxisPair<Option<usize>>,
    pub boundary_fraction: AxisPair<Option<f64>>,
    pub uniform_color: Option<(u8, u8, u8)>,
    pub white_fraction: f64,
    pub black_fraction: f64,
    pub cell_mismatch: Option<Array2<f32>>,
}

fn validate(rgb: &[u8], width: usize, height: usize) -> Result<(), &'static str> {
    if width == 0
        || height == 0
        || width.checked_mul(height).and_then(|n| n.checked_mul(3)) != Some(rgb.len())
    {
        return Err("Expected a nonempty packed RGB image with width * height * 3 bytes.");
    }
    Ok(())
}

// Compare all three channels without short-circuiting so LLVM can vectorize rows.
fn differs([r, g, b]: [u8; 3], [r0, g0, b0]: [u8; 3]) -> bool {
    (r != r0) | (g != g0) | (b != b0)
}

fn count_row(
    pixels: &[[u8; 3]],
    above: &[[u8; 3]],
    cols: &mut [usize],
    repeats: usize,
) -> (usize, usize, usize) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") {
        // Runtime dispatch enables LLVM to vectorize both loops with AVX2.
        return unsafe { count_row_avx2(pixels, above, cols, repeats) };
    }
    count_edges(pixels, above, cols, repeats)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn count_row_avx2(
    pixels: &[[u8; 3]],
    above: &[[u8; 3]],
    cols: &mut [usize],
    repeats: usize,
) -> (usize, usize, usize) {
    count_edges(pixels, above, cols, repeats)
}

#[inline(always)]
fn count_edges(
    pixels: &[[u8; 3]],
    above: &[[u8; 3]],
    cols: &mut [usize],
    repeats: usize,
) -> (usize, usize, usize) {
    let (mut light, mut dark) = (0, 0);
    let mut changes = 0;
    for (&pixel, &prev) in pixels.iter().zip(above) {
        changes += usize::from(differs(pixel, prev));
        let [r, g, b] = pixel;
        light += usize::from(r.min(g).min(b) >= 242);
        dark += usize::from(r.max(g).max(b) <= 13);
    }
    for ((&pixel, &left), count) in pixels[1..].iter().zip(pixels).zip(&mut cols[1..]) {
        *count += usize::from(differs(pixel, left)) * repeats;
    }
    (changes, light, dark)
}

fn spacing(edges: &[usize]) -> Option<usize> {
    let mut seams = edges
        .iter()
        .enumerate()
        .filter_map(|(i, &n)| (n > 0).then_some(i));
    let mut previous = seams.next()?;
    let mut pitch = seams.next()? - previous;
    previous += pitch;
    let mut repeated = false;
    for position in seams {
        let mut gap = position - previous;
        while gap != 0 {
            (pitch, gap) = (gap, pitch % gap);
        }
        if pitch == 1 {
            return None;
        }
        previous = position;
        repeated = true;
    }
    (repeated && pitch > 1).then_some(pitch)
}

fn phase(edges: &[usize], size: usize) -> (Option<usize>, Option<f64>) {
    let mut bins = vec![0; size];
    for (i, &count) in edges.iter().enumerate() {
        bins[i % size] += count;
    }
    let total: usize = bins.iter().sum();
    if total == 0 {
        return (Some(0), None);
    }
    let strongest = *bins.iter().max().unwrap();
    let mut peaks = bins
        .iter()
        .enumerate()
        .filter_map(|(i, &n)| (n == strongest).then_some(i));
    let first = peaks.next();
    (
        first.filter(|_| peaks.next().is_none()),
        Some(strongest as f64 / total as f64),
    )
}

fn mismatches(rgb: &[u8], width: usize, height: usize, size: usize) -> Array2<f32> {
    let cols = width / size;
    let mut fractions = Array2::zeros((height / size, cols));
    fractions
        .as_slice_mut()
        .unwrap()
        .par_chunks_mut(cols)
        .enumerate()
        .for_each(|(row, cells)| {
            let mut colors = Vec::<[u8; 3]>::new();
            for (col, value) in cells.iter_mut().enumerate() {
                let start = (row * width + col) * size * 3;
                let lines = || {
                    (0..size).map(|i| {
                        let pos = start + i * width * 3;
                        &rgb[pos..pos + size * 3]
                    })
                };
                if lines().all(|line| {
                    line.chunks_exact(3)
                        .all(|pixel| pixel == &rgb[start..start + 3])
                }) {
                    continue;
                }
                colors.clear();
                for line in lines() {
                    colors.extend(line.chunks_exact(3).map(|p| [p[0], p[1], p[2]]));
                }
                colors.sort_unstable();
                let mode = colors
                    .chunk_by(|a, b| a == b)
                    .map(|run| run.len())
                    .max()
                    .unwrap();
                *value = 1.0 - mode as f32 / colors.len() as f32;
            }
        });
    fractions
}

impl PixelGrid {
    pub fn analyze_rgb(
        rgb: &[u8],
        width: usize,
        height: usize,
        label: Option<usize>,
        measure_cells: bool,
    ) -> Result<Self, &'static str> {
        validate(rgb, width, height)?;
        if label.is_some_and(|p| p == 0 || p > width.min(height)) {
            return Err("pixel_size must be positive and fit inside the image.");
        }
        // A row and column histogram suffices for every candidate pitch.
        let mut rows = vec![0usize; height];
        let mut cols = vec![0usize; width];
        let (mut white, mut black) = (0usize, 0usize);
        // Consecutive identical rows share horizontal edges and color counts.
        // Only the first row in a run can differ vertically from its predecessor.
        let stride = width * 3;
        let mut lines = rgb.chunks_exact(stride).enumerate().peekable();
        // The first row has no vertical edge.
        let mut above = rgb[..stride].as_chunks::<3>().0;
        while let Some((y, line)) = lines.next() {
            let mut repeats = 1;
            while lines.next_if(|&(_, next)| line == next).is_some() {
                repeats += 1;
            }
            let (pixels, _) = line.as_chunks::<3>();
            let (changes, light, dark) = count_row(pixels, above, &mut cols, repeats);
            rows[y] = changes;
            white += light * repeats;
            black += dark * repeats;
            above = pixels;
        }
        let uniform_color =
            (rows.iter().chain(&cols).all(|&n| n == 0)).then_some((rgb[0], rgb[1], rgb[2]));
        let inferred_size = spacing(&rows).filter(|&pitch| spacing(&cols) == Some(pitch));
        let pixel_size = label.or(inferred_size);
        let ((y, vertical), (x, horizontal)) = match pixel_size {
            Some(size) => (phase(&rows, size), phase(&cols, size)),
            None => ((None, None), (None, None)),
        };
        let count = (width * height) as f64;
        Ok(Self {
            pixel_size,
            inferred_size,
            offset: (y, x),
            boundary_fraction: (vertical, horizontal),
            uniform_color,
            white_fraction: white as f64 / count,
            black_fraction: black as f64 / count,
            cell_mismatch: pixel_size.filter(|_| measure_cells).map(|p| {
                // When changes occur only on the origin-aligned grid, every
                // pixel within each cell has the same value.
                let aligned = |edges: &[usize]| {
                    edges
                        .chunks(p)
                        .all(|chunk| chunk[1..].iter().all(|&v| v == 0))
                };
                if aligned(&rows) && aligned(&cols) {
                    Array2::zeros((height / p, width / p))
                } else {
                    mismatches(rgb, width, height, p)
                }
            }),
        })
    }

    pub fn snap(
        &self,
        requested: (isize, isize),
        image: Size,
        target: Size,
    ) -> Result<Size, &'static str> {
        let size = self
            .pixel_size
            .ok_or("Cannot infer pixel_size. Supply an explicit label.")?;
        let align = |start: isize,
                     offset: Option<usize>,
                     fraction: Option<f64>,
                     extent: usize,
                     length: usize| {
            if length == 0 || length % size != 0 {
                return Err("Target must contain whole pixel cells.");
            }
            if fraction.is_some_and(|x| x != 1.) {
                return Err("Image has color changes inside the proposed pixel_size grid.");
            }
            let offset = offset.ok_or("Ambiguous pixel grid offset.")?;
            let room = extent
                .checked_sub(length)
                .and_then(|limit| limit.checked_sub(offset))
                .ok_or("No whole-cell crop fits the image at this offset.")?;
            let desired = (start.max(0) as usize).saturating_sub(offset);
            let index = desired.saturating_add((size - 1) / 2) / size;
            Ok(offset + index.min(room / size) * size)
        };
        Ok((
            align(
                requested.0,
                self.offset.0,
                self.boundary_fraction.0,
                image.1,
                target.1,
            )?,
            align(
                requested.1,
                self.offset.1,
                self.boundary_fraction.1,
                image.0,
                target.0,
            )?,
        ))
    }
}

#[cfg(feature = "python-bindings")]
mod python {
    use super::*;
    use numpy::PyArray2;
    use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

    #[pymethods]
    impl PixelGrid {
        #[staticmethod]
        #[pyo3(signature=(rgb, width, height, pixel_size=None, *, measure_cells=false))]
        fn analyze(
            py: Python<'_>,
            rgb: &[u8],
            width: usize,
            height: usize,
            pixel_size: Option<usize>,
            measure_cells: bool,
        ) -> PyResult<Self> {
            py.detach(|| Self::analyze_rgb(rgb, width, height, pixel_size, measure_cells))
                .map_err(PyValueError::new_err)
        }

        /// Test a batch of immutable packed RGB byte strings, stopping at the first differing pixel.
        #[staticmethod]
        fn uniform_batch(py: Python<'_>, images: Vec<Bound<'_, PyBytes>>) -> PyResult<Vec<bool>> {
            let rows: Vec<_> = images.iter().map(|im| im.as_bytes()).collect();
            if rows.iter().any(|r| r.is_empty() || r.len() % 3 != 0) {
                return Err(PyValueError::new_err("Expected packed RGB bytes."));
            }
            Ok(py.detach(|| {
                rows.par_iter()
                    .map(|r| r[3..] == r[..r.len() - 3])
                    .collect()
            }))
        }

        #[getter]
        fn pixel_size(&self) -> Option<usize> {
            self.pixel_size
        }
        #[getter]
        fn inferred_size(&self) -> Option<usize> {
            self.inferred_size
        }
        #[getter]
        fn offset(&self) -> AxisPair<Option<usize>> {
            self.offset
        }
        #[getter]
        fn boundary_fraction(&self) -> AxisPair<Option<f64>> {
            self.boundary_fraction
        }
        #[getter]
        fn white_fraction(&self) -> f64 {
            self.white_fraction
        }
        #[getter]
        fn black_fraction(&self) -> f64 {
            self.black_fraction
        }
        #[getter]
        fn uniform_color(&self) -> Option<(u8, u8, u8)> {
            self.uniform_color
        }
        #[getter]
        fn cell_mismatch<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f32>>> {
            self.cell_mismatch
                .as_ref()
                .map(|a| PyArray2::from_owned_array(py, a.clone()))
        }
        #[getter]
        fn crop_shift(&self) -> AxisPair<Option<isize>> {
            let delta = |offset: Option<usize>| {
                let p = self.pixel_size? as isize;
                let n = offset? as isize;
                Some(if 2 * n < p { n } else { n - p })
            };
            (delta(self.offset.0), delta(self.offset.1))
        }
        fn aligned_crop(
            &self,
            coordinates: (isize, isize),
            image_size: Size,
            target_size: Size,
        ) -> PyResult<Size> {
            self.snap(coordinates, image_size, target_size)
                .map_err(PyValueError::new_err)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solid_color_has_no_deducible_pitch() {
        let solid = [32, 41, 51].repeat(64);
        let grid = PixelGrid::analyze_rgb(&solid, 8, 8, None, true).unwrap();
        assert_eq!(grid.uniform_color, Some((32, 41, 51)));
        assert_eq!(grid.pixel_size, None);
        assert_eq!(grid.white_fraction, 0.);
        assert_eq!(grid.black_fraction, 0.);
        assert!(grid.snap((1, 0), (8, 8), (4, 4)).is_err());
        let grid = PixelGrid::analyze_rgb(
            &[242, 242, 242, 13, 13, 13, 12, 13, 14, 255, 241, 255],
            2,
            2,
            Some(2),
            true,
        )
        .unwrap();
        assert_eq!((grid.white_fraction, grid.black_fraction), (0.25, 0.25));
        assert_eq!(grid.cell_mismatch.unwrap()[[0, 0]], 0.75);
    }

    #[test]
    fn repeated_rows_preserve_edge_weights_and_partial_cells() {
        let dark = [13, 0, 12];
        let light = [242, 243, 255];
        let neutral = [242, 241, 255];
        let a = [dark, dark, light, light, light];
        let b = [dark, neutral, neutral, neutral, neutral];
        let rgb = [a, a, a, b, b, [dark; 5]];
        let grid =
            PixelGrid::analyze_rgb(rgb.as_flattened().as_flattened(), 5, 6, Some(2), true).unwrap();

        assert_eq!(grid.black_fraction, 13. / 30.);
        assert_eq!(grid.white_fraction, 9. / 30.);
        assert_eq!(grid.offset, (Some(1), Some(0)));
        assert_eq!(grid.boundary_fraction, (Some(1.), Some(3. / 5.)));
        assert_eq!(
            grid.cell_mismatch.unwrap(),
            ndarray::array![[0., 0.], [0.25, 0.5], [0.25, 0.5]]
        );

        let rgb = [a, a, [dark; 5], [dark; 5], a];
        let aligned =
            PixelGrid::analyze_rgb(rgb.as_flattened().as_flattened(), 5, 5, Some(2), true).unwrap();
        assert_eq!(aligned.cell_mismatch.unwrap(), Array2::<f32>::zeros((2, 2)));
    }

    #[test]
    fn phase_and_cell_modes_are_independent() {
        let mut rgb = Vec::new();
        for y in 0..32 {
            for x in 0..40 {
                rgb.extend_from_slice(&[(x + 1) / 4, (y + 2) / 4, 0]);
            }
        }
        let grid = PixelGrid::analyze_rgb(&rgb, 40, 32, None, true).unwrap();
        assert_eq!(grid.pixel_size, Some(4));
        assert_eq!(grid.offset, (Some(2), Some(3)));
        assert_eq!(grid.snap((0, 0), (40, 32), (24, 24)), Ok((2, 3)));
        assert_eq!(grid.snap((7, 15), (40, 32), (24, 24)), Ok((6, 15)));
        assert!(grid.snap((0, 0), (40, 32), (40, 32)).is_err());
        assert!(grid.cell_mismatch.unwrap().iter().all(|&v| v == 0.625));
        let labeled = PixelGrid::analyze_rgb(&rgb, 40, 32, Some(2), false).unwrap();
        assert_eq!(labeled.inferred_size, Some(4));
        assert_eq!(labeled.pixel_size, Some(2));
        assert!(labeled.cell_mismatch.is_none());
    }

    #[test]
    fn inconsistent_input_is_rejected() {
        assert!(PixelGrid::analyze_rgb(&[], 0, 0, None, false).is_err());
        assert!(PixelGrid::analyze_rgb(&[1, 2], 1, 1, None, false).is_err());
        assert!(PixelGrid::analyze_rgb(&[0; 12], 2, 2, Some(0), false).is_err());
        assert!(PixelGrid::analyze_rgb(&[0; 12], 2, 2, Some(3), false).is_err());
        assert!(PixelGrid::analyze_rgb(&[1; 3], usize::MAX, 1, None, false).is_err());
    }
}
