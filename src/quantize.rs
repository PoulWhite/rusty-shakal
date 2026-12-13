//! Palette quantization: median-cut (Heckbert, 1982) and a simple k-means.
//!
//! Both algorithms work on RGB only; alpha is preserved separately by the caller.

use std::collections::{HashMap, HashSet};

use clap::ValueEnum;
use image::RgbaImage;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::Rng;
use rand::SeedableRng;

/// Number of pixels sampled by k-means. A full-resolution photo has too many
/// pixels for the naive O(pixels * k * iterations) loop, while 20k samples are
/// more than enough to recover a palette.
const KMEANS_MAX_SAMPLES: usize = 20_000;
const KMEANS_ITERATIONS: usize = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum QuantizeMode {
    /// Classic Heckbert median-cut
    #[value(name = "median-cut")]
    MedianCut,
    /// Simplified k-means with seeded random initialization
    #[value(name = "kmeans")]
    Kmeans,
}

/// An RGB palette. Its length is always in `1..=256`, so a palette index fits
/// into a `u8` (which is required by indexed PNG and GIF).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Palette {
    pub colors: Vec<[u8; 3]>,
}

impl Palette {
    pub fn len(&self) -> usize {
        self.colors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.colors.is_empty()
    }
}

/// Quantizes `image` to at most `colors` colors with the selected algorithm.
pub fn quantize(image: &RgbaImage, colors: usize, mode: QuantizeMode, seed: u64) -> Palette {
    let target = colors.clamp(2, 256);
    match mode {
        QuantizeMode::MedianCut => median_cut(image, target),
        QuantizeMode::Kmeans => kmeans(image, target, seed),
    }
}

/// A box of RGB samples used by median-cut.
struct ColorBox {
    pixels: Vec<[u8; 3]>,
}

impl ColorBox {
    fn new(pixels: Vec<[u8; 3]>) -> Self {
        Self { pixels }
    }

    /// Per-channel extent of the box.
    fn ranges(&self) -> [u8; 3] {
        let mut min = [u8::MAX; 3];
        let mut max = [0u8; 3];
        for pixel in &self.pixels {
            for channel in 0..3 {
                min[channel] = min[channel].min(pixel[channel]);
                max[channel] = max[channel].max(pixel[channel]);
            }
        }
        [
            max[0].saturating_sub(min[0]),
            max[1].saturating_sub(min[1]),
            max[2].saturating_sub(min[2]),
        ]
    }

    /// The channel with the largest spread; ties prefer red, then green.
    fn widest_channel(&self) -> usize {
        let ranges = self.ranges();
        let mut channel = 0;
        for candidate in 1..3 {
            if ranges[candidate] > ranges[channel] {
                channel = candidate;
            }
        }
        channel
    }

    fn widest_range(&self) -> u8 {
        self.ranges().into_iter().max().unwrap_or(0)
    }

    fn average(&self) -> [u8; 3] {
        if self.pixels.is_empty() {
            return [0, 0, 0];
        }
        let mut sums = [0u64; 3];
        for pixel in &self.pixels {
            for channel in 0..3 {
                sums[channel] += pixel[channel] as u64;
            }
        }
        let count = self.pixels.len() as u64;
        [
            ((sums[0] + count / 2) / count) as u8,
            ((sums[1] + count / 2) / count) as u8,
            ((sums[2] + count / 2) / count) as u8,
        ]
    }

    /// Sorts the samples along the widest channel and splits them at the median
    /// sample (not the median color value). This keeps the two halves balanced
    /// by pixel count, which is what Heckbert's algorithm prescribes.
    fn split(mut self) -> (Self, Self) {
        let channel = self.widest_channel();
        self.pixels.sort_unstable_by_key(|pixel| pixel[channel]);
        let middle = self.pixels.len() / 2;
        let right = self.pixels.split_off(middle);
        (Self::new(self.pixels), Self::new(right))
    }
}

/// Heckbert median-cut, following the original 1982 paper:
///
/// 1. Put every pixel of the image into one color box.
/// 2. Repeatedly pick the box with the largest color extent (the longest side of
///    its RGB bounding box).
/// 3. Sort the pixels of that box along the channel with the largest spread and
///    split the box at the median pixel, producing two boxes.
/// 4. Stop when the requested number of boxes is reached (or when no box can be
///    split any further).
/// 5. The palette is the average color of each box.
pub fn median_cut(image: &RgbaImage, colors: usize) -> Palette {
    let target = colors.clamp(2, 256);
    let pixels = collect_pixels(image);
    if pixels.is_empty() {
        return Palette {
            colors: vec![[0, 0, 0]],
        };
    }

    let mut boxes = vec![ColorBox::new(pixels)];

    while boxes.len() < target {
        // Choose the splittable box with the largest extent. Boxes containing a
        // single repeated color have a zero extent and cannot contribute more
        // than one palette entry.
        let candidate = boxes
            .iter()
            .enumerate()
            .filter(|(_, b)| b.pixels.len() > 1 && b.widest_range() > 0)
            .max_by_key(|(_, b)| b.widest_range())
            .map(|(index, _)| index);

        let Some(index) = candidate else {
            break;
        };

        let color_box = boxes.swap_remove(index);
        let (left, right) = color_box.split();
        boxes.push(left);
        boxes.push(right);
    }

    let mut palette: Vec<[u8; 3]> = boxes.iter().map(ColorBox::average).collect();
    // Sorting makes the result deterministic regardless of box order, and
    // deduplication avoids wasting palette slots on identical averages.
    palette.sort_unstable();
    palette.dedup();
    if palette.is_empty() {
        palette.push([0, 0, 0]);
    }

    Palette { colors: palette }
}

/// Simplified k-means:
///
/// 1. Collect up to `KMEANS_MAX_SAMPLES` distinct opaque pixels.
/// 2. Pick `k` of them at random (seeded, therefore reproducible) as centroids.
/// 3. Assign every sample to the nearest centroid and recompute each centroid as
///    the mean of its cluster.
/// 4. Repeat a fixed number of times, stopping early when centroids stop moving.
///
/// Empty clusters are re-seeded with a random sample so they do not become
/// permanent dead palette entries.
pub fn kmeans(image: &RgbaImage, colors: usize, seed: u64) -> Palette {
    let target = colors.clamp(2, 256);
    let samples = sample_unique_pixels(image, KMEANS_MAX_SAMPLES);
    if samples.is_empty() {
        return Palette {
            colors: vec![[0, 0, 0]],
        };
    }

    let k = target.min(samples.len());
    let mut rng = StdRng::seed_from_u64(seed);

    let mut indices: Vec<usize> = (0..samples.len()).collect();
    indices.shuffle(&mut rng);
    let mut centroids: Vec<[f32; 3]> = indices[..k]
        .iter()
        .map(|&index| to_f32(samples[index]))
        .collect();

    for _ in 0..KMEANS_ITERATIONS {
        let mut sums = vec![[0.0f64; 3]; k];
        let mut counts = vec![0usize; k];

        for &sample in &samples {
            let cluster = nearest_centroid(&centroids, sample);
            for channel in 0..3 {
                sums[cluster][channel] += sample[channel] as f64;
            }
            counts[cluster] += 1;
        }

        let mut largest_shift = 0.0f32;
        for cluster in 0..k {
            let updated = if counts[cluster] > 0 {
                let count = counts[cluster] as f64;
                [
                    (sums[cluster][0] / count) as f32,
                    (sums[cluster][1] / count) as f32,
                    (sums[cluster][2] / count) as f32,
                ]
            } else {
                // Re-seed an empty cluster from a random sample.
                to_f32(samples[rng.gen_range(0..samples.len())])
            };
            largest_shift = largest_shift.max(distance_squared(centroids[cluster], updated).sqrt());
            centroids[cluster] = updated;
        }

        // Sub-pixel movement cannot change the 8-bit palette any more.
        if largest_shift < 0.5 {
            break;
        }
    }

    let mut palette: Vec<[u8; 3]> = centroids
        .iter()
        .map(|c| {
            [
                c[0].round().clamp(0.0, 255.0) as u8,
                c[1].round().clamp(0.0, 255.0) as u8,
                c[2].round().clamp(0.0, 255.0) as u8,
            ]
        })
        .collect();
    palette.sort_unstable();
    palette.dedup();
    if palette.is_empty() {
        palette.push([0, 0, 0]);
    }

    Palette { colors: palette }
}

/// Finds the palette entry closest to `rgb` using squared RGB distance.
///
/// Returns 0 for an empty palette; callers never pass one, but returning a valid
/// index is safer than panicking.
pub fn nearest_index(palette: &Palette, rgb: [u8; 3]) -> usize {
    let mut best_index = 0;
    let mut best_distance = u32::MAX;

    for (index, color) in palette.colors.iter().enumerate() {
        let dr = color[0] as i32 - rgb[0] as i32;
        let dg = color[1] as i32 - rgb[1] as i32;
        let db = color[2] as i32 - rgb[2] as i32;
        let distance = (dr * dr + dg * dg + db * db) as u32;
        if distance < best_distance {
            best_distance = distance;
            best_index = index;
        }
    }

    best_index
}

/// Maps every pixel to the index of its nearest palette color.
pub fn map_to_indices(image: &RgbaImage, palette: &Palette) -> Vec<u8> {
    let mut cache: HashMap<u32, u8> = HashMap::with_capacity(4096);
    let mut indices = Vec::with_capacity((image.width() * image.height()) as usize);

    for pixel in image.pixels() {
        let key = ((pixel[0] as u32) << 16) | ((pixel[1] as u32) << 8) | pixel[2] as u32;
        let index = *cache.entry(key).or_insert_with(|| {
            // Palette length is <= 256, so the cast to u8 is lossless.
            nearest_index(palette, [pixel[0], pixel[1], pixel[2]]) as u8
        });
        indices.push(index);
    }

    indices
}

/// Converts an indexed image back to RGBA, preserving the original alpha channel.
pub fn indices_to_image(
    indices: &[u8],
    palette: &Palette,
    width: u32,
    height: u32,
    alpha_source: &RgbaImage,
) -> RgbaImage {
    let mut data = Vec::with_capacity(indices.len() * 4);
    for (index, source) in indices.iter().zip(alpha_source.pixels()) {
        let color = palette.colors[*index as usize];
        data.extend_from_slice(&[color[0], color[1], color[2], source[3]]);
    }
    // The buffer length is exactly width * height * 4 by construction.
    RgbaImage::from_raw(width, height, data)
        .expect("indices and alpha source have matching dimensions")
}

/// Maps the image to the palette without dithering.
pub fn map_to_palette(image: &RgbaImage, palette: &Palette) -> RgbaImage {
    let indices = map_to_indices(image, palette);
    indices_to_image(&indices, palette, image.width(), image.height(), image)
}

/// Collects the RGB values of visible pixels. Fully transparent pixels are
/// ignored because their color is meaningless (skins often store black there).
fn collect_pixels(image: &RgbaImage) -> Vec<[u8; 3]> {
    let mut pixels = Vec::with_capacity((image.width() * image.height()) as usize);
    for pixel in image.pixels() {
        if pixel[3] > 0 {
            pixels.push([pixel[0], pixel[1], pixel[2]]);
        }
    }
    pixels
}

/// Samples distinct opaque pixels with a uniform stride.
fn sample_unique_pixels(image: &RgbaImage, max_samples: usize) -> Vec<[u8; 3]> {
    let total = (image.width() as usize) * (image.height() as usize);
    if total == 0 || max_samples == 0 {
        return Vec::new();
    }

    let stride = (total / max_samples).max(1);
    let mut seen: HashSet<[u8; 3]> = HashSet::with_capacity(max_samples);
    let mut samples = Vec::with_capacity(max_samples);

    for (position, pixel) in image.pixels().enumerate() {
        if position % stride != 0 || pixel[3] == 0 {
            continue;
        }
        let rgb = [pixel[0], pixel[1], pixel[2]];
        if seen.insert(rgb) {
            samples.push(rgb);
            if samples.len() >= max_samples {
                break;
            }
        }
    }

    samples
}

fn nearest_centroid(centroids: &[[f32; 3]], sample: [u8; 3]) -> usize {
    let mut best_index = 0;
    let mut best_distance = f32::MAX;
    for (index, centroid) in centroids.iter().enumerate() {
        let distance = distance_squared(*centroid, to_f32(sample));
        if distance < best_distance {
            best_distance = distance;
            best_index = index;
        }
    }
    best_index
}

fn to_f32(rgb: [u8; 3]) -> [f32; 3] {
    [rgb[0] as f32, rgb[1] as f32, rgb[2] as f32]
}

fn distance_squared(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    dr * dr + dg * dg + db * db
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    fn image_with_colors(colors: &[[u8; 3]], repeat: u32) -> RgbaImage {
        let width = colors.len() as u32 * repeat;
        let mut image = RgbaImage::new(width, 1);
        for (x, color) in colors.iter().enumerate() {
            for offset in 0..repeat {
                image.put_pixel(
                    x as u32 * repeat + offset,
                    0,
                    Rgba([color[0], color[1], color[2], 255]),
                );
            }
        }
        image
    }

    #[test]
    fn median_cut_finds_two_obvious_colors() {
        let image = image_with_colors(&[[250, 10, 10], [10, 10, 250]], 8);
        let palette = median_cut(&image, 2);
        assert_eq!(palette.len(), 2);
        assert!(palette.colors.contains(&[250, 10, 10]));
        assert!(palette.colors.contains(&[10, 10, 250]));
    }

    #[test]
    fn median_cut_never_exceeds_target() {
        let mut image = RgbaImage::new(16, 16);
        for (x, y, pixel) in image.enumerate_pixels_mut() {
            *pixel = Rgba([(x * 16) as u8, (y * 16) as u8, 128, 255]);
        }
        let palette = median_cut(&image, 16);
        assert!(palette.len() <= 16);
        assert!(!palette.is_empty());
    }

    #[test]
    fn kmeans_is_reproducible_with_same_seed() {
        let mut image = RgbaImage::new(32, 32);
        for (x, y, pixel) in image.enumerate_pixels_mut() {
            *pixel = Rgba([(x * 8) as u8, (y * 8) as u8, ((x + y) * 4) as u8, 255]);
        }
        let first = kmeans(&image, 8, 42);
        let second = kmeans(&image, 8, 42);
        assert_eq!(first, second);
        assert!(first.len() <= 8);
    }

    #[test]
    fn nearest_index_returns_exact_color() {
        let palette = Palette {
            colors: vec![[0, 0, 0], [255, 255, 255], [255, 0, 0]],
        };
        assert_eq!(nearest_index(&palette, [255, 0, 0]), 2);
        assert_eq!(nearest_index(&palette, [250, 5, 5]), 2);
        assert_eq!(nearest_index(&palette, [0, 0, 0]), 0);
    }

    #[test]
    fn mapping_uses_only_palette_colors_and_keeps_alpha() {
        let image = image_with_colors(&[[1, 2, 3], [200, 100, 50]], 2);
        let palette = median_cut(&image, 2);
        let mapped = map_to_palette(&image, &palette);
        for pixel in mapped.pixels() {
            assert!(palette.colors.contains(&[pixel[0], pixel[1], pixel[2]]));
            assert_eq!(pixel[3], 255);
        }
    }

    #[test]
    fn quantize_dispatches_both_algorithms() {
        let image = image_with_colors(&[[0, 0, 0], [255, 255, 255]], 4);
        let median = quantize(&image, 2, QuantizeMode::MedianCut, 1);
        let means = quantize(&image, 2, QuantizeMode::Kmeans, 1);
        assert_eq!(median.len(), 2);
        assert_eq!(means.len(), 2);
    }
}
