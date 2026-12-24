use anyhow::Result;
use image::ImageReader;

pub fn load_image_from_path(path: &str) -> Result<Vec<u8>> {
    Ok(std::fs::read(path)?)
}

pub fn load_and_decode_image(path: &str) -> Result<image::DynamicImage> {
    let img = ImageReader::open(path)?.decode()?;
    Ok(img)
}
