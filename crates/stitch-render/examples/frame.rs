//! Shows detected plate frame remnants: writes `<out>/<name>` with frame pixels in red.
//!
//! ```text
//! cargo run --release -p stitch-render --example frame -- <out dir> <image>...
//! ```

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = std::path::PathBuf::from(&args[0]);
    std::fs::create_dir_all(&out)?;
    for path in &args[1..] {
        let img = image::open(path)?.to_luma8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let px: Vec<f32> = img.iter().map(|&v| v as f32).collect();
        let dist = stitch_render::frame::detect(&px, w, h).map(|m| stitch_render::frame::distance(&m, w, h));
        println!("{path}: {}", if dist.is_some() { "frame" } else { "-" });
        let rgb = image::RgbImage::from_fn(w as u32, h as u32, |x, y| {
            let v = img.get_pixel(x, y).0[0];
            match &dist {
                Some(d) if d[y as usize * w + x as usize] == 0 => image::Rgb([255, 0, 0]),
                _ => image::Rgb([v, v, v]),
            }
        });
        rgb.save(out.join(std::path::Path::new(path).file_name().unwrap()))?;
    }
    Ok(())
}
