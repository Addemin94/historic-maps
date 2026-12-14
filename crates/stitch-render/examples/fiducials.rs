//! Shows fiducial removal: writes `<out>/<name>` with the original left and the cleaned
//! plate right.
//!
//! ```text
//! cargo run --release -p stitch-render --example fiducials -- <out dir> <image>...
//! ```

use stitch_render::fiducials;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = std::path::PathBuf::from(&args[0]);
    std::fs::create_dir_all(&out)?;
    for path in &args[1..] {
        let img = image::open(path)?.to_luma8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let mut px: Vec<f32> = img.iter().map(|&v| v as f32).collect();
        let t = std::time::Instant::now();
        let star = fiducials::remove(&mut px, w, h);
        println!("{path}: {:.0?} {:?}", t.elapsed(), star.as_ref().map(|s| (s.cx as i64, s.cy as i64, s.rays.iter().map(|r| r.1 as i64).collect::<Vec<_>>())));
        let mut both = image::GrayImage::new(2 * w as u32 + 8, h as u32);
        image::imageops::replace(&mut both, &img, 0, 0);
        let clean = image::GrayImage::from_raw(w as u32, h as u32, px.iter().map(|&v| v.clamp(0.0, 255.0) as u8).collect()).unwrap();
        image::imageops::replace(&mut both, &clean, w as i64 + 8, 0);
        both.save(out.join(std::path::Path::new(path).file_name().unwrap()))?;
    }
    Ok(())
}
