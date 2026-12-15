//! The per-pixel work of `crosscheck` on the GPU (wgpu on Vulkan): the alignment search
//! (`align.wgsl`) and the neighbours' votes (`votes.wgsl`). Per plate, the warped neighbours
//! are uploaded once; the block shifts are picked on the CPU in between.
//!
//! The alignment sums add the same values in the same order as the CPU, and Vulkan requires
//! correctly rounded f32 addition and subtraction (abs, min and max are exact), so the
//! shifts are the same. The votes are too, except where a line mean (a division, which
//! Vulkan allows to be off by an ulp or two) lands exactly on a threshold.

use super::{BLOCK, EXTREME_MARGIN, COARSE_T, FINE_T, LINE_T, Lines, Plate, Votes, WITNESS_TEX};
use anyhow::{Context, Result, bail};
use std::sync::{Condvar, Mutex};

/// Plates on the GPU at once (each holds about 10 MB per neighbour there).
const SLOTS: usize = 8;

/// A compute device with the pipelines. Shared by all threads; each call has its own buffers.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    align: wgpu::ComputePipeline,
    shift: wgpu::ComputePipeline,
    votes: wgpu::ComputePipeline,
    free: Mutex<usize>,
    freed: Condvar,
    pub name: String,
}

impl Gpu {
    /// The first hardware Vulkan adapter, high-performance preferred.
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .context("no Vulkan adapter")?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            bail!("only a software Vulkan adapter ({})", info.name);
        }
        let available = adapter.limits();
        let required_limits = wgpu::Limits {
            max_storage_buffer_binding_size: available.max_storage_buffer_binding_size,
            max_buffer_size: available.max_buffer_size,
            max_storage_buffers_per_shader_stage: 12,
            ..wgpu::Limits::default()
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("crosscheck"), required_limits, ..Default::default() }))?;
        let pipeline = |source: &str, entry: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(entry), source: wgpu::ShaderSource::Wgsl(source.into()) });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let align = pipeline(include_str!("align.wgsl"), "main");
        let shift = pipeline(include_str!("votes.wgsl"), "shift");
        let votes = pipeline(include_str!("votes.wgsl"), "votes");
        Ok(Self { device, queue, align, shift, votes, free: Mutex::new(SLOTS), freed: Condvar::new(), name: info.name })
    }

    /// The votes of the warped neighbours `warped` on `plate` (as `votes` after aligning).
    pub fn votes(&self, plate: &Plate, blocks: &[Option<Vec<usize>>], warped: &[[Vec<f32>; 3]]) -> Result<Votes> {
        let npix = plate.w * plate.h;
        if warped.is_empty() {
            return Ok(Votes { seen: vec![0; npix], strong: vec![0; npix], weak: vec![0; npix] });
        }
        let _slot = self.slot();
        let n = warped.len();
        let s = plate.max_shift();
        let side = 2 * s as usize + 1;
        let (pw, plen) = (plate.w + 2 * s as usize, (plate.w + 2 * s as usize) * (plate.h + 2 * s as usize));
        let (mut pts, mut ranges) = (Vec::new(), Vec::with_capacity(2 * blocks.len()));
        for b in blocks {
            let start = pts.len();
            pts.extend(b.iter().flatten().map(|&i| i as u32));
            ranges.extend([start as u32, (pts.len() - start) as u32]);
        }
        // Buffers can't be empty.
        if pts.is_empty() {
            pts.push(0);
        }
        // Fine, coarse and tex of every neighbour, padded: the alignment reads the fine third.
        let mut padded = vec![f32::NAN; 3 * n * plen];
        for k in 0..3 {
            for (o, w) in warped.iter().enumerate() {
                let dst = &mut padded[(k * n + o) * plen..][..plen];
                for y in 0..plate.h {
                    dst[(y + s as usize) * pw + s as usize..][..plate.w].copy_from_slice(&w[k][y * plate.w..][..plate.w]);
                }
            }
        }
        let padded = self.upload("padded", bytemuck::cast_slice(&padded), wgpu::BufferUsages::STORAGE);

        // 1. Alignment sums, best shifts on the CPU.
        let cells = n * blocks.len() * side * side;
        let params = [plate.w as u32, side as u32, pw as u32, plen as u32, blocks.len() as u32, 0, 0, 0];
        let sums = self.output("sums", 4 * cells);
        let counts = self.output("counts", 4 * cells);
        let buffers = [
            &self.upload("params", bytemuck::cast_slice(&params), wgpu::BufferUsages::UNIFORM),
            &self.upload("fine", bytemuck::cast_slice(&plate.fine), wgpu::BufferUsages::STORAGE),
            &self.upload("pts", bytemuck::cast_slice(&pts), wgpu::BufferUsages::STORAGE),
            &self.upload("ranges", bytemuck::cast_slice(&ranges), wgpu::BufferUsages::STORAGE),
            &padded,
            &sums,
            &counts,
        ];
        let t0 = std::time::Instant::now();
        let read = self.run(&self.align, &buffers, [(side * side).div_ceil(64) as u32, blocks.len() as u32, n as u32], &[&sums, &counts])?;
        super::stage(7, t0);
        let (sums, counts): (Vec<f32>, &[u32]) = (read[0].iter().map(|&b| f32::from_bits(b)).collect(), &read[1]);
        let shifts = side * side;
        let mut smooth = Vec::with_capacity(2 * n * blocks.len());
        for o in 0..n {
            let best: Vec<Option<(isize, isize)>> = blocks
                .iter()
                .enumerate()
                .map(|(b, pts)| {
                    let cell = (o * blocks.len() + b) * shifts;
                    Plate::best_shift(&sums[cell..cell + shifts], &counts[cell..cell + shifts], pts.as_ref()?.len(), s)
                })
                .collect();
            smooth.extend(plate.smooth_shifts(&best).into_iter().flat_map(|(dx, dy)| [dx as i32, dy as i32]));
        }

        // 2. Aligned neighbours, then the votes.
        let lines = Lines::new(plate.sim.scale());
        let line_len = lines.dirs[0].len();
        let dirs: Vec<i32> = lines.dirs.iter().flatten().flat_map(|&(dx, dy)| [dx as i32, dy as i32]).collect();
        let u = |v: usize| (v as u32).to_le_bytes();
        let f = |v: f32| v.to_le_bytes();
        let params: Vec<u8> = [
            u(plate.w),
            u(plate.h),
            u(plate.tolerance()),
            u(n),
            u(s as usize),
            u(pw),
            u(plen),
            u(plate.w.div_ceil(BLOCK)),
            u(blocks.len()),
            u(npix),
            u(line_len),
            u(0),
            f(FINE_T[0]),
            f(FINE_T[1]),
            f(COARSE_T[0]),
            f(COARSE_T[1]),
            f(LINE_T[0]),
            f(LINE_T[1]),
            f(WITNESS_TEX),
            f(EXTREME_MARGIN),
        ]
        .concat();
        let valid: Vec<u32> = plate.valid.iter().map(|&v| v as u32).collect();
        let dir: Vec<u32> = plate.line_dir.iter().map(|&k| k as u32).collect();
        let aligned = self.output("aligned", 4 * 3 * n * npix);
        let votes = self.output("votes", 4 * npix);
        let s = wgpu::BufferUsages::STORAGE;
        let buffers = [
            &self.upload("params", &params, wgpu::BufferUsages::UNIFORM),
            &self.upload("smooth", bytemuck::cast_slice(&smooth), s),
            &padded,
            &aligned,
            &self.upload("pfine", bytemuck::cast_slice(&plate.fine), s),
            &self.upload("pcoarse", bytemuck::cast_slice(&plate.coarse), s),
            &self.upload("ptex", bytemuck::cast_slice(&plate.tex), s),
            &self.upload("pvalid", bytemuck::cast_slice(&valid), s),
            &self.upload("pline", bytemuck::cast_slice(&plate.line), s),
            &self.upload("pdir", bytemuck::cast_slice(&dir), s),
            &self.upload("dirs", bytemuck::cast_slice(&dirs), s),
            &votes,
        ];
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let groups = npix.div_ceil(64) as u32;
        self.pass(&mut encoder, &self.shift, &buffers, &[0, 1, 2, 3], [groups, n as u32, 1]);
        self.pass(&mut encoder, &self.votes, &buffers, &[0, 3, 4, 5, 6, 7, 8, 9, 10, 11], [groups, 1, 1]);
        let t0 = std::time::Instant::now();
        let read = self.finish(encoder, &[&votes])?;
        super::stage(8, t0);
        let packed = &read[0];
        Ok(Votes {
            seen: packed.iter().map(|&v| v as u8).collect(),
            strong: packed.iter().map(|&v| (v >> 8) as u8).collect(),
            weak: packed.iter().map(|&v| (v >> 16) as u8).collect(),
        })
    }

    /// Waits for a free slot; held until dropped.
    fn slot(&self) -> Slot<'_> {
        let mut free = self.free.lock().unwrap();
        while *free == 0 {
            free = self.freed.wait(free).unwrap();
        }
        *free -= 1;
        Slot(self)
    }

    fn upload(&self, label: &str, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.len() as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buf, 0, bytes);
        buf
    }

    fn output(&self, label: &str, size: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Records a dispatch of `pipeline` with `buffers[k]` at binding `k` for the bindings in
    /// `used` (the layout derived from the shader has only those its entry point uses).
    fn pass(&self, encoder: &mut wgpu::CommandEncoder, pipeline: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer], used: &[usize], groups: [u32; 3]) {
        let layout = pipeline.get_bind_group_layout(0);
        let entries: Vec<wgpu::BindGroupEntry> =
            used.iter().map(|&k| wgpu::BindGroupEntry { binding: k as u32, resource: buffers[k].as_entire_binding() }).collect();
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
    }

    /// One dispatch using all of `buffers`, then `outputs` read back.
    fn run(&self, pipeline: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer], groups: [u32; 3], outputs: &[&wgpu::Buffer]) -> Result<Vec<Vec<u32>>> {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let all: Vec<usize> = (0..buffers.len()).collect();
        self.pass(&mut encoder, pipeline, buffers, &all, groups);
        self.finish(encoder, outputs)
    }

    /// Submits `encoder` with copies of `outputs` and reads them back.
    fn finish(&self, mut encoder: wgpu::CommandEncoder, outputs: &[&wgpu::Buffer]) -> Result<Vec<Vec<u32>>> {
        let staging: Vec<wgpu::Buffer> = outputs
            .iter()
            .map(|b| {
                let st = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("read"),
                    size: b.size(),
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                encoder.copy_buffer_to_buffer(b, 0, &st, 0, b.size());
                st
            })
            .collect();
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        for b in &staging {
            let tx = tx.clone();
            b.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap_or(()));
        }
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        for _ in &staging {
            rx.recv()??;
        }
        Ok(staging
            .iter()
            .map(|b| bytemuck::pod_collect_to_vec(&b.slice(..).get_mapped_range()))
            .collect())
    }
}

/// A reserved GPU slot (see `Gpu::slot`).
struct Slot<'a>(&'a Gpu);

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        *self.0.free.lock().unwrap() += 1;
        self.0.freed.notify_one();
    }
}
