//! Minimal `.npy` reader/writer (little-endian f64 / i64 / f32, C order).
//! Used for dumping intermediates so they can be compared against the Python pipeline.

use anyhow::{bail, Context, Result};
use std::io::{Read, Write};
use std::path::Path;

fn header(descr: &str, shape: &[usize]) -> Vec<u8> {
    let shape_str = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => format!(
            "({})",
            shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")
        ),
    };
    let mut h = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
        descr, shape_str
    );
    let total = 10 + h.len() + 1;
    let pad = (64 - total % 64) % 64;
    h.push_str(&" ".repeat(pad));
    h.push('\n');
    let mut out = Vec::with_capacity(10 + h.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(h.len() as u16).to_le_bytes());
    out.extend_from_slice(h.as_bytes());
    out
}

pub fn write_f64(path: &Path, data: &[f64], shape: &[usize]) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(&header("<f8", shape))?;
    for v in data {
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

pub fn write_i64(path: &Path, data: &[i64], shape: &[usize]) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(&header("<i8", shape))?;
    for v in data {
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

pub fn write_2d(path: &Path, rows: &[Vec<f64>]) -> Result<()> {
    let n = rows.len();
    let m = if n > 0 { rows[0].len() } else { 0 };
    let mut flat = Vec::with_capacity(n * m);
    for r in rows {
        flat.extend_from_slice(r);
    }
    write_f64(path, &flat, &[n, m])
}

/// Read an npy file as f64 (accepts <f8, <f4, <i8, <i4). Returns (data, shape).
pub fn read_f64(path: &Path) -> Result<(Vec<f64>, Vec<usize>)> {
    let mut f = std::fs::File::open(path).with_context(|| format!("open {:?}", path))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)?;
    if &buf[..6] != b"\x93NUMPY" {
        bail!("not npy");
    }
    let major = buf[6];
    let (hlen, off) = if major == 1 {
        (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize, 12)
    };
    let h = std::str::from_utf8(&buf[off..off + hlen])?;
    let descr = h.split("'descr':").nth(1).unwrap().split('\'').nth(1).unwrap().to_string();
    if h.contains("'fortran_order': True") {
        bail!("fortran order unsupported");
    }
    let sh = h.split("'shape':").nth(1).unwrap();
    let sh = &sh[sh.find('(').unwrap() + 1..sh.find(')').unwrap()];
    let shape: Vec<usize> = sh
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect();
    let body = &buf[off + hlen..];
    let data: Vec<f64> = match descr.as_str() {
        "<f8" => body.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(),
        "<f4" => body
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        "<i8" => body
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        "<i4" => body
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        d => bail!("unsupported dtype {d}"),
    };
    Ok((data, shape))
}

/// Read a 2-D npy into rows.
pub fn read_2d(path: &Path) -> Result<Vec<Vec<f64>>> {
    let (d, s) = read_f64(path)?;
    if s.len() == 1 {
        return Ok(vec![d]);
    }
    let m = s[1];
    Ok(d.chunks(m.max(1)).map(|c| c.to_vec()).collect())
}
