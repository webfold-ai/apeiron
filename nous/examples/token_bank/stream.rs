//! Token streams, document ranges and spectral helpers.

use crate::*;

/// Read a little-endian `u32` file.
/// A read-only mapping of a little-endian `u32` token file.
///
/// The fit walks the token stream several times and keeps the count tables in anonymous memory;
/// reading the stream into a `Vec` would charge it twice against the same cap. A file mapping is
/// reclaimable page cache, so the token bytes compete with the tables only while they are hot.
pub(crate) struct MappedU32 {
    #[cfg(unix)]
    pub(crate) ptr: *mut libc::c_void,
    #[cfg(unix)]
    pub(crate) len: usize,
    #[cfg(not(unix))]
    owned: Vec<u32>,
}

#[cfg(unix)]
impl MappedU32 {
    pub(crate) fn open(path: &str) -> Result<Self, Box<dyn Error>> {
        if cfg!(target_endian = "big") {
            return Err("MappedU32 needs a little-endian host".into());
        }
        let file = File::open(path)?;
        let bytes = file.metadata()?.len();
        if bytes % 4 != 0 {
            return Err(format!("{path} is not a u32 stream").into());
        }
        let len = usize::try_from(bytes / 4)?;
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
            });
        }
        // SAFETY: `file` is open for reading, the offset is page-aligned and the length is the
        // file's own byte length; the mapping is private and read-only. The pointer is checked
        // against `MAP_FAILED` before it is stored, and `Drop` unmaps exactly this range.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                bytes as usize,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(Self { ptr, len })
    }

    pub(crate) fn as_slice(&self) -> &[u32] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: the mapping is at least `len * 4` readable bytes, page-aligned by `mmap`, and
        // the host is little-endian, so the file's `u32` bytes have the expected representation.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u32>(), self.len) }
    }
}

#[cfg(not(unix))]
impl MappedU32 {
    pub(crate) fn open(path: &str) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            owned: read_u32s(path)?,
        })
    }

    pub(crate) fn as_slice(&self) -> &[u32] {
        &self.owned
    }
}

#[cfg(unix)]
impl Drop for MappedU32 {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: the pointer and length are the ones `mmap` returned and `as_slice` exposed;
            // no slice outlives this object because `as_slice` borrows `self`.
            unsafe {
                libc::munmap(self.ptr, self.len * 4);
            }
        }
    }
}

pub(crate) fn read_u32s(path: &str) -> Result<Vec<u32>, Box<dyn Error>> {
    let raw = std::fs::read(path)?;
    if raw.len() % 4 != 0 {
        return Err(format!("{path} is not a u32 stream").into());
    }
    let mut out = Vec::with_capacity(raw.len() / 4);
    for chunk in raw.as_chunks::<4>().0 {
        out.push(u32::from_le_bytes(*chunk));
    }
    Ok(out)
}

/// The `(start, end)` ranges of the NUL-delimited documents.
pub(crate) fn doc_ranges(tokens: &[u32]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for i in 0..=tokens.len() {
        if i == tokens.len() || tokens[i] == u32::MAX {
            if i > start {
                out.push((start, i));
            }
            start = i + 1;
        }
    }
    out
}

/// The Jacobi eigenvalues of a symmetric matrix, descending.
#[allow(
    clippy::many_single_char_names,
    reason = "the rotation indices p, q, the matrix a, its order n and the rotation t, c, s are \
              the standard Jacobi notation"
)]
pub(crate) fn jacobi(mut a: [[f64; MAX_HEADS]; MAX_HEADS], n: usize) -> Vec<f64> {
    for _ in 0..64 {
        let mut off = 0.0;
        for p in 0..n {
            for q in p + 1..n {
                off += a[p][q] * a[p][q];
            }
        }
        if off < 1e-20 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p][q];
                if apq.abs() < 1e-20 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if theta >= 0.0 {
                    1.0 / (theta + (theta * theta + 1.0).sqrt())
                } else {
                    -1.0 / (-theta + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                let app = a[p][p];
                let aqq = a[q][q];
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r][p];
                        let arq = a[r][q];
                        a[r][p] = c * arp - s * arq;
                        a[p][r] = a[r][p];
                        a[r][q] = s * arp + c * arq;
                        a[q][r] = a[r][q];
                    }
                }
            }
        }
    }
    let mut values: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
    values.sort_by(|x, y| y.partial_cmp(x).unwrap_or(std::cmp::Ordering::Equal));
    values
}

/// Roy–Vetterli effective rank; `energy` squares the eigenvalues.
pub(crate) fn erank(values: &[f64], n: usize, energy: bool) -> f64 {
    let weight = |value: f64| {
        let value = value.max(0.0);
        if energy {
            value * value
        } else {
            value
        }
    };
    let total: f64 = values.iter().take(n).map(|&value| weight(value)).sum();
    if total <= 0.0 {
        return 0.0;
    }
    let mut entropy = 0.0;
    for &value in values.iter().take(n) {
        let p = weight(value) / total;
        if p > 0.0 {
            entropy -= p * p.ln();
        }
    }
    entropy.exp()
}

/// Cumulative eigenvalue energy through the first `k` components.
pub(crate) fn cumulative(values: &[f64], n: usize, k: usize) -> f64 {
    let total: f64 = values.iter().take(n).map(|value| value.max(0.0)).sum();
    if total <= 0.0 {
        return 0.0;
    }
    values
        .iter()
        .take(k.min(n))
        .map(|value| value.max(0.0))
        .sum::<f64>()
        / total
}
