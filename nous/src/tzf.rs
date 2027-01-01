//! Borrowed TinyASR tensor directory. Offsets and scales stay in the original TZF storage.
//! Model-specific topology and language settings are validated by the consumer.
use std::collections::BTreeMap;

/// Checked tensor view. Row padding is included in the stored payload.
#[derive(Debug)]
pub struct Tensor<'a> {
    /// Logical shape in row-major order.
    pub shape: Vec<usize>,
    /// Original f32, signed i8 or offset-binary i4 bytes.
    pub data: &'a [u8],
    /// Original little-endian f16/f32 scales, empty for f32 weights.
    pub scales: &'a [u8],
    /// Width per code.
    pub bits: u8,
    /// Number of codes per scale, zero for float tensors.
    pub group: usize,
    /// Physical codes per row after padding.
    pub stride: usize,
}
impl Tensor<'_> {
    /// Signed weight before scaling. Reject padding and floating tensors.
    #[must_use]
    pub fn code(&self, row: usize, col: usize) -> Option<i8> {
        let rows = *self.shape.first()?;
        if row >= rows
            || col
                >= self.shape[1..]
                    .iter()
                    .try_fold(1usize, |n, &d| n.checked_mul(d))?
        {
            return None;
        }
        let p = row.checked_mul(self.stride)?.checked_add(col)?;
        match self.bits {
            4 => Some(((self.data.get(p / 2)? >> (4 * (p % 2))) & 15) as i8 - 8),
            8 => Some(*self.data.get(p)? as i8),
            _ => None,
        }
    }
}
/// A zero-copy model index, with names unique across all tensors.
#[derive(Debug)]
pub struct Archive<'a> {
    bytes: &'a [u8],
    /// Stored tensors by name.
    pub tensors: BTreeMap<&'a str, Tensor<'a>>,
    /// Token count.
    pub pieces: usize,
}
type R<T> = Result<T, &'static str>;
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> R<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or("length overflow")?;
        let s = self.bytes.get(self.pos..end).ok_or("truncated TZF")?;
        self.pos = end;
        Ok(s)
    }
    fn byte(&mut self) -> R<u8> {
        Ok(self.take(1)?[0])
    }
    fn num(&mut self) -> R<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(|_| "integer")?) as usize)
    }
    fn text(&mut self) -> R<&'a str> {
        let n = u16::from_le_bytes(self.take(2)?.try_into().map_err(|_| "length")?);
        std::str::from_utf8(self.take(usize::from(n))?).map_err(|_| "bad utf8")
    }
    fn align(&mut self) -> R<()> {
        self.take((4 - self.pos % 4) % 4)?;
        Ok(())
    }
}
fn mul(a: usize, b: usize) -> R<usize> {
    a.checked_mul(b).ok_or("TZF size overflow")
}
impl<'a> Archive<'a> {
    /// Validate sizes and index all stored groups without changing quantisation.
    pub fn parse(bytes: &'a [u8]) -> R<Self> {
        let mut r = Reader { bytes, pos: 0 };
        let magic = r.take(4)?;
        if &magic[..3] != b"TZF" || !(b'1'..=b'7').contains(&magic[3]) {
            return Err("TZF version");
        }
        for _ in 0..r.num()? {
            r.text()?;
            r.num()?;
        }
        if magic[3] >= b'3' {
            for _ in 0..r.num()? {
                r.text()?;
                r.text()?;
            }
        }
        let count = r.num()?;
        if !(1..=65536).contains(&count) {
            return Err("tensor count");
        }
        let mut tensors = BTreeMap::new();
        for _ in 0..count {
            let name = r.text()?;
            let kind = if magic[3] == b'1' { 0 } else { r.byte()? };
            let rank = r.byte()?;
            if rank > 16 {
                return Err("rank");
            }
            let shape = (0..rank).map(|_| r.num()).collect::<R<Vec<_>>>()?;
            let n = shape.iter().try_fold(1, |a, &d| mul(a, d))?;
            let tensor = match kind {
                0 => {
                    r.align()?;
                    let stride = n
                        .checked_div(shape.first().copied().unwrap_or(1))
                        .unwrap_or(0);
                    Tensor {
                        shape,
                        bits: 32,
                        group: 0,
                        stride,
                        data: r.take(mul(n, 4)?)?,
                        scales: &[],
                    }
                }
                1 => {
                    let bits = r.byte()?;
                    let group = r.num()?;
                    let st = r.byte()?;
                    let rows = *shape.first().ok_or("scalar integer")?;
                    if group == 0 || n == 0 || st > 1 {
                        return Err("quantisation");
                    }
                    let stride = mul((n / rows).div_ceil(group), group)?;
                    let total = mul(rows, stride)?;
                    r.align()?;
                    let data = r.take(match bits {
                        4 => total.div_ceil(2),
                        8 => total,
                        _ => return Err("width"),
                    })?;
                    r.align()?;
                    let scales = r.take(mul(total / group, if st == 1 { 2 } else { 4 })?)?;
                    Tensor {
                        shape,
                        data,
                        scales,
                        bits,
                        group,
                        stride,
                    }
                }
                _ => return Err("kind"),
            };
            if tensors.insert(name, tensor).is_some() {
                return Err("duplicate tensor");
            }
        }
        let pieces = r.num()?;
        for _ in 0..pieces {
            r.text()?;
        }
        if r.pos != bytes.len() {
            return Err("trailing bytes");
        }
        Ok(Self {
            bytes,
            tensors,
            pieces,
        })
    }
    /// Forward the original storage to a compatible backend.
    #[must_use]
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn odd_row() {
        let mut b = b"TZF2".to_vec();
        b.extend(0u32.to_le_bytes());
        b.extend(1u32.to_le_bytes());
        b.extend([1, 0, b'w', 1, 2]);
        b.extend(2u32.to_le_bytes());
        b.extend(3u32.to_le_bytes());
        b.push(4);
        b.extend(4u32.to_le_bytes());
        b.push(1);
        while b.len() % 4 != 0 {
            b.push(0)
        }
        b.extend([0xf0, 0x18, 0x78, 0xff]);
        b.extend([0, 60, 0, 60]);
        b.extend(0u32.to_le_bytes());
        let a = Archive::parse(&b).unwrap();
        let w = &a.tensors["w"];
        assert_eq!(w.code(0, 0), Some(-8));
        assert_eq!(w.code(0, 1), Some(7));
        assert_eq!(w.code(1, 0), Some(0));
        assert_eq!(w.code(1, 3), None);
        for n in 0..b.len() {
            assert!(Archive::parse(&b[..n]).is_err())
        }
        b.push(0);
        assert!(Archive::parse(&b).is_err());
    }
}
