use super::{read_gguf_string, read_u32_le, read_u64_le};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    io::{Read, Seek, SeekFrom},
};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct Layout {
    pub elements: u64,
    pub bytes: u64,
    pub expert_bytes: u64,
    pub lookup_bytes: u64,
    pub by_type: BTreeMap<u32, u64>,
    pub layers: BTreeMap<u32, u64>,
    pub file_type: Option<u64>,
}

// Offsets include inter-tensor padding. Read directory records only, never weight data.
pub(super) fn inspect(
    r: &mut (impl Read + Seek),
    count: u64,
    alignment: u64,
    file_type: Option<u64>,
) -> Option<Layout> {
    if !(1..=200_000).contains(&count) || !alignment.is_power_of_two() || alignment > 65536 {
        return None;
    }
    let mut out = Layout {
        file_type,
        ..Default::default()
    };
    let mut entries = Vec::new();
    for _ in 0..count {
        let name = read_gguf_string(r, 512).ok()??;
        let dims = read_u32_le(r).ok()?;
        if !(1..=4).contains(&dims) {
            return None;
        }
        let mut n = 1u64;
        for _ in 0..dims {
            n = n.checked_mul(read_u64_le(r).ok()?)?;
        }
        if n == 0 {
            return None;
        }
        out.elements = out.elements.checked_add(n)?;
        let ty = read_u32_le(r).ok()?;
        let off = read_u64_le(r).ok()?;
        let layer = name
            .strip_prefix("blk.")
            .and_then(|s| s.split('.').next()?.parse::<u32>().ok());
        entries.push((
            off,
            ty,
            layer,
            name.contains("_exps."),
            name.contains("token_embd."),
        ));
    }
    let start = r
        .stream_position()
        .ok()?
        .checked_next_multiple_of(alignment)?;
    out.bytes = r.seek(SeekFrom::End(0)).ok()?.checked_sub(start)?;
    entries.sort_unstable();
    if entries[0].0 != 0 {
        return None;
    }
    for (i, &(offset, ty, layer, expert, lookup)) in entries.iter().enumerate() {
        let size = entries
            .get(i + 1)
            .map_or(out.bytes, |e| e.0)
            .checked_sub(offset)?;
        if size == 0 || offset % alignment != 0 {
            return None;
        }
        *out.by_type.entry(ty).or_default() += size;
        if let Some(l) = layer {
            *out.layers.entry(l).or_default() += size
        }
        if expert {
            out.expert_bytes += size
        } else if lookup {
            out.lookup_bytes += size
        }
    }
    Some(out)
}

#[test]
fn separates_lookup_and_experts() {
    let mut data = vec![];
    for (name, off) in [
        ("blk.0.ffn_up_exps.weight", 32u64),
        ("per_layer_token_embd.weight", 0),
    ] {
        data.extend((name.len() as u64).to_le_bytes());
        data.extend(name.as_bytes());
        data.extend(1u32.to_le_bytes());
        data.extend(32u64.to_le_bytes());
        data.extend(12u32.to_le_bytes());
        data.extend(off.to_le_bytes());
    }
    data.resize(data.len().next_multiple_of(32) + 96, 0);
    let mut r = std::io::Cursor::new(data);
    let l = inspect(&mut r, 2, 32, None).unwrap();
    assert_eq!(
        (l.elements, l.expert_bytes, l.lookup_bytes, l.layers[&0]),
        (64, 64, 32, 64)
    );
    r.set_position(0);
    assert!(inspect(&mut r, 3, 32, None).is_none());
}
