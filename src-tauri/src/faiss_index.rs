//! Pure-Rust reader and fast nearest-neighbor searcher for RVC FAISS `.index` files.
//! Supports both `IndexIVFFlat` (`IwFl`) and `IndexFlatL2` / `IndexFlat` (`IxF2`, `IxFl`)
//! with zero C++ / cmake / libfaiss dependencies.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub struct FaissIndex {
    pub dim: usize,
    pub ntotal: usize,
    /// Coarse k-means centroids `[nlist * dim]` (empty for flat index)
    centroids: Vec<f32>,
    centroid_half_norms: Vec<f32>,
    /// Inverted lists of vectors: each entry is `[list_len * dim]`
    lists: Vec<Vec<f32>>,
    list_half_norms: Vec<Vec<f32>>,
}

fn read_exact_bytes<R: Read>(r: &mut R, n: usize) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32_vec<R: Read>(r: &mut R, count: usize) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0_f32; count];
    // Safe byte slice view on little-endian architectures (x86_64 / aarch64)
    #[cfg(target_endian = "little")]
    {
        let byte_len = count * std::mem::size_of::<f32>();
        let byte_slice =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, byte_len) };
        r.read_exact(byte_slice).map_err(|e| e.to_string())?;
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut b = [0u8; 4];
        for slot in &mut out {
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            *slot = f32::from_le_bytes(b);
        }
    }
    Ok(out)
}

#[inline]
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let chunks_a = a.chunks_exact(8);
    let chunks_b = b.chunks_exact(8);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();

    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;

    for (ca, cb) in chunks_a.zip(chunks_b) {
        s0 += ca[0] * cb[0] + ca[4] * cb[4];
        s1 += ca[1] * cb[1] + ca[5] * cb[5];
        s2 += ca[2] * cb[2] + ca[6] * cb[6];
        s3 += ca[3] * cb[3] + ca[7] * cb[7];
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        total += x * y;
    }
    total
}

fn compute_half_norms(vecs: &[f32], dim: usize) -> Vec<f32> {
    if dim == 0 {
        return Vec::new();
    }
    vecs.chunks_exact(dim)
        .map(|v| 0.5 * dot_product(v, v))
        .collect()
}

impl FaissIndex {
    pub fn load(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("Failed to open .index: {e}"))?;
        let mut r = BufReader::with_capacity(1024 * 1024, file);

        let magic = read_exact_bytes(&mut r, 4)?;
        let d = read_u32(&mut r)? as usize;
        let ntotal = read_u64(&mut r)? as usize;
        let _dummy1 = read_u64(&mut r)?;
        let _dummy2 = read_u64(&mut r)?;
        let _is_trained = read_u8(&mut r)?;
        let _metric = read_u32(&mut r)?;

        if d != 256 && d != 768 {
            return Err(format!("Unsupported FAISS index dimension: {d}"));
        }

        // Case 1: Flat index (`IxF2`, `IxFl`, `IxFI`)
        if &magic == b"IxF2" || &magic == b"IxFl" || &magic == b"IxFI" {
            let codes_len = read_u64(&mut r)? as usize;
            if codes_len != ntotal * d {
                return Err(format!(
                    "Flat index codes_len mismatch: {codes_len} vs {}",
                    ntotal * d
                ));
            }
            let flat_vecs = read_f32_vec(&mut r, codes_len)?;
            let norms = compute_half_norms(&flat_vecs, d);
            return Ok(Self {
                dim: d,
                ntotal,
                centroids: Vec::new(),
                centroid_half_norms: Vec::new(),
                lists: vec![flat_vecs],
                list_half_norms: vec![norms],
            });
        }

        // Case 2: IndexIVFFlat (`IwFl`)
        if &magic != b"IwFl" {
            return Err(format!(
                "Unsupported FAISS index format magic: {:?}",
                String::from_utf8_lossy(&magic)
            ));
        }

        let nlist = read_u64(&mut r)? as usize;
        let _nprobe = read_u64(&mut r)?;

        // Coarse quantizer header
        let q_magic = read_exact_bytes(&mut r, 4)?;
        if &q_magic != b"IxF2" && &q_magic != b"IxFl" && &q_magic != b"IxFI" {
            return Err(format!(
                "Unsupported IVF coarse quantizer: {:?}",
                String::from_utf8_lossy(&q_magic)
            ));
        }
        let qd = read_u32(&mut r)? as usize;
        let qntotal = read_u64(&mut r)? as usize;
        let _qd1 = read_u64(&mut r)?;
        let _qd2 = read_u64(&mut r)?;
        let _q_trained = read_u8(&mut r)?;
        let _q_metric = read_u32(&mut r)?;
        let q_codes_len = read_u64(&mut r)? as usize;

        if qd != d || q_codes_len != qntotal * d {
            return Err("Invalid IVF coarse quantizer dimensions".to_string());
        }
        let centroids = read_f32_vec(&mut r, q_codes_len)?;
        let centroid_half_norms = compute_half_norms(&centroids, d);

        // DirectMap
        let dm_type = read_u8(&mut r)?;
        let dm_array_len = read_u64(&mut r)?;
        if dm_array_len > 0 {
            r.seek(SeekFrom::Current((dm_array_len * 8) as i64))
                .map_err(|e| e.to_string())?;
        }
        if dm_type == 2 {
            // Hashtable pairs
            let ht_len = read_u64(&mut r)?;
            if ht_len > 0 {
                r.seek(SeekFrom::Current((ht_len * 16) as i64))
                    .map_err(|e| e.to_string())?;
            }
        }

        // ArrayInvertedLists (`ilar`)
        let inv_magic = read_exact_bytes(&mut r, 4)?;
        if &inv_magic != b"ilar" {
            return Err(format!(
                "Unsupported FAISS inverted list magic: {:?}",
                String::from_utf8_lossy(&inv_magic)
            ));
        }
        let inv_nlist = read_u64(&mut r)? as usize;
        let code_size = read_u64(&mut r)? as usize;
        if inv_nlist != nlist || code_size != d * 4 {
            return Err(format!(
                "IVF inverted list mismatch: nlist={inv_nlist}/{nlist}, code_size={code_size}"
            ));
        }

        let list_type = read_exact_bytes(&mut r, 4)?;
        let mut sizes = vec![0usize; nlist];
        if &list_type == b"full" {
            let sizes_len = read_u64(&mut r)? as usize;
            for i in 0..sizes_len.min(nlist) {
                sizes[i] = read_u64(&mut r)? as usize;
            }
        } else if &list_type == b"sprs" {
            let pairs_u64 = read_u64(&mut r)? as usize;
            let n_pairs = pairs_u64 / 2;
            for _ in 0..n_pairs {
                let idx = read_u64(&mut r)? as usize;
                let sz = read_u64(&mut r)? as usize;
                if idx < nlist {
                    sizes[idx] = sz;
                }
            }
        } else {
            return Err("Unknown FAISS inverted list size format".to_string());
        }

        let mut lists = Vec::with_capacity(nlist);
        let mut list_half_norms = Vec::with_capacity(nlist);

        for &sz in &sizes {
            if sz == 0 {
                lists.push(Vec::new());
                list_half_norms.push(Vec::new());
            } else {
                let vecs = read_f32_vec(&mut r, sz * d)?;
                // Skip `sz` int64 IDs
                r.seek(SeekFrom::Current((sz * 8) as i64))
                    .map_err(|e| e.to_string())?;
                let norms = compute_half_norms(&vecs, d);
                lists.push(vecs);
                list_half_norms.push(norms);
            }
        }

        Ok(Self {
            dim: d,
            ntotal,
            centroids,
            centroid_half_norms,
            lists,
            list_half_norms,
        })
    }

    /// Blends each `[dim]` frame of `feats` (`[n_frames * dim]`) with top-8 nearest neighbors
    /// from the FAISS index using RVC's inverse-squared-L2 weighting.
    pub fn blend_features(&self, feats: &mut [f32], index_rate: f32) {
        let rate = index_rate.clamp(0.0, 1.0);
        if rate <= 0.001 || self.ntotal == 0 || self.dim == 0 {
            return;
        }
        let d = self.dim;
        const NPROBE: usize = 3;
        const TOP_K: usize = 8;

        let mut retrieved = vec![0.0_f32; d];

        for query in feats.chunks_exact_mut(d) {
            let q_half_norm = 0.5 * dot_product(query, query);

            // Step 1: Select candidate inverted lists
            let mut probe_lists: [usize; NPROBE] = [0; NPROBE];
            let probe_count = if self.centroids.is_empty() {
                probe_lists[0] = 0;
                1
            } else {
                let mut best_c = [(f32::INFINITY, 0usize); NPROBE];
                for (c_idx, (c_vec, &c_hnorm)) in self
                    .centroids
                    .chunks_exact(d)
                    .zip(self.centroid_half_norms.iter())
                    .enumerate()
                {
                    if self.lists[c_idx].is_empty() {
                        continue;
                    }
                    // Half L2^2 = 0.5*||q||^2 + 0.5*||c||^2 - dot(q, c)
                    let half_dist = q_half_norm + c_hnorm - dot_product(query, c_vec);
                    if half_dist < best_c[NPROBE - 1].0 {
                        best_c[NPROBE - 1] = (half_dist, c_idx);
                        for j in (1..NPROBE).rev() {
                            if best_c[j].0 < best_c[j - 1].0 {
                                best_c.swap(j, j - 1);
                            } else {
                                break;
                            }
                        }
                    }
                }
                let mut n = 0;
                for &(dist, idx) in &best_c {
                    if dist.is_finite() {
                        probe_lists[n] = idx;
                        n += 1;
                    }
                }
                n
            };

            if probe_count == 0 {
                continue;
            }

            // Step 2: Find top-K nearest vectors across probed lists
            let mut top_k = [(f32::INFINITY, 0usize, 0usize); TOP_K];
            for &l_idx in &probe_lists[..probe_count] {
                let l_vecs = &self.lists[l_idx];
                let l_norms = &self.list_half_norms[l_idx];
                for (v_idx, (vec_slice, &v_hnorm)) in
                    l_vecs.chunks_exact(d).zip(l_norms.iter()).enumerate()
                {
                    let dist_sq =
                        (2.0 * (q_half_norm + v_hnorm - dot_product(query, vec_slice))).max(1e-6);
                    if dist_sq < top_k[TOP_K - 1].0 {
                        top_k[TOP_K - 1] = (dist_sq, l_idx, v_idx);
                        for j in (1..TOP_K).rev() {
                            if top_k[j].0 < top_k[j - 1].0 {
                                top_k.swap(j, j - 1);
                            } else {
                                break;
                            }
                        }
                    }
                }
            }

            // Step 3: Weighted average by (1 / dist_sq)^2 (standard RVC formula)
            retrieved.fill(0.0);
            let mut weight_sum = 0.0_f32;
            for &(dist_sq, l_idx, v_idx) in &top_k {
                if !dist_sq.is_finite() {
                    continue;
                }
                let w = (1.0 / dist_sq).powi(2);
                weight_sum += w;
                let v_slice = &self.lists[l_idx][v_idx * d..(v_idx + 1) * d];
                for i in 0..d {
                    retrieved[i] += w * v_slice[i];
                }
            }

            if weight_sum > 1e-12 {
                let inv_w = 1.0 / weight_sum;
                let keep = 1.0 - rate;
                for i in 0..d {
                    query[i] = rate * (retrieved[i] * inv_w) + keep * query[i];
                }
            }
        }
    }
}
