//! Interpolating checkpoints that share a shape.
//!
//! `w = sum_i a_i w_i / sum_i a_i`, tensor by tensor, optionally rescaled so
//! each tensor keeps the length it has in one parent. Parameters are matched by
//! name, so a name or a shape that differs is an error rather than a silent
//! partial merge.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::{Device, Tensor, safetensors};

use super::{CONFIG_FILE, ModelConfig, WEIGHTS_FILE};

/// Writes the weighted interpolation of `checkpoints` into `out`.
///
/// `weights` are coefficients, one per checkpoint, not required to sum to 1.
/// `scale_to` names a checkpoint whose tensor lengths the result takes: each
/// merged tensor is multiplied by `parent_norm / merged_norm`, which undoes the
/// shrinking an average of differently-signed tensors suffers.
pub fn merge(
    checkpoints: &[PathBuf],
    weights: &[f64],
    scale_to: Option<usize>,
    out: &Path,
) -> Result<()> {
    if checkpoints.is_empty() {
        bail!("no checkpoints to merge");
    }
    if weights.len() != checkpoints.len() {
        bail!(
            "{} weights for {} checkpoints",
            weights.len(),
            checkpoints.len()
        );
    }
    if weights.iter().any(|weight| *weight < 0.0) {
        bail!("weights must not be negative");
    }
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        bail!("weights sum to zero");
    }
    if let Some(index) = scale_to
        && index >= checkpoints.len()
    {
        bail!(
            "scale_to {index} is outside {} checkpoints",
            checkpoints.len()
        );
    }

    let configs: Vec<ModelConfig> = checkpoints
        .iter()
        .map(|dir| ModelConfig::load(&dir.join(CONFIG_FILE)))
        .collect::<Result<_>>()?;
    if configs.windows(2).any(|pair| pair[0] != pair[1]) {
        bail!("checkpoints have different shapes; only equal shapes interpolate");
    }

    let device = Device::Cpu;
    let maps: Vec<HashMap<String, Tensor>> = checkpoints
        .iter()
        .map(|dir| {
            let path = dir.join(WEIGHTS_FILE);
            safetensors::load(&path, &device)
                .with_context(|| format!("reading weights from `{}`", path.display()))
        })
        .collect::<Result<_>>()?;

    let mut merged: HashMap<String, Tensor> = HashMap::new();
    for name in maps[0].keys() {
        let mut sum: Option<Tensor> = None;
        for (map, weight) in maps.iter().zip(weights) {
            let tensor = map
                .get(name)
                .with_context(|| format!("`{name}` is missing from a checkpoint"))?;
            let term = tensor.affine(*weight / total, 0.0)?;
            sum = Some(match sum {
                None => term,
                Some(accumulated) => accumulated.broadcast_add(&term)?,
            });
        }
        let mut value = sum.expect("at least one checkpoint was read");
        if let Some(index) = scale_to {
            let parent = maps[index]
                .get(name)
                .expect("the names were checked to agree");
            let parent_norm = length(parent)?;
            let merged_norm = length(&value)?;
            if merged_norm > 0.0 {
                value = value.affine(f64::from(parent_norm / merged_norm), 0.0)?;
            }
        }
        merged.insert(name.clone(), value);
    }

    std::fs::create_dir_all(out).with_context(|| format!("creating `{}`", out.display()))?;
    configs[0].save(&out.join(CONFIG_FILE))?;
    safetensors::save(&merged, out.join(WEIGHTS_FILE))
        .with_context(|| format!("writing `{}`", out.display()))?;
    Ok(())
}

/// L2 length of a tensor, as one number.
fn length(tensor: &Tensor) -> Result<f32> {
    Ok(tensor.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelVariant;

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("chess-distill-merge-{}-{name}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn config() -> ModelConfig {
        ModelConfig {
            d_model: 16,
            n_layers: 1,
            n_heads: 2,
            d_ff: 32,
            lookahead: None,
            plies: 1,
            variant: ModelVariant::Plain,
            encoding: None,
            planes: None,
        }
    }

    /// A checkpoint whose every parameter is `value`.
    fn write(dir: &Path, value: f32, config: &ModelConfig) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        config.save(&dir.join(CONFIG_FILE)).unwrap();
        let mut map = HashMap::new();
        map.insert(
            "weight".to_string(),
            Tensor::full(value, (2, 2), &Device::Cpu).unwrap(),
        );
        safetensors::save(&map, dir.join(WEIGHTS_FILE)).unwrap();
        dir.to_path_buf()
    }

    fn value(dir: &Path) -> f32 {
        let map = safetensors::load(dir.join(WEIGHTS_FILE), &Device::Cpu).unwrap();
        map["weight"]
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()[0]
    }

    #[test]
    fn equal_weights_average_the_parents() {
        let dir = temp_dir("average");
        let a = write(&dir.join("a"), 1.0, &config());
        let b = write(&dir.join("b"), 3.0, &config());
        let out = dir.join("out");
        merge(&[a, b], &[1.0, 1.0], None, &out).unwrap();
        assert!((value(&out) - 2.0).abs() < 1e-6);
    }

    #[test]
    fn unequal_weights_interpolate_between_the_parents() {
        let dir = temp_dir("weighted");
        let a = write(&dir.join("a"), 1.0, &config());
        let b = write(&dir.join("b"), 3.0, &config());
        let out = dir.join("out");
        // (3*1 + 1*3) / 4 = 1.5
        merge(&[a, b], &[3.0, 1.0], None, &out).unwrap();
        assert!((value(&out) - 1.5).abs() < 1e-6);
    }

    #[test]
    fn scaling_restores_the_parent_length() {
        let dir = temp_dir("scaled");
        let a = write(&dir.join("a"), 1.0, &config());
        let b = write(&dir.join("b"), 3.0, &config());
        let out = dir.join("out");
        // The average is 2; rescaled to b's length of 3 it is 3 again.
        merge(&[a, b], &[1.0, 1.0], Some(1), &out).unwrap();
        assert!((value(&out) - 3.0).abs() < 1e-6);
    }

    #[test]
    fn a_shape_mismatch_is_an_error() {
        let dir = temp_dir("mismatch");
        let a = write(&dir.join("a"), 1.0, &config());
        let mut other = config();
        other.d_model = 32;
        other.n_heads = 4;
        let b = write(&dir.join("b"), 3.0, &other);
        let out = dir.join("out");
        assert!(merge(&[a, b], &[1.0, 1.0], None, &out).is_err());
    }

    #[test]
    fn a_bad_weight_count_is_an_error() {
        let dir = temp_dir("weights");
        let a = write(&dir.join("a"), 1.0, &config());
        assert!(
            merge(
                std::slice::from_ref(&a),
                &[1.0, 1.0],
                None,
                &dir.join("out")
            )
            .is_err()
        );
        assert!(merge(&[a], &[0.0], None, &dir.join("out")).is_err());
    }
}
