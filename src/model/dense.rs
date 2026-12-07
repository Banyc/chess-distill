//! Parameterised building blocks: a dense layer and a layer norm.
//!
//! Both hold their parameters as [`Var`] so the optimizer and the checkpoint
//! writer see every parameter exactly once, in [`Dense::named_vars`] order.

use anyhow::Result;
use candle_core::{D, DType, Device, Tensor, Var};

/// `y = x Wᵀ + b`, applied to a 2-D `[rows, in_dim]` input.
#[derive(Debug)]
pub struct Dense {
    weight: Var,
    bias: Var,
}

impl Dense {
    /// Creates the layer with weights drawn from `N(0, 1/sqrt(in_dim))` and a
    /// zero bias.
    pub fn new(in_dim: usize, out_dim: usize, device: &Device) -> Result<Self> {
        let std = (1.0 / in_dim as f64).sqrt() as f32;
        Ok(Self {
            weight: Var::randn(0f32, std, (out_dim, in_dim), device)?,
            bias: Var::zeros((out_dim,), DType::F32, device)?,
        })
    }

    /// Applies the layer.
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let weight = self.weight.as_tensor().t()?;
        Ok(xs.matmul(&weight)?.broadcast_add(self.bias.as_tensor())?)
    }

    /// Appends `{prefix}.weight` and `{prefix}.bias`.
    pub fn named_vars(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        out.push((format!("{prefix}.weight"), self.weight.clone()));
        out.push((format!("{prefix}.bias"), self.bias.clone()));
    }
}

/// Root-mean-square normalisation over the last dimension, `[rows, d] -> [rows, d]`.
///
/// `y = x / sqrt(mean(x²) + eps) * w`: the vector is rescaled to unit RMS and
/// rotated by a learned gain. The mean is not subtracted, so one parameter
/// vector replaces LayerNorm's weight and bias, and one reduction replaces two.
#[derive(Debug)]
pub struct RmsNorm {
    weight: Var,
    eps: f64,
}

impl RmsNorm {
    /// Creates the normalisation with unit gain.
    pub fn new(d_model: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            weight: Var::ones((d_model,), DType::F32, device)?,
            eps: 1e-5,
        })
    }

    /// Normalises the last dimension and applies the learned gain.
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mean_square = xs.sqr()?.mean_keepdim(D::Minus1)?;
        let inverse_rms = mean_square.affine(1.0, self.eps)?.sqrt()?.recip()?;
        Ok(xs
            .broadcast_mul(&inverse_rms)?
            .broadcast_mul(self.weight.as_tensor())?)
    }

    /// Appends `{prefix}.weight`.
    pub fn named_vars(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        out.push((format!("{prefix}.weight"), self.weight.clone()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_scales_to_unit_rms_without_centering() {
        let device = Device::Cpu;
        let norm = RmsNorm::new(4, &device).unwrap();
        let xs = Tensor::new(&[[1f32, 2., 3., 4.]], &device).unwrap();
        let ys = norm.forward(&xs).unwrap().to_vec2::<f32>().unwrap();
        let mean: f32 = ys[0].iter().sum::<f32>() / 4.0;
        let rms: f32 = (ys[0].iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-4, "rms {rms}");
        // The mean is kept, not removed: 2.5 / sqrt(7.5).
        assert!((mean - 0.912_870_9).abs() < 1e-5, "mean {mean}");
    }

    #[test]
    fn rms_norm_is_scale_invariant() {
        let device = Device::Cpu;
        let norm = RmsNorm::new(3, &device).unwrap();
        let xs = Tensor::new(&[[1f32, -2., 0.5]], &device).unwrap();
        let scaled = xs.affine(10.0, 0.0).unwrap();
        let a = norm.forward(&xs).unwrap().to_vec2::<f32>().unwrap();
        let b = norm.forward(&scaled).unwrap().to_vec2::<f32>().unwrap();
        for (x, y) in a[0].iter().zip(&b[0]) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
    }

    #[test]
    fn dense_shapes_its_output() {
        let device = Device::Cpu;
        let layer = Dense::new(3, 5, &device).unwrap();
        let xs = Tensor::zeros((7, 3), DType::F32, &device).unwrap();
        assert_eq!(layer.forward(&xs).unwrap().dims(), &[7, 5]);

        let mut names = Vec::new();
        layer.named_vars("block", &mut names);
        assert_eq!(names.len(), 2);
        assert_eq!(names[0].0, "block.weight");
        assert_eq!(names[1].0, "block.bias");
    }
}
