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

/// Layer normalisation over the last dimension, `[rows, d] -> [rows, d]`.
#[derive(Debug)]
pub struct Norm {
    weight: Var,
    bias: Var,
    eps: f64,
}

impl Norm {
    /// Creates the normalisation with unit scale and zero shift.
    pub fn new(d_model: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            weight: Var::ones((d_model,), DType::F32, device)?,
            bias: Var::zeros((d_model,), DType::F32, device)?,
            eps: 1e-5,
        })
    }

    /// Normalises the last dimension and applies the learned affine map.
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mean = xs.mean_keepdim(D::Minus1)?;
        let centered = xs.broadcast_sub(&mean)?;
        let variance = centered.sqr()?.mean_keepdim(D::Minus1)?;
        let denom = variance.affine(1.0, self.eps)?.sqrt()?;
        let normalized = centered.broadcast_div(&denom)?;
        Ok(normalized
            .broadcast_mul(self.weight.as_tensor())?
            .broadcast_add(self.bias.as_tensor())?)
    }

    /// Appends `{prefix}.weight` and `{prefix}.bias`.
    pub fn named_vars(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        out.push((format!("{prefix}.weight"), self.weight.clone()));
        out.push((format!("{prefix}.bias"), self.bias.clone()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_output_has_zero_mean_and_unit_variance() {
        let device = Device::Cpu;
        let norm = Norm::new(4, &device).unwrap();
        let xs = Tensor::new(&[[1f32, 2., 3., 4.]], &device).unwrap();
        let ys = norm.forward(&xs).unwrap().to_vec2::<f32>().unwrap();
        let mean: f32 = ys[0].iter().sum::<f32>() / 4.0;
        let variance: f32 = ys[0].iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-5, "mean {mean}");
        assert!((variance - 1.0).abs() < 1e-3, "variance {variance}");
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
