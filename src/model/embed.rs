//! From planes to one token per square.

use anyhow::{Result, bail};
use candle_core::{Device, Tensor, Var};

use crate::encode::planes::{BOARD_SQUARES, Encoding};

use super::config::ModelConfig;
use super::dense::Dense;
use super::position::square_encoding;

/// Projects the planes of each square to `d_model` and adds the square's fixed
/// 2-D encoding.
///
/// The encoding is geometry, not a parameter: [`square_encoding`] builds it from
/// the file and the rank, so a checkpoint holds no position table.
#[derive(Debug)]
pub struct Embedding {
    projection: Dense,
    position: Tensor,
    /// Zeroes the planes the config masks out; absent when nothing is masked.
    mask: Option<Tensor>,
    d_model: usize,
    planes: usize,
}

impl Embedding {
    /// Creates the projection, the 64 square encodings and the plane mask.
    pub fn new(config: &ModelConfig, encoding: Encoding, device: &Device) -> Result<Self> {
        let planes = encoding.planes();
        let mask = match config.planes {
            Some(mask) => {
                if mask & !(1u64 << planes).wrapping_sub(1) != 0 {
                    bail!(
                        "planes mask {mask:#x} names a plane above the {planes} \
                         that `{encoding}` writes"
                    );
                }
                Some(Tensor::from_vec(
                    (0..planes)
                        .map(|plane| {
                            if (mask >> plane) & 1 == 1 {
                                1.0f32
                            } else {
                                0.0
                            }
                        })
                        .collect::<Vec<f32>>(),
                    (1, planes, 1),
                    device,
                )?)
            }
            None => None,
        };
        Ok(Self {
            projection: Dense::new(planes, config.d_model, device)?,
            position: Tensor::from_vec(
                square_encoding(config.d_model),
                (BOARD_SQUARES, config.d_model),
                device,
            )?,
            mask,
            d_model: config.d_model,
            planes,
        })
    }

    /// Maps `[batch, planes, 64]` to `[batch, 64, d_model]`.
    pub fn forward(&self, planes: &Tensor) -> Result<Tensor> {
        let (batch, plane_count, squares) = planes.dims3()?;
        if plane_count != self.planes || squares != BOARD_SQUARES {
            bail!(
                "expected planes [{batch}, {}, {BOARD_SQUARES}], got {:?}",
                self.planes,
                planes.dims()
            );
        }
        // A masked plane is zeroed here rather than left out of the tensor, so
        // the shape and every stored weight stay the same as an arm that uses
        // all of them.
        let planes = match &self.mask {
            Some(mask) => planes.broadcast_mul(mask)?,
            None => planes.clone(),
        };
        let xs = planes
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch * BOARD_SQUARES, self.planes))?;
        let xs = self
            .projection
            .forward(&xs)?
            .reshape((batch, BOARD_SQUARES, self.d_model))?;
        Ok(xs.broadcast_add(&self.position)?)
    }

    /// Appends the projection's parameters.
    pub fn named_vars(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        self.projection
            .named_vars(&format!("{prefix}.projection"), out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelVariant;

    fn config(planes: Option<u64>) -> ModelConfig {
        ModelConfig {
            d_model: 8,
            n_layers: 1,
            n_heads: 2,
            d_ff: 16,
            lookahead: None,
            plies: 1,
            variant: ModelVariant::Plain,
            encoding: None,
            planes,
        }
    }

    /// One plane lit at one square, everything else zero.
    fn lit(device: &Device, plane: usize, square: usize) -> Tensor {
        let count = Encoding::Facts.planes();
        let mut values = vec![0f32; count * BOARD_SQUARES];
        values[plane * BOARD_SQUARES + square] = 1.0;
        Tensor::from_vec(values, (1, count, BOARD_SQUARES), device).unwrap()
    }

    fn empty(device: &Device) -> Tensor {
        Tensor::zeros(
            (1, Encoding::Facts.planes(), BOARD_SQUARES),
            candle_core::DType::F32,
            device,
        )
        .unwrap()
    }

    fn out(embedding: &Embedding, input: &Tensor) -> Vec<f32> {
        embedding
            .forward(input)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    }

    #[test]
    fn a_masked_plane_cannot_change_the_output() {
        let device = Device::Cpu;
        let embedding = Embedding::new(&config(Some(0b1)), Encoding::Facts, &device).unwrap();
        let base = out(&embedding, &empty(&device));

        // Plane 33 is masked out by this config, so lighting it must not move a
        // single number; plane 0 is kept, so lighting it must.
        assert_eq!(base, out(&embedding, &lit(&device, 33, 7)));
        assert_ne!(base, out(&embedding, &lit(&device, 0, 7)));
    }

    #[test]
    fn without_a_mask_every_plane_reaches_the_output() {
        let device = Device::Cpu;
        let embedding = Embedding::new(&config(None), Encoding::Facts, &device).unwrap();
        let base = out(&embedding, &empty(&device));
        assert_ne!(base, out(&embedding, &lit(&device, 33, 7)));
    }

    #[test]
    fn a_mask_above_the_encoding_is_refused() {
        let device = Device::Cpu;
        let above = 1u64 << Encoding::Placement.planes();
        let error = Embedding::new(&config(Some(above)), Encoding::Placement, &device)
            .unwrap_err()
            .to_string();
        assert!(error.contains("placement"), "{error}");
    }
}
