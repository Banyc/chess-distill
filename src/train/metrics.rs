//! The loss history of a run, on disk.
//!
//! Every step appends one row to `<run>/metrics.csv`, flushed immediately: a
//! run that is stopped, killed or interrupted keeps the curve up to its last
//! completed step, and `chess-distill plot` redraws it from the file alone.
//!
//! The header names the columns, so a file written before a column existed
//! still reads: a missing column is `NaN`, and the figure skips what it cannot
//! draw.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

/// File name inside the run directory.
pub const FILE: &str = "metrics.csv";

/// Columns written, in order.
pub const COLUMNS: [&str; 8] = [
    "step", "loss", "top1", "lr", "entropy", "kl", "overlap", "value",
];

/// One row of the history.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetricPoint {
    /// Optimizer step, counting from 1.
    pub step: usize,
    /// Cross entropy between teacher and model, mean over the batch.
    pub loss: f32,
    /// Fraction of positions whose best legal move is the teacher's.
    pub top1: f32,
    /// Learning rate used by the step.
    pub lr: f64,
    /// Teacher entropy `H(p)`, mean over the batch, in nats.
    pub entropy: f32,
    /// `KL(p ‖ q)`, which is `loss - entropy`, mean over the batch.
    pub kl: f32,
    /// `sum_c p_c q_c`: the probability that a move drawn from the teacher and
    /// a move drawn from the model are the same move.
    pub overlap: f32,
    /// Mean squared error of the value head against the teacher value.
    pub value: f32,
}

impl MetricPoint {
    /// A row whose KL is read off the two numbers it already has.
    pub fn new(
        step: usize,
        loss: f32,
        top1: f32,
        lr: f64,
        entropy: f32,
        overlap: f32,
        value: f32,
    ) -> Self {
        Self {
            step,
            loss,
            top1,
            lr,
            entropy,
            kl: loss - entropy,
            overlap,
            value,
        }
    }
}

/// Appends rows to the run's CSV.
#[derive(Debug)]
pub struct MetricsWriter {
    path: PathBuf,
    out: BufWriter<File>,
}

impl MetricsWriter {
    /// Creates `dir/metrics.csv`, replacing an earlier file.
    pub fn create(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating run directory `{}`", dir.display()))?;
        let path = dir.join(FILE);
        let file = File::create(&path)
            .with_context(|| format!("creating metrics file `{}`", path.display()))?;
        let mut out = BufWriter::new(file);
        writeln!(out, "{}", COLUMNS.join(","))?;
        out.flush()?;
        Ok(Self { path, out })
    }

    /// The file being written.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Writes one row and flushes it.
    pub fn record(&mut self, point: MetricPoint) -> Result<()> {
        writeln!(
            self.out,
            "{},{},{},{},{},{},{},{}",
            point.step,
            number(point.loss),
            number(point.top1),
            number_f64(point.lr),
            number(point.entropy),
            number(point.kl),
            number(point.overlap),
            number(point.value),
        )
        .with_context(|| format!("appending to `{}`", self.path.display()))?;
        self.out.flush()?;
        Ok(())
    }
}

/// Reads a run's history.
///
/// A run killed mid-write leaves a partial last line; that line is dropped. A
/// malformed line anywhere else is an error: the file is machine-written, so a
/// bad row means the file was edited or mixed up, not that the run was cut
/// short.
pub fn read(dir: &Path) -> Result<Vec<MetricPoint>> {
    let path = dir.join(FILE);
    let file =
        File::open(&path).with_context(|| format!("opening metrics file `{}`", path.display()))?;
    let mut lines = BufReader::new(file).lines();
    let header = lines
        .next()
        .with_context(|| format!("`{}` is empty", path.display()))??;
    let columns = Columns::parse(&path, &header)?;

    let mut points = Vec::new();
    let mut pending: Option<(usize, String)> = None;
    for (offset, line) in lines.enumerate() {
        let line = line?;
        let number = offset + 2;
        if let Some((previous_number, previous)) = pending.replace((number, line)) {
            points.push(columns.parse_row(&path, previous_number, &previous)?);
        }
    }
    // The last line is parsed leniently: a killed run leaves it incomplete.
    if let Some((number, last)) = pending
        && let Ok(point) = columns.parse_row(&path, number, &last)
    {
        points.push(point);
    }
    if points.is_empty() {
        bail!("`{}` holds no complete row", path.display());
    }
    Ok(points)
}

/// Column positions, read from the header so an older file still skips in.
#[derive(Debug)]
struct Columns {
    /// Fields the header declares. The writer emits one per column, so a row
    /// with fewer has been cut mid-write.
    width: usize,
    step: usize,
    loss: usize,
    top1: Option<usize>,
    lr: Option<usize>,
    entropy: Option<usize>,
    kl: Option<usize>,
    overlap: Option<usize>,
    value: Option<usize>,
}

impl Columns {
    fn parse(path: &Path, header: &str) -> Result<Self> {
        let names: Vec<&str> = header.split(',').map(str::trim).collect();
        let find = |name: &str| names.iter().position(|column| *column == name);
        let required = |name: &str| -> Result<usize> {
            find(name).with_context(|| format!("`{}` has no `{name}` column", path.display()))
        };
        Ok(Self {
            width: names.len(),
            step: required("step")?,
            loss: required("loss")?,
            top1: find("top1"),
            lr: find("lr"),
            entropy: find("entropy"),
            kl: find("kl"),
            overlap: find("overlap"),
            value: find("value"),
        })
    }

    fn parse_row(&self, path: &Path, number: usize, line: &str) -> Result<MetricPoint> {
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() < self.width {
            bail!(
                "`{}` line {number} has {} fields, the header declares {}",
                path.display(),
                fields.len(),
                self.width
            );
        }
        let field = |index: usize| -> Option<&str> {
            fields.get(index).copied().filter(|text| !text.is_empty())
        };
        let required = |index: usize, name: &str| -> Result<&str> {
            field(index)
                .with_context(|| format!("`{}` line {number} has no `{name}`", path.display()))
        };
        let optional = |index: Option<usize>| -> &str { index.and_then(field).unwrap_or("") };

        let step = required(self.step, "step")?
            .parse::<usize>()
            .with_context(|| {
                format!(
                    "`{}` line {number}: `step` is not an integer",
                    path.display()
                )
            })?;
        let number_of = |text: &str, name: &str| -> Result<f64> {
            if text.is_empty() {
                return Ok(f64::NAN);
            }
            text.parse::<f64>().with_context(|| {
                format!(
                    "`{}` line {number}: `{name}` is `{text}`, not a number",
                    path.display()
                )
            })
        };
        let loss = number_of(required(self.loss, "loss")?, "loss")? as f32;
        Ok(MetricPoint {
            step,
            loss,
            top1: number_of(optional(self.top1), "top1")? as f32,
            lr: number_of(optional(self.lr), "lr")?,
            entropy: number_of(optional(self.entropy), "entropy")? as f32,
            kl: number_of(optional(self.kl), "kl")? as f32,
            overlap: number_of(optional(self.overlap), "overlap")? as f32,
            value: number_of(optional(self.value), "value")? as f32,
        })
    }
}

fn number(value: f32) -> String {
    if value.is_finite() {
        value.to_string()
    } else {
        String::new()
    }
}

fn number_f64(value: f64) -> String {
    if value.is_finite() {
        value.to_string()
    } else {
        String::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "chess-distill-metrics-{}-{name}",
            std::process::id()
        ));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn roundtrips_a_history_with_the_decomposition() {
        let dir = run_dir("roundtrip");
        let mut writer = MetricsWriter::create(&dir).unwrap();
        let expected = [
            MetricPoint::new(1, 3.5, 0.0, 1e-6, 1.0, 0.25, 0.5),
            MetricPoint::new(2, 2.0, 0.5, 2e-6, 0.75, 0.5, 0.25),
        ];
        for point in expected {
            writer.record(point).unwrap();
        }
        let read_back = read(&dir).unwrap();
        assert_eq!(read_back.len(), 2);
        assert_eq!(read_back[0], expected[0]);
        assert_eq!(read_back[1], expected[1]);
        // KL is the loss minus the floor, both means over the same batch.
        assert!((read_back[0].kl - 2.5).abs() < 1e-6);
        assert!((read_back[1].kl - 1.25).abs() < 1e-6);
        assert_eq!(read_back[0].value, 0.5);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn reads_a_file_written_before_the_decomposition() {
        let dir = run_dir("legacy");
        std::fs::write(
            dir.join(FILE),
            "step,loss,top1,lr\n1,3.5,0.25,0.001\n2,3.0,0.5,0.0005\n",
        )
        .unwrap();
        let points = read(&dir).unwrap();
        assert_eq!(points.len(), 2);
        assert_eq!(points[1].loss, 3.0);
        assert_eq!(points[1].top1, 0.5);
        assert_eq!(points[1].lr, 0.0005);
        assert!(points[1].entropy.is_nan() && points[1].kl.is_nan() && points[1].overlap.is_nan());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn ignores_a_column_it_does_not_know() {
        let dir = run_dir("extra");
        std::fs::write(
            dir.join(FILE),
            "step,loss,top1,lr,notes\n1,2.0,0.5,0.001,hello\n",
        )
        .unwrap();
        let points = read(&dir).unwrap();
        assert_eq!(points.len(), 1);
        assert_eq!(points[0].loss, 2.0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn drops_a_partial_last_row() {
        let dir = run_dir("partial");
        let mut writer = MetricsWriter::create(&dir).unwrap();
        writer
            .record(MetricPoint::new(1, 4.0, 0.5, 1e-3, 0.9, 0.3, 0.2))
            .unwrap();
        let path = dir.join(FILE);
        let mut text = std::fs::read_to_string(&path).unwrap();
        text.push_str("2,3.1");
        std::fs::write(&path, text).unwrap();
        assert_eq!(read(&dir).unwrap().len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_broken_earlier_row_is_an_error() {
        let dir = run_dir("broken");
        std::fs::write(dir.join(FILE), "step,loss,top1,lr\n1,oops,0,1\n2,3,0,1\n").unwrap();
        assert!(read(&dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_missing_loss_column_is_an_error() {
        let dir = run_dir("nocolumn");
        std::fs::write(dir.join(FILE), "step,entropy\n1,0.9\n").unwrap();
        assert!(read(&dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
